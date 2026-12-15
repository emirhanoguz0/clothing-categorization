"""B08: versioned inference adapter for the v10b EfficientNet-B0 *subtype* head (class-structure-v1).

Independent of the legacy 19-attribute EfficientNet (``efficientnet_attribute19``): it never
reads that model's weights/thresholds and publishes under its own F01 namespace
``efficientnet_b0_subtype_v10b``. It loads the existing B02 fine-tune checkpoint and the B06
calib-only temperature/abstention profile, verifies both by SHA-256 and identity, and returns
per-garment records with raw logits, raw and calibrated probabilities, a decision
(``predicted`` / ``unknown``) and provenance; ``to_f01`` turns a record into a validated F01
subtype packet that ``to_e02`` can project.

Safe fallback (never forces a label):
* checkpoint missing / SHA mismatch / wrong format or identity / torch missing
  -> ``UnavailableSubtypeAdapter``: every garment is ``unavailable`` (E02 shows the parent category);
* calibration profile missing / SHA mismatch / invalid / bound to another checkpoint
  -> model still runs, but every garment is ``unknown`` with raw logits only (``uncalibrated``);
* non-finite model output or an unusable crop -> that garment is ``unavailable``.

No training, threshold tuning, dataset evaluation or local app wiring happens here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .calibration import SCHEMA as PROFILE_SCHEMA, probabilities
from .contract import REPO_ROOT, ClassSpec, load_class_spec, sha256_file

SCHEMA = "b08-subtype-inference-v1"
ADAPTER_VERSION = "b08-subtype-adapter-v1"
MODEL_ID = "efficientnet_b0_subtype_v10b"
MODEL_NAME = "efficientnet_b0"
PINNED_CHECKPOINT_SHA256 = "1dacaa12c685bbf3a0fc34a7dfb8256026feaf4bb695e53913b6b9994d83554a"
DEFAULT_PROFILE_PATH = REPO_ROOT / "evidence/gates/2026-11-09/b06_effb0_v10b_calibration_r1/profile.json"
# Portable text hash (UTF-8, CRLF -> LF), identical to the B06 evidence hashes.json entry.
PINNED_PROFILE_SHA256 = "5a780e224d80ba9f401b092cf8b03ea97d3becbf17ccbb761126956d0df58ef5"
PREPROCESSING_CONFIG = "configs/b08_subtype_preprocessing_v1.json"
THRESHOLD_POLICIES = ("class", "global")
THRESHOLD_STATUSES = ("SELECTED", "ABSTAIN_ALL_NO_FEASIBLE_SUPPORT", "NOT_SUPPORTED")
LIMITATIONS = (
    "Temperature/thresholds were fitted and measured on the same B06 calib rows (apparent metrics).",
    "Calib labels are automatic v10b proxies; no human-verified support or independent holdout.",
    "unknown is low-confidence abstention, not validated OOD detection.",
    "denim/leather jackets are NOT_SUPPORTED; trousers/leggings/sweatpants always abstain under the class policy.",
)


class AdapterError(ValueError):
    """A checkpoint, profile or input violates the B08 contract."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def text_sha256(path) -> str:
    """Git-portable text hash: UTF-8 bytes with CRLF normalised to LF."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def line_ending_sha256_variants(path) -> tuple[str, str]:
    """(LF, CRLF) hashes of the same text content.

    B06 was calibrated on a Windows ``core.autocrlf`` checkout, so its recorded
    class-structure hash is the CRLF working-tree hash while Git (and Linux CI)
    hold LF bytes.  Both variants are bound to the exact current content; any
    content change still fails closed.
    """
    lf = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return (hashlib.sha256(lf).hexdigest(),
            hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest())


def _finite(value, lo=-math.inf, hi=math.inf):
    return type(value) in (int, float) and math.isfinite(value) and lo <= value <= hi


def preprocessing_provenance():
    """Exactly the F01 subtype provenance the class-structure-v1 taxonomy expects (raw-byte config SHA)."""
    from src.model_contracts.validation import metadata_file
    config, sha = metadata_file(PREPROCESSING_CONFIG)
    return dict(preprocessing_version=config["version"], preprocessing_sha256=sha,
                crop_policy=config["crop_policy_version"])


# ---------------------------------------------------------------- calibration profile

def validate_profile(profile: dict, spec: ClassSpec, checkpoint_sha256: str | None = None) -> dict:
    """Strict B06 profile check; raises AdapterError('PROFILE_INVALID' | 'PROFILE_CHECKPOINT_MISMATCH')."""
    def bad(detail):
        raise AdapterError("PROFILE_INVALID", detail)

    if not isinstance(profile, dict) or profile.get("schema") != PROFILE_SCHEMA or profile.get("role") != "calib":
        bad("schema/role must be b06 calib")
    if profile.get("class_codes") != list(spec.codes):
        bad("class codes differ from class-structure-v1")
    context = profile.get("context")
    if not isinstance(context, dict) or context.get("model") != MODEL_NAME:
        bad("context must name efficientnet_b0")
    structure_hashes = {spec.sha256,
                        *line_ending_sha256_variants(REPO_ROOT / "configs/class_structure_v1.json")}
    if context.get("class_structure_sha256") not in structure_hashes:
        bad("class-structure-v1 file hash differs from the calibrated one")
    if checkpoint_sha256 is not None and context.get("checkpoint_sha256") != checkpoint_sha256:
        raise AdapterError("PROFILE_CHECKPOINT_MISMATCH", "profile was fitted for another checkpoint")
    active = profile.get("active_indices")
    if (not isinstance(active, list) or not active or len(set(active)) != len(active) or active != sorted(active)
            or any(type(i) is not int or not 0 <= i < spec.num_classes for i in active)):
        bad("active_indices")
    bounds = profile.get("temperature_bounds")
    temperature = profile.get("temperature")
    if (not isinstance(bounds, list) or len(bounds) != 2 or not all(_finite(b) for b in bounds)
            or not _finite(temperature, max(bounds[0], 1e-12), bounds[1])):
        bad("temperature must be finite, positive and inside its bounds")
    rules = profile.get("class_thresholds")
    if not isinstance(rules, dict) or set(rules) != {str(i) for i in range(spec.num_classes)}:
        bad("class_thresholds must cover every class code")
    for key, rule in rules.items():
        _validate_rule(rule, int(key) in active, f"class {key}")
    _validate_rule(profile.get("global_threshold"), True, "global")
    return profile


def _validate_rule(rule, active, where):
    if not isinstance(rule, dict) or rule.get("status") not in THRESHOLD_STATUSES:
        raise AdapterError("PROFILE_INVALID", f"{where}: threshold status")
    threshold = rule.get("threshold")
    if not active and (rule["status"] != "NOT_SUPPORTED" or threshold is not None):
        raise AdapterError("PROFILE_INVALID", f"{where}: inactive class must be NOT_SUPPORTED/null")
    if rule["status"] == "SELECTED":
        if not _finite(threshold, 0.0, 1.0):
            raise AdapterError("PROFILE_INVALID", f"{where}: selected threshold must be in [0,1]")
    elif threshold is not None:
        raise AdapterError("PROFILE_INVALID", f"{where}: abstaining rule must have a null threshold")


def load_profile(path=DEFAULT_PROFILE_PATH, *, expected_sha256=PINNED_PROFILE_SHA256, spec=None,
                 checkpoint_sha256=None):
    """Returns (profile, portable sha). expected_sha256=None skips pinning (tests only)."""
    path = Path(path)
    if not path.is_file():
        raise AdapterError("PROFILE_MISSING", str(path))
    digest = text_sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise AdapterError("PROFILE_SHA_MISMATCH", digest)
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AdapterError("PROFILE_INVALID", "not UTF-8 JSON") from exc
    return validate_profile(profile, spec or load_class_spec(), checkpoint_sha256), digest


# ---------------------------------------------------------------- pure decision rule

def decide(logits, profile, spec: ClassSpec, *, active_indices, threshold_policy="class"):
    """Pure numpy decision for a [N, C] logit batch. ``profile=None`` -> uncalibrated abstention."""
    if threshold_policy not in THRESHOLD_POLICIES:
        raise ValueError(f"threshold_policy must be one of {THRESHOLD_POLICIES}")
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != spec.num_classes:
        raise ValueError("Expected [N, 18] logits")
    active = list(active_indices)
    rows = []
    for row in x:
        out = dict(raw_logits=row.tolist(), raw_probabilities=None, calibrated_probabilities=None,
                   class_id=None, label=None, confidence=None, threshold=None, threshold_status=None,
                   threshold_policy=threshold_policy if profile is not None else None)
        if not np.isfinite(row[active]).all():
            out.update(status="unavailable", abstain_reason="NON_FINITE_MODEL_OUTPUT", raw_logits=None)
            rows.append(out)
            continue
        if not np.isfinite(row).all():  # untrained inactive columns are irrelevant but must stay JSON-safe
            row = np.where(np.isfinite(row), row, 0.0)
            out["raw_logits"] = row.tolist()
        raw = probabilities(row[None], 1.0, active)[0]
        out["raw_probabilities"] = raw.tolist()
        if profile is None:
            out.update(status="unknown", abstain_reason="CALIBRATION_PROFILE_UNAVAILABLE")
            rows.append(out)
            continue
        calibrated = probabilities(row[None], profile["temperature"], active)[0]
        index = int(calibrated.argmax())
        confidence = float(calibrated[index])
        rule = profile["class_thresholds"][str(index)] if threshold_policy == "class" else profile["global_threshold"]
        out.update(calibrated_probabilities=calibrated.tolist(), threshold=rule["threshold"],
                   threshold_status=rule["status"])
        if rule["threshold"] is None:
            out.update(status="unknown", abstain_reason="CLASS_" + rule["status"] + ":" + spec.codes[index])
        elif confidence >= rule["threshold"]:
            out.update(status="predicted", class_id=index, label=spec.codes[index], confidence=confidence,
                       abstain_reason=None)
        else:
            out.update(status="unknown", abstain_reason="BELOW_CALIBRATED_THRESHOLD:" + spec.codes[index])
        rows.append(out)
    return rows


# ---------------------------------------------------------------- crop / preprocess

def crop_box_xyxy(bbox, width: int, height: int):
    """F01 half-open float bbox -> integer PIL box: floor(x1,y1), ceil(x2,y2), clamped."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or not all(_finite(v) for v in bbox):
        raise AdapterError("PREPROCESS_FAILED", "bbox must be four finite numbers")
    x1, y1, x2, y2 = bbox
    box = (max(0, math.floor(x1)), max(0, math.floor(y1)), min(width, math.ceil(x2)), min(height, math.ceil(y2)))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise AdapterError("PREPROCESS_FAILED", f"empty crop for {list(bbox)} on {width}x{height}")
    return box


def preprocess(image, bbox_xyxy=None):
    """PIL image (+ optional F01 bbox) -> float32 tensor [3,224,224], same eval transform as training."""
    from .models import build_transforms
    rgb = image.convert("RGB")
    if bbox_xyxy is not None:
        rgb = rgb.crop(crop_box_xyxy(bbox_xyxy, *rgb.size))
    return build_transforms("none")[1](rgb)


# ---------------------------------------------------------------- adapters

class _Base:
    model_id = MODEL_ID

    def _record(self, item, decision, provenance, calibration, latency):
        record = dict(schema=SCHEMA, adapter_version=ADAPTER_VERSION, model_id=self.model_id,
                      binding=copy.deepcopy(item.get("binding")), taxonomy_version="class-structure-v1",
                      class_order=list(self.spec.codes), active_codes=[self.spec.codes[i] for i in self.active],
                      calibration=copy.deepcopy(calibration), provenance=copy.deepcopy(provenance),
                      latency_ms=copy.deepcopy(latency), limitations=list(LIMITATIONS))
        record.update(decision)
        return record

    def to_f01(self, record):
        """Validated F01 subtype packet. Calibrated mode exports calibrated probabilities only."""
        from src.model_contracts.adapters import unavailable_subtype
        from src.model_contracts.validation import validate_subtype
        binding = record["binding"]
        if record["status"] == "unavailable":
            return unavailable_subtype(binding, self.model_id, record["abstain_reason"])
        calibrated = record["calibration"]["status"] == "calibrated"
        scores = (dict(kind="probabilities", values=record["calibrated_probabilities"]) if calibrated
                  else dict(kind="logits", values=record["raw_logits"]))
        packet = dict(binding=copy.deepcopy(binding), model_id=self.model_id, status=record["status"],
                      class_id=record["class_id"], label=record["label"], class_order=list(self.spec.codes),
                      taxonomy_version="class-structure-v1", scores=copy.deepcopy(scores),
                      confidence=record["confidence"],
                      calibration=dict(status=record["calibration"]["status"],
                                       artifact_sha256=record["calibration"]["artifact_sha256"],
                                       selected_on=record["calibration"]["selected_on"]),
                      provenance={k: record["provenance"][k] for k in
                                  ("checkpoint_sha256", "preprocessing_version", "preprocessing_sha256", "crop_policy")},
                      abstain_reason=record["abstain_reason"])
        return validate_subtype(packet, binding)

    def attach(self, f01_result, records):
        """Join subtype packets into an F01 result (no other model packet is touched)."""
        from src.model_contracts.adapters import join_components
        return join_components(f01_result, subtypes=[self.to_f01(r) for r in records])


class UnavailableSubtypeAdapter(_Base):
    """Fallback when the checkpoint cannot be trusted: never scores, never labels."""

    def __init__(self, reason: str, detail: str = "", spec: ClassSpec | None = None):
        self.reason, self.detail = reason, detail
        self.spec = spec or load_class_spec()
        self.active = []
        self.status = dict(adapter="UNAVAILABLE", reason=reason, detail=detail, calibration="not_available")

    def infer(self, items):
        calibration = dict(status="not_available", artifact_sha256=None, selected_on=None)
        provenance = dict.fromkeys(("checkpoint_sha256", "preprocessing_version", "preprocessing_sha256", "crop_policy"))
        decision = dict(status="unavailable", abstain_reason=self.reason, raw_logits=None, raw_probabilities=None,
                        calibrated_probabilities=None, class_id=None, label=None, confidence=None,
                        threshold=None, threshold_status=None, threshold_policy=None)
        return [self._record(item, decision, provenance, calibration, None) for item in items]


class SubtypeInferenceAdapter(_Base):
    """Loaded, identity-verified checkpoint (+ optional verified B06 profile)."""

    def __init__(self, model, *, spec, active, checkpoint_sha256, epoch, profile, profile_sha256,
                 profile_error, device, amp, threshold_policy, warnings):
        self.model, self.spec, self.active = model, spec, list(active)
        self.checkpoint_sha256, self.epoch = checkpoint_sha256, epoch
        self.profile, self.profile_sha256, self.profile_error = profile, profile_sha256, profile_error
        self.device, self.amp, self.threshold_policy = device, amp, threshold_policy
        self.warnings = list(warnings)
        self.preprocessing = preprocessing_provenance()
        calibrated = profile is not None
        self.calibration = dict(status="calibrated" if calibrated else "uncalibrated",
                                artifact_sha256=profile_sha256 if calibrated else None,
                                selected_on="calibration" if calibrated else None,
                                temperature=profile["temperature"] if calibrated else None,
                                profile_error=profile_error)
        self.status = dict(adapter="CALIBRATED" if calibrated else "UNCALIBRATED_ABSTAIN_ONLY",
                           checkpoint_sha256=checkpoint_sha256, checkpoint_epoch=epoch,
                           profile_sha256=profile_sha256, profile_error=profile_error,
                           device=str(device), amp=amp, threshold_policy=threshold_policy, warnings=self.warnings)

    @classmethod
    def load(cls, checkpoint, *, expected_checkpoint_sha256=PINNED_CHECKPOINT_SHA256,
             profile_path=DEFAULT_PROFILE_PATH, expected_profile_sha256=PINNED_PROFILE_SHA256,
             device="cpu", amp="off", threshold_policy="class", spec=None):
        """Strict: raises AdapterError for checkpoint problems; profile problems -> uncalibrated mode."""
        if threshold_policy not in THRESHOLD_POLICIES or amp not in ("off", "fp16"):
            raise ValueError("Invalid threshold_policy/amp")
        if not isinstance(expected_checkpoint_sha256, str) or len(expected_checkpoint_sha256) != 64:
            raise AdapterError("CHECKPOINT_SHA_NOT_PINNED")
        spec = spec or load_class_spec()
        path = Path(checkpoint)
        if not path.is_file():
            raise AdapterError("CHECKPOINT_MISSING", str(path))
        digest = sha256_file(path)
        if digest != expected_checkpoint_sha256:
            raise AdapterError("CHECKPOINT_SHA_MISMATCH", digest)
        try:
            import torch
        except ImportError as exc:
            raise AdapterError("TORCH_UNAVAILABLE") from exc
        from .engine import load_checkpoint
        from .models import build_classifier
        try:
            ckpt = load_checkpoint(path, spec)
        except Exception as exc:  # wrong format, class codes or unreadable pickle
            raise AdapterError("CHECKPOINT_FORMAT_INVALID", str(exc)) from exc
        if ckpt.get("model_name") != MODEL_NAME or ckpt.get("config", {}).get("freeze") != "none":
            raise AdapterError("CHECKPOINT_IDENTITY_MISMATCH", "requires the full fine-tune EfficientNet-B0")
        try:
            active = [spec.index(c) for c in ckpt["active_codes"]]
        except (KeyError, ValueError) as exc:
            raise AdapterError("CHECKPOINT_IDENTITY_MISMATCH", "active codes") from exc
        warnings = []
        profile, profile_sha, profile_error = None, None, None
        try:
            profile, profile_sha = load_profile(profile_path, expected_sha256=expected_profile_sha256, spec=spec,
                                                checkpoint_sha256=digest)
            if profile["active_indices"] != active:
                raise AdapterError("PROFILE_INVALID", "active classes differ from checkpoint")
        except AdapterError as exc:
            profile, profile_sha, profile_error = None, None, exc.reason
        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            warnings.append("CUDA_UNAVAILABLE_FELL_BACK_TO_CPU")
            dev = torch.device("cpu")
        if dev.type != "cuda" and amp != "off":
            amp = "off"
        try:
            model, _ = build_classifier(MODEL_NAME, spec.num_classes, active, pretrained=False,
                                        dropout=ckpt["config"].get("dropout", 0.2))
            model.load_state_dict(ckpt["model_state"], strict=True)
        except Exception as exc:
            raise AdapterError("CHECKPOINT_STATE_INVALID", str(exc)) from exc
        if model.active_indices.tolist() != active:
            raise AdapterError("CHECKPOINT_IDENTITY_MISMATCH", "active mask metadata drift")
        model.requires_grad_(False)
        model.eval()
        model.to(dev)
        return cls(model, spec=spec, active=active, checkpoint_sha256=digest, epoch=ckpt.get("epoch"),
                   profile=profile, profile_sha256=profile_sha, profile_error=profile_error, device=dev, amp=amp,
                   threshold_policy=threshold_policy, warnings=warnings)

    def infer(self, items):
        """items: [{binding, image (PIL), bbox_xyxy (F01 half-open) or None}] -> B08 records."""
        import torch
        from .engine import autocast
        items = list(items)
        start = time.perf_counter()
        tensors, ok, failed = [], [], {}
        for index, item in enumerate(items):
            try:
                tensors.append(preprocess(item["image"], item.get("bbox_xyxy")))
                ok.append(index)
            except AdapterError as exc:
                failed[index] = exc.reason
            except Exception:  # unreadable/corrupt image object
                failed[index] = "PREPROCESS_FAILED"
        t_pre = time.perf_counter()
        logits = np.empty((0, self.spec.num_classes))
        forward_error = None
        if tensors:
            try:
                with torch.inference_mode(), autocast(self.device, self.amp):
                    out = self.model(torch.stack(tensors).to(self.device))
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                logits = out.float().cpu().numpy()
            except Exception:
                forward_error = "INFERENCE_FAILED"
        t_fwd = time.perf_counter()
        decisions = decide(logits, self.profile, self.spec, active_indices=self.active,
                           threshold_policy=self.threshold_policy) if forward_error is None else []
        t_post = time.perf_counter()
        latency = dict(batch_size=len(items), preprocess=1e3 * (t_pre - start), forward=1e3 * (t_fwd - t_pre),
                       postprocess=1e3 * (t_post - t_fwd), total=1e3 * (t_post - start), device=str(self.device),
                       amp=self.amp)
        provenance = dict(checkpoint_sha256=self.checkpoint_sha256, checkpoint_epoch=self.epoch,
                          profile_sha256=self.profile_sha256, device=str(self.device), amp=self.amp,
                          **self.preprocessing)
        by_index = dict(zip(ok, decisions))
        records = []
        for index, item in enumerate(items):
            decision = by_index.get(index)
            if decision is None:
                reason = failed.get(index, forward_error or "INFERENCE_FAILED")
                decision = dict(status="unavailable", abstain_reason=reason, raw_logits=None, raw_probabilities=None,
                                calibrated_probabilities=None, class_id=None, label=None, confidence=None,
                                threshold=None, threshold_status=None, threshold_policy=None)
            records.append(self._record(item, decision, provenance, self.calibration, latency))
        return records


def load_adapter(checkpoint, **kwargs):
    """Safe entry point: never raises for checkpoint/profile problems; returns a fallback adapter instead."""
    try:
        return SubtypeInferenceAdapter.load(checkpoint, **kwargs)
    except AdapterError as exc:
        return UnavailableSubtypeAdapter(exc.reason, str(exc), kwargs.get("spec"))
