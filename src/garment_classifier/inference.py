"""C08 (#39): F01/E02 inference adapter for the EXP019 DINOv2 subtype ensemble (class-structure-v1).

Same record and F01 packet format as the B08 EfficientNet adapter (it reuses B08's ``_Base`` and pure
``decide``), published under its own namespace ``dinov2_vits14_subtype_v10b_ensemble``. The manifest
``configs/c08_dinov2_ensemble_v1.json`` pins every member checkpoint by SHA-256 and holds the calib-only
temperature and abstain threshold (C07); ``configs/c08_dinov2_r1_v1.json`` is r1 alone with
its own C07 calibration (fast mode). Members run at their own input size; their softmax
probabilities are averaged and ``log(mean probability)`` is handed to ``decide`` as logits, so the
temperature means exactly what C07 fitted.

Fallback, never forcing a label:
* manifest missing/invalid, member missing or SHA mismatch -> ``UnavailableSubtypeAdapter`` (E02 shows the parent category)
* calibrated confidence below the threshold -> F01 ``unknown``; the record also carries ``fallback``:
  the parent (blazer -> jacket) or group (Upper body / Lower body / Dress) that does pass the threshold, for display.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from .contract import REPO_ROOT, ClassSpec, load_class_spec, sha256_file
from .subtype_adapter import AdapterError, UnavailableSubtypeAdapter, _Base, crop_box_xyxy, decide, text_sha256

MODEL_ID = "dinov2_vits14_subtype_v10b_ensemble"
MANIFEST_VERSION = "c08-dinov2-ensemble-v1"
DEFAULT_MANIFEST = REPO_ROOT / "configs/c08_dinov2_ensemble_v1.json"
PREPROCESSING_CONFIG = "configs/c08_dinov2_ensemble_preprocessing_v1.json"
GROUP_NAMES = {"upper": "Upper body", "lower": "Lower body", "dress": "Dress"}
LIMITATIONS = (
    "Temperature/threshold fitted on calib; test measured once (macro-F1 0.832, coverage 91.8%, risk 5.9%).",
    "Labels are automatic v10b proxies; no human-verified independent holdout.",
    "unknown is low-confidence abstention; OOD AUROC 0.82 on Fashionpedia vest/jumpsuit/cape only.",
    "denim/leather jackets are NOT_SUPPORTED.",
)


def hierarchy_fallback(probs: dict, spec: ClassSpec, threshold: float) -> dict | None:
    """Parent, then group, whose summed probability reaches the threshold (display only, not an F01 label)."""
    top = max(probs, key=probs.get)
    for parent in spec.ancestors(top):
        p = sum(v for c, v in probs.items() if c == parent or parent in spec.ancestors(c))
        if p >= threshold:
            return {"level": "parent", "code": parent, "probability": p}
    group = spec.group(top)
    p = sum(v for c, v in probs.items() if spec.group(c) == group)
    if p >= threshold:
        return {"level": "group", "code": group, "name_en": GROUP_NAMES.get(group, group), "probability": p}
    return None


def preprocessing_provenance():
    from src.model_contracts.validation import metadata_file
    config, sha = metadata_file(PREPROCESSING_CONFIG)
    return dict(preprocessing_version=config["version"], preprocessing_sha256=sha,
                crop_policy=config["crop_policy_version"])


def load_manifest(path=DEFAULT_MANIFEST, spec=None):
    path = Path(path)
    if not path.is_file():
        raise AdapterError("MANIFEST_MISSING", str(path))
    m = json.loads(path.read_text(encoding="utf-8"))
    ok = (m.get("version") == MANIFEST_VERSION and m.get("model_id") == MODEL_ID and m.get("fitted_on") == "calib"
          and isinstance(m.get("members"), list) and m["members"]
          and 0 < float(m.get("temperature", 0)) < 10 and 0 <= float(m.get("abstain_threshold", -1)) <= 1)
    if not ok:
        raise AdapterError("MANIFEST_INVALID", str(path))
    return m, text_sha256(path)


class EnsembleSubtypeAdapter(_Base):
    model_id = MODEL_ID

    def __init__(self, members, *, spec, active, manifest, manifest_sha256, device, amp):
        self.members, self.spec, self.active = members, spec, list(active)
        self.manifest, self.device, self.amp = manifest, device, amp
        self.profile = {"temperature": float(manifest["temperature"]),
                        "global_threshold": {"status": "SELECTED", "threshold": float(manifest["abstain_threshold"])}}
        self.preprocessing = preprocessing_provenance()
        self.calibration = dict(status="calibrated", artifact_sha256=manifest_sha256, selected_on="calibration",
                                temperature=self.profile["temperature"], profile_error=None)
        self.provenance = dict(checkpoint_sha256=manifest_sha256, checkpoint_epoch=None, profile_sha256=manifest_sha256,
                               member_sha256={m["name"]: m["sha256"] for m in manifest["members"]},
                               device=str(device), amp=amp, **self.preprocessing)
        self.status = dict(adapter="CALIBRATED_ENSEMBLE", members=[m["name"] for m in manifest["members"]],
                           manifest_sha256=manifest_sha256, device=str(device), amp=amp)

    @classmethod
    def load(cls, manifest=DEFAULT_MANIFEST, *, device="cpu", amp="off", dinov2_repo=None, spec=None):
        """Fast single-model mode: configs/c08_dinov2_r1_v1.json (r1 with its own C07 calibration)."""
        import torch
        from .engine import load_checkpoint
        from .models import build_classifier, build_transforms
        spec = spec or load_class_spec()
        m, sha = load_manifest(manifest, spec)
        chosen = m["members"]  # calibration belongs to exactly this member set; no subsets
        dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        amp = amp if dev.type == "cuda" else "off"
        loaded, active = [], None
        for x in chosen:
            path = Path(x["checkpoint"]) if Path(x["checkpoint"]).is_absolute() else REPO_ROOT / x["checkpoint"]
            if not path.is_file():
                raise AdapterError("CHECKPOINT_MISSING", f"{x['name']}: {path}")
            if sha256_file(path) != x["sha256"]:
                raise AdapterError("CHECKPOINT_SHA_MISMATCH", x["name"])
            ckpt = load_checkpoint(path, spec)
            config = ckpt["config"]
            if config.get("image_size", 224) != x["image_size"] or config.get("head", "linear") != x["head"]:
                raise AdapterError("CHECKPOINT_IDENTITY_MISMATCH", x["name"])
            idx = [spec.index(c) for c in ckpt["active_codes"]]
            if active is not None and idx != active:
                raise AdapterError("CHECKPOINT_IDENTITY_MISMATCH", "members disagree on active classes")
            active = idx
            model, _ = build_classifier(ckpt["model_name"], spec.num_classes, idx, pretrained=False,
                                        dinov2_repo=dinov2_repo or config.get("dinov2_repo"),
                                        dropout=config["dropout"], head=config.get("head", "linear"))
            model.load_state_dict(ckpt["model_state"], strict=True)
            model.requires_grad_(False)
            loaded.append((model.eval().to(dev), build_transforms("none", x["image_size"])[1]))
        return cls(loaded, spec=spec, active=active, manifest=m, manifest_sha256=sha, device=dev, amp=amp)

    def infer(self, items):
        """items: [{binding, image (PIL), bbox_xyxy (F01 half-open) or None}] -> B08-format records."""
        import torch
        from .engine import autocast
        items = list(items)
        start = time.perf_counter()
        crops, ok, failed = [], [], {}
        for i, item in enumerate(items):
            try:
                rgb = item["image"].convert("RGB")
                if item.get("bbox_xyxy") is not None:
                    rgb = rgb.crop(crop_box_xyxy(item["bbox_xyxy"], *rgb.size))
                crops.append(rgb)
                ok.append(i)
            except AdapterError as exc:
                failed[i] = exc.reason
            except Exception:
                failed[i] = "PREPROCESS_FAILED"
        t_pre = time.perf_counter()
        logits, error = np.empty((0, self.spec.num_classes)), None
        if crops:
            try:
                mean = None
                for model, tf in self.members:
                    x = torch.stack([tf(c) for c in crops]).to(self.device)
                    with torch.inference_mode(), autocast(self.device, self.amp):
                        p = torch.softmax(model(x).float()[:, self.active], 1).cpu().numpy()
                    mean = p if mean is None else mean + p
                mean /= len(self.members)
                logits = np.full((len(crops), self.spec.num_classes), -np.inf)
                logits[:, self.active] = np.log(np.clip(mean, 1e-12, None))
            except Exception:
                error = "INFERENCE_FAILED"
        t_fwd = time.perf_counter()
        decisions = decide(logits, self.profile, self.spec, active_indices=self.active,
                           threshold_policy="global") if error is None else []
        threshold = self.profile["global_threshold"]["threshold"]
        for d in decisions:
            d["fallback"] = None
            if d["status"] == "unknown" and d.get("calibrated_probabilities"):
                probs = {self.spec.codes[i]: d["calibrated_probabilities"][i] for i in self.active}
                d["fallback"] = hierarchy_fallback(probs, self.spec, threshold)
        latency = dict(batch_size=len(items), members=len(self.members), preprocess=1e3 * (t_pre - start),
                       forward=1e3 * (t_fwd - t_pre), total=1e3 * (time.perf_counter() - start),
                       device=str(self.device), amp=self.amp)
        by_index = dict(zip(ok, decisions))
        records = []
        for i, item in enumerate(items):
            d = by_index.get(i) or dict(status="unavailable", abstain_reason=failed.get(i, error or "INFERENCE_FAILED"),
                                        raw_logits=None, raw_probabilities=None, calibrated_probabilities=None,
                                        class_id=None, label=None, confidence=None, threshold=None,
                                        threshold_status=None, threshold_policy=None, fallback=None)
            rec = self._record(item, d, self.provenance, self.calibration, latency)
            rec["limitations"] = list(LIMITATIONS)
            records.append(rec)
        return records


def load_adapter(manifest=DEFAULT_MANIFEST, **kwargs):
    """Safe entry point: checkpoint/manifest problems give an UnavailableSubtypeAdapter instead of raising."""
    try:
        return EnsembleSubtypeAdapter.load(manifest, **kwargs)
    except AdapterError as exc:
        fallback = UnavailableSubtypeAdapter(exc.reason, str(exc), kwargs.get("spec"))
        fallback.model_id = MODEL_ID
        return fallback
