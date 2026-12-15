"""F05 offline selective classification; no inference or training.

Hashes bind supplied bytes/records, not truth, independence or usage rights.
See docs/experiments/F05-selective-risk-evaluator.md for the v1 protocol.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from src.evaluation.detector_ap import canonical_json, digest
from src.subtype_data.manifest import CLASS_NAMES, safe_path, valid_sha

INPUT_SCHEMA = "f05-selective-input-v1"
LOCK_SCHEMA = "f05-selective-lock-v1"
REPORT_SCHEMA = "f05-selective-report-v1"
CONTEXT_FIELDS = {"model", "checkpoint_sha256", "source_manifest_sha256", "dataset_id",
                  "taxonomy_version", "crop_policy", "label_policy", "class_order", "synthetic"}
PRED_FIELDS = {"schema", "sample_id", "split", "model", "checkpoint_sha256",
               "class_order", "scores", "prediction"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(value, keys):
    require(isinstance(value, dict) and set(value) == set(keys), "Invalid contract fields")


def text(value):
    return isinstance(value, str) and bool(value.strip())


def probability(value):
    try:
        return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
    except OverflowError:
        return False


def validate_input(document):
    fields(document, {"schema", "role", "partition_id", "context", "ground_truth", "predictions"})
    require(document["schema"] == INPUT_SCHEMA, "Unsupported input schema")
    role = document["role"]
    require(role in ("calibration", "test", "validation"), "Invalid role")
    require(text(document["partition_id"]), "Missing independent partition identity")
    context = document["context"]
    fields(context, CONTEXT_FIELDS)
    require(context["class_order"] == list(CLASS_NAMES), "Unsupported class order")
    for key in ("checkpoint_sha256", "source_manifest_sha256"):
        require(valid_sha(context[key]), "Invalid SHA256")
    for key in ("model", "dataset_id", "taxonomy_version", "crop_policy", "label_policy"):
        require(text(context[key]), "Missing context identity")
    require(type(context["synthetic"]) is bool, "synthetic must be explicit")
    gt, predictions = {}, {}
    for name, destination in (("ground_truth", gt), ("predictions", predictions)):
        require(isinstance(document[name], list), "Rows must be arrays")
        for row in document[name]:
            fields(row, {"sample_id", "split", "class_id", "status"} if name == "ground_truth" else PRED_FIELDS)
            sid = row["sample_id"]
            require(text(sid) and sid not in destination, "Invalid or duplicate sample ID")
            require(row["split"] == role, "Mismatched split")
            destination[sid] = row
            if name == "ground_truth":
                status, label = row["status"], row["class_id"]
                require(status in ("verified", "unknown", "unverified", "ood"), "Invalid GT status")
                require((type(label) is int and 0 <= label < len(CLASS_NAMES)) if status == "verified"
                        else label is None, "GT status/class mismatch")
            else:
                require(row["schema"] == "subtype-predictions-v1", "Requires F02 predictions")
                require(all(row[k] == context[k] for k in ("model", "checkpoint_sha256", "class_order")),
                        "Prediction metadata drift")
                scores = row["scores"]
                require(isinstance(scores, list) and len(scores) == len(CLASS_NAMES)
                        and all(probability(v) for v in scores) and abs(sum(scores) - 1) <= 1e-3,
                        "Scores must be finite probabilities summing to one")
                argmax = max(range(len(scores)), key=scores.__getitem__)
                require(row["prediction"] in ("unknown", CLASS_NAMES[argmax]), "Prediction is not argmax")
    require(set(gt) == set(predictions), "Missing GT or prediction")
    return gt, predictions


def input_sha256(document):
    """Canonical content hash, invariant to JSONL row order (IDs are unique)."""
    validate_input(document)
    value = dict(document)
    for key in ("ground_truth", "predictions"):
        value[key] = sorted(document[key], key=lambda row: row["sample_id"])
    return digest(value)


def _cases(document):
    gt, predictions = validate_input(document)
    return [(sid, gt[sid], predictions[sid], max(predictions[sid]["scores"]),
             max(range(len(CLASS_NAMES)), key=predictions[sid]["scores"].__getitem__)) for sid in sorted(gt)]


def _covered(row, threshold):
    return row[2]["prediction"] != "unknown" and row[3] >= threshold


def fit(calibration, *, holdout_sha256, max_risk=0.1, n_bins=10):
    """Maximize calibration coverage subject to empirical risk <= max_risk.

    Receives only a holdout commitment, never holdout scores or labels.
    """
    require(calibration.get("role") == "calibration", "Threshold selection requires calibration")
    require(valid_sha(holdout_sha256), "Missing holdout commitment")
    require(probability(max_risk), "Invalid maximum risk")
    require(type(n_bins) is int and 1 <= n_bins <= 100, "Bins must be 1..100")
    cases = [r for r in _cases(calibration) if r[1]["status"] == "verified"]
    candidates = sorted({0.0, 1.0} | {r[3] for r in cases})
    curve, feasible = [], []
    eligible = sorted((r for r in cases if r[2]["prediction"] != "unknown"), key=lambda r: -r[3])
    count = errors = 0
    for threshold in reversed(candidates):
        while count < len(eligible) and eligible[count][3] >= threshold:
            errors += eligible[count][4] != eligible[count][1]["class_id"]
            count += 1
        risk = errors / count if count else None
        curve.append(dict(threshold=threshold, covered=count, errors=errors, risk=risk))
        if count and risk <= max_risk:
            feasible.append((count, -threshold, threshold))
    curve.reverse()
    # 1.0000000000000002 safely rejects even confidence=1. No supported feasible point.
    threshold = max(feasible)[2] if feasible else math.nextafter(1.0, math.inf)
    return {"schema": LOCK_SCHEMA, "calibration_sha256": input_sha256(calibration),
            "holdout_sha256": holdout_sha256, "context": json.loads(canonical_json(calibration["context"])),
            "calibration_partition_id": calibration["partition_id"],
            "calibration_sample_ids": sorted(r[0] for r in _cases(calibration)),
            "max_risk": max_risk, "n_bins": n_bins, "threshold": threshold,
            "calibration_support": len(cases), "selection_curve": curve,
            "selection_status": "SELECTED" if feasible else "ABSTAIN_ALL_NO_FEASIBLE_SUPPORT"}


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def confidence_curve(confidence, correct):
    """Taxonomy-neutral numerical kernel; callers own label provenance/eligibility.

    Include whole tied-confidence groups, just as F05's inclusive threshold.
    This helper does not validate or grant the F05 verified-GT contract.
    """
    require(len(confidence) == len(correct), "Confidence/correct length mismatch")
    require(all(probability(v) for v in confidence), "Invalid confidence")
    require(all(type(v) is bool for v in correct), "Correct must be boolean")
    rows = sorted(zip(confidence, correct), reverse=True)
    points, count, errors = [], 0, 0
    for threshold in sorted({0.0, 1.0} | set(confidence), reverse=True):
        while count < len(rows) and rows[count][0] >= threshold:
            errors += not rows[count][1]
            count += 1
        points.append(dict(threshold=threshold, covered=count, errors=errors,
                           risk=_ratio(errors, count)))
    return list(reversed(points))


def reliability_bins(confidence, correct, n_bins):
    """F05 equal-width reliability/ECE kernel, independent of taxonomy."""
    require(type(n_bins) is int and 1 <= n_bins <= 100, "Bins must be 1..100")
    require(len(confidence) == len(correct), "Confidence/correct length mismatch")
    require(all(probability(v) for v in confidence), "Invalid confidence")
    require(all(type(v) is bool for v in correct), "Correct must be boolean")
    bins = []
    for i in range(n_bins):
        rows = [(c, ok) for c, ok in zip(confidence, correct)
                if min(int(c * n_bins), n_bins - 1) == i]
        bins.append(dict(lower=i / n_bins, upper=(i + 1) / n_bins, count=len(rows),
                         accuracy=_ratio(sum(ok for _, ok in rows), len(rows)),
                         mean_confidence=_ratio(sum(c for c, _ in rows), len(rows))))
    ece = (sum(b["count"] / len(confidence) * abs(b["accuracy"] - b["mean_confidence"])
               for b in bins if b["count"]) if confidence else None)
    return bins, ece


def metrics(document, threshold, n_bins):
    cases = _cases(document)
    known = [r for r in cases if r[1]["status"] == "verified"]
    accepted = [r for r in known if _covered(r, threshold)]
    correct = sum(r[4] == r[1]["class_id"] for r in accepted)
    bins, ece = reliability_bins([r[3] for r in known],
                                 [r[4] == r[1]["class_id"] for r in known], n_bins)
    ood = [r for r in cases if r[1]["status"] == "ood"]
    return {"total": len(cases), "verified_support": len(known),
            "unknown_gt": sum(r[1]["status"] == "unknown" for r in cases),
            "unverified_gt": sum(r[1]["status"] == "unverified" for r in cases),
            "input_abstain": sum(r[2]["prediction"] == "unknown" for r in cases),
            "all_covered": sum(_covered(r, threshold) for r in cases),
            "covered": len(accepted), "abstained": len(known) - len(accepted),
            "coverage": _ratio(len(accepted), len(known)),
            "all_sample_coverage": _ratio(sum(_covered(r, threshold) for r in cases), len(cases)),
            "overall_accuracy": _ratio(correct, len(known)),
            "argmax_accuracy": _ratio(sum(r[4] == r[1]["class_id"] for r in known), len(known)),
            "selective_risk": _ratio(len(accepted) - correct, len(accepted)),
            "class_support": {name: sum(r[1]["class_id"] == i for r in known)
                              for i, name in enumerate(CLASS_NAMES)},
            "predictive_confidence": _ratio(sum(r[3] for r in known), len(known)),
            "ece": ece, "ece_bins": bins,
            "ood": {"status": "EVALUATED" if ood else "NOT_EVALUATED", "support": len(ood),
                    "rejection_rate": _ratio(sum(not _covered(r, threshold) for r in ood), len(ood))}}


def evaluate(calibration, holdout, lock, *, expected_lock_sha256):
    require(valid_sha(expected_lock_sha256) and digest(lock) == expected_lock_sha256, "Lock hash changed")
    expected = fit(calibration, holdout_sha256=lock.get("holdout_sha256"),
                   max_risk=lock.get("max_risk"), n_bins=lock.get("n_bins"))
    require(lock == expected, "Changed calibration or locked threshold")
    validate_input(holdout)
    require(holdout["role"] in ("test", "validation"), "Holdout requires test/validation")
    require(holdout["context"] == calibration["context"], "Manifest/model/policy context drift")
    require(holdout["partition_id"] != calibration["partition_id"], "Partition identity leakage")
    require(not set(lock["calibration_sample_ids"]) & {r["sample_id"] for r in holdout["ground_truth"]},
            "Calibration/holdout sample leakage")
    require(input_sha256(holdout) == lock["holdout_sha256"], "Holdout commitment changed")
    return {"schema": REPORT_SCHEMA, "context": lock["context"], "role": holdout["role"],
            "partition_id": holdout["partition_id"], "lock_sha256": expected_lock_sha256,
            "sample_ids": sorted(r["sample_id"] for r in holdout["ground_truth"]),
            "calibration_sha256": lock["calibration_sha256"], "holdout_sha256": lock["holdout_sha256"],
            "threshold": lock["threshold"], "metrics": metrics(holdout, lock["threshold"], lock["n_bins"]),
            "confidence_interval": {"status": "NOT_EVALUATED", "reason": "Empirical descriptive metrics only; no sampling/independence assumption validated"},
            "provenance_status": "DECLARED_CONTEXT_AND_CONTENT_HASHES_ONLY",
            "limitations": ["Raw model scores and ECE do not guarantee calibration or future risk",
                            "Sample IDs do not establish image/product/group independence",
                            "Calibration risk is an optimized in-sample estimate; no statistical risk guarantee",
                            "No model superiority or EXP019-GO claim"]}


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def parse_json(raw):
    def reject(value):
        raise ValueError("Nonfinite JSON constant: " + value)
    return json.loads(raw, object_pairs_hook=_pairs, parse_constant=reject)


def safe_file(root, reference):
    require(safe_path(reference), "Unsafe file reference")
    root = Path(root).resolve(strict=True)
    path = root / reference
    current = root
    for part in Path(reference).parts:
        current = current / part
        require(not current.is_symlink() and not (hasattr(current, "is_junction") and current.is_junction()),
                "Links/junctions are forbidden")
    resolved = path.resolve(strict=True)
    require(resolved.is_relative_to(root) and resolved.is_file(), "File escapes input root")
    return resolved


def load_bundle(root, reference):
    """Descriptor holds only root-relative paths and expected byte SHA256s."""
    descriptor = parse_json(safe_file(root, reference).read_text(encoding="utf-8"))
    fields(descriptor, {"schema", "role", "partition_id", "context", "files"})
    fields(descriptor["files"], {"predictions", "ground_truth", "source_manifest"})
    rows = {}
    for name, spec in descriptor["files"].items():
        fields(spec, {"path", "sha256"})
        require(valid_sha(spec["sha256"]), "Invalid file SHA256")
        raw = safe_file(root, spec["path"]).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == spec["sha256"], "File hash changed")
        if name != "source_manifest":
            rows[name] = [parse_json(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        else:
            require(spec["sha256"] == descriptor["context"]["source_manifest_sha256"], "Manifest SHA drift")
    document = {k: v for k, v in descriptor.items() if k != "files"}
    document.update(rows)
    validate_input(document)
    return document


def write_new_report(project_root, relative_path, report):
    """Explicit outputs/ path, exclusive creation, no overwrite or link traversal."""
    require(safe_path(relative_path) and relative_path.startswith("outputs/"), "Output must be under outputs/")
    root = Path(project_root).resolve(strict=True)
    path = root / relative_path
    current = root
    for part in Path(relative_path).parts:
        current = current / part
        require(not current.is_symlink() and not (hasattr(current, "is_junction") and current.is_junction()),
                "Output links/junctions are forbidden")
    require(path.resolve().is_relative_to(root), "Output escapes project root")
    payload = canonical_json(report) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)


def synthetic_example():
    context = dict(model="synthetic-no-model", checkpoint_sha256="0" * 64,
                   source_manifest_sha256="1" * 64, dataset_id="F05-synthetic",
                   taxonomy_version="synthetic-v1", crop_policy="no-images",
                   label_policy="synthetic-verified", class_order=list(CLASS_NAMES), synthetic=True)
    def bundle(role, values):
        gt, predictions = [], []
        for i, (scores, label) in enumerate(values):
            sid = f"synthetic-{role}-{i}"
            gt.append(dict(sample_id=sid, split=role, class_id=label, status="verified"))
            predictions.append(dict(schema="subtype-predictions-v1", sample_id=sid, split=role,
                                    model=context["model"], checkpoint_sha256=context["checkpoint_sha256"],
                                    class_order=list(CLASS_NAMES), scores=scores,
                                    prediction=CLASS_NAMES[max(range(4), key=scores.__getitem__)]))
        return dict(schema=INPUT_SCHEMA, role=role, partition_id=role, context=dict(context),
                    ground_truth=gt, predictions=predictions)
    calibration = bundle("calibration", [([.9, .1, 0, 0], 0), ([.6, .4, 0, 0], 1)])
    holdout = bundle("test", [([1, 0, 0, 0], 0), ([.8, .2, 0, 0], 1), ([.5, .5, 0, 0], 0)])
    lock = fit(calibration, holdout_sha256=input_sha256(holdout), max_risk=0, n_bins=2)
    return evaluate(calibration, holdout, lock, expected_lock_sha256=digest(lock))
