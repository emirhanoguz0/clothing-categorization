"""F03 offline detector AP. Standard library only; deliberately not COCOeval."""
from __future__ import annotations

import hashlib
import json
import math

EVALUATOR_VERSION = "detector-ap-v1"
INPUT_SCHEMA = "detector-ap-input-v1"
PROTOCOL = {
    "ap": "101-point interpolated precision envelope at recall 0..1 inclusive",
    "iou_thresholds": [i / 100 for i in range(50, 100, 5)],
    "matching": "per-class score descending, image_id then instance id; highest unmatched IoU then GT id",
    "bbox": "original-image pixel xyxy half-open, no clipping, no +1",
    "masks": "original-image binary raster; all instances required, no bbox-derived masks",
    "macro": "GT-supported categories only; unsupported predictions remain FP in per-class counts",
    "coco_equivalent": False,
    "omissions": ["area ranges", "ignore", "crowd", "maxDets", "official COCO category averaging"],
}


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fields(value, required, optional=()):
    _require(isinstance(value, dict) and set(required) <= set(value)
             and set(value) <= set(required) | set(optional), "Invalid or unknown contract fields")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _sha(value):
    return value is None or (isinstance(value, str) and len(value) == 64
                             and all(c in "0123456789abcdef" for c in value))


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _box(value):
    _require(isinstance(value, list) and len(value) == 4 and all(_number(x) for x in value),
             "bbox must contain four finite numbers")
    x1, y1, x2, y2 = value
    _require(0 <= x1 < x2 and 0 <= y1 < y2, "bbox must have positive area and nonnegative coordinates")
    area = (x2 - x1) * (y2 - y1)
    _require(_number(area) and area > 0, "Nonfinite or zero bbox area")
    return value


def box_iou(a, b):
    a, b = _box(a), _box(b)
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    # Subtract before adding to avoid overflow of two individually valid areas.
    union = area_a - intersection + area_b
    _require(_number(union) and union > 0, "Invalid bbox union")
    return intersection / union


def _mask(mask):
    _require(isinstance(mask, list) and bool(mask) and isinstance(mask[0], list) and bool(mask[0]),
             "Mask must be a nonempty binary matrix")
    width = len(mask[0])
    _require(all(isinstance(row, list) and len(row) == width
                 and all(type(v) in (bool, int) and v in (0, 1) for v in row) for row in mask),
             "Mask must be rectangular and binary")
    return len(mask), width


def mask_iou(a, b):
    _require(_mask(a) == _mask(b), "Mask shape mismatch")
    intersection = union = 0
    for row_a, row_b in zip(a, b):
        for x, y in zip(row_a, row_b):
            intersection += bool(x and y)
            union += bool(x or y)
    return intersection / union if union else 0.0


def _validate(gt, predictions, expected_checkpoint_sha256):
    for document, predicted in ((gt, False), (predictions, True)):
        _fields(document, {"schema", "split", "manifest_sha256", "categories", "images", "instances"},
                {"model"} if predicted else ())
        _require(document["schema"] == INPUT_SCHEMA and _text(document["split"]), "Invalid schema/split")
        _require(_sha(document["manifest_sha256"]), "Invalid manifest SHA256")
        categories = document["categories"]
        _require(isinstance(categories, dict) and bool(categories)
                 and all(_text(k) and _text(v) for k, v in categories.items())
                 and len(set(categories.values())) == len(categories), "Invalid category dictionary")
        images = document["images"]
        _require(isinstance(images, list), "images must be a list")
        image_map = {}
        for image in images:
            _fields(image, {"image_id", "width", "height"})
            _require(_text(image["image_id"]) and image["image_id"] not in image_map, "Duplicate/invalid image_id")
            _require(all(type(image[k]) is int and image[k] > 0 for k in ("width", "height")), "Invalid image size")
            image_map[image["image_id"]] = image
        rows = document["instances"]
        _require(isinstance(rows, list), "instances must be a list")
        ids = set()
        for row in rows:
            _fields(row, {"id", "image_id", "category_id", "bbox"} | ({"score"} if predicted else set()), {"mask"})
            _require(_text(row["id"]) and row["id"] not in ids, "Duplicate/invalid instance id")
            ids.add(row["id"])
            _require(_text(row["image_id"]) and row["image_id"] in image_map, "Unknown image_id")
            _require(_text(row["category_id"]) and row["category_id"] in categories, "Unknown category_id")
            box = _box(row["bbox"])
            image = image_map[row["image_id"]]
            _require(box[2] <= image["width"] and box[3] <= image["height"], "bbox outside original image")
            if row.get("mask") is not None:
                _require(_mask(row["mask"]) == (image["height"], image["width"]), "Mask shape differs from image")
            if predicted:
                _require(_number(row["score"]) and 0 <= row["score"] <= 1, "Invalid score")
        if predicted:
            _require("model" in document, "Missing model metadata")
            model = document["model"]
            _fields(model, {"name", "checkpoint_sha256", "hardware", "inference"})
            _require(_text(model["name"]) and _sha(model["checkpoint_sha256"]), "Invalid model/checkpoint")
            _require(model["hardware"] is None or _text(model["hardware"]), "Invalid hardware metadata")
            _require(model["inference"] is None or isinstance(model["inference"], dict), "Invalid inference metadata")
    for key in ("split", "manifest_sha256", "categories"):
        _require(gt[key] == predictions[key], "Mixed " + key)
    _require(sorted(gt["images"], key=lambda x: x["image_id"]) ==
             sorted(predictions["images"], key=lambda x: x["image_id"]), "Different image_id space or dimensions")
    _require(_sha(expected_checkpoint_sha256), "Invalid expected checkpoint SHA256")
    if expected_checkpoint_sha256 is not None:
        _require(predictions["model"]["checkpoint_sha256"] == expected_checkpoint_sha256, "Mixed checkpoint")
    # Also rejects nonfinite numbers hidden in inference metadata.
    canonical_json(gt)
    canonical_json(predictions)


def _curve(ground_truth, predictions, threshold, overlaps):
    used, tp, precision, recall, matches = set(), 0, [], [], []
    for rank, prediction in enumerate(predictions, 1):
        candidates = []
        for overlap, gt_id in overlaps[prediction["id"]]:
            if gt_id not in used and overlap >= threshold:
                candidates.append((overlap, gt_id))
        match = sorted(candidates, key=lambda item: (-item[0], item[1]))[0][1] if candidates else None
        if match is not None:
            used.add(match)
            tp += 1
        precision.append(tp / rank)
        recall.append(tp / len(ground_truth) if ground_truth else 0.0)
        matches.append({"prediction_id": prediction["id"], "gt_id": match})
    # Reverse cumulative maximum is the interpolated precision envelope.
    envelope, best = [], 0.0
    for value in reversed(precision):
        best = max(best, value)
        envelope.append(best)
    envelope.reverse()
    cursor, samples = 0, []
    for index in range(101):
        while cursor < len(recall) and recall[cursor] < index / 100:
            cursor += 1
        samples.append(envelope[cursor] if cursor < len(envelope) else 0.0)
    return {"ap": sum(samples) / 101 if ground_truth else None,
            "tp": tp, "fp": len(predictions) - tp, "fn": len(ground_truth) - tp,
            "precision": precision, "recall": recall, "matches": matches}


def _metrics(gt, predictions, categories, mode):
    per_class = {}
    for category in sorted(categories):
        truth = [r for r in gt if r["category_id"] == category]
        ranked = sorted((r for r in predictions if r["category_id"] == category),
                        key=lambda r: (-r["score"], r["image_id"], r["id"]))
        by_image = {}
        for row in truth:
            by_image.setdefault(row["image_id"], []).append(row)
        # Overlap is threshold-independent. Retain scalar IoUs only for this class,
        # never cross-image pairs; matching state is rebuilt at every threshold.
        overlaps = {}
        for prediction in ranked:
            overlaps[prediction["id"]] = [
                ((box_iou(prediction["bbox"], row["bbox"]) if mode == "box"
                  else mask_iou(prediction["mask"], row["mask"])), row["id"])
                for row in by_image.get(prediction["image_id"], [])]
        thresholds = {f"{t:.2f}": _curve(truth, ranked, t, overlaps) for t in PROTOCOL["iou_thresholds"]}
        per_class[category] = {"support": len(truth), "predictions": len(ranked), "thresholds": thresholds,
                               "ap50": thresholds["0.50"]["ap"],
                               "ap50_95": sum(v["ap"] for v in thresholds.values()) / 10 if truth else None}
    supported = [v for v in per_class.values() if v["support"]]
    return {"status": "EVALUATED", "per_class": per_class,
            "map50": sum(v["ap50"] for v in supported) / len(supported) if supported else None,
            "map50_95": sum(v["ap50_95"] for v in supported) / len(supported) if supported else None}


def evaluate(ground_truth, predictions, *, expected_checkpoint_sha256=None):
    """Evaluate one canonical model export against one GT export; never runs inference."""
    _validate(ground_truth, predictions, expected_checkpoint_sha256)
    gt, pred = ground_truth["instances"], predictions["instances"]
    missing = [key for key, value in {
        "manifest_sha256": ground_truth["manifest_sha256"],
        "checkpoint_sha256": predictions["model"]["checkpoint_sha256"],
        "hardware": predictions["model"]["hardware"],
        "inference": predictions["model"]["inference"],
    }.items() if value is None]
    mask_complete = bool(gt or pred) and all(r.get("mask") is not None for r in gt + pred)
    return {"evaluator_version": EVALUATOR_VERSION, "protocol": PROTOCOL.copy(),
            "config_sha256": digest({"evaluator_version": EVALUATOR_VERSION, "protocol": PROTOCOL}),
            "input_sha256": {"ground_truth": digest(ground_truth), "predictions": digest(predictions)},
            "split": ground_truth["split"], "manifest_sha256": ground_truth["manifest_sha256"],
            "categories": dict(ground_truth["categories"]),
            "model": predictions["model"], "missing_metadata": missing,
            "provenance_status": "INCOMPLETE" if missing else "DECLARED_NOT_VERIFIED",
            "counts": {"images": len(ground_truth["images"]), "gt": len(gt), "predictions": len(pred)},
            "box": _metrics(gt, pred, ground_truth["categories"], "box"),
            "mask": (_metrics(gt, pred, ground_truth["categories"], "mask") if mask_complete else
                     {"status": "NOT_EVALUATED", "reason": "Missing instance masks or no instances"})}
