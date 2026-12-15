"""Evidence-only garment/attribute compatibility audit.

This module NEVER converts an absent Fashionpedia label into a negative.
Category support comes from positive co-occurrences in the TRAIN JSON only;
scores, thresholds and detector outputs are never modified.
"""
from __future__ import annotations

from collections import Counter
from html import escape
import math

# Fashionpedia original category IDs -> project's trained 8-class IDs.
ORIGINAL_TO_MODEL = {0: 0, 1: 1, 4: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7}
CLASS_NAMES = (
    "shirt, blouse", "top, t-shirt, sweatshirt", "jacket", "pants",
    "shorts", "skirt", "coat", "dress",
)
ATTRIBUTE_COUNT = 19
CSV_COLUMNS = (
    "sample_id", "garment_index", "detector_class", "detector_confidence",
    "attribute_id", "attribute_name", "score", "threshold", "above_threshold",
    "train_positive_count", "train_category_instances", "evidence_status",
    "review_flag", "manual_verdict", "manual_note",
)


def build_training_evidence(train: dict, attributes: list[dict], minimum_support: int = 20) -> dict:
    """Positive TRAIN annotation counts. Never estimate negatives or ground truth applicability."""
    if not isinstance(minimum_support, int) or minimum_support < 1:
        raise ValueError("minimum_support must be positive")
    if not isinstance(train, dict) or not isinstance(train.get("annotations"), list):
        raise ValueError("Expected Fashionpedia annotations list")
    if not isinstance(attributes, list) or len(attributes) != ATTRIBUTE_COUNT:
        raise ValueError("Expected original 19-attribute handoff mapping")
    ids = []
    for idx, row in enumerate(attributes):
        if row.get("index") != idx or type(row.get("attribute_id")) is not int:
            raise ValueError("Non-contiguous attribute mapping")
        ids.append(row["attribute_id"])
    if len(set(ids)) != ATTRIBUTE_COUNT:
        raise ValueError("Duplicate attribute IDs")
    selected = set(ids)

    categories = {str(i): {"class_id": i, "class_name": CLASS_NAMES[i],
                           "annotation_count": 0, "positives": {str(a): 0 for a in ids}}
                  for i in range(8)}
    seen_annotation_ids = set()
    for ann in train["annotations"]:
        if not isinstance(ann, dict):
            raise ValueError("Invalid training annotation")
        orig = ann.get("category_id")
        if orig not in ORIGINAL_TO_MODEL or ann.get("iscrowd", False):
            continue
        ann_id = ann.get("id")
        if ann_id in seen_annotation_ids:
            raise ValueError("Repeated Fashionpedia annotation ID")
        seen_annotation_ids.add(ann_id)
        entry = categories[str(ORIGINAL_TO_MODEL[orig])]
        entry["annotation_count"] += 1
        positives = ann.get("attribute_ids", [])
        if positives is None:
            positives = []
        if not isinstance(positives, list):
            raise ValueError("Invalid attribute_ids in training annotation")
        for aid in set(positives) & selected:
            entry["positives"][str(aid)] += 1

    return {
        "schema": "attribute-positive-support-v1",
        "split": "Fashionpedia original TRAIN annotations only",
        "minimum_positive_support_for_review": minimum_support,
        "attribute_ids": ids,
        "categories": categories,
        "warning": ("Only positive annotation counts; missing/absent labels are UNKNOWN, "
                    "not negative or proof that an attribute is inapplicable."),
    }


def evidence_status(count: int, denominator: int, minimum: int) -> str:
    if denominator == 0:
        return "no_category_evidence"
    if count == 0:
        return "not_observed_in_train"
    if count < minimum:
        return "rare_positive_in_train"
    return "observed_in_train"


def inspect_garment(garment: dict, evidence: dict, sample_id: str) -> list[dict]:
    """Return all 19 untouched attribute decisions plus independent category evidence."""
    seg = garment["segmentation"]
    class_id = seg["class_id"]
    if type(class_id) is not int or not 0 <= class_id < 8:
        raise ValueError("Unknown detector class id")
    if seg["class_name"] != CLASS_NAMES[class_id]:
        raise ValueError("Detector class name does not match class id")
    preds = garment["attributes"]["efficientnet"]
    if preds.get("status") != "PREDICTIONS_READY":
        raise ValueError("Expected real EfficientNet predictions")
    original = preds["predictions"]
    if not isinstance(original, list) or len(original) != ATTRIBUTE_COUNT:
        raise ValueError("Expected exactly 19 raw attribute predictions")
    cat = evidence["categories"][str(class_id)]
    expected_ids = evidence["attribute_ids"]
    if cat["annotation_count"] == 0:
        raise ValueError("No positive-support baseline for this detector class")
    minimum = evidence["minimum_positive_support_for_review"]
    rows = []
    for i, pred in enumerate(original):
        if pred.get("attribute_id") != expected_ids[i]:
            raise ValueError("Prediction attribute order/id differs from original mapping")
        score, threshold = pred.get("score"), pred.get("threshold")
        if (type(score) not in (float, int) or type(threshold) not in (float, int)
                or not math.isfinite(score) or not math.isfinite(threshold)
                or not 0 <= score <= 1 or not 0 <= threshold <= 1):
            raise ValueError("Invalid score/threshold")
        above = pred.get("above_threshold")
        if type(above) is not bool or above != (score >= threshold):
            raise ValueError("Calibrated decision differs from unchanged raw score")
        count = cat["positives"][str(expected_ids[i])]
        status = evidence_status(count, cat["annotation_count"], minimum)
        flag = ("review_positive_with_" + status) if above and status in (
            "not_observed_in_train", "rare_positive_in_train") else ""
        rows.append({
            "sample_id": sample_id,
            "garment_index": garment["instance_index"],
            "detector_class": seg["class_name"],
            "detector_confidence": seg["confidence"],
            "attribute_id": expected_ids[i],
            "attribute_name": pred["attribute_name"],
            "score": score, "threshold": threshold, "above_threshold": above,
            "train_positive_count": count,
            "train_category_instances": cat["annotation_count"],
            "evidence_status": status, "review_flag": flag,
            "manual_verdict": "", "manual_note": "",
        })
    return rows


def render_html(entries: list[dict], summary: dict) -> str:
    """Offline review page. Relative links point back to the unchanged batch."""
    articles = []
    for entry in entries:
        rows = entry["rows"]
        displayed = sorted((r for r in rows if r["above_threshold"]),
                           key=lambda r: -r["score"])
        trs = "".join(
            "<tr><td>" + escape(r["attribute_name"]) + "</td><td>"
            + f'{r["score"]:.3f}' + "</td><td>" + str(r["train_positive_count"])
            + "</td><td>" + escape(r["evidence_status"])
            + "</td><td>" + escape(r["review_flag"]) + "</td></tr>"
            for r in displayed
        )
        crop = "../samples/" + entry["sample_id"] + "/instances/instance_" + (
            f'{entry["garment_index"]:03d}') + "_bbox.png"
        full = "../samples/" + entry["sample_id"] + "/analysis_efficientnet.html"
        articles.append(
            "<article><h2>Sample " + escape(entry["sample_id"])
            + " / garment #" + str(entry["garment_index"]) + ": "
            + escape(entry["class_name"]) + "</h2>"
            + '<a href="' + escape(full, quote=True)
            + '">Original unmodified analysis</a>'
            + '<img src="' + escape(crop, quote=True) + '" alt="bbox crop">'
            + "<table><tr><th>Attribute</th><th>Raw score</th>"
            + "<th>TRAIN positive count</th><th>Evidence</th><th>Review only</th></tr>"
            + trs + "</table></article>"
        )
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Clothing Attribute Evidence Review</title><style>"
        "body{font:15px system-ui;background:#111827;color:#e5e7eb;"
        "max-width:1100px;margin:24px auto;padding:12px}"
        "article{background:#1f2937;padding:18px;border-radius:12px;margin:16px 0}"
        "table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #374151;"
        "padding:7px;text-align:left}img{max-width:180px;max-height:180px;display:block;"
        "margin:10px 0}a{color:#93c5fd}small{color:#fbbf24}</style></head><body>"
        "<h1>Category × attribute: training evidence only</h1>"
        "<p>" + str(summary["garments"]) + " garments; "
        + str(summary["review_flagged_above_threshold"])
        + " weak-threshold-positive attribute predictions need evidence review.</p>"
        "<p><strong>Not applicability ground truth.</strong> No scores or model decisions "
        "have been changed. Zero TRAIN positives does NOT mean forbidden attribute. "
        "Absence in Fashionpedia is UNKNOWN, not a trusted negative. "
        "Detector class mismatches may make the evidence category incorrect.</p>"
        + "".join(articles) + "</body></html>"
    )
