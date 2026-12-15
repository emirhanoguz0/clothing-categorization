"""E02 GarmentObservation v1 — opt-in result contract, zero GPU dependencies.

This module does not change EXP-018 report schemas or attribute inference.
Model scores are metadata; validation is NOT calibration or accuracy certification.
"""
from __future__ import annotations
from html import escape
import json
import math
from pathlib import Path, PurePosixPath
import re

VERSION = "garment-observation-v1"
SUBTYPE_STATES = {"predicted", "unknown", "unavailable", "not_applicable"}
DECISIONS = {"positive_weak", "verified_positive", "verified_negative",
             "unknown", "not_applicable", "not_evaluated"}
CALIBRATION = {"calibrated", "uncalibrated", "not_available"}
HASH = re.compile(r"[0-9a-f]{64}\Z")


def _fail(where: str, reason: str) -> None:
    raise ValueError(f"{where}: {reason}")


def _object(value: object, keys: set[str], where: str) -> dict:
    if not isinstance(value, dict) or set(value) != keys:
        _fail(where, f"expected exact keys {sorted(keys)}")
    return value


def _text(value: object, where: str, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    if not isinstance(value, str) or not value.strip():
        _fail(where, "expected nonempty string")


def _score(value: object, where: str, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        _fail(where, "expected finite score between 0 and 1")


def _reference(value: object, where: str) -> None:
    if value is None:
        return
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        _fail(where, "unsafe image reference")
    parts = PurePosixPath(value)
    if (parts.is_absolute() or parts.as_posix() != value
            or any(x in (".", "..", "") for x in parts.parts)
            or parts.suffix.lower() not in (".png", ".jpg", ".jpeg")):
        _fail(where, "unsafe image reference")


def validate_observation(value: object) -> dict:
    root = _object(value, {"schema_version", "image_id", "source_kind",
                           "instances", "provenance"}, "root")
    if root["schema_version"] != VERSION:
        _fail("root", "unsupported schema_version")
    _text(root["image_id"], "image_id")
    if root["source_kind"] not in ("mock", "photo", "video"):
        _fail("source_kind", "unknown source kind")
    provenance = _object(root["provenance"], {
        "crop_policy", "detector_checkpoint_sha256", "subtype_checkpoint_sha256",
        "attribute_checkpoint_sha256_by_model", "notes"}, "provenance")
    _text(provenance["crop_policy"], "crop_policy")
    for k in ("detector_checkpoint_sha256", "subtype_checkpoint_sha256",
              ):
        val = provenance[k]
        if val is not None and (not isinstance(val, str) or not HASH.fullmatch(val)):
            _fail(k, "expected 64-char lowercase SHA256 or null")
    attr_hashes = provenance["attribute_checkpoint_sha256_by_model"]
    if not isinstance(attr_hashes, dict):
        _fail("provenance.attribute_checkpoint_sha256_by_model", "expected model-to-checkpoint mapping")
    for model_name, hash_value in attr_hashes.items():
        _text(model_name, "attribute model name")
        if hash_value is not None and (not isinstance(hash_value, str) or not HASH.fullmatch(hash_value)):
            _fail("attribute checkpoint", "expected SHA256 or null")
    if not isinstance(provenance["notes"], list) or not all(
            isinstance(s, str) and s.strip() for s in provenance["notes"]):
        _fail("provenance.notes", "expected list of nonempty strings")
    if not isinstance(root["instances"], list):
        _fail("instances", "expected array")
    seen_ids = set()
    for i, item in enumerate(root["instances"]):
        where = f"instances[{i}]"
        obj = _object(item, {"garment_id", "detector", "subtype", "attributes",
                             "colors", "warnings"}, where)
        gid = obj["garment_id"]
        _text(gid, where + ".garment_id")
        if gid in seen_ids:
            _fail(where, "duplicate garment_id")
        seen_ids.add(gid)
        det = _object(obj["detector"], {"model", "version", "category_id",
                      "category_name", "score", "bbox_xyxy", "mask_reference"},
                      where + ".detector")
        _text(det["model"], where + ".detector.model")
        _text(det["version"], where + ".detector.version")
        _text(det["category_name"], where + ".detector.category_name")
        if type(det["category_id"]) is not int or det["category_id"] < 0:
            _fail(where, "invalid category ID")
        _score(det["score"], where + ".detector.score")
        box = det["bbox_xyxy"]
        if (not isinstance(box, list) or len(box) != 4
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in box)
                or box[0] >= box[2] or box[1] >= box[3] or min(box) < 0):
            _fail(where, "invalid detector bbox_xyxy")
        _reference(det["mask_reference"], where + ".detector.mask_reference")
        sub = _object(obj["subtype"], {"status", "label_id", "confidence",
            "raw_scores", "model", "taxonomy_version", "calibration_status",
            "abstain_reason"}, where + ".subtype")
        if sub["status"] not in SUBTYPE_STATES or sub["calibration_status"] not in CALIBRATION:
            _fail(where + ".subtype", "invalid subtype state/calibration")
        _text(sub["label_id"], where + ".subtype.label_id", nullable=True)
        _text(sub["model"], where + ".subtype.model", nullable=True)
        _text(sub["taxonomy_version"], where + ".subtype.taxonomy_version", nullable=True)
        _text(sub["abstain_reason"], where + ".subtype.abstain_reason", nullable=True)
        _score(sub["confidence"], where + ".subtype.confidence", nullable=True)
        if not isinstance(sub["raw_scores"], dict):
            _fail(where, "raw_scores must be object")
        for k, val in sub["raw_scores"].items():
            _text(k, where + ".subtype.raw_scores key")
            _score(val, where + ".subtype.raw_scores")
        if sub["status"] == "predicted":
            if sub["label_id"] is None or sub["model"] is None or sub["taxonomy_version"] is None:
                _fail(where, "predicted subtype needs model, label and taxonomy")
            if sub["confidence"] is None or sub["calibration_status"] != "calibrated":
                _fail(where, "predicted status requires calibrated confidence")
        else:
            if sub["label_id"] is not None or sub["confidence"] is not None:
                _fail(where, "non-predicted subtype must abstain, never force label")
        if not isinstance(obj["attributes"], list):
            _fail(where, "attributes must be array")
        seen_attr = set()
        for a in obj["attributes"]:
            row = _object(a, {"attribute_id", "model", "raw_score", "threshold",
                               "decision_status"}, where + ".attribute")
            if type(row["attribute_id"]) is not int or row["attribute_id"] < 0:
                _fail(where, "invalid attribute ID")
            _text(row["model"], where + ".attribute.model")
            if row["model"] not in attr_hashes:
                _fail(where, "attribute model has no checkpoint provenance entry")
            key = (row["model"], row["attribute_id"])
            if key in seen_attr:
                _fail(where, "duplicate attribute within same model")
            seen_attr.add(key)
            _score(row["raw_score"], where + ".attribute.raw_score")
            _score(row["threshold"], where + ".attribute.threshold", nullable=True)
            if row["decision_status"] not in DECISIONS:
                _fail(where, "unknown attribute decision")
            if row["decision_status"] == "positive_weak" and row["threshold"] is None:
                _fail(where, "weak positive requires a documented threshold")
        if not isinstance(obj["colors"], list):
            _fail(where, "colors must be array")
        for color in obj["colors"]:
            c = _object(color, {"name", "coverage", "method", "status"}, where + ".color")
            _text(c["name"], where + ".color.name")
            _text(c["method"], where + ".color.method")
            _score(c["coverage"], where + ".color.coverage")
            if c["status"] not in ("estimated", "unknown"):
                _fail(where, "invalid color status")
        if not isinstance(obj["warnings"], list) or not all(
                isinstance(x, str) and x.strip() for x in obj["warnings"]):
            _fail(where, "warnings must be list of messages")
    return root


def render_mock_html(value: dict) -> str:
    """Safe static HTML; no JS, no network, no injected image paths."""
    value = validate_observation(value)
    cards = []
    for g in value["instances"]:
        detector, sub = g["detector"], g["subtype"]
        label = sub["label_id"] if sub["status"] == "predicted" else detector["category_name"]
        uncertainty = (f"Subtype: {sub['label_id']} (calibrated)"
                       if sub["status"] == "predicted" else
                       f"Subtype: {sub['status']} — fell back to the general category")
        attrs = "".join(
            f"<li>Model {escape(a['model'])} · attr #{a['attribute_id']}: "
            f"{a['raw_score']:.3f} — {escape(a['decision_status'])}</li>"
            for a in g["attributes"])
        cards.append(
            f"<article><h2>{escape(g['garment_id'])} — {escape(label)}</h2>"
            f"<p>Detector: {escape(detector['model'])} / "
            f"{escape(detector['category_name'])} ({detector['score']:.3f})</p>"
            f"<p>{escape(uncertainty)}</p><ul>{attrs}</ul>"
            f"<small>{escape(' · '.join(g['warnings']))}</small></article>")
    body = "".join(cards) if cards else "<p>No garment detected.</p>"
    return ("""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Clothing Categorization · E02 Mock Observation</title>
<style>body{font:15px/1.5 system-ui;background:#0f1724;color:#e9f0fc;
max-width:850px;margin:30px auto;padding:0 18px}
article{background:#1a2940;padding:18px;border-radius:12px;margin:12px 0}
small{color:#afc0d8}h1,h2{margin:8px 0}ul{padding-left:20px}
.warn{color:#edd092}</style></head><body><h1>Clothing Categorization — Observation v1</h1>
<p class="warn">Synthetic MOCK only; not a real inference, accuracy or calibration measurement.</p>"""
            + body + "</body></html>")


def write_mock_preview(value: dict, path: Path) -> Path:
    if path.exists():
        raise FileExistsError("Refusing to overwrite existing preview")
    html = render_mock_html(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(html)
    return path
