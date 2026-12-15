r"""EXP-013: batch DINOv2 EXP-003C inference on saved RF-DETR + EfficientNet results.

No detector rerun, no EfficientNet rerun, no training, no remote hub download.
Original sample reports, model weights and calibration decisions stay untouched.
Requires trusted local facebookresearch/dinov2 code and prior verified checkpoint.

Example:
  python scripts/batch_dinov2_photo.py --batch-dir "outputs/batch_photo_analysis/batch_rfdetr_..." --dinov2-repo "%LOCALAPPDATA%/dinov2_source"
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_dinov2_handoff import (
    DEFAULT_WEIGHTS, DEFAULT_MAPPING, inspect_checkpoint, inspect_mapping,
)
from scripts.smoke_dinov2_photo import prepare_instance, load_model_offline
from src.inference.dinov2_smoke import (
    build_aligned_comparison, postprocess_scores, prepare_tensor_numpy,
    resolve_local_dinov2_repository,
)

PINNED_SHA256 = "5b51eacf903a0864318853e07e70bcf5eba8da2e2dc0991c38383a4275b9c2bf"
DINO_FIELDS = ("sample_id", "image_name", "instance_index", "class_name",
               "attribute_id", "attribute_name", "raw_sigmoid_score", "threshold_status")
COMMON_FIELDS = ("sample_id", "image_name", "instance_index", "class_name",
                 "attribute_id", "attribute_name", "dinov2_raw_score",
                 "efficientnet_raw_score", "efficientnet_calibrated_threshold",
                 "efficientnet_above_threshold")


def read_manifest(batch: Path) -> list[dict]:
    file = batch / "selection_manifest.json"
    source = json.loads(file.read_text(encoding="utf-8"))
    entries = source.get("selected_images")
    if (source.get("schema_version") != "batch-selection-v1" or
            not isinstance(entries, list) or not entries or
            source.get("count") != len(entries)):
        raise ValueError("Invalid original RF-DETR batch manifest")
    for index, entry in enumerate(entries):
        if (not isinstance(entry, dict) or entry.get("sample_id") != f"{index:03d}"
                or not isinstance(entry.get("image_filename"), str)
                or Path(entry["image_filename"]).name != entry["image_filename"]):
            raise ValueError(f"Invalid original batch sample entry at {index}")
    return entries


def prepare_records(batch: Path, selected: list[dict]) -> tuple[list[dict], list[dict]]:
    """All validation is before GPU allocation. Unsupported masks are explicitly skipped."""
    records, skipped = [], []
    for item in selected:
        sid, expected_name = item["sample_id"], item["image_filename"]
        sample_dir = batch / "samples" / sid
        raw = json.loads((sample_dir / "predictions.json").read_text(encoding="utf-8"))
        name = str(raw.get("source_image", "")).replace("\\", "/").split("/")[-1]
        if name != expected_name:
            raise ValueError(f"Image name mismatch at sample {sid}")
        detections = raw.get("detections")
        if not isinstance(detections, list):
            raise ValueError(f"Invalid detector results at {sid}")
        for instance, detection in enumerate(detections):
            if detection.get("instance_index") != instance:
                raise ValueError(f"Noncontiguous detector instance at {sid}")
            if not detection.get("mask_available"):
                skipped.append({
                    "sample_id": sid, "image_name": expected_name,
                    "instance_index": instance, "reason": "NO_STORED_DETECTOR_MASK",
                })
                continue
            crop, original_detection, efficientnet = prepare_instance(batch, sid, instance)
            tensor = prepare_tensor_numpy(crop)
            records.append({
                "sample_id": sid, "image_name": expected_name,
                "instance_index": instance,
                "class_id": original_detection["class_id"],
                "class_name": original_detection["class_name"],
                "segmentation_confidence": original_detection["confidence"],
                "bbox_xyxy": original_detection["bbox_xyxy"],
                "efficientnet": efficientnet,
                "tensor": tensor,
            })
    return records, skipped


def build_output(records: list[dict], skipped: list[dict],
                 probabilities: list[list[float]], mapping: dict,
                 meta: dict, selected: list[dict], device: str,
                 runtime_seconds: float, peak_cuda_mb: float | None) -> dict:
    if len(records) != len(probabilities):
        raise ValueError("DINOv2 inference output is misaligned with detector instances")
    instances = []
    for rec, scores in zip(records, probabilities):
        dino = postprocess_scores(scores, mapping)
        shared = build_aligned_comparison(dino, rec["efficientnet"])
        if len(shared) != 16:
            raise ValueError(f"Expected 16 shared Fashionpedia attribute IDs; got {len(shared)}")
        instances.append({
            "sample_id": rec["sample_id"],
            "image_name": rec["image_name"],
            "instance_index": rec["instance_index"],
            "segmentation": {
                "class_id": rec["class_id"],
                "class_name": rec["class_name"],
                "confidence": rec["segmentation_confidence"],
                "bbox_xyxy": rec["bbox_xyxy"],
            },
            "dinov2": {"status": "RAW_SIGMOID_NOT_CALIBRATED", "predictions": dino},
            "efficientnet": {
                "status": "ORIGINAL_WEAK_CALIBRATED_DECISIONS_UNCHANGED",
                "predictions": rec["efficientnet"],
            },
            "common16": shared,
        })
    return {
        "schema": "exp013-dinov2-batch-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Existing RF-DETR-Seg Small / EfficientNet-B0 batch (no rerun)",
        "original_sample_count": len(selected),
        "processed_garment_count": len(instances),
        "skipped_missing_mask_count": len(skipped),
        "skipped_garments": skipped,
        "device": device, "dinov2_inference_seconds": round(runtime_seconds, 5),
        "dinov2_cuda_peak_memory_mb": peak_cuda_mb,
        "dinov2_checkpoint_sha256": meta["checkpoint_sha256"],
        "dinov2_checkpoint_reported_validation_mAP": meta["reported_mAP"],
        "dinov2_attribute_count": 30, "efficientnet_attribute_count": 19,
        "common_attribute_count": 16,
        "dinov2_input_policy": (
            "5%-padded detector bbox, black outside saved detector mask; "
            "PIL bicubic 224x224, ImageNet normalization"),
        "data_warning": (
            "Selected validation examples are NOT an independent held-out test. "
            "DINO sigmoid outputs are not calibrated, have no positivity threshold. "
            "EfficientNet 19 outputs use a different weak-label evaluation policy "
            "and bbox crop. Same Fashionpedia attribute ID does NOT imply comparable scores. "
            "No accuracy or winner is claimed."),
        "images": selected,
        "instances": instances,
    }


def render_gallery(report: dict) -> str:
    esc = lambda x: escape(str(x), quote=True)
    sections = []
    for item in report["images"]:
        sid = item["sample_id"]
        cards = []
        for g in (a for a in report["instances"] if a["sample_id"] == sid):
            idx = g["instance_index"]
            sorted_dino = sorted(g["dinov2"]["predictions"], key=lambda p: -p["score"])
            dino_li = "".join(
                "<li>" + esc(a["attribute_name"]) + ": " + f'{a["score"]:.3f}'
                + "</li>" for a in sorted_dino[:7])
            enet_pass = sorted(
                (a for a in g["efficientnet"]["predictions"] if a["above_threshold"]),
                key=lambda a: -a["score"])
            enet_li = "".join(
                "<li>" + esc(a["attribute_name"]) + ": " + f'{a["score"]:.3f}'
                + "</li>" for a in enet_pass[:7])
            common_rows = "".join(
                "<tr><td>" + esc(a["name"]) + "</td><td>"
                + f'{a["dinov2_score"]:.3f}' + "</td><td>"
                + f'{a["efficientnet_score"]:.3f}' + "</td></tr>"
                for a in g["common16"])
            crop = f"../samples/{sid}/instances/instance_{idx:03d}_masked.png"
            cards.append(
                '<div class="garment"><img src="' + esc(crop) + '" alt="Stored detector mask">'
                + "<div><h3>#" + str(idx) + " " + esc(g["segmentation"]["class_name"])
                + " (" + f'{g["segmentation"]["confidence"]:.1%}' + ")</h3>"
                + "<p>DINOv2 raw sigmoid top 7 (no calibrated threshold)</p><ol>"
                + dino_li + "</ol><p>EfficientNet weak-threshold positives (top 7)</p><ol>"
                + (enet_li or "<li>None above weak threshold</li>") + "</ol>"
                + '<details><summary>16 shared Fashionpedia IDs (score alignment only)</summary>'
                + "<table><tr><th>Attribute</th><th>DINO raw</th><th>EfficientNet raw</th></tr>"
                + common_rows + "</table></details></div></div>")
        overlay = f"../samples/{sid}/overlay.png"
        sections.append(
            "<section><h2>Image " + esc(sid) + ": " + esc(item["image_filename"])
            + '</h2><img class="overlay" src="' + esc(overlay)
            + '" alt="Original saved segmentation overlay">'
            + ("".join(cards) if cards else "<p>No DINOv2-compatible masked garments.</p>")
            + "</section>")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>EXP-013 DINOv2 + EfficientNet batch</title><style>'
        'body{font:15px system-ui;background:#111827;color:#e5e7eb;'
        'max-width:1150px;margin:22px auto;padding:12px}section{background:#1f2937;'
        'padding:16px;margin:18px 0;border-radius:12px}.overlay{max-height:330px;'
        'max-width:100%}.garment{display:flex;gap:20px;padding:12px 0;'
        'border-top:1px solid #374151}.garment img{width:150px;max-height:180px;'
        'object-fit:contain;background:#000}.garment div{flex:1;min-width:0}'
        'ol{margin:5px 0 14px}li{padding:2px}summary{cursor:pointer}'
        'table{border-collapse:collapse;margin:10px 0;width:100%}th,td{padding:5px;'
        'border-bottom:1px solid #374151;text-align:left}small{color:#fbbf24}</style>'
        '</head><body><h1>EXP-013 — DINOv2 + EfficientNet offline batch</h1>'
        "<p>" + str(report["original_sample_count"]) + " images / "
        + str(report["processed_garment_count"]) + " processed garments / "
        + str(report["skipped_missing_mask_count"]) + " skipped without masks.</p>"
        '<p><strong>No model ranking or accuracy:</strong> DINOv2 raw scores are NOT '
        'calibrated; EfficientNet uses weak-label threshold decisions. Their 16 shared '
        'attribute IDs are aligned for reading only. Original RF-DETR and EfficientNet '
        'outputs remain unchanged. Stored masked crops shown without the 5% padding '
        'used internally for DINOv2.</p>'
        + "".join(sections) + "</body></html>"
    )


def write_reports(output: Path, report: dict) -> None:
    """Exclusive new folder; never overwrite an existing batch or previous smoke."""
    output.mkdir(parents=False, exist_ok=False)
    with (output / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    summary = {k: v for k, v in report.items() if k not in ("images", "instances")}
    summary["dinov2_score_rows"] = len(report["instances"]) * 30
    summary["common16_score_rows"] = len(report["instances"]) * 16
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "dinov2_scores.csv").open("x", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=DINO_FIELDS)
        writer.writeheader()
        for garment in report["instances"]:
            for p in garment["dinov2"]["predictions"]:
                writer.writerow({
                    "sample_id": garment["sample_id"], "image_name": garment["image_name"],
                    "instance_index": garment["instance_index"],
                    "class_name": garment["segmentation"]["class_name"],
                    "attribute_id": p["attribute_id"], "attribute_name": p["attribute_name"],
                    "raw_sigmoid_score": p["score"], "threshold_status": "NOT_CALIBRATED",
                })
    with (output / "common16_scores.csv").open("x", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=COMMON_FIELDS)
        writer.writeheader()
        for garment in report["instances"]:
            for p in garment["common16"]:
                writer.writerow({
                    "sample_id": garment["sample_id"], "image_name": garment["image_name"],
                    "instance_index": garment["instance_index"],
                    "class_name": garment["segmentation"]["class_name"],
                    "attribute_id": p["attribute_id"], "attribute_name": p["name"],
                    "dinov2_raw_score": p["dinov2_score"],
                    "efficientnet_raw_score": p["efficientnet_score"],
                    "efficientnet_calibrated_threshold": p["efficientnet_threshold"],
                    "efficientnet_above_threshold": p["efficientnet_above_threshold"],
                })
    (output / "gallery.html").write_text(render_gallery(report), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--dinov2-repo", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--expected-sha256", default=PINNED_SHA256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 32:
        parser.error("--batch-size must be 1..32")
    batch = args.batch_dir.resolve()
    if not batch.is_dir():
        parser.error(f"Missing batch folder: {batch}")
    selected = read_manifest(batch)
    records, skipped = prepare_records(batch, selected)
    if not records:
        parser.error("No garments with stored detector masks")
    print("Original batch:", len(selected), "images")
    print("Mask-aware garments:", len(records), "skipped no mask:", len(skipped))
    if args.prepare_only:
        print("PREPARE PASS — models not loaded and no files written.")
        return

    mapping = inspect_mapping(args.mapping.resolve())
    meta = inspect_checkpoint(args.checkpoint.resolve(), mapping["count"])
    if meta["checkpoint_sha256"] != args.expected_sha256:
        raise ValueError("Checkpoint SHA256 mismatch with verified EXP-003C weight")
    import torch
    source = resolve_local_dinov2_repository(args.dinov2_repo, Path(torch.hub.get_dir()))
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu")
    print("Loading DINOv2 model ONCE from trusted local repo:", source, flush=True)
    model = load_model_offline(source, args.checkpoint.resolve(), device, mapping["count"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    all_scores = []
    with torch.inference_mode():
        for start in range(0, len(records), args.batch_size):
            part = records[start:start + args.batch_size]
            inp = torch.from_numpy(np.stack([r["tensor"] for r in part])).to(device)
            logits = model(inp)
            if tuple(logits.shape) != (len(part), mapping["count"]):
                raise ValueError("Unexpected batched DINO logits shape")
            scores = torch.sigmoid(logits).float().cpu().tolist()
            all_scores.extend(scores)
            print(f"DINOv2 inferred {len(all_scores)}/{len(records)} garments", flush=True)
    if device == "cuda":
        torch.cuda.synchronize()
        peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
    else:
        peak = None
    runtime = time.perf_counter() - t0
    output = build_output(records, skipped, all_scores, mapping, meta, selected,
                          device, runtime, peak)
    folder = batch / ("dinov2_batch_" +
                      datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    write_reports(folder, output)
    print("\n=== DINOv2 batch PASS ===")
    print("Images:", len(selected))
    print("Processed garments:", len(records))
    print("Skipped missing detector masks:", len(skipped))
    print("DINOv2 raw attribute rows:", 30 * len(records))
    print("Shared attribute comparisons:", 16 * len(records))
    print("DINOv2 inference seconds (model load excluded):", round(runtime, 3))
    print("Peak CUDA allocated MB:", peak)
    print("NOTE: No calibrated DINOv2 thresholds; no new accuracy metric.")
    print("Gallery:", folder / "gallery.html")
    print("CSV:", folder / "common16_scores.csv")
    print("Summary:", folder / "summary.json")


if __name__ == "__main__":
    main()
