"""Single-image garment instance segmentation with an existing checkpoint.

Examples:
  .\\.venv-rfdetr\\Scripts\\python.exe scripts\\photo_segment.py --backend rfdetr --image C:\\path\\photo.jpg
  .\\.venv\\Scripts\\python.exe scripts\\photo_segment.py --backend yolo --image C:\\path\\photo.jpg

This is a segmentation-only prototype; no attribute model is loaded.
All files remain under ignored outputs/ unless --output-dir is explicitly set.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.photo_inference_geometry import (  # noqa: E402
    mask_nms, person_view_windows, square_tile_windows, touches_interior_edge)
CLASSES = [
    "shirt, blouse", "top, t-shirt, sweatshirt", "jacket", "pants",
    "shorts", "skirt", "coat", "dress",
]
WEIGHTS = {
    "yolo": ROOT / "outputs/yolo26/baseline_8class/weights/best.pt",
    "rfdetr": ROOT / "outputs/rfdetr/small_8class_v1/checkpoint_best_total.pth",
}


def rfdetr_resolution(checkpoint: Path) -> int:
    """Input size the RF-DETR checkpoint was trained at; RFDETRSegSmall does not apply it by itself."""
    import torch
    return int(torch.load(checkpoint, map_location="cpu", weights_only=False)["model_config"]["resolution"])


def checked_checkpoint(path: Path, expected_sha256: str | None = None) -> str:
    if not path.is_file():
        raise ValueError(f"Checkpoint not found: {path}")
    if expected_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("Expected checkpoint SHA256 must be 64 lowercase hex characters")
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    actual = digest.hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError("Checkpoint SHA256 mismatch; model not loaded")
    return actual


def check_yolo_taxonomy(model) -> None:
    names = model.names
    if isinstance(names, dict):
        names = [names.get(index) for index in range(len(names))]
    if list(names) != CLASSES or model.task != 'segment':
        raise ValueError("YOLO checkpoint is not the expected 8-class segmentation taxonomy")

DEFAULT_TILING = {"rfdetr": "square", "yolo": "off"}


def _rfdetr_rows(model, rgb, threshold):
    import cv2
    h, w = rgb.shape[:2]
    detection = model.predict(rgb, threshold=threshold)
    masks = [] if detection.mask is None else list(detection.mask)
    rows = []
    for idx, (box, score, cid) in enumerate(zip(detection.xyxy, detection.confidence, detection.class_id)):
        a = np.asarray(masks[idx], dtype=np.uint8) if idx < len(masks) else np.zeros((h, w), np.uint8)
        if a.shape != (h, w):
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST)
        rows.append({"bbox": [float(v) for v in box], "confidence": float(score),
                     "class_id": int(cid), "mask": a.astype(bool)})
    return rows


def _yolo_rows(model, rgb, threshold, device):
    import cv2
    h, w = rgb.shape[:2]
    result = model.predict(np.ascontiguousarray(rgb[:, :, ::-1]), imgsz=640, conf=threshold,
                           device=device, verbose=False)[0]
    if result.boxes is None:
        return []
    polygons = [] if result.masks is None else result.masks.xy
    rows = []
    for idx, (box, score, cid) in enumerate(zip(result.boxes.xyxy.cpu().numpy(),
                                                result.boxes.conf.cpu().numpy(),
                                                result.boxes.cls.cpu().numpy().astype(int))):
        mask = np.zeros((h, w), dtype=np.uint8)
        if idx < len(polygons) and len(polygons[idx]) >= 3:
            cv2.fillPoly(mask, [np.rint(polygons[idx]).astype(np.int32)], 1)
        rows.append({"bbox": [float(v) for v in box], "confidence": float(score),
                     "class_id": int(cid), "mask": mask.astype(bool)})
    return rows


def _window_rows(predict_one, rgb, window):
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = window
    out = []
    for row in predict_one(np.ascontiguousarray(rgb[y0:y1, x0:x1])):
        full = np.zeros((h, w), dtype=bool)
        full[y0:y1, x0:x1] = row["mask"]
        b = row["bbox"]
        out.append({**row, "mask": full, "bbox": [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]})
    return out


def tiled_predict(predict_one, rgb, windows, person_windows=(), pool_out=None):
    """Full frame plus square windows; tile outputs mapped back and mask-NMS merged.

    With a single full-frame window and no person windows this is exactly the
    untiled prediction. ``person_windows`` (EXPERIMENTAL, opt-in, PHOTO-STABLE #110)
    add person-focused crops; their detections touching an interior crop side are
    dropped as cut-garment fragments before the same mask NMS. ``pool_out`` (a list,
    EXPERIMENTAL PHOTO-CLASS-01) receives the pre-NMS rows; results are unchanged.
    """
    h, w = rgb.shape[:2]
    if windows == [(0, 0, w, h)] and not person_windows:
        rows = predict_one(rgb)
        if pool_out is not None:
            pool_out.extend(rows)
        return sorted(rows, key=lambda r: r["confidence"], reverse=True)
    rows = list(predict_one(rgb))
    for window in windows:
        if window != (0, 0, w, h):
            rows.extend(_window_rows(predict_one, rgb, window))
    for window in person_windows:
        rows.extend(r for r in _window_rows(predict_one, rgb, window)
                    if not touches_interior_edge(r["bbox"], window, w, h))
    if pool_out is not None:
        pool_out.extend(rows)
    return mask_nms(rows)


def segment_image(predict_one, image, *, backend: str, image_path: Path, outdir: Path,
                  checkpoint: Path, checkpoint_sha256: str, device: str, confidence: float,
                  pool_threshold: float, candidate_floor: float, started: float,
                  tiling: str | None = None, person_boxes: list | None = None,
                  class_ambiguity: bool = False, t4_head: dict | None = None,
                  t4_block: dict | None = None) -> dict:
    """Predict, export crops and write predictions.json for an already loaded model.

    E11: shared by the one-shot CLI (model loaded in this process, then exits) and the
    opt-in long-lived worker (model reused). ``started`` is the caller's timer origin,
    so ``model_and_export_seconds`` keeps its CLI meaning (load included) there.
    TBT2 T4 (EXPERIMENTAL, opt-in): with ``t4_head`` the rows carry decoder embeddings and each
    kept garment gets ``experimental_t4_subtype`` metadata; ``t4_block`` is the report status.
    """
    import cv2
    import torch
    from scripts.garment_crop_exports import export_instance_crops, write_png
    h, w = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tiling = tiling or DEFAULT_TILING[backend]
    windows = square_tile_windows(w, h) if tiling == "square" else [(0, 0, w, h)]
    person_windows, person_count = [], None
    if person_boxes is not None:  # already validated photo-person-boxes-v1 boxes
        person_count = len(person_boxes)
        person_windows = person_view_windows(person_boxes, w, h)
    raw_pool = [] if class_ambiguity else None
    pool = tiled_predict(predict_one, rgb, windows, person_windows, pool_out=raw_pool)
    rows = [r for r in pool if r["confidence"] >= confidence]
    candidates = [r for r in pool if r["confidence"] < confidence]
    xyxy = [r["bbox"] for r in rows]
    scores = [r["confidence"] for r in rows]
    class_id = [r["class_id"] for r in rows]
    masks = [r["mask"] for r in rows]
    t4_rows = None
    if t4_head is not None:
        from scripts.photo_t4_head import annotate
        t4_rows = annotate(rows, t4_head)
    predictions = []
    instance_masks = []
    canvas = image.copy()
    for idx, (box, score, cid) in enumerate(zip(xyxy, scores, class_id)):
        cls = int(cid)
        if not 0 <= cls < len(CLASSES):
            raise ValueError(f"Unexpected class index: {cls}")
        mask = masks[idx] if idx < len(masks) else np.zeros((h, w), dtype=bool)
        if mask.any():
            tint = np.array([155, 200, 240], dtype=np.float32)
            canvas[mask] = (0.65 * canvas[mask] + 0.35 * tint).astype(np.uint8)
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        x1, x2 = sorted([max(0, min(w, x1)), max(0, min(w, x2))])
        y1, y2 = sorted([max(0, min(h, y1)), max(0, min(h, y2))])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), 2)
        cv2.putText(canvas, f"{CLASSES[cls]} {float(score):.2f}", (x1, max(20, y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        instance_masks.append(mask if mask.any() else None)
        predictions.append({
            "instance_index": idx, "class_id": cls, "class_name": CLASSES[cls],
            "confidence": round(float(score), 6),
            "bbox_xyxy": [x1, y1, x2, y2],
            "mask_area_pixels": int(mask.sum()),
        })
        if raw_pool is not None:
            from scripts.photo_class_guard import class_ambiguity
            predictions[-1]["experimental_class_ambiguity"] = class_ambiguity(
                {"mask": mask, "class_id": cls, "confidence": float(score)}, raw_pool, CLASSES)
        if t4_rows is not None:
            predictions[-1]["experimental_t4_subtype"] = t4_rows[idx]
    outdir.mkdir(parents=True, exist_ok=False)
    for index, prediction in enumerate(predictions):
        prediction.update(
            export_instance_crops(
                image, prediction["bbox_xyxy"], instance_masks[index],
                outdir / "instances", index,
            )
        )
    write_png(outdir / "overlay.png", canvas)
    report = {"backend": backend, "source_image": str(image_path), "checkpoint": str(checkpoint),
              "checkpoint_sha256": checkpoint_sha256, "device": device,
              "model_and_export_seconds": round(time.perf_counter() - started, 6),
              "peak_cuda_allocator_mb": (round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
                                         if device == 'cuda' else None),
              "memory_scope": "model loading, prediction and export; CUDA allocator peak, not total VRAM",
              "result_kind": "SEGMENTATION_ONLY_DEMONSTRATION_NO_GROUND_TRUTH",
              "image_width": w, "image_height": h, "confidence_threshold": confidence,
              "inference_geometry": {"tiling": tiling, "windows_xyxy": [list(x) for x in windows],
                                     "merge": "class-agnostic mask NMS (IoU>=0.5; same-class containment>=0.8)"
                                     if len(windows) > 1 or person_windows else "none",
                                     "experimental_person_crops": None if person_boxes is None else {
                                         "status": "EXPERIMENTAL_OPT_IN_PHOTO_STABLE_110",
                                         "persons_detected": person_count, "min_people": 2,
                                         "windows_xyxy": [list(x) for x in person_windows],
                                         "crop_edge_fragments": "dropped (interior crop side, 3 px)"}},
              "below_threshold_candidates": {
                  "scope": "DEBUG_ONLY_NOT_GARMENTS: below confidence_threshold, never exported or classified",
                  "floor": candidate_floor,
                  "items": [{"class_name": CLASSES[r["class_id"]], "confidence": round(r["confidence"], 6),
                             "bbox_xyxy": [int(round(v)) for v in r["bbox"]]} for r in candidates
                            if r["confidence"] >= candidate_floor and 0 <= r["class_id"] < len(CLASSES)]},
              **({} if raw_pool is None else {"experimental_class_ambiguity": {
                  "status": "EXPERIMENTAL_OPT_IN_PHOTO_CLASS_01",
                  "rule": "flagged when another parent class's summed pool score >= 0.5 x the kept class's",
                  "pool_floor": pool_threshold, "vote_mask_iou": 0.5,
                  "effect": "metadata only; class, score, mask and exports unchanged",
                  "flagged_instances": [p["instance_index"] for p in predictions
                                        if p["experimental_class_ambiguity"]["flagged"]]}}),
              **({} if t4_block is None else {"experimental_t4_subtype": t4_block}),
              "attribute_inference": "NOT_IMPLEMENTED",
              "crop_policy": "original-resolution bbox xyxy (exclusive x2,y2); masked background black",
              "detections": predictions}
    (outdir / "predictions.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    return report


def write_original_preview(image, output: Path) -> None:
    """Export bounded pixels from the detector's decoded input, without source metadata."""
    import cv2

    height, width = image.shape[:2]
    scale = min(1, 1600 / max(width, height))
    if scale < 1:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise RuntimeError("Could not encode original photo preview")
    with output.open("xb") as stream:
        stream.write(encoded.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("yolo", "rfdetr"), required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--original-preview", action="store_true",
                        help="Export a bounded, metadata-free original.jpg for the result page")
    parser.add_argument("--checkpoint", type=Path, help="Explicit existing local checkpoint; never downloaded")
    parser.add_argument("--expected-sha256", help="Verify checkpoint bytes before loading")
    parser.add_argument("--tiling", choices=("square", "off"),
                        help="square: full frame + overlapping square windows on non-square photos, "
                             "mask-NMS merged (default for rfdetr; PHOTO-STABLE #110). off: full frame only "
                             "(default for yolo)")
    parser.add_argument("--person-boxes", type=Path,
                        help="EXPERIMENTAL opt-in (rfdetr only): photo-person-boxes-v1 JSON from "
                             "scripts/photo_person_boxes.py. With >=2 sizeable people, adds person-focused "
                             "crops (crop-edge fragments dropped, same mask NMS). Omit for the default path")
    parser.add_argument("--experimental-class-ambiguity", action="store_true",
                        help="EXPERIMENTAL opt-in (rfdetr only, PHOTO-CLASS-01 #217): per garment, record the "
                             "score-summed class vote of the overlapping raw pool and flag it when another "
                             "parent class holds >= half of the kept class's score. Metadata only: labels, "
                             "scores, masks and exports are unchanged")
    parser.add_argument("--experimental-t4-head", type=Path,
                        help="EXPERIMENTAL opt-in (rfdetr only, TBT2 T4): .npz linear head from "
                             "scripts/tbt2_t4_tiles.py export-head. Adds an 18-code subtype guess per garment from the "
                             "RF-DETR decoder embedding. Metadata only: labels, scores, masks and exports are unchanged; "
                             "a head trained for another checkpoint is reported unavailable")
    parser.add_argument("--candidate-floor", type=float, default=0.25,
                        help="Record below-threshold candidates >= this score in predictions.json for debugging; "
                             "they are never exported as garments")
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be 0..1")
    if not 0 <= args.candidate_floor <= 1:
        parser.error("--candidate-floor must be 0..1")
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    if args.person_boxes is not None and args.backend != "rfdetr":
        parser.error("--person-boxes is only supported for --backend rfdetr")
    if args.experimental_class_ambiguity and args.backend != "rfdetr":
        parser.error("--experimental-class-ambiguity is only supported for --backend rfdetr")
    if args.experimental_t4_head is not None and args.backend != "rfdetr":
        parser.error("--experimental-t4-head is only supported for --backend rfdetr")
    if args.experimental_t4_head is not None and not args.experimental_t4_head.is_file():
        parser.error(f"T4 head not found: {args.experimental_t4_head}")
    if args.person_boxes is not None and not args.person_boxes.is_file():
        parser.error(f"Person boxes not found: {args.person_boxes}")
    checkpoint = args.checkpoint or WEIGHTS[args.backend]
    try:
        checkpoint_sha256 = checked_checkpoint(checkpoint, args.expected_sha256)
    except ValueError as exc:
        parser.error(str(exc))
    outdir = args.output_dir or ROOT / "outputs" / "photo_segmentation" / (args.backend + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if outdir.exists():
        parser.error(f"Output exists (not overwritten): {outdir}")

    import cv2
    import torch
    from scripts.garment_crop_exports import export_instance_crops
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but not available")
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error("Cannot decode image; use a JPG or PNG")
    h, w = image.shape[:2]
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    pool_threshold = min(args.confidence, args.candidate_floor)
    if args.backend == "yolo":
        from ultralytics import YOLO
        model = YOLO(str(checkpoint))
        check_yolo_taxonomy(model)
        predict_one = lambda array: _yolo_rows(model, array, pool_threshold, args.device)
    else:
        from rfdetr import RFDETRSegSmall
        model = RFDETRSegSmall(pretrain_weights=str(checkpoint), num_classes=8,
                               device=args.device, resolution=rfdetr_resolution(checkpoint))
        predict_one = lambda array: _rfdetr_rows(model, array, pool_threshold)
    t4_head, t4_block = None, None
    if args.experimental_t4_head is not None:
        from scripts import photo_t4_head as t4h
        try:
            head = t4h.load_head(args.experimental_t4_head)
        except (OSError, ValueError, KeyError):
            t4_block = t4h.report_block(None, status="unavailable", reason="HEAD_FILE_INVALID",
                                        rf8_checkpoint_sha256=checkpoint_sha256)
        else:
            if head["rf8_checkpoint_sha256"] != checkpoint_sha256:
                t4_block = t4h.report_block(head, status="unavailable", reason="HEAD_CHECKPOINT_MISMATCH",
                                            rf8_checkpoint_sha256=checkpoint_sha256)
            else:
                capture = t4h.EmbeddingCapture(model)
                predict_one = lambda array: capture.rows(array, (h, w), pool_threshold)
                t4_head = head
                t4_block = t4h.report_block(head, status="available", rf8_checkpoint_sha256=checkpoint_sha256)
    person_boxes = None
    if args.person_boxes is not None:
        from scripts.photo_person_boxes import load_person_boxes
        h, w = image.shape[:2]
        try:
            person_boxes = load_person_boxes(args.person_boxes, w, h)
        except ValueError as exc:
            parser.error(str(exc))
    report = segment_image(predict_one, image, backend=args.backend, image_path=args.image, outdir=outdir,
                  checkpoint=checkpoint, checkpoint_sha256=checkpoint_sha256, device=args.device,
                  confidence=args.confidence, pool_threshold=pool_threshold,
                  candidate_floor=args.candidate_floor, started=started, tiling=args.tiling,
                  person_boxes=person_boxes, class_ambiguity=args.experimental_class_ambiguity,
                  t4_head=t4_head, t4_block=t4_block)
    if args.original_preview:
        write_original_preview(image, outdir / "original.jpg")
    print(f"Detections: {len(report['detections'])}")
    print(f"Results: {outdir}")

if __name__ == "__main__":
    main()
