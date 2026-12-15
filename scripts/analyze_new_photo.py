r"""EXP-017: Run all THREE existing models on one arbitrary local JPG/PNG photo.

PowerShell:
  .\.venv-rfdetr\Scripts\python.exe scripts\analyze_new_photo.py --image path\to\photo.jpg --dinov2-repo "$env:LOCALAPPDATA\dinov2_source"

Stages: RF-DETR-Seg Small (one isolated subprocess) -> EfficientNet-B0 bbox
(19 weak-label outputs) -> DINOv2 ViT-S/14 mask-aware (30 raw sigmoid)
-> 16 shared IDs -> read-only offline HTML.

All artifacts written ONLY under a freshly named, ignored outputs/new_photo_analysis/
directory. Source photo never sent to a service. No weights retrained or overwritten.
Saved results do not measure accuracy. Local trusted DINOv2 code is required.

E16 (opt-in, EXPERIMENTAL, default OFF): --experimental-subtype-checkpoint runs the pinned
v10b EfficientNet-B0 subtype adapter (B08 + B06 calibration) on each RF-DETR garment bbox
after the attribute models and shows per-garment subtype / calibrated confidence / unknown /
unavailable in the E15 panel. Any failure falls back to the parent class. Not OOD detection.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.batch_dinov2_photo import PINNED_SHA256, build_output, write_reports
from scripts.check_dinov2_handoff import (
    DEFAULT_MAPPING, DEFAULT_WEIGHTS, inspect_checkpoint, inspect_mapping,
)
from scripts.smoke_dinov2_photo import prepare_instance, load_model_offline
from src.inference.dinov2_smoke import (
    prepare_tensor_numpy, resolve_local_dinov2_repository,
)
from src.inference.efficientnet_live import infer_bbox_crops, verify_handoff
from src.pipeline.photo_analysis_pipeline import prepare_analysis
from scripts.photo_dashboard import render_dashboard, validate_result
from scripts.photo_segment import checked_checkpoint

RFDETR_WEIGHTS = ROOT / "outputs/rfdetr/small_8class_v1/checkpoint_best_total.pth"
MARICA_DIR = ROOT / "outputs/model_handoff/marica"
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
NO_GT_WARNING = (
    "User-selected photo without ground-truth labels: this is an unverified live "
    "inference demonstration, NOT independent evaluation. DINOv2's 30 sigmoid "
    "scores have no calibrated decision thresholds. EfficientNet's 19 weak-label "
    "threshold decisions do not establish truth or verified absence. Two "
    "architectures use different input crops and missing-label training policies."
)


def source_image_checks(path: Path) -> Path:
    """No network URL, no arbitrary unverified input or encoded image attachment."""
    image = path.expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(f"Source image not found: {image}")
    if image.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError("Only .jpg/.jpeg/.png local photos are supported")
    if image.stat().st_size > 30 * 1024 * 1024:
        raise ValueError("Source image exceeds 30 MiB limit for a demo")
    if image.stat().st_size == 0:
        raise ValueError("Empty photo")
    return image


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_saved_detection(saved: dict) -> list[dict]:
    """Do not fabricate DINO scores for missing RF-DETR masks."""
    if saved.get("backend") != "rfdetr":
        raise ValueError("Only RF-DETR segmentation is supported for EXP-017")
    dets = saved.get("detections")
    if not isinstance(dets, list):
        raise ValueError("Missing detector instances")
    for index, det in enumerate(dets):
        if not isinstance(det, dict) or det.get("instance_index") != index:
            raise ValueError(f"Bad detector instance identity: {index}")
        if det.get("mask_available") is not True:
            raise ValueError(
                f"Garment #{index} has no detector segmentation mask; refusing "
                "to silently substitute a bbox crop for DINOv2")
    return dets


def make_new_photo_record(index: int, detection: dict, enet: list[dict],
                          tensor: np.ndarray, label: str) -> dict:
    if (detection.get("instance_index") != index or len(enet) != 19
            or tensor.shape != (3, 224, 224) or not np.isfinite(tensor).all()):
        raise ValueError("Unaligned detector / EfficientNet / DINOv2 garment instance")
    return {
        "sample_id": "000", "image_name": label, "instance_index": index,
        "class_id": detection["class_id"],
        "class_name": detection["class_name"],
        "segmentation_confidence": detection["confidence"],
        "bbox_xyxy": detection["bbox_xyxy"],
        "efficientnet": enet, "tensor": tensor,
    }


def write_live_analysis(sample: Path, base: Path, marica: Path, predictions: list[list[dict]],
                        settings: dict) -> None:
    """Write intermediate EfficientNet contract once for strict DINO crop reuse."""
    report = prepare_analysis(sample, base, marica_dir=marica)
    garments = report["garments"]
    if len(garments) != len(predictions):
        raise ValueError("EfficientNet result count does not match RF-DETR garment count")
    for garment, rows in zip(garments, predictions):
        garment["attributes"]["efficientnet"] = {
            "status": "PREDICTIONS_READY",
            "predictions": rows,
            "count_above_threshold": sum(p["above_threshold"] for p in rows),
            "crop_kind": "bbox",
            "note": "Weak-label calibration only; no verified negatives",
        }
    report["models"]["efficientnet"].update(settings)
    report["models"]["efficientnet"]["status"] = "PREDICTIONS_READY"
    report["models"]["efficientnet"]["missing_files"] = []
    report["models"]["efficientnet"]["note"] = settings["weak_label_notice"]
    report["accuracy_notice"] = NO_GT_WARNING
    report["schema_version"] = "photo-analysis-v1-efficientnet-live"
    with (sample / "analysis_efficientnet.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def build_live_report(records: list[dict], scores: list[list[float]],
                      mapping: dict, meta: dict, label: str, image_sha256: str,
                      device: str, elapsed: float, peak: float | None,
                      settings: dict) -> dict:
    selected = [{"sample_id": "000", "image_filename": label,
                 "source_sha256": image_sha256}]
    obj = build_output(records, [], scores, mapping, meta, selected, device, elapsed, peak)
    obj["source"] = "EXP-017: new local user photo, newly run RF-DETR + EfficientNet + DINOv2"
    obj["data_warning"] = NO_GT_WARNING
    obj["source_image_sha256"] = image_sha256
    obj["segmenter"] = "RF-DETR-Seg Small"
    obj["efficientnet_checkpoint_sha256"] = settings["checkpoint_sha256"]
    obj["efficientnet_runtime_warnings"] = settings["runtime_warnings"]
    obj["result_kind"] = "DEMONSTRATION_UNVERIFIED_NO_GROUND_TRUTH"
    return obj


def render_live_dashboard(report: dict, focus_context: dict | None = None, *,
                          original_available: bool = False) -> str:
    """Display parent fallback without inventing subtype inference.

    E16: an optional, source-bound E15 context adds experimental subtype results. If that
    context cannot be verified against the report, the page falls back to the parent view.
    """
    originals = ('000',) if original_available else ()
    if focus_context is not None:
        try:
            return render_dashboard(report, focus_context=focus_context, subtype_results=True,
                                    original_samples=originals)
        except ValueError:
            status = report.get('experimental_subtype')
            if isinstance(status, dict):
                status['status'] = 'IDENTITY_MISMATCH_PARENT_FALLBACK'
    return render_dashboard(report, subtype_results=True, original_samples=originals)


def run_experimental_subtype(raw: dict, image: Path, *, checkpoint: Path | None, expected_sha256: str | None,
                             device: str, source_sha256: str, detector_run_id: str,
                             manifest: Path | None = None, dinov2_repo: Path | None = None) -> dict:
    """E16 opt-in stage (B08 EfficientNet checkpoint, or C08 DINOv2 ensemble manifest).
    Never raises for model problems; returns context/summary/f01/observation."""
    from src.garment_classifier.subtype_adapter import load_adapter
    from src.local_app.photo_subtype import decode_like_detector, run_photo_subtype
    import torch
    cuda = device == 'cuda' and torch.cuda.is_available()
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    if manifest is not None:
        from src.garment_classifier.inference import load_adapter as load_c08
        adapter = load_c08(manifest, device=device, amp='fp16' if cuda else 'off', dinov2_repo=dinov2_repo)
    else:
        adapter = load_adapter(checkpoint, expected_checkpoint_sha256=expected_sha256, device=device,
                               amp='fp16' if cuda else 'off')
    load_seconds = time.perf_counter() - start
    try:
        decoded = decode_like_detector(image)
    except Exception:
        decoded = None
    out = run_photo_subtype(raw, decoded, adapter, source_sha256=source_sha256,
                            detector_run_id=detector_run_id)
    if cuda:
        torch.cuda.synchronize()
    out['summary']['runtime'] = {
        'load_seconds': round(load_seconds, 6),
        'stage_seconds': round(time.perf_counter() - start, 6),
        'peak_cuda_allocator_mb': round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if cuda else None,
        'memory_scope': 'CUDA allocator peak during the subtype stage only; not total device VRAM.',
    }
    model = getattr(adapter, 'model', None)
    del adapter, model
    if cuda:
        torch.cuda.empty_cache()
    return out


def run_person_boxes(image: Path, out: Path, python: Path, weights: Path) -> Path | None:
    """PHOTO-STABLE #110 EXPERIMENTAL opt-in: COCO person boxes in the ultralytics venv (CPU).

    Any failure returns None so the default detector path runs unchanged.
    """
    if not python.is_file() or not weights.is_file():
        print("Experimental person crops unavailable (person venv/weights missing); default path used", flush=True)
        return None
    cmd = [str(python), str(ROOT / "scripts/photo_person_boxes.py"), "--image", str(image),
           "--out", str(out), "--weights", str(weights), "--device", "cpu"]
    try:
        subprocess.run(cmd, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Experimental person crops failed ({type(exc).__name__}); default path used", flush=True)
        return None
    return out if out.is_file() else None


def run_detector(image: Path, sample: Path, checkpoint: Path,
                 confidence: float, device: str, expected_sha256: str | None = None,
                 tiling: str | None = None, person_boxes: Path | None = None,
                 class_ambiguity: bool = False, t4_head: Path | None = None) -> None:
    """Segmenter exits first, releasing its GPU model before attribute inference."""
    cmd = [
        sys.executable, str(ROOT / "scripts/photo_segment.py"),
        "--backend", "rfdetr", "--image", str(image),
        "--output-dir", str(sample), "--confidence", str(confidence),
        "--device", device,
        "--checkpoint", str(checkpoint), "--original-preview",
    ]
    if expected_sha256 is not None:
        cmd.extend(("--expected-sha256", expected_sha256))
    if tiling is not None:
        cmd.extend(("--tiling", tiling))
    if person_boxes is not None:
        cmd.extend(("--person-boxes", str(person_boxes)))
    if class_ambiguity:
        cmd.append("--experimental-class-ambiguity")
    if t4_head is not None:
        cmd.extend(("--experimental-t4-head", str(t4_head)))
    subprocess.run(cmd, check=True)


def main() -> None:
    pipeline_start = time.perf_counter()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--dinov2-repo", type=Path, required=True,
                   help="Trusted LOCAL facebookresearch/dinov2 checkout (no auto-network)")
    p.add_argument("--output-root", type=Path, default=ROOT / "outputs/new_photo_analysis")
    p.add_argument("--rfdetr-checkpoint", type=Path, default=RFDETR_WEIGHTS)
    p.add_argument("--rfdetr-sha256", help="Independently expected RF-DETR checkpoint SHA256; checked before output creation")
    p.add_argument("--marica-dir", type=Path, default=MARICA_DIR)
    p.add_argument("--dinov2-checkpoint", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    p.add_argument("--expected-sha256", default=PINNED_SHA256)
    p.add_argument("--confidence", type=float, default=0.4)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--detector-tiling", choices=("square", "off"),
                   help="RF-DETR inference geometry (default: photo_segment's rfdetr default, square tiles)")
    p.add_argument("--experimental-person-crops", action="store_true",
                   help="PHOTO-STABLE #110 opt-in EXPERIMENTAL: add person-focused RF-DETR crops on "
                        "multi-person photos (local COCO person boxes, CPU). Default OFF")
    p.add_argument("--experimental-class-ambiguity", action="store_true",
                   help="PHOTO-CLASS-01 #217 opt-in EXPERIMENTAL: record per-garment parent-class "
                        "ambiguity from the raw RF-DETR pool in predictions.json (labels unchanged). Default OFF")
    p.add_argument("--person-python", type=Path, default=ROOT / ".venv/Scripts/python.exe",
                   help="Python of the ultralytics venv used only for person boxes")
    p.add_argument("--person-weights", type=Path, default=ROOT / "yolo26s-seg.pt",
                   help="Existing local COCO person detector (never downloaded)")
    p.add_argument("--experimental-t4-head", type=Path,
                   help="TBT2 T4 opt-in EXPERIMENTAL: .npz linear head on the RF-DETR decoder embedding "
                        "(scripts/tbt2_t4_tiles.py export-head). Adds an 18-code subtype guess per garment as metadata; "
                        "parent class, score and mask are unchanged. Default off")
    p.add_argument("--experimental-subtype-checkpoint", type=Path,
                   help="E16 opt-in EXPERIMENTAL: existing local v10b EfficientNet-B0 subtype checkpoint "
                        "(B08). Omit to keep the default parent-only view.")
    p.add_argument("--experimental-subtype-manifest", type=Path,
                   help="C08 opt-in EXPERIMENTAL: DINOv2 ensemble manifest (e.g. configs/c08_dinov2_ensemble_v1.json, "
                        "or configs/c08_dinov2_r1_v1.json for the fast single model). Not with --experimental-subtype-checkpoint.")
    p.add_argument("--experimental-subtype-sha256",
                   help="Expected v10b checkpoint SHA256 (default: the B08 pinned value)")
    args = p.parse_args()

    if not (0 <= args.confidence <= 1):
        p.error("--confidence must be between 0 and 1")
    image = source_image_checks(args.image)
    source = resolve_local_dinov2_repository(args.dinov2_repo, Path("_unused"))
    if not args.rfdetr_checkpoint.is_file():
        p.error(f"RF-DETR checkpoint missing: {args.rfdetr_checkpoint}")
    if args.rfdetr_sha256 is not None:
        try:
            checked_checkpoint(args.rfdetr_checkpoint, args.rfdetr_sha256)
        except ValueError as exc:
            p.error(str(exc))
    spec = verify_handoff(args.marica_dir.resolve(), require_checkpoint=True)
    mapping = inspect_mapping(args.mapping.resolve())
    meta = inspect_checkpoint(args.dinov2_checkpoint.resolve(), mapping["count"])
    if meta["checkpoint_sha256"] != args.expected_sha256:
        p.error("EXP-003C checkpoint SHA256 changed; model not loaded")
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but not available")
    if args.device == "cpu":
        print("CPU mode can be slow, especially RF-DETR", flush=True)
    subtype_sha = None
    if args.experimental_subtype_checkpoint is not None:
        from src.garment_classifier.subtype_adapter import PINNED_CHECKPOINT_SHA256
        subtype_sha = (args.experimental_subtype_sha256 or PINNED_CHECKPOINT_SHA256).lower()
    elif args.experimental_subtype_sha256 is not None:
        p.error("--experimental-subtype-sha256 requires --experimental-subtype-checkpoint")
    if args.experimental_subtype_checkpoint is not None and args.experimental_subtype_manifest is not None:
        p.error("choose one subtype model: --experimental-subtype-checkpoint or --experimental-subtype-manifest")

    # Label is deliberately canonical: no arbitrary source filename embedded in local HTML.
    label = "uploaded_photo" + image.suffix.lower()
    target = args.output_root.resolve() / (
        "live_photo_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    if target.exists():
        p.error(f"Target exists; refusing to overwrite: {target}")
    target.mkdir(parents=True, exist_ok=False)
    samples = target / "samples"
    samples.mkdir()
    sample = samples / "000"
    print("=== EXP-017 NEW PHOTO ===")
    print("Source:", image)
    print("Private local output:", target)
    print("Segmenting with RF-DETR in a separate subprocess...", flush=True)
    person_boxes = None
    if args.experimental_person_crops:
        print("EXPERIMENTAL person crops: detecting people (CPU)...", flush=True)
        person_boxes = run_person_boxes(image, target / "person_boxes.json",
                                        args.person_python, args.person_weights)
    run_detector(image, sample, args.rfdetr_checkpoint.resolve(),
                 args.confidence, args.device, args.rfdetr_sha256, args.detector_tiling,
                 person_boxes, args.experimental_class_ambiguity,
                 args.experimental_t4_head.expanduser().resolve() if args.experimental_t4_head else None)
    raw = json.loads((sample / "predictions.json").read_text(encoding="utf-8"))
    dets = validate_saved_detection(raw)
    print("RF-DETR detected garments:", len(dets), flush=True)

    rows: list[list[dict]] = []
    settings = {
        "checkpoint_sha256": spec["checkpoint_sha256"],
        "runtime_warnings": [],
        "weak_label_notice": spec["weak_label_notice"],
        "attribute_count": 19,
    }
    efficientnet_seconds = 0.
    efficientnet_peak = None
    if dets:
        paths = [sample / d["bbox_crop"] for d in dets]
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        start = time.perf_counter()
        rows, settings = infer_bbox_crops(paths, args.marica_dir.resolve(),
                                         device_name=args.device)
        if args.device == "cuda":
            torch.cuda.synchronize()
            efficientnet_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        efficientnet_seconds = time.perf_counter() - start
        print(f"EfficientNet: {len(rows)} garments × 19 attributes", flush=True)
    # This also produces strict intermediate contract for DINOv2 mask reconstruction.
    write_live_analysis(sample, ROOT, args.marica_dir.resolve(), rows, settings)

    records: list[dict] = []
    for index in range(len(dets)):
        crop, detection, efficientnet = prepare_instance(target, "000", index)
        normalized = prepare_tensor_numpy(crop)
        records.append(make_new_photo_record(index, detection, efficientnet,
                                             normalized, label))
    dino_scores: list[list[float]] = []
    peak: float | None = None
    elapsed = 0.
    dino_load_seconds = 0.
    if records:
        print("Loading EXP-003C DINOv2 from verified local source:", source, flush=True)
        start = time.perf_counter()
        model = load_model_offline(source, args.dinov2_checkpoint.resolve(),
                                   args.device, mapping["count"])
        if args.device == "cuda":
            torch.cuda.synchronize()
        dino_load_seconds = time.perf_counter() - start
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            # Small chunks accommodate low-VRAM GPUs and many garments in one photo.
            for offset in range(0, len(records), 4):
                chunk = records[offset:offset + 4]
                batch = torch.from_numpy(
                    np.stack([r["tensor"] for r in chunk])).to(args.device)
                logits = model(batch)
                if tuple(logits.shape) != (len(chunk), mapping["count"]):
                    raise ValueError("Unexpected DINOv2 logits shape")
                dino_scores.extend(torch.sigmoid(logits).float().cpu().tolist())
        if args.device == "cuda":
            torch.cuda.synchronize()
            peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        elapsed = time.perf_counter() - start
        print(f"DINOv2: {len(dino_scores)} garments × 30 raw attributes", flush=True)
    else:
        print("No garments detected; writing zero-detection dashboard (no attribute inference).")

    subtype = None
    image_sha256 = sha256_file(image)
    manifest = args.experimental_subtype_manifest
    if args.experimental_subtype_checkpoint is not None or manifest is not None:
        if records:
            # The DINOv2 model is no longer needed; release it before the subtype stage.
            model = None
            print("Experimental subtype: " + ("C08 DINOv2 ensemble + C07 calibration..." if manifest is not None
                                              else "(E16) v10b EfficientNet-B0 + B06 calibration..."), flush=True)
        subtype = run_experimental_subtype(
            raw, image, device=args.device, source_sha256=image_sha256, detector_run_id="rfdetr:" + target.name,
            checkpoint=args.experimental_subtype_checkpoint.expanduser().resolve()
            if args.experimental_subtype_checkpoint is not None else None,
            expected_sha256=subtype_sha,
            manifest=manifest.expanduser().resolve() if manifest is not None else None, dinov2_repo=source)
        counts = subtype['summary']['decision_counts']
        print(f"Experimental subtype status: {subtype['summary']['status']} "
              f"(predicted {counts['predicted']}, unknown {counts['unknown']}, "
              f"unavailable {counts['unavailable']})", flush=True)

    out = build_live_report(records, dino_scores, mapping, meta, label,
                            image_sha256, args.device, elapsed, peak, settings)
    out['rfdetr_expected_sha256'] = args.rfdetr_sha256
    out['rfdetr_checkpoint_sha256'] = raw['checkpoint_sha256']
    out['runtime_measurements'] = {
        'device': args.device,
        'rfdetr_model_and_export_seconds': raw['model_and_export_seconds'],
        'rfdetr_peak_cuda_allocator_mb': raw['peak_cuda_allocator_mb'],
        'efficientnet_load_and_inference_seconds': round(efficientnet_seconds, 6),
        'efficientnet_peak_cuda_allocator_mb': efficientnet_peak,
        'dinov2_load_seconds': round(dino_load_seconds, 6),
        'dinov2_inference_seconds': round(elapsed, 6),
        'dinov2_peak_cuda_allocator_mb': peak,
        'pipeline_before_report_seconds': round(time.perf_counter() - pipeline_start, 6),
        'memory_scope': 'Per-stage CUDA allocator peaks; not total device VRAM. RF-DETR runs in a separate process.',
    }
    if subtype is not None:
        out['experimental_subtype'] = subtype['summary']
    t4_summary = None
    if args.experimental_t4_head is not None:
        from scripts.photo_t4_head import photo_summary
        t4_summary = photo_summary(raw)
        if t4_summary is not None:
            out['experimental_t4_subtype'] = t4_summary
            print(f"Experimental T4 subtype status: {t4_summary['status']} ({len(t4_summary['garments'])} garments)",
                  flush=True)
    validate_result(out)
    saved_results = target / "dinov2_batch_live"
    write_reports(saved_results, out)
    if subtype is not None:
        # Private local audit trail (ignored outputs/): F01 keeps raw/calibrated vectors.
        for name, value in (("subtype_f01.json", subtype['f01']), ("subtype_e02.json", subtype['observation'])):
            if value is not None:
                with (target / name).open("x", encoding="utf-8") as stream:
                    json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
                    stream.write("\n")
    html_dir = target / "photo_dashboard_live"
    html_dir.mkdir(exist_ok=False)
    html_path = html_dir / "index.html"
    page = render_live_dashboard(out, subtype['context'] if subtype is not None else None,
                                 original_available=(sample / "original.jpg").is_file())
    if t4_summary is not None:
        from scripts.photo_t4_head import inject_section
        page = inject_section(page, t4_summary)
    with html_path.open("x", encoding="utf-8") as stream:
        stream.write(page)
    print("\n=== EXP-017 new photo analysis PASS ===")
    print("Garments:", len(records))
    print("DINOv2 raw score rows:", len(records) * 30)
    print("EfficientNet calibrated weak-label rows:", len(records) * 19)
    print("Shared-ID rows:", len(records) * 16)
    print("DINOv2 inference seconds (excluding load):", round(elapsed, 4))
    print("Peak DINOv2 CUDA allocator MB (not total VRAM):", peak)
    print("Original image remains local. No ground-truth accuracy measured.")
    print("Report:", saved_results / "result.json")
    print("HTML:", html_path)


if __name__ == "__main__":
    main()
