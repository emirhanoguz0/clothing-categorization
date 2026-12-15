r"""EXP-012: one real DINOv2 EXP-003C garment inference from saved RF-DETR results.

No detector rerun, no training, no remote hub code/weights download, no output overwrite.
Example: python scripts/smoke_dinov2_photo.py --batch-dir "outputs\batch_photo_analysis\batch_rfdetr_20261013_170605_518273" --sample 015
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.dinov2_smoke import (
    reconstruct_padded_mask_crop, prepare_tensor_numpy,
    resolve_local_dinov2_repository, safe_batch_relative_path,
    postprocess_scores, build_aligned_comparison, render_smoke_html,
)
from scripts.check_dinov2_handoff import (
    DEFAULT_WEIGHTS, DEFAULT_MAPPING, inspect_mapping, inspect_checkpoint,
)


def prepare_instance(batch_dir: Path, sample_id: str, index: int):
    if len(sample_id) != 3 or not sample_id.isdigit() or index < 0:
        raise ValueError("Expected three-digit sample and nonnegative garment index")
    directory = (batch_dir.resolve() / "samples" / sample_id).resolve()
    if not directory.is_relative_to(batch_dir.resolve()) or not directory.is_dir():
        raise FileNotFoundError(f"Sample missing: {directory}")
    raw = json.loads((directory / "predictions.json").read_text(encoding="utf-8"))
    report = json.loads((directory / "analysis_efficientnet.json").read_text(encoding="utf-8"))
    instances, garments = raw.get("detections"), report.get("garments")
    if (raw.get("backend") != "rfdetr" or not isinstance(instances, list)
            or not isinstance(garments, list) or len(instances) != len(garments)):
        raise ValueError("Expected one existing RF-DETR + EfficientNet batch sample")
    if index >= len(instances):
        raise ValueError(f"Sample has only {len(instances)} garments")
    item, garment = instances[index], garments[index]
    if (item.get("instance_index") != index or garment.get("instance_index") != index
            or item.get("bbox_xyxy") != garment["segmentation"]["bbox_xyxy"]
            or not item.get("mask_available")):
        raise ValueError("Model/instance mismatch or binary mask unavailable")
    masked = safe_batch_relative_path(directory, item["masked_crop"])
    safe_batch_relative_path(directory, item["binary_mask_crop"])
    crop = reconstruct_padded_mask_crop(masked, item["bbox_xyxy"],
                                        raw["image_width"], raw["image_height"])
    enet = garment["attributes"]["efficientnet"]
    if enet.get("status") != "PREDICTIONS_READY" or len(enet.get("predictions", [])) != 19:
        raise ValueError("Missing original EfficientNet predictions")
    return crop, item, enet["predictions"]


def load_model_offline(source: Path, checkpoint: Path, device: str, labels: int):
    """Reconstruct original architecture without editing Emirhan's training source."""
    source = resolve_local_dinov2_repository(source, Path("_unused"))
    import torch
    from torch import nn

    backbone = torch.hub.load(str(source), "dinov2_vits14",
                              source="local", pretrained=False)
    if backbone.embed_dim != 384:
        raise ValueError("Expected ViT-S/14 embed_dim=384")

    class OriginalArchitecture(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
            self.head = nn.Sequential(
                nn.LayerNorm(384), nn.Linear(384, 512), nn.GELU(),
                nn.Dropout(0.2), nn.Linear(512, labels))

        def forward(self, x):
            return self.head(self.backbone(x))

    model = OriginalArchitecture(backbone)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("crop_mode") != "mask_aware" or payload.get("num_attributes") != labels:
        raise ValueError("Unexpected EXP-003C checkpoint metadata")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--sample", default="015")
    parser.add_argument("--garment", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--dinov2-repo", type=Path, default=None,
                        help="Trusted local facebookresearch/dinov2 clone, no auto-download")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--expected-sha256",
                        default="5b51eacf903a0864318853e07e70bcf5eba8da2e2dc0991c38383a4275b9c2bf",
                        help="Checkpoint digest previously verified on the user's machine")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Reconstruct padded crop only; no torch import or model inference")
    args = parser.parse_args()

    batch = args.batch_dir.resolve()
    if not batch.is_dir():
        parser.error(f"Batch directory missing: {batch}")
    crop, detection, efficientnet = prepare_instance(batch, args.sample, args.garment)
    normalized = prepare_tensor_numpy(crop)
    print(f"Sample {args.sample} garment {args.garment}: {detection['class_name']}"
          f" ({detection['confidence']:.3f})")
    print(f"Mask-aware padded crop: {crop.width}x{crop.height} -> (3,224,224)")
    if args.prepare_only:
        print("PREPARE PASS — no model weights loaded.")
        return

    mapper = inspect_mapping(args.mapping.resolve())
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint missing: {args.checkpoint}")
    import torch
    details = inspect_checkpoint(args.checkpoint.resolve(), mapper["count"])
    if details["checkpoint_sha256"] != args.expected_sha256:
        raise ValueError("SHA256 differs from the user-verified DINOv2 checkpoint")
    source = resolve_local_dinov2_repository(args.dinov2_repo, Path(torch.hub.get_dir()))
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; try --device cpu")
    print("Trusted local DINOv2 source:", source, flush=True)
    print("Loading EXP-003C original ViT-S/14 architecture and all weights...", flush=True)
    model = load_model_offline(source, args.checkpoint.resolve(), device, mapper["count"])
    inp = torch.from_numpy(normalized).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(inp)
        if logits.shape != (1, mapper["count"]):
            raise ValueError("Unexpected DINOv2 output dimensions")
        scores = torch.sigmoid(logits)[0].float().cpu().tolist()
    predictions = postprocess_scores(scores, mapper)
    comparison = build_aligned_comparison(predictions, efficientnet)
    if len(comparison) != 16:
        raise ValueError(f"Expected 16 common Fashionpedia attribute IDs, got {len(comparison)}")

    payload = {
        "schema": "dinov2-exp003c-photo-smoke-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sample_id": args.sample, "garment_index": args.garment,
        "detection": detection,
        "preprocessing": {
            "crop_mode": "mask_aware", "padding_ratio": 0.05,
            "tensor_shape": [3, 224, 224], "resize": "PIL bicubic",
            "normalization": "ImageNet",
            "mask_limit": "Binary mask only saved inside RF-DETR bbox; outside black",
        },
        "dinov2": {
            "model": "dinov2_vits14, 384-512-30 MLP",
            "checkpoint_sha256": details["checkpoint_sha256"],
            "reported_validation_mAP": details["reported_mAP"],
            "threshold_status": "NOT_CALIBRATED",
            "predictions": predictions,
        },
        "efficientnet": {
            "source": "original saved 19-attribute analysis_efficientnet.json",
            "predictions": efficientnet,
        },
        "common_attributes": comparison,
        "warning": "One saved validation sample, not accuracy. Different label policies and crop contracts.",
    }
    root = batch / ("dinov2_smoke_" +
                    datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    root.mkdir(parents=False, exist_ok=False)
    crop_name = "mask_aware_padded.png"
    crop.save(root / crop_name)
    (root / "result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "comparison.html").write_text(
        render_smoke_html(payload, crop_name), encoding="utf-8")

    print("\n=== DINOv2 real photo smoke PASS ===")
    print("Device:", device)
    print("Attributes:", len(predictions), "shared with EfficientNet:", len(comparison))
    print("Top-8 DINOv2 raw sigmoid scores (NOT calibrated):")
    for row in sorted(predictions, key=lambda p: -p["score"])[:8]:
        print(f"  {row['attribute_name']}: {row['score']:.4f}")
    print("JSON:", root / "result.json")
    print("HTML:", root / "comparison.html")


if __name__ == "__main__":
    main()
