"""EXP-012: offline-safe RF-DETR mask crop -> DINOv2 ViT-S/14 smoke-test helpers.

The trained FashionpediaAttributeDataset (is_train=False) used:
- 5% padding on original bbox x,y,w,h with int() truncation and clamping;
- original image with all pixels outside the garment segmentation set to black;
- PIL bicubic 224x224 and ImageNet channel normalization.

Exported RF-DETR masks are only saved INSIDE the detector bbox. We preserve
those exact garment pixels and pad black outside the bbox. This is necessarily
an approximation where the detector mask extends beyond its bbox.
"""
from __future__ import annotations

from html import escape
import math
from pathlib import Path

import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def padded_box(box: list[int], width: int, height: int, padding_ratio: float = 0.05) -> tuple[int, int, int, int]:
    if (type(width) is not int or type(height) is not int or width < 1 or height < 1
            or len(box) != 4 or any(type(v) is not int for v in box)):
        raise ValueError("Invalid dimensions / xyxy integer box")
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Invalid or out of bounds bbox")
    if not math.isfinite(padding_ratio) or not 0 <= padding_ratio < .5:
        raise ValueError("Invalid padding_ratio")
    pad_x, pad_y = (x2 - x1) * padding_ratio, (y2 - y1) * padding_ratio
    # Match original training int() truncation, NOT Python round() / ceil().
    return (max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y)),
            min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y)))


def reconstruct_padded_mask_crop(masked_bbox_path: Path, box: list[int],
                                 width: int, height: int) -> Image.Image:
    """Copy stored masked detector bbox into original-resolution black padded canvas."""
    if not masked_bbox_path.is_file():
        raise FileNotFoundError(f"Missing masked detector crop: {masked_bbox_path}")
    x1, y1, x2, y2 = box
    padded_x1, padded_y1, padded_x2, padded_y2 = padded_box(box, width, height)
    with Image.open(masked_bbox_path) as image:
        masked = image.convert("RGB")
    if masked.size != (x2 - x1, y2 - y1):
        raise ValueError("Saved masked bbox dimensions do not match detector prediction")
    output = Image.new("RGB", (padded_x2 - padded_x1, padded_y2 - padded_y1), (0, 0, 0))
    output.paste(masked, (x1 - padded_x1, y1 - padded_y1))
    return output


def prepare_tensor_numpy(image: Image.Image) -> np.ndarray:
    """Matches the PIL bicubic + torchvision ToTensor + Normalize eval recipe."""
    resized = image.convert("RGB").resize((224, 224), resample=Image.Resampling.BICUBIC)
    array = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    normalized = (array - MEAN) / STD
    if normalized.shape != (3, 224, 224) or not np.isfinite(normalized).all():
        raise ValueError("Invalid normalized tensor")
    return np.ascontiguousarray(normalized, dtype=np.float32)


def resolve_local_dinov2_repository(explicit: Path | None, hub_cache: Path) -> Path:
    """Strict offline mode: never resolve a remote GitHub alias or run an auto-download."""
    from src.local_app.errors import LocalFailure, validate_local_source

    candidates = ([explicit] if explicit is not None else [
        hub_cache / "facebookresearch_dinov2_main",
        hub_cache / "facebookresearch_dinov2_master",
    ])
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            # Check the original path before resolve() hides links/junctions.
            # Share the launcher policy with direct CLI/model callers.
            return validate_local_source(candidate)
        except LocalFailure:
            continue
    raise FileNotFoundError(
        "Local DINOv2 source not found. Supply --dinov2-repo with a trusted local "
        "clone containing hubconf.py and dinov2/, or clone the official "
        "facebookresearch/dinov2 repo to external/dinov2. "
        "Automatic torch.hub network download is deliberately disabled."
    )


def safe_batch_relative_path(sample_dir: Path, relative: object) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
        raise ValueError("Unsafe relative crop path")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Unsafe relative crop path")
    candidate = (sample_dir / path).resolve()
    if not candidate.is_relative_to(sample_dir.resolve()):
        raise ValueError("Crop path escapes sample directory")
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def postprocess_scores(scores: list[float], mapper: dict) -> list[dict]:
    if len(scores) != mapper["count"]:
        raise ValueError("Incorrect number of model outputs")
    result = []
    for idx, v in enumerate(scores):
        if not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError("Sigmoid outputs must be finite values in [0,1]")
        aid = next(a for a, j in mapper["id_to_idx"].items() if j == idx)
        result.append({"attribute_id": aid, "attribute_name": mapper["names"][idx],
                       "score": float(v)})
    return result


def build_aligned_comparison(dinov2: list[dict], efficientnet: list[dict]) -> list[dict]:
    """Preserve uncalibrated DINO scores; align solely by Fashionpedia attribute ID."""
    e_by_id = {r["attribute_id"]: r for r in efficientnet}
    if len(e_by_id) != len(efficientnet):
        raise ValueError("Duplicate EfficientNet attribute IDs")
    aligned = []
    for d in dinov2:
        other = e_by_id.get(d["attribute_id"])
        if other is not None:
            aligned.append({
                "attribute_id": d["attribute_id"],
                "name": d["attribute_name"],
                "dinov2_score": d["score"],
                "efficientnet_score": other["score"],
                "efficientnet_threshold": other["threshold"],
                "efficientnet_above_threshold": other["above_threshold"],
            })
    return aligned


def render_smoke_html(payload: dict, crop_filename: str) -> str:
    def e(x: object) -> str:
        return escape(str(x), quote=True)

    raw = sorted(payload["dinov2"]["predictions"], key=lambda r: -r["score"])
    items = "".join(f"<li>{e(r['attribute_name'])} (ID {r['attribute_id']}): "
                    f"{r['score']:.3f}</li>" for r in raw[:15])
    trs = "".join(
        "<tr><td>" + e(r["name"]) + "</td><td>"
        + f'{r["dinov2_score"]:.3f}' + "</td><td>"
        + f'{r["efficientnet_score"]:.3f}' + "</td><td>"
        + f'{r["efficientnet_threshold"]:.3f}' + "</td></tr>"
        for r in payload["common_attributes"]
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>EXP-012 DINOv2 smoke</title>'
        '<style>body{font:15px system-ui;max-width:900px;margin:25px auto;padding:15px;'
        'color:#e5e7eb;background:#111827}section{background:#1f2937;padding:18px;'
        'border-radius:12px;margin:12px 0}img{max-width:280px;display:block}'
        'table{border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #374151;'
        'text-align:left}</style></head><body>'
        "<h1>EXP-012: RF-DETR → DINOv2 ViT-S/14</h1><p>Sample " + e(payload["sample_id"])
        + " / garment " + e(payload["garment_index"]) + "</p>"
        "<p>Smoke inference only: no DINOv2 threshold calibration, "
        "no new ground truth accuracy or model ranking. "
        "EfficientNet and DINOv2 have different training label policies/crops.</p>"
        '<section><img src="' + e(crop_filename) + '" alt="Mask-aware DINOv2 crop">'
        "<h2>DINOv2 top-15 raw sigmoid scores (NOT calibrated)</h2><ol>" + items
        + "</ol></section><section><h2>Shared Fashionpedia IDs: "
        + str(len(payload["common_attributes"])) + "</h2><p>Only ID alignment; "
        "scores must not be compared as if calibrated across models.</p>"
        "<table><tr><th>Attribute</th><th>DINO raw</th><th>EfficientNet raw</th>"
        "<th>EfficientNet calibrated threshold</th></tr>" + trs
        + "</table></section></body></html>"
    )
