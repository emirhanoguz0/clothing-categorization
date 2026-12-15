"""Export original-resolution garment crops from detector boxes and masks.

Bounding boxes use original image pixel coordinates with exclusive x2/y2.
Classification adapters must apply their own resizing and normalization.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def write_png(path: Path, pixels: np.ndarray) -> None:
    """Write a new PNG with Unicode filename support on Windows."""
    ok, encoded = cv2.imencode('.png', pixels)
    if not ok:
        raise OSError(f'Could not encode PNG: {path}')
    with path.open('xb') as stream:
        stream.write(encoded.tobytes())


def export_instance_crops(
    image_bgr: np.ndarray,
    bbox_xyxy: list[int],
    full_mask: np.ndarray | None,
    output_dir: Path,
    instance_index: int,
) -> dict:
    """Save bbox crop and (when available) a black-background crop and binary mask."""
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
        raise ValueError("image_bgr must be uint8 HxWx3")
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in bbox_xyxy)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Empty or out-of-image bbox")
    if instance_index < 0:
        raise ValueError("Invalid instance index")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError("Output folder is a file")

    region = image_bgr[y1:y2, x1:x2]
    valid_mask = full_mask is not None
    if valid_mask:
        full_mask = np.asarray(full_mask)
        if full_mask.shape != (height, width):
            raise ValueError("Segmentation mask dimensions differ from source image")
        mask_crop = full_mask[y1:y2, x1:x2].astype(bool)
        valid_mask = bool(mask_crop.any())

    stem = f"instance_{instance_index:03d}"
    bbox_name = f"{stem}_bbox.png"
    masked_name = f"{stem}_masked.png"
    mask_name = f"{stem}_mask.png"
    filenames = [bbox_name] + ([masked_name, mask_name] if valid_mask else [])
    if any((output_dir / filename).exists() for filename in filenames):
        raise FileExistsError("Instance crop already exists; refusing to overwrite")

    output_dir.mkdir(parents=True, exist_ok=True)
    bbox_path = output_dir / bbox_name
    write_png(bbox_path, region)

    result = {
        "bbox_crop": f"instances/{bbox_name}",
        "masked_crop": None,
        "binary_mask_crop": None,
        "mask_available": valid_mask,
        "crop_width": x2 - x1,
        "crop_height": y2 - y1,
    }
    if valid_mask:
        masked = region.copy()
        masked[~mask_crop] = 0
        masked_path = output_dir / masked_name
        mask_path = output_dir / mask_name
        write_png(masked_path, masked)
        write_png(mask_path, mask_crop.astype(np.uint8) * 255)
        result["masked_crop"] = f"instances/{masked_name}"
        result["binary_mask_crop"] = f"instances/{mask_name}"
    return result
