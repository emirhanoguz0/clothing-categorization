"""Training-free inference-geometry helpers for real-photo garment segmentation.

PHOTO-STABLE #110 diagnostics showed that RF-DETR's default square resize squashes
wide multi-person photos (e.g. 900x500 -> 384x384 shrinks people 2.3x horizontally
but only 1.3x vertically). These helpers keep the trained checkpoint unchanged and
only choose how pixels are presented to it and how overlapping outputs are merged.
"""
from __future__ import annotations

import math

import numpy as np

RFDETR_SHAPE_MULTIPLE = 24  # RF-DETR-Seg Small: patch_size 12 x num_windows 2


def aspect_shape(width: int, height: int, short_side: int = 384,
                 multiple: int = RFDETR_SHAPE_MULTIPLE, max_ratio: float = 3.0) -> tuple[int, int]:
    """(height, width) for RF-DETR ``predict(shape=...)`` preserving aspect ratio.

    Both sides are multiples of ``multiple``; the long side is capped at
    ``max_ratio * short_side`` so panoramas cannot explode memory.
    """
    if width <= 0 or height <= 0:
        raise ValueError("image size must be positive")
    if short_side <= 0 or short_side % multiple:
        raise ValueError(f"short_side must be a positive multiple of {multiple}")
    ratio = min(max(width, height) / min(width, height), max_ratio)
    long_side = max(multiple, int(round(short_side * ratio / multiple)) * multiple)
    return (short_side, long_side) if width >= height else (long_side, short_side)


def square_tile_windows(width: int, height: int, overlap: float = 0.25,
                        min_ratio: float = 1.25) -> list[tuple[int, int, int, int]]:
    """Square windows (side = short image side) sliding along the long axis.

    Returns ``[(0, 0, width, height)]`` when the image is already near-square.
    Windows are evenly spaced, cover the full image and overlap by >= ``overlap``.
    """
    if width <= 0 or height <= 0:
        raise ValueError("image size must be positive")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    side, long_side = min(width, height), max(width, height)
    if long_side / side < min_ratio:
        return [(0, 0, width, height)]
    count = math.ceil((long_side - side) / (side * (1 - overlap))) + 1
    starts = [round(i * (long_side - side) / (count - 1)) for i in range(count)]
    if width >= height:
        return [(s, 0, s + side, height) for s in starts]
    return [(0, s, width, s + side) for s in starts]


def _mask_overlap(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    inter = np.logical_and(a, b).sum()
    if not inter:
        return 0.0, 0.0
    union = np.logical_or(a, b).sum()
    smaller = min(a.sum(), b.sum())
    return float(inter / union), float(inter / smaller) if smaller else 0.0


def mask_nms(rows: list[dict], iou: float = 0.5, containment: float = 0.8) -> list[dict]:
    """Class-agnostic greedy mask NMS for merging full-frame and tile predictions.

    A lower-score row is dropped if its mask IoU with a kept row is >= ``iou``,
    or if it is the same class and >= ``containment`` of the smaller mask lies
    inside the kept one (tile-border fragments of the same garment).
    Rows need ``mask`` (bool HxW), ``confidence`` and ``class_id``.
    """
    kept: list[dict] = []
    for row in sorted(rows, key=lambda r: r["confidence"], reverse=True):
        if not np.asarray(row["mask"]).any():
            continue
        drop = False
        for other in kept:
            m_iou, m_cont = _mask_overlap(row["mask"], other["mask"])
            if m_iou >= iou or (row["class_id"] == other["class_id"] and m_cont >= containment):
                drop = True
                break
        if not drop:
            kept.append(row)
    return kept


# --------------------------------------------------------------------------
# PHOTO-STABLE #110 follow-up (experimental, opt-in): person-focused crops,
# multi-scale windows and fragment-aware mask merging. Pure helpers only.
# --------------------------------------------------------------------------
def person_crop_windows(person_boxes, width: int, height: int, margin: float = 0.12,
                        max_aspect: float = 2.0, min_height_frac: float = 0.15,
                        max_frame_iou: float = 0.8) -> list[tuple[int, int, int, int]]:
    """Integer crop windows around detected people.

    Each box ``(x0, y0, x1, y1[, score])`` is expanded by ``margin`` of its size,
    widened/heightened so the long/short ratio is at most ``max_aspect`` (the
    model stretches every input to a square), and clipped to the image. Tiny
    people (height < ``min_height_frac`` of the image) and crops that are almost
    the whole frame (IoU with the frame >= ``max_frame_iou``) are skipped, since
    the full-frame pass already covers those.
    """
    if width <= 0 or height <= 0:
        raise ValueError("image size must be positive")
    if margin < 0 or max_aspect < 1:
        raise ValueError("margin must be >= 0 and max_aspect >= 1")
    frame = width * height
    out: list[tuple[int, int, int, int]] = []
    for box in person_boxes:
        x0, y0, x1, y1 = (float(v) for v in box[:4])
        bw, bh = x1 - x0, y1 - y0
        if bw <= 1 or bh <= 1 or bh < min_height_frac * height:
            continue
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        cw, ch = bw * (1 + 2 * margin), bh * (1 + 2 * margin)
        cw, ch = max(cw, ch / max_aspect), max(ch, cw / max_aspect)
        cw, ch = min(cw, width), min(ch, height)
        nx0 = int(round(min(max(cx - cw / 2, 0), width - cw)))
        ny0 = int(round(min(max(cy - ch / 2, 0), height - ch)))
        win = (nx0, ny0, min(width, nx0 + int(round(cw))), min(height, ny0 + int(round(ch))))
        if (win[2] - win[0]) * (win[3] - win[1]) / frame >= max_frame_iou or win in out:
            continue
        out.append(win)
    return out


def multiscale_windows(width: int, height: int, scale: float = 0.6,
                       overlap: float = 0.25) -> list[tuple[int, int, int, int]]:
    """Square zoom windows (side = ``scale`` x short side) on a 2-D grid with overlap."""
    if width <= 0 or height <= 0:
        raise ValueError("image size must be positive")
    if not 0 < scale < 1 or not 0 <= overlap < 1:
        raise ValueError("scale must be in (0, 1) and overlap in [0, 1)")
    side = max(1, int(round(min(width, height) * scale)))

    def starts(length: int) -> list[int]:
        if length <= side:
            return [0]
        count = math.ceil((length - side) / (side * (1 - overlap))) + 1
        return [round(i * (length - side) / (count - 1)) for i in range(count)]

    return [(x, y, x + side, y + side) for y in starts(height) for x in starts(width)]


def fused_mask_nms(rows: list[dict], iou: float = 0.5, containment: float = 0.8,
                   mode: str = "vote") -> list[dict]:
    """``mask_nms`` that also repairs fragmented masks of the kept instance.

    Suppression decisions are identical to :func:`mask_nms` (same kept rows, same
    scores and classes). Only the kept mask changes: same-class rows suppressed by
    a kept row form its cluster, and

    * ``mode="union"``: kept mask = union of the cluster;
    * ``mode="vote"``: a pixel is kept when at least half of the cluster members
      cover it (for a 2-member cluster this is the union; for larger clusters a
      majority, which removes one-off bleeding from a single view).

    Different-class suppressed rows never change the kept mask.
    """
    if mode not in ("union", "vote"):
        raise ValueError("mode must be 'union' or 'vote'")
    kept: list[dict] = []
    members: list[list[np.ndarray]] = []
    for row in sorted(rows, key=lambda r: r["confidence"], reverse=True):
        mask = np.asarray(row["mask"], dtype=bool)
        if not mask.any():
            continue
        target = None
        for k, other in enumerate(kept):
            m_iou, m_cont = _mask_overlap(mask, members[k][0])
            if m_iou >= iou or (row["class_id"] == other["class_id"] and m_cont >= containment):
                target = k
                break
        if target is None:
            kept.append(dict(row))
            members.append([mask])
        elif row["class_id"] == kept[target]["class_id"]:
            members[target].append(mask)
    for row, group in zip(kept, members):
        if len(group) == 1:
            row["mask"] = group[0]
            continue
        stack = np.stack(group)
        fused = stack.any(0) if mode == "union" else stack.sum(0) * 2 >= len(group)
        ys, xs = np.nonzero(fused)
        row["mask"] = fused
        row["bbox"] = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
        row["fused_members"] = len(group)
    return kept


def mask_fragments(mask: np.ndarray, min_fraction: float = 0.02) -> int:
    """Number of 4-connected components holding >= ``min_fraction`` of the mask."""
    mask = np.asarray(mask, dtype=bool)
    total = int(mask.sum())
    if not total:
        return 0
    try:
        import cv2
        n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
        sizes = np.bincount(labels.ravel())[1:]
    except ImportError:  # pragma: no cover - cv2 is present in both project venvs
        from scipy import ndimage
        labels, n = ndimage.label(mask)
        sizes = np.bincount(labels.ravel())[1:]
    return int((sizes >= max(1, min_fraction * total)).sum())


def touches_interior_edge(bbox, window, width: int, height: int, tol: float = 3.0) -> bool:
    """True when ``bbox`` (full-image xyxy) touches a side of ``window`` that is not an image border.

    Garments cut by a crop boundary come back as thin partial masks; on the E18
    sample this rule cut person-crop false positives 88 -> 54 while correct matches rose 309 -> 311.
    """
    x0, y0, x1, y1 = window
    return ((x0 > 0 and bbox[0] - x0 <= tol) or (y0 > 0 and bbox[1] - y0 <= tol)
            or (x1 < width and x1 - bbox[2] <= tol) or (y1 < height and y1 - bbox[3] <= tol))


def person_view_windows(person_boxes, width: int, height: int, min_people: int = 2,
                        min_height_frac: float = 0.15) -> list[tuple[int, int, int, int]]:
    """Person crop windows only for multi-person photos (>= ``min_people`` sizeable people)."""
    tall = [b for b in person_boxes if float(b[3]) - float(b[1]) >= min_height_frac * height]
    if len(tall) < min_people:
        return []
    return person_crop_windows(tall, width, height, min_height_frac=min_height_frac)
