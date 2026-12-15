"""PHOTO-STABLE #110 (EXPERIMENTAL, opt-in): person boxes for person-focused RF-DETR crops.

Runs an EXISTING local COCO person detector (default: repo-root ``yolo26s-seg.pt``; never
downloaded) in the ultralytics venv and writes a small JSON that
``photo_segment.py --person-boxes`` consumes:

  .\\.venv\\Scripts\\python.exe scripts\\photo_person_boxes.py --image photo.jpg --out boxes.json

No garment model, no training, nothing leaves the machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SCHEMA = "photo-person-boxes-v1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "yolo26s-seg.pt"


def load_person_boxes(path: Path, width: int, height: int) -> list[list[float]]:
    """Validated ``[[x0, y0, x1, y1, score], ...]`` from a person-boxes JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise ValueError(f"person boxes must use schema {SCHEMA}")
    if data.get("image_size") != [width, height]:
        raise ValueError("person boxes were computed for a different image size")
    boxes = []
    for box in data.get("boxes", []):
        if len(box) != 5 or not all(isinstance(v, (int, float)) for v in box):
            raise ValueError("each person box must be [x0, y0, x1, y1, score]")
        x0, y0, x1, y1, score = (float(v) for v in box)
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height and 0 <= score <= 1):
            raise ValueError("person box outside the image or invalid score")
        boxes.append([x0, y0, x1, y1, score])
    return boxes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--confidence", type=float, default=0.35)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if not a.weights.is_file():
        p.error(f"Local COCO person detector not found (never downloaded): {a.weights}")
    if a.out.exists():
        p.error(f"Output exists (not overwritten): {a.out}")
    from PIL import Image, ImageOps
    import numpy as np
    from ultralytics import YOLO
    model = YOLO(str(a.weights))
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    if names.get(0) != "person":
        p.error("person detector must be a COCO model (class 0 = person)")
    image = ImageOps.exif_transpose(Image.open(a.image)).convert("RGB")
    w, h = image.size
    bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
    r = model.predict(bgr, imgsz=640, conf=a.confidence, classes=[0], device=a.device, verbose=False)[0]
    boxes = [] if r.boxes is None else [
        [round(min(max(float(b[0]), 0), w), 1), round(min(max(float(b[1]), 0), h), 1),
         round(min(max(float(b[2]), 0), w), 1), round(min(max(float(b[3]), 0), h), 1), round(float(s), 3)]
        for b, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
    digest = hashlib.sha256(a.weights.read_bytes()).hexdigest()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"schema": SCHEMA, "image_size": [w, h], "detector_sha256": digest,
                                 "confidence": a.confidence, "boxes": boxes}) + "\n", encoding="utf-8")
    print(f"Persons: {len(boxes)}")


if __name__ == "__main__":
    main()
