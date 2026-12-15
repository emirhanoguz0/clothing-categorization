r"""Read-only audit of Emirhan DINOv2 handoff.

Does not import DINOv2 or download code/weights, never calls torch.hub.
  python scripts/check_dinov2_handoff.py
  python scripts/check_dinov2_handoff.py --inspect-weights

The optional weight inspection uses torch.load(weights_only=True) and loads only
locally supplied trusted model files. It does not invoke model inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_COUNT = 30
SOURCE_FILES = (
    "src/data/__init__.py",
    "src/data/attribute_dataset.py",
    "src/data/attribute_mapping.py",
    "src/models/dinov2_attribute.py",
    "predict_dinov2.py",
)
DEFAULT_WEIGHTS = ROOT / "outputs/dinov2_attributes/mask_finetuned/best_dinov2_model.pt"
DEFAULT_MAPPING = ROOT / "configs/attribute_mapping.json"


def inspect_mapping(mapping_path: Path) -> dict:
    raw = json.loads(mapping_path.read_text(encoding="utf-8"))
    if raw.get("num_attributes") != EXPECTED_COUNT:
        raise ValueError("Expected exactly 30 DINOv2 attributes")
    forward, backward = raw.get("id_to_idx"), raw.get("idx_to_name")
    if not isinstance(forward, dict) or not isinstance(backward, dict):
        raise ValueError("Mapping requires id_to_idx and idx_to_name dictionaries")
    if len(forward) != EXPECTED_COUNT or len(backward) != EXPECTED_COUNT:
        raise ValueError("Unexpected length of DINOv2 mapping dictionaries")
    ids = {}
    for raw_id, index in forward.items():
        try:
            attribute_id = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("Non-numeric attribute ID") from exc
        if str(attribute_id) != raw_id or type(index) is not int:
            raise ValueError("Noncanonical ID or noninteger mapping index")
        ids[attribute_id] = index
    if sorted(ids.values()) != list(range(EXPECTED_COUNT)):
        raise ValueError("DINOv2 mapping indices must be contiguous 0..29")
    for index in range(EXPECTED_COUNT):
        val = backward.get(str(index))
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Missing attribute name at index {index}")
    return {"count": EXPECTED_COUNT, "id_to_idx": ids,
            "names": [backward[str(i)] for i in range(EXPECTED_COUNT)]}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def inspect_checkpoint(checkpoint_path: Path, num_attributes: int) -> dict:
    """Never call torch.hub; inspect trained checkpoint metadata with weights-only load."""
    import torch

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint is not a dict")
    if payload.get("crop_mode") != "mask_aware":
        raise ValueError("Expected original mask-aware fine-tuned checkpoint")
    if payload.get("num_attributes") != num_attributes:
        raise ValueError("DINOv2 checkpoint output dimension mismatch")
    state = payload.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("No model_state_dict")
    final = state.get("head.4.weight")
    if not isinstance(final, torch.Tensor) or final.ndim != 2 or final.shape[0] != num_attributes:
        raise ValueError("Final layer does not have the 30-attribute output shape")
    if not any(key.startswith("backbone.") for key in state):
        raise ValueError("Backbone weights absent; source architecture cannot be reconstructed")
    return {
        "crop_mode": payload["crop_mode"],
        "num_attributes": num_attributes,
        "best_epoch": payload.get("epoch"),
        "reported_mAP": payload.get("mAP"),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "state_dict_parameter_count": len(state),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--inspect-weights", action="store_true",
                        help="Explicitly inspect checkpoint via torch.load(weights_only=True)")
    args = parser.parse_args()
    missing = [p for p in SOURCE_FILES if not (ROOT / p).is_file()]
    if missing:
        parser.error("DINOv2 source files not found: " + ", ".join(missing))
    if not args.mapping.is_file():
        parser.error(f"Mapping not found: {args.mapping}")
    mapping = inspect_mapping(args.mapping)
    print("DINOv2 original source modules: PRESENT")
    print("DINOv2 mapping: PASS, count:", mapping["count"])
    print("Expected trained model: mask-aware / 5% padded GT crops / ViT-S/14 / 30 labels")
    print("NOTE: Saved predictions from the older predict_dinov2.py use its default bbox "
          "checkpoint and are NOT the EXP-003C mask fine-tuned inference protocol.")
    if not args.checkpoint.is_file():
        print("DINOv2 checkpoint: MISSING — request mask_finetuned/best_dinov2_model.pt from Emirhan.")
        return
    print("DINOv2 checkpoint: PRESENT")
    print("Checkpoint SHA256:", sha256_file(args.checkpoint))
    if args.inspect_weights:
        inspected = inspect_checkpoint(args.checkpoint, mapping["count"])
        print("Weight contract: PASS")
        print("Checkpoint details:", json.dumps(inspected, ensure_ascii=False, indent=2))
    else:
        print("Checkpoint metadata not inspected; run with --inspect-weights only for a trusted local file.")
    print("NOTE: No inference, no torch.hub downloads, no head calibration checks performed.")


if __name__ == "__main__":
    main()
