"""DINOv2 handoff inspection. No inference until original training code is present."""
from __future__ import annotations

from pathlib import Path
from .common_types import ModelReadiness


def inspect_dinov2(root: Path, checkpoint: Path | None = None) -> ModelReadiness:
    ckpt = checkpoint or root / 'outputs/dinov2_attributes/mask_finetuned/best_dinov2_model.pt'
    required = {
        'best_dinov2_model.pt': ckpt,
        'attribute_mapping.json': root / 'configs/attribute_mapping.json',
        'src/data/attribute_dataset.py': root / 'src/data/attribute_dataset.py',
        'src/data/attribute_mapping.py': root / 'src/data/attribute_mapping.py',
    }
    found = [label for label, path in required.items() if path.is_file()]
    missing = [label for label, path in required.items() if not path.is_file()]
    return ModelReadiness(
        model='dinov2_vits14',
        status='MODEL_NOT_CONNECTED',
        available_files=found,
        missing_files=missing,
        note=('Files have not been loaded or validated against the original training contract; '
              '30-attribute checkpoint, crop preprocessing, and missing-label semantics require review.'),
    )
