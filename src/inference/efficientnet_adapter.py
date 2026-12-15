"""EfficientNet handoff inspection. Never guesses attribute thresholds or label IDs."""
from __future__ import annotations

from pathlib import Path
from .common_types import ModelReadiness


def inspect_efficientnet(root: Path, handoff_dir: Path | None = None) -> ModelReadiness:
    directory = handoff_dir or root / 'outputs/model_handoff/marica'
    required = {
        'best.pt': directory / 'best.pt',
        'thresholds.json': directory / 'thresholds.json',
        'metadata.json': directory / 'metadata.json',
    }
    available = [label for label, path in required.items() if path.is_file()]
    missing = [label for label, path in required.items() if not path.is_file()]
    # Drive may show calibration_config without a visible extension.
    calibration_files = [directory / 'calibration_config.json', directory / 'calibration_config']
    if any(path.is_file() for path in calibration_files):
        available.append('calibration_config')
    else:
        missing.append('calibration_config (verify exact filename)')
    return ModelReadiness(
        model='efficientnet_b0',
        status='MODEL_NOT_CONNECTED',
        available_files=available,
        missing_files=missing,
        note=('Weak-label BCE checkpoint (19 attributes): do not score until checkpoint, '
              'weak-label contract, threshold checksums and crop normalization are validated. '
              'Screenshot filenames alone do not verify content.'),
    )
