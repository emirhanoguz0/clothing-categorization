"""Invoke the unchanged EXP-017 three-model CLI in an isolated process.

RF-DETR -> EfficientNet19 -> DINOv2-30 and report rendering remain owned by
scripts/analyze_new_photo.py and its existing inference/dashboard adapters.
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def analysis_command(photo: Path, dinov2_source: Path, output_root: Path,
                     device: str, *, rfdetr_checkpoint: Path | None = None,
                     marica_dir: Path | None = None,
                     dinov2_checkpoint: Path | None = None,
                     rfdetr_sha256: str | None = None,
                     experimental_subtype_checkpoint: Path | None = None,
                     experimental_subtype_manifest: Path | None = None,
                     experimental_person_crops: bool = False,
                     experimental_t4_head: Path | None = None) -> list[str]:
    command = [
        sys.executable, "-u", str(ROOT / "scripts/analyze_new_photo.py"),
        "--image", str(photo), "--dinov2-repo", str(dinov2_source),
        "--output-root", str(output_root), "--device", device,
    ]
    for flag, path in (("--rfdetr-checkpoint", rfdetr_checkpoint),
                       ("--marica-dir", marica_dir),
                       ("--dinov2-checkpoint", dinov2_checkpoint)):
        if path is not None:
            command.extend((flag, str(path)))
    if rfdetr_sha256 is not None:
        command.extend(("--rfdetr-sha256", rfdetr_sha256))
    if experimental_subtype_checkpoint is not None:
        # E16 opt-in experimental subtype stage; absent by default.
        command.extend(("--experimental-subtype-checkpoint", str(experimental_subtype_checkpoint)))
    if experimental_subtype_manifest is not None:
        # C08 opt-in DINOv2 ensemble subtype stage; absent by default.
        command.extend(("--experimental-subtype-manifest", str(experimental_subtype_manifest)))
    if experimental_t4_head is not None:
        # TBT2 T4 opt-in experimental decoder-embedding subtype head; absent by default.
        command.extend(("--experimental-t4-head", str(experimental_t4_head)))
    if experimental_person_crops:
        # PHOTO-STABLE #110: optional person-focused detection on multi-person photos.
        command.append('--experimental-person-crops')
    return command
