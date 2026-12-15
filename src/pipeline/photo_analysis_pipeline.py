"""Offline merger for photo_segment outputs. No weights loaded, no detector rerun."""
from __future__ import annotations

import json
import re
from pathlib import Path

from src.inference.common_types import ContractError
from src.inference.dinov2_adapter import inspect_dinov2
from src.inference.efficientnet_adapter import inspect_efficientnet
from src.inference.result_formatter import format_analysis, render_analysis_html


def prepare_analysis(results_dir: Path, project_root: Path,
                     emirhan_checkpoint: Path | None = None,
                     marica_dir: Path | None = None) -> dict:
    directory = results_dir.resolve()
    report_file = directory / 'predictions.json'
    if not report_file.is_file():
        raise FileNotFoundError(f'Missing detector report: {report_file}')
    with report_file.open('r', encoding='utf-8') as handle:
        raw = json.load(handle)
    dinov2 = inspect_dinov2(project_root, emirhan_checkpoint)
    efficientnet = inspect_efficientnet(project_root, marica_dir)
    return format_analysis(raw, directory, dinov2, efficientnet)


def save_analysis(results_dir: Path, report: dict, stem: str = 'analysis') -> Path:
    if not re.fullmatch(r'[A-Za-z0-9_-]+', stem):
        raise ValueError('Unsafe report stem')
    target = results_dir / (stem + '.json')
    if target.exists():
        raise FileExistsError(f'Analysis already exists, refusing overwrite: {target}')
    preview = results_dir / (stem + '.html')
    if preview.exists():
        raise FileExistsError(f'HTML preview already exists: {preview}')
    # 'x' is atomic creation: no overwriting an existing report.
    page = render_analysis_html(report)
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    with preview.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(page)
    return target
