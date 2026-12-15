"""Validate detector results and construct explicit, non-fabricated attribute slots."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .common_types import ContractError, ModelReadiness


EXPECTED_CLASSES = (
    'shirt, blouse', 'top, t-shirt, sweatshirt', 'jacket', 'pants',
    'shorts', 'skirt', 'coat', 'dress',
)


def _crop_path(results_dir: Path, value: object, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f'{field} must be a nonempty relative path or null')
    path = Path(value)
    if path.is_absolute() or '\\' in value or ':' in value or '..' in path.parts:
        raise ContractError(f'Unsafe {field} path: {value}')
    # Refuse any reference outside the run directory, including symlink escapes.
    base = results_dir.resolve()
    candidate = (base / path).resolve()
    if not candidate.is_relative_to(base):
        raise ContractError(f'{field} escapes results directory')
    if not candidate.is_file():
        raise ContractError(f'Missing {field}: {candidate}')
    return path.as_posix()


def format_analysis(raw: dict[str, Any], results_dir: Path,
                    dinov2: ModelReadiness, efficientnet: ModelReadiness) -> dict[str, Any]:
    if not isinstance(raw, dict) or raw.get('backend') not in ('yolo', 'rfdetr'):
        raise ContractError('Input is not a YOLO/RF-DETR photo_segment report')
    if raw.get('attribute_inference') != 'NOT_IMPLEMENTED':
        raise ContractError('Expected segmentation-only input; will not overwrite existing attribute results')
    width, height = raw.get('image_width'), raw.get('image_height')
    if type(width) is not int or type(height) is not int or width < 1 or height < 1:
        raise ContractError('Invalid source dimensions')
    detections = raw.get('detections')
    if not isinstance(detections, list):
        raise ContractError('detections must be an array')

    garments = []
    for index, detection in enumerate(detections):
        if not isinstance(detection, dict):
            raise ContractError(f'detection {index} is not a JSON object')
        cid = detection.get('class_id')
        if type(cid) is not int or not 0 <= cid < 8:
            raise ContractError(f'Invalid class_id in detection {index}')
        if detection.get('class_name') != EXPECTED_CLASSES[cid]:
            raise ContractError(f'Class mapping mismatch in detection {index}')
        if detection.get('instance_index') != index:
            raise ContractError(f'Non-contiguous instance index at {index}')
        box = detection.get('bbox_xyxy')
        if (not isinstance(box, list) or len(box) != 4
                or any(type(v) is not int for v in box)
                or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)):
            raise ContractError(f'Invalid bbox at index {index}')
        score = detection.get('confidence')
        if not isinstance(score, (int, float)) or not 0 <= score <= 1:
            raise ContractError(f'Invalid confidence at index {index}')
        bbox_crop = _crop_path(results_dir, detection.get('bbox_crop'), 'bbox_crop')
        if bbox_crop is None:
            raise ContractError('New crop-export photo_segment output required; bbox_crop missing')
        masked = _crop_path(results_dir, detection.get('masked_crop'), 'masked_crop')
        mask = _crop_path(results_dir, detection.get('binary_mask_crop'), 'binary_mask_crop')
        if (masked is None) != (mask is None):
            raise ContractError('masked crop and binary mask must appear together')
        if detection.get('mask_available') != (masked is not None):
            raise ContractError(f'mask availability mismatch at index {index}')
        garments.append({
            'instance_index': index,
            'segmentation': {
                'class_id': cid,
                'class_name': EXPECTED_CLASSES[cid],
                'confidence': float(score),
                'bbox_xyxy': box,
                'mask_area_pixels': detection.get('mask_area_pixels'),
            },
            'crops': {'bbox': bbox_crop, 'masked': masked, 'binary_mask': mask},
            'attributes': {
                'dinov2': {'status': dinov2.status, 'predictions': []},
                'efficientnet': {'status': efficientnet.status, 'predictions': []},
            },
        })
    return {
        'schema_version': 'photo-analysis-v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_segmenter': raw['backend'],
        'source_image': raw.get('source_image'),
        'run_dir': str(results_dir.resolve()),
        'garment_count': len(garments),
        'models': {'dinov2': dinov2.as_json(), 'efficientnet': efficientnet.as_json()},
        'garments': garments,
        'accuracy_notice': 'Attributes not inferred. Do not interpret empty predictions as negative labels.',
    }


def render_analysis_html(report: dict[str, Any]) -> str:
    """Local static preview of detector data and *actual* per-model predictions."""
    from html import escape

    def e(value: object) -> str:
        return escape(str(value), quote=True)

    cards = []
    for item in report['garments']:
        seg = item['segmentation']
        masked = item['crops']['masked'] or item['crops']['bbox']
        attribute_html = []
        for model_key, label in (('dinov2', 'DINOv2'), ('efficientnet', 'EfficientNet')):
            entry = item['attributes'][model_key]
            if entry.get('status') != 'PREDICTIONS_READY':
                attribute_html.append(f'<p><strong>{label}:</strong> Not connected — no attribute prediction</p>')
                continue
            rows = entry.get('predictions', [])
            # Threshold passes are only model decisions; absence is not a known negative.
            selected = [r for r in rows if r.get('above_threshold')]
            selected.sort(key=lambda r: r['score'], reverse=True)
            if selected:
                li = ''.join(
                    f'<li>{e(r["attribute_name"])}: {float(r["score"]):.1%} '
                    f'(threshold {float(r["threshold"]):.0%})</li>'
                    for r in selected
                )
                attribute_html.append(
                    f'<p><strong>{label}:</strong> {len(selected)}/{len(rows)} above calibrated thresholds</p>'
                    f'<ul>{li}</ul>'
                )
            else:
                attribute_html.append(f'<p><strong>{label}:</strong> No attribute above calibrated threshold '
                                      '(not proof of attribute absence).</p>')
        cards.append(f'''<article>
  <img src="{e(masked)}" alt="Clothing crop {int(item['instance_index'])}">
  <section>
    <h2>#{int(item['instance_index']) + 1}: {e(seg['class_name'])}</h2>
    <p>Segmentation confidence: {float(seg['confidence']):.2%}</p>
    {''.join(attribute_html)}
  </section>
</article>''')
    card_html = '\n'.join(cards) if cards else '<p>No clothing detected.</p>'
    if report['models']['efficientnet']['status'] == 'PREDICTIONS_READY':
        notice = ('Experimental EfficientNet weak-label predictions, not validated facts. '
                  'Thresholds were tuned on weak-label calibration data; non-matches are unknown.')
    else:
        notice = ('Attribute inference is not connected. Empty predictions are not negative labels.')
    warnings = report['models']['efficientnet'].get('runtime_warnings', [])
    warning_html = ''.join(f'<p class="notice">{e(w)}</p>' for w in warnings)
    return f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clothing Photo Analysis</title>
<style>
body{{font-family:system-ui,Segoe UI,sans-serif;background:#111827;color:#e5e7eb;margin:auto;max-width:1080px;padding:28px}}
header{{border-bottom:1px solid #374151;margin-bottom:24px}}
article{{display:flex;gap:22px;background:#1f2937;border-radius:12px;padding:18px;margin:16px 0;align-items:flex-start}}
article img{{width:220px;max-height:340px;object-fit:contain;background:black;border-radius:8px}}
section{{flex:1}} h2{{margin-top:0}} p{{color:#d1d5db}}
.notice{{color:#fbbf24}} .summary{{width:100%;max-height:500px;object-fit:contain;background:#030712}}
li{{padding:2px 0}} @media(max-width:650px){{article{{flex-direction:column}}article img{{width:100%}}}}
</style></head><body>
<header><h1>Photo clothing analysis</h1>
<p>Segmenter: {e(report['source_segmenter'])} · Garments: {int(report['garment_count'])}</p>
<p class="notice">{e(notice)}</p>{warning_html}</header>
<img class="summary" src="overlay.png" alt="Segmentation overlay">
<h2>Detected garments</h2>{card_html}
</body></html>'''
