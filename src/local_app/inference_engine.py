"""E11 opt-in model cache + per-frame analysis for the long-lived webcam worker.

Runs ONLY inside scripts/local_app_worker.py (one process, one request at a
time). The HTTP server never imports this module or torch.

``detailed`` mirrors scripts/analyze_new_photo.py main() step by step with the
same helpers (RF-DETR square tiling -> EfficientNet19 -> DINOv2-30 -> EXP-013
report -> dashboard); the only difference is that models are loaded once and
reused. E16 subtype and PHOTO-STABLE person crops are not supported here; the
studio refuses the worker when they are enabled. Equivalence with the one-shot
CLI is checked by scripts/e11_webcam_benchmark.py (``equivalence`` section).

``fast``/``balanced`` skip later stages and record explicit ``unavailable``
rows. Legacy tracking writes a report and HTML. Live mode returns a compact
frame from the same analysis and may use CUDA when explicitly selected.
"""
from __future__ import annotations

from base64 import b64encode
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import time

import numpy as np

from .errors import LocalFailure, validate_local_source
from .model_invocation import ROOT
from .profiles import SKIPPED, get_profile, stage_plan
from .upload import InputError, MAX_LIVE_BYTES, validate_image_bytes

PROFILE_SCHEMA = 'e11-profile-result-v1'
LIVE_MAX_MASK_EDGE = 64
LIVE_MAX_GARMENTS = 32


def _sync(device: str) -> None:
    if device == 'cuda':
        import torch
        torch.cuda.synchronize()


class ModelCache:
    """Lazily loaded, reused models. Bounded: at most one instance of each of 3 models."""

    def __init__(self, *, device: str, dinov2_source: Path, rfdetr_checkpoint: Path,
                 marica_dir: Path, dinov2_checkpoint: Path, mapping: Path,
                 rfdetr_sha256: str | None = None, expected_dinov2_sha256: str | None = None,
                 subtype_manifest: Path | None = None):
        from scripts.photo_segment import checked_checkpoint
        if device not in ('cpu', 'cuda'):
            raise ValueError('Expected an explicit CPU or CUDA device')
        if device == 'cuda':
            import torch
            if not torch.cuda.is_available():
                raise LocalFailure('CUDA_UNAVAILABLE')
        self.device = device
        self.source = dinov2_source
        self.rfdetr_checkpoint = rfdetr_checkpoint.resolve()
        self.rfdetr_checkpoint_sha256 = checked_checkpoint(self.rfdetr_checkpoint, rfdetr_sha256)
        self.rfdetr_expected_sha256 = rfdetr_sha256
        self.marica_dir = marica_dir.resolve()
        self.mapping_path = mapping.resolve()
        self.dinov2_checkpoint = dinov2_checkpoint.resolve()
        self.expected_dinov2_sha256 = expected_dinov2_sha256
        self.mapping = self.meta = None
        self.subtype_manifest = subtype_manifest.resolve() if subtype_manifest is not None else None
        self._rfdetr = self._efficientnet = self._dinov2 = self._subtype = None
        self.load_seconds: dict[str, float] = {}

    def _timed_load(self, key: str, loader):
        start = time.perf_counter()
        value = loader()
        _sync(self.device)
        self.load_seconds[key] = round(time.perf_counter() - start, 6)
        return value

    def rfdetr(self):
        if self._rfdetr is None:
            def load():
                from rfdetr import RFDETRSegSmall
                from scripts.photo_segment import rfdetr_resolution
                return RFDETRSegSmall(pretrain_weights=str(self.rfdetr_checkpoint), num_classes=8,
                                      device=self.device, resolution=rfdetr_resolution(self.rfdetr_checkpoint))
            self._rfdetr = self._timed_load('rfdetr', load)
        return self._rfdetr

    def efficientnet(self):
        if self._efficientnet is None:
            from src.inference.efficientnet_live import load_bbox_model
            self._efficientnet = self._timed_load(
                'efficientnet', lambda: load_bbox_model(self.marica_dir, device_name=self.device))
        return self._efficientnet

    def prepare_dinov2(self) -> None:
        """Check the pinned handoff once when a detailed frame first requires it."""
        if self.meta is not None:
            return
        from scripts.batch_dinov2_photo import PINNED_SHA256
        from scripts.check_dinov2_handoff import inspect_checkpoint, inspect_mapping
        from scripts.photo_segment import checked_checkpoint
        if not self.dinov2_checkpoint.is_file() or not self.mapping_path.is_file():
            raise LocalFailure('CHECKPOINT_MISSING')
        expected = self.expected_dinov2_sha256 or PINNED_SHA256
        try:
            checked_checkpoint(self.dinov2_checkpoint, expected)
            mapping = inspect_mapping(self.mapping_path)
            meta = inspect_checkpoint(self.dinov2_checkpoint, mapping['count'])
            if meta['checkpoint_sha256'] != expected:
                raise ValueError('DINOv2 checkpoint changed during verification')
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            raise LocalFailure('DINO_CHECKPOINT_INVALID') from exc
        self.source = validate_local_source(self.source)
        self.mapping, self.meta = mapping, meta

    def dinov2(self):
        if self._dinov2 is None:
            self.prepare_dinov2()
            from scripts.smoke_dinov2_photo import load_model_offline
            self._dinov2 = self._timed_load('dinov2', lambda: load_model_offline(
                self.source, self.dinov2_checkpoint, self.device, self.mapping['count']))
        return self._dinov2

    def subtype(self):
        """C08 DINOv2 subtype ensemble (opt-in); a missing/changed member gives an `unavailable` adapter."""
        if self._subtype is None:
            from src.garment_classifier.inference import load_adapter
            self._subtype = self._timed_load('subtype', lambda: load_adapter(
                self.subtype_manifest, device=self.device, dinov2_repo=self.source))
        return self._subtype

    def loaded(self) -> list[str]:
        return [k for k, v in (('rfdetr', self._rfdetr), ('efficientnet', self._efficientnet),
                               ('dinov2', self._dinov2), ('subtype', self._subtype)) if v is not None]


def _new_target(output_root: Path) -> Path:
    target = output_root.resolve() / (
        'live_photo_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    target.mkdir(parents=True, exist_ok=False)  # never overwrite another run
    return target


def _write_new(path: Path, value: dict) -> None:
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def _decode_live_frame(path: Path) -> np.ndarray:
    import cv2

    if not 0 < path.stat().st_size <= MAX_LIVE_BYTES:
        raise LocalFailure('LIVE_FRAME_INVALID')
    encoded = path.read_bytes()
    try:
        validate_image_bytes(encoded, 'image/jpeg', live=True)
    except InputError as exc:
        raise LocalFailure(exc.code) from exc
    # OpenCV file APIs can lose non-ASCII path characters on Windows.
    pixels = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        raise LocalFailure('PHOTO_DECODE_FAILED')
    return pixels


def _live_mask(sample: Path, detection: dict) -> dict | None:
    from PIL import Image

    if not detection['mask_available']:
        return None
    with Image.open(sample / detection['binary_mask_crop']) as crop:
        x1, y1, x2, y2 = detection['bbox_xyxy']
        if crop.size != (x2 - x1, y2 - y1):
            raise ValueError('Detector binary crop does not match its original bbox')
        scale = min(1., LIVE_MAX_MASK_EDGE / max(crop.size))
        width, height = (max(1, round(edge * scale)) for edge in crop.size)
        mask = crop.convert('L').resize((width, height), Image.Resampling.NEAREST)
        # Row-major pixels, most-significant bit first, zero padding at the end.
        bits = np.packbits((np.asarray(mask) != 0).ravel(), bitorder='big')
    return {'width': width, 'height': height, 'bits': b64encode(bits.tobytes()).decode('ascii')}


def _subtype_view(record: dict, codes_tr: dict) -> dict:
    """C08 record -> live display fields (E02-compatible keys for the tracker + Turkish names)."""
    fallback = record.get('fallback') or {}
    return {'status': record['status'], 'label_id': record.get('class_id'), 'label': record.get('label'),
            'label_tr': codes_tr.get(record.get('label')), 'confidence': record.get('confidence'),
            'calibration_status': 'calibrated' if record['status'] in ('predicted', 'unknown') else 'not_available',
            'abstain_reason': record.get('abstain_reason'), 'fallback_tr': codes_tr.get(fallback.get('code'))}


def _live_payload(raw: dict, instances: list[dict], enet_rows: list[list[dict]],
                  sample: Path, peak_cuda_mb: float | None, subtypes: dict | None = None) -> dict:
    from .result_view import PARENT_TR

    from_report = {instance['instance_index']: instance for instance in instances}
    garments = []
    for detection in raw['detections'][:LIVE_MAX_GARMENTS]:
        index = detection['instance_index']
        instance = from_report.get(index)
        if instance is None:
            # Detailed inference only builds report rows for garments with real masks.
            instance = {'efficientnet': {'status': 'ORIGINAL_WEAK_CALIBRATED_DECISIONS_UNCHANGED',
                                         'predictions': enet_rows[index]},
                        'dinov2': {'status': 'unavailable', 'predictions': []}}
        parent = detection['class_name']
        stages = ('efficientnet', 'dinov2')
        garments.append({
            'instance_index': index, 'parent': parent, 'parent_tr': PARENT_TR[parent],
            'score': detection['confidence'], 'bbox_xyxy': detection['bbox_xyxy'],
            'mask': _live_mask(sample, detection),
            'attributes': {model: [{key: row[key] for key in ('attribute_id', 'attribute_name', 'score')}
                                   for row in instance[model]['predictions']] for model in stages},
            'attribute_status': {model: instance[model]['status'] for model in stages},
            **({'subtype': subtypes[index]} if subtypes and index in subtypes else {}),
        })
    return {'width': raw['image_width'], 'height': raw['image_height'], 'garments': garments,
            'peak_cuda_allocator_mb': peak_cuda_mb}


def analyze_frame(cache: ModelCache, image: Path, output_root: Path, profile_name: str,
                  confidence: float = 0.4, *, live: bool = False) -> dict:
    """Analyze one image, returning either the legacy HTML path or a compact frame."""
    from scripts.analyze_new_photo import (
        build_live_report, make_new_photo_record, render_live_dashboard, sha256_file,
        source_image_checks, validate_saved_detection, write_live_analysis)
    from scripts.batch_dinov2_photo import write_reports
    from scripts.photo_dashboard import validate_result
    from scripts.photo_segment import _rfdetr_rows, segment_image, write_original_preview
    from scripts.smoke_dinov2_photo import prepare_instance
    from src.inference.dinov2_smoke import prepare_tensor_numpy
    from src.inference.efficientnet_live import predict_bbox_crops
    import cv2
    import torch

    profile = get_profile(profile_name)
    pipeline_start = time.perf_counter()
    loads_before = dict(cache.load_seconds)
    image = source_image_checks(image)
    bgr = _decode_live_frame(image) if live else cv2.imread(str(image))
    if bgr is None:
        raise ValueError('Cannot decode image; use a JPG or PNG')
    if profile['dinov2']:
        cache.prepare_dinov2()
    if cache.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    label = 'uploaded_photo' + image.suffix.lower()
    target = _new_target(output_root)
    sample = target / 'samples' / '000'
    sample.parent.mkdir()

    # RF-DETR (cached model; same tiling/threshold/export code as photo_segment.py).
    model = cache.rfdetr()
    pool_threshold = min(confidence, 0.25)
    started = time.perf_counter()
    raw = segment_image(lambda array: _rfdetr_rows(model, array, pool_threshold), bgr,
                        backend='rfdetr', image_path=image, outdir=sample,
                        checkpoint=cache.rfdetr_checkpoint,
                        checkpoint_sha256=cache.rfdetr_checkpoint_sha256, device=cache.device,
                        confidence=confidence, pool_threshold=pool_threshold, candidate_floor=0.25,
                        started=started, tiling=profile['detector_tiling'])
    rfdetr_seconds = time.perf_counter() - started
    dets = raw['detections'] if live else validate_saved_detection(raw)

    rows: list[list[dict]] = []
    settings = None
    efficientnet_seconds = 0.
    if profile['efficientnet']:
        loaded = cache.efficientnet()
        spec = loaded['specification']
        settings = {'checkpoint_sha256': spec['checkpoint_sha256'], 'runtime_warnings': [],
                    'weak_label_notice': spec['weak_label_notice'], 'attribute_count': 19}
        if dets:
            start = time.perf_counter()
            rows, settings = predict_bbox_crops(loaded, [sample / d['bbox_crop'] for d in dets])
            efficientnet_seconds = time.perf_counter() - start
        if profile['dinov2'] or not live:
            write_live_analysis(sample, ROOT, cache.marica_dir, rows, settings)

    subtypes: dict[int, dict] = {}
    subtype_seconds = 0.
    if profile['subtype'] and cache.subtype_manifest is None:
        raise LocalFailure('CHECKPOINT_MISSING')
    if live and profile['subtype'] and dets:
        from PIL import Image
        adapter = cache.subtype()
        codes_tr = {c['code']: c['en'] for c in json.loads(
            (ROOT / 'configs/class_structure_v1.json').read_text(encoding='utf-8'))['classes']}
        codes_tr.update({'upper': 'Upper clothing', 'lower': 'Lower clothing'})
        crops = []
        for d in dets[:LIVE_MAX_GARMENTS]:
            with Image.open(sample / d['bbox_crop']) as crop:
                crops.append(crop.convert('RGB'))
        start = time.perf_counter()
        recs = adapter.infer([dict(binding=None, image=c, bbox_xyxy=None) for c in crops])
        subtype_seconds = time.perf_counter() - start
        subtypes = {d['instance_index']: _subtype_view(r, codes_tr) for d, r in zip(dets, recs)}

    dino_scores: list[list[float]] = []
    records: list[dict] = []
    dinov2_seconds = 0.
    if profile['dinov2']:
        for index, det in enumerate(dets):
            if live and not det['mask_available']:
                continue
            crop, detection, efficientnet = prepare_instance(target, '000', index)
            records.append(make_new_photo_record(index, detection, efficientnet,
                                                 prepare_tensor_numpy(crop), label))
        if records:
            dmodel = cache.dinov2()
            start = time.perf_counter()
            with torch.inference_mode():
                for offset in range(0, len(records), 4):
                    chunk = records[offset:offset + 4]
                    batch = torch.from_numpy(np.stack([r['tensor'] for r in chunk])).to(cache.device)
                    logits = dmodel(batch)
                    if tuple(logits.shape) != (len(chunk), cache.mapping['count']):
                        raise ValueError('Unexpected DINOv2 logits shape')
                    dino_scores.extend(torch.sigmoid(logits).float().cpu().tolist())
            dinov2_seconds = time.perf_counter() - start

    image_sha256 = sha256_file(image)
    loads = {k: v for k, v in cache.load_seconds.items() if k not in loads_before}
    peak_cuda_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if cache.device == 'cuda' else None
    runtime = {
        'device': cache.device, 'worker': f'e11-persistent-{cache.device}', 'profile': profile['name'],
        'stage_plan': stage_plan(profile['name']),
        'model_load_seconds_this_frame': loads,
        'models_reused': [k for k in cache.loaded() if k not in loads],
        'rfdetr_model_and_export_seconds': raw['model_and_export_seconds'],
        'rfdetr_model_load_included': False,
        'rfdetr_peak_cuda_allocator_mb': raw['peak_cuda_allocator_mb'],
        'efficientnet_load_and_inference_seconds': round(efficientnet_seconds, 6),
        'efficientnet_peak_cuda_allocator_mb': None,
        'dinov2_load_seconds': loads.get('dinov2', 0.),
        'dinov2_inference_seconds': round(dinov2_seconds, 6),
        'dinov2_peak_cuda_allocator_mb': None,
        'pipeline_before_report_seconds': round(time.perf_counter() - pipeline_start, 6),
        'memory_scope': ('Peak PyTorch CUDA allocator includes cached resident models and current frame allocations.'
                         if cache.device == 'cuda' else
                         'CPU worker; CUDA not used. Model load is reported separately per frame.'),
    }
    report_start = time.perf_counter()
    if profile['dinov2']:
        out = build_live_report(records, dino_scores, cache.mapping, cache.meta, label,
                                image_sha256, cache.device, dinov2_seconds, peak_cuda_mb, settings)
        out['rfdetr_expected_sha256'] = cache.rfdetr_expected_sha256
        out['rfdetr_checkpoint_sha256'] = raw['checkpoint_sha256']
        out['runtime_measurements'] = runtime
        validate_result(out)
    else:
        out = profile_report(raw, rows, settings, profile['name'], image_sha256, label, runtime)

    if live:
        frame = _live_payload(raw, out['instances'], rows, sample, peak_cuda_mb, subtypes)
    else:
        html_dir = target / 'photo_dashboard_live'
        html_dir.mkdir(exist_ok=False)
        if profile['dinov2']:
            write_reports(target / 'dinov2_batch_live', out)
            write_original_preview(bgr, sample / 'original.jpg')
            page = render_live_dashboard(out, original_available=True)
        else:
            (target / 'dinov2_batch_live').mkdir(exist_ok=False)
            _write_new(target / 'dinov2_batch_live' / 'result.json', out)
            page = render_profile_page(out)
        html_path = html_dir / 'index.html'
        with html_path.open('x', encoding='utf-8') as stream:
            stream.write(page)
    timing = {
        'profile': profile['name'], 'model_load_seconds_this_frame': loads,
        'rfdetr_seconds': round(rfdetr_seconds, 6),
        'efficientnet_seconds': round(efficientnet_seconds, 6),
        'dinov2_seconds': round(dinov2_seconds, 6),
        'subtype_seconds': round(subtype_seconds, 6),
        'report_seconds': round(time.perf_counter() - report_start, 6),
        'worker_total_seconds': round(time.perf_counter() - pipeline_start, 6),
        'garments': len(dets),
    }
    return {'frame': frame, 'timing': timing} if live else {'html': str(html_path), 'timing': timing}


def profile_report(raw: dict, efficientnet_rows: list[list[dict]], settings: dict | None,
                   profile_name: str, image_sha256: str, label: str, runtime: dict) -> dict:
    """fast/balanced machine-readable result; skipped stages are explicit, never reused."""
    plan = stage_plan(profile_name)
    dets = raw['detections']
    if efficientnet_rows and len(efficientnet_rows) != len(dets):
        raise ValueError('EfficientNet result count does not match RF-DETR garment count')
    unavailable = lambda: {'status': 'unavailable', 'reason': SKIPPED, 'predictions': []}
    instances = []
    for index, det in enumerate(dets):
        enet = unavailable()
        if plan['efficientnet']['status'] == 'run':
            enet = {'status': 'ORIGINAL_WEAK_CALIBRATED_DECISIONS_UNCHANGED',
                    'predictions': efficientnet_rows[index] if efficientnet_rows else []}
        instances.append({
            'sample_id': '000', 'image_name': label, 'instance_index': det['instance_index'],
            'segmentation': {'class_id': det['class_id'], 'class_name': det['class_name'],
                             'confidence': det['confidence'], 'bbox_xyxy': det['bbox_xyxy']},
            'efficientnet': enet, 'dinov2': unavailable(),
            'common16': {'status': 'unavailable', 'reason': SKIPPED},
        })
    return {
        'schema': PROFILE_SCHEMA, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'result_kind': 'DEMONSTRATION_UNVERIFIED_NO_GROUND_TRUTH',
        'source_image_sha256': image_sha256, 'segmenter': 'RF-DETR-Seg Small',
        'rfdetr_checkpoint_sha256': raw['checkpoint_sha256'],
        'efficientnet_checkpoint_sha256': settings['checkpoint_sha256'] if settings else None,
        'stage_plan': plan, 'processed_garment_count': len(instances),
        'notice': ('E11 experimental profile: skipped model stages are shown as "unavailable"; '
                   'features are not copied from earlier frames or from a cache. Accuracy was not measured.'),
        'images': [{'sample_id': '000', 'image_filename': label, 'source_sha256': image_sha256}],
        'instances': instances, 'runtime_measurements': runtime,
    }


def render_profile_page(report: dict) -> str:
    """Small offline page; every value escaped; no scripts."""
    e = lambda value: escape(str(value), quote=True)
    plan = report['stage_plan']
    stage_tr = lambda s: 'ran' if s['status'] == 'run' else 'unavailable (skipped by profile)'
    rows = []
    for g in report['instances']:
        seg = g['segmentation']
        enet = g['efficientnet']
        if enet['status'] == 'unavailable':
            attrs = 'unavailable'
        else:
            above = [p['attribute_name'] for p in enet['predictions'] if p.get('above_threshold')]
            attrs = ', '.join(above) if above else 'none above threshold'
        rows.append(f"<tr><td>{e(g['instance_index'])}</td><td>{e(seg['class_name'])}</td>"
                    f"<td>{e(round(seg['confidence'], 3))}</td><td>{e(seg['bbox_xyxy'])}</td>"
                    f"<td>{e(attrs)}</td><td>unavailable</td></tr>")
    body = ''.join(rows) or '<tr><td colspan="6">No garment detected.</td></tr>'
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>E11 profile result</title>'
            '<style>body{font-family:system-ui,sans-serif;margin:24px;background:#111827;color:#e5e7eb}'
            'table{border-collapse:collapse}td,th{border-bottom:1px solid #374151;padding:6px 10px;'
            'text-align:left}.n{background:#3b2f0b;padding:10px;border-radius:8px}</style></head><body>'
            f"<h1>Experimental profile result · {e(plan['profile'])}</h1>"
            f"<p class=\"n\">{e(report['notice'])}</p>"
            f"<p>RF-DETR: {e(stage_tr(plan['rfdetr']))} (tile: {e(plan['rfdetr']['tiling'])}) · "
            f"EfficientNet: {e(stage_tr(plan['efficientnet']))} · DINOv2: {e(stage_tr(plan['dinov2']))}</p>"
            '<table><tr><th>#</th><th>Parent class</th><th>Score</th><th>Box</th>'
            '<th>EfficientNet (above threshold)</th><th>DINOv2</th></tr>' + body + '</table></body></html>')
