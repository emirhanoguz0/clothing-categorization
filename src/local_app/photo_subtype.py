"""E16: opt-in, EXPERIMENTAL v10b EfficientNet-B0 subtype stage for one local app photo.

Default OFF. The EXP-017 photo pipeline calls this only when an explicit subtype checkpoint is
given. It reuses the existing contracts end to end and adds no model logic of its own:

    RF-DETR predictions.json --(F01 from_photo_segment)--> F01 result (source-bound garment IDs)
      --(B08 adapter.infer on the same decoded image + each F01 bbox)--> B08 records
      --(adapter.attach / to_e02)--> E02 observation --(E15 context)--> E03/E07 photo panel

Every garment keeps its own F01 binding (image SHA + detector run + instance index); the
adapter receives that binding with its own bbox, and the join is by garment_id, never by list
position. Failures never force a label: an untrusted checkpoint yields ``unavailable`` for every
garment, a missing/foreign B06 profile yields ``unknown`` (raw logits only), and if the
F01/E02/E15 identity chain itself cannot be verified the caller gets no context and the panel
falls back to the parent class (``NO_SUBTYPE_INFERENCE``).

The calibrated confidence is a relative score among the 16 active subtype classes for an
already-detected garment crop. It is NOT garment-presence or OOD confidence: B06 selected a
0.0 threshold for skirt/dress/jeans/shorts, so even noise can be labelled. No training,
calibration, threshold tuning or dataset inference happens here.
"""
from __future__ import annotations

import copy
import hashlib
import json

from src.garment_classifier.subtype_adapter import (
    LIMITATIONS, MODEL_ID, UnavailableSubtypeAdapter,
)
from src.model_contracts.adapters import from_photo_segment, to_e02

STAGE_VERSION = 'e16-photo-subtype-v1'
SAMPLE_ID = '000'
EXPERIMENTAL_LABEL = 'EXPERIMENTAL'
EXPERIMENTAL_NOTICE = (
    'Experimental subtype (E16, optional): v10b EfficientNet-B0 + B06 calibration. '
    'Subtype confidence is only the relative calibrated probability among the 16 active classes '
    'on a detected garment crop; it does not verify that the garment exists or that it is not out-of-distribution (OOD). '
    'Because the B06 skirt/dress/jeans/shorts thresholds are 0.0, even noise can receive a label. '
    'Temperature and thresholds were chosen on the same calib rows with automatic proxy labels; this is not human approval.'
)
C08_MODEL_ID = 'dinov2_vits14_subtype_v10b_ensemble'
C08_NOTICE = (
    'Experimental subtype (C08, optional): v10b DINOv2 ViT-S/14 four-model ensemble + C07 calibration '
    '(test macro-F1 0.832; coverage 91.8% at 5% risk threshold). Confidence is the relative calibrated probability among the 16 active classes '
    'on a detected garment crop; a below-threshold result stays Unknown. OOD separation is limited (AUROC 0.82, only '
    'Fashionpedia vest/jumpsuit/cape). Labels are automatic proxies; not human approval.'
)
STAGE_LIMITATIONS = LIMITATIONS + (
    'B06 class thresholds are 0.0 for skirt/dress/jeans/shorts: any crop routed to them is predicted (no OOD gate).',
    'Subtype confidence is not detector confidence and not evidence that a garment is present.',
    'E16 output is a local experimental view; it is not EXP019, SEG10 or PHOTO-STABLE GO evidence.',
)
DECISION_STATES = ('predicted', 'unknown', 'unavailable')


def masked_reference(sample_id: str, index: int) -> str:
    """The E15/E07 masked-crop reference for one detector instance (never another instance's)."""
    return f'samples/{sample_id}/instances/instance_{index:03d}_masked.png'


def detector_provenance(raw: dict) -> dict:
    """F01 detector provenance for a photo_segment run.

    RF-DETR has no versioned preprocessing config file; its run geometry (tiling windows, merge,
    confidence threshold) and crop policy are hashed as a canonical descriptor instead.
    """
    geometry = raw.get('inference_geometry')
    tiling = geometry.get('tiling') if isinstance(geometry, dict) else None
    descriptor = dict(backend=raw.get('backend'), confidence_threshold=raw.get('confidence_threshold'),
                      inference_geometry=geometry, crop_policy=raw.get('crop_policy'))
    digest = hashlib.sha256(json.dumps(descriptor, sort_keys=True, separators=(',', ':'),
                                       ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()
    return dict(checkpoint_sha256=raw.get('checkpoint_sha256'),
                preprocessing_version=f"photo-segment-{raw.get('backend')}-tiling-{tiling or 'NOT_RECORDED'}",
                preprocessing_sha256=digest, crop_policy=raw.get('crop_policy'))


def f01_from_detection(raw: dict, *, source_sha256: str, detector_run_id: str,
                       sample_id: str = SAMPLE_ID) -> dict:
    """Validated F01 result for the saved detector run; mask refs point at the same instance only."""
    source = copy.deepcopy(raw)
    for index, det in enumerate(source.get('detections') or []):
        if isinstance(det, dict):
            det['binary_mask_crop'] = (masked_reference(sample_id, index)
                                       if det.get('mask_available') is True else None)
    return from_photo_segment(source, source_sha256=source_sha256, detector_run_id=detector_run_id,
                              detector_provenance=detector_provenance(raw))


def decode_like_detector(path):
    """Decode exactly as photo_segment does (cv2.imread, EXIF-aware) and return a PIL RGB image."""
    import cv2
    from PIL import Image
    array = cv2.imread(str(path))
    if array is None:
        raise ValueError('Cannot decode image')
    return Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))


def _public_status(adapter) -> dict:
    """Adapter status without free-text details (they may hold private local paths)."""
    status = adapter.status
    keep = ('adapter', 'reason', 'calibration', 'checkpoint_sha256', 'checkpoint_epoch', 'profile_sha256',
            'profile_error', 'device', 'amp', 'threshold_policy', 'warnings', 'members', 'manifest_sha256')
    return {k: copy.deepcopy(status[k]) for k in keep if k in status}


def _summary(status: str, adapter=None, records=(), **extra) -> dict:
    counts = {state: sum(r['status'] == state for r in records) for state in DECISION_STATES}
    latency = records[0]['latency_ms'] if records and records[0].get('latency_ms') else None
    model_id = getattr(adapter, 'model_id', MODEL_ID)
    c08 = model_id == C08_MODEL_ID
    limitations = list(records[0]['limitations']) if c08 and records and records[0].get('limitations') else list(STAGE_LIMITATIONS)
    return dict(stage=STAGE_VERSION, experimental=True, enabled=True, status=status, model_id=model_id,
                adapter=_public_status(adapter) if adapter is not None else None,
                decision_counts=counts, latency_ms=copy.deepcopy(latency),
                notice=C08_NOTICE if c08 else EXPERIMENTAL_NOTICE, limitations=limitations, **extra)


def run_photo_subtype(raw: dict, image, adapter, *, source_sha256: str, detector_run_id: str,
                      sample_id: str = SAMPLE_ID) -> dict:
    """Run the experimental stage for one photo; never raises for model or identity problems.

    ``image`` is the decoded source photo (PIL) or None if decoding failed. Returns
    ``{context, summary, f01, observation}``: ``context`` is the E15 focus context (or None ->
    parent fallback); ``summary`` is path-free metadata for the saved report.
    """
    try:
        f01 = f01_from_detection(raw, source_sha256=source_sha256, detector_run_id=detector_run_id,
                                 sample_id=sample_id)
    except (ValueError, TypeError, KeyError):
        return dict(context=None, f01=None, observation=None,
                    summary=_summary('IDENTITY_UNVERIFIED_PARENT_FALLBACK', adapter))
    if not f01['instances']:
        return dict(context=None, f01=f01, observation=None, summary=_summary('NO_GARMENTS', adapter))
    model_id = getattr(adapter, 'model_id', MODEL_ID)
    runner = adapter
    if image is None or tuple(image.size) != (f01['image']['width'], f01['image']['height']):
        # Decoded pixels do not match the detector frame: cropping would misattribute garments.
        runner = UnavailableSubtypeAdapter('PREPROCESS_FAILED', 'decoded image differs from detector frame',
                                           getattr(adapter, 'spec', None))
        runner.model_id = model_id
    items = [dict(binding=copy.deepcopy(inst['binding']), image=image,
                  bbox_xyxy=copy.deepcopy(inst['detector']['bbox_xyxy'])) for inst in f01['instances']]
    try:
        records = runner.infer(items)
        if [r['binding'] for r in records] != [i['binding'] for i in items]:
            raise ValueError('Subtype record binding mismatch')
        joined = runner.attach(f01, records)
        observation = to_e02(joined, subtype_model=model_id)
    except Exception:  # never let the optional stage break the photo analysis
        runner = UnavailableSubtypeAdapter('INFERENCE_FAILED', '', getattr(adapter, 'spec', None))
        runner.model_id = model_id
        records = runner.infer(items)
        joined = runner.attach(f01, records)
        observation = to_e02(joined, subtype_model=model_id)
    status = runner.status['adapter']
    context = {sample_id: dict(source_sha256=source_sha256, detector_run_id=detector_run_id,
                               observation=observation)}
    return dict(context=context, f01=joined, observation=observation,
                summary=_summary(status, runner, records))
