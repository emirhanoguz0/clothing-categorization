"""Run a strictly checked EXP-004 EfficientNet-B0 on saved detector bbox crops.

Unlike the original readiness-only adapter, this explicitly performs inference.
It does not silently recover from mismatched checkpoints, unsafe weight formats,
or incompatible target label policies.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any
import json
import math

import numpy as np
from PIL import Image

MODEL_NAME = "efficientnet_b0.ra_in1k"
PROTOCOL = "exp004-masked-weak-evaluation-v1"
RULE = "calibration-only-f1-grid-0.05:0.01:0.95-tie-nearest-0.5-then-higher"
CROP_POLICY = "bbox-floor-ceil-clamp-rgb-bicubic-stretch224-v1"
IDS = (136, 135, 128, 137, 146, 154, 149, 147, 142, 141, 143,
       229, 225, 230, 234, 317, 325, 328, 322)
MEAN_LIST = [0.485, 0.456, 0.406]
STD_LIST = [0.229, 0.224, 0.225]
MEAN = np.array(MEAN_LIST, dtype=np.float32)[:, None, None]
STD = np.array(STD_LIST, dtype=np.float32)[:, None, None]


class EfficientNetContractError(ValueError):
    """Model, calibration or preprocessing do not agree."""


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open('rb') as fp:
        for part in iter(lambda: fp.read(1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def canonical_digest(obj: Any) -> str:
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)
    return sha256(data.encode('utf-8')).hexdigest()


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'File missing: {path}')
    obj = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(obj, dict):
        raise EfficientNetContractError(f'Expected JSON object: {path}')
    return obj


def verify_handoff(directory: Path, *, require_checkpoint: bool = True) -> dict:
    """Validate the *original* Marica handoff without interpreting scores as ground truth.

    No torch or timm import is needed here. Checkpoint bytes are never loaded.
    """
    directory = directory.resolve()
    threshold_artifact = _read_json(directory / 'thresholds.json')
    metadata = _read_json(directory / 'metadata.json')
    train_file = directory / 'calibration_config.json'
    if not train_file.exists():
        train_file = directory / 'calibration_config'
    train = _read_json(train_file)
    if (threshold_artifact.get('protocol') != PROTOCOL
            or threshold_artifact.get('rule') != RULE
            or threshold_artifact.get('selected_on') != 'calibration'):
        raise EfficientNetContractError('Unrecognized calibration protocol or selection split')
    expected_digest = threshold_artifact.get('sha256')
    body = {k: v for k, v in threshold_artifact.items() if k != 'sha256'}
    if expected_digest != canonical_digest(body):
        raise EfficientNetContractError('thresholds.json checksum does not match its content')

    tc = threshold_artifact.get('contract')
    cc = train.get('contract')
    if not isinstance(tc, dict) or not isinstance(cc, dict):
        raise EfficientNetContractError('Missing calibration/training contract')
    attr_rows = metadata.get('config', {}).get('candidate_mapping')
    if not isinstance(attr_rows, list) or len(attr_rows) != len(IDS):
        raise EfficientNetContractError('Expected a 19-attribute candidate mapping')
    for i, row in enumerate(attr_rows):
        if (not isinstance(row, dict) or row.get('index') != i
                or row.get('attribute_id') != IDS[i]
                or not isinstance(row.get('name'), str) or not row['name'].strip()):
            raise EfficientNetContractError(f'Attribute name/index/id mismatch at index {i}')

    if (tc.get('dataset') != metadata.get('dataset_contract_sha256')
            or tc.get('dataset') != cc.get('dataset')
            or tc.get('attribute_ids') != list(IDS)
            or cc.get('attribute_ids') != list(IDS)
            or tc.get('crop') != CROP_POLICY
            or cc.get('crop') != CROP_POLICY
            or metadata.get('config', {}).get('crop', {}).get('version') != CROP_POLICY
            or tc.get('model') != MODEL_NAME
            or cc.get('model') != MODEL_NAME):
        raise EfficientNetContractError('Attribute, dataset, model or crop contract mismatch')
    if (tc.get('weak_labels') != cc.get('weak_labels')
            or tc['weak_labels'].get('human_verified_dataset') is not False
            or tc['weak_labels'].get('hypothetical_negatives_are_trusted') is not False
            or cc.get('mode') != 'weak-train'
            or not cc.get('training_features', {}).get('freeze_backbone') is True):
        raise EfficientNetContractError('Weak-label policy/training mode differs')

    prep = train.get('preprocessing', {})
    if (prep.get('input_size') != [3, 224, 224]
            or prep.get('crop') != CROP_POLICY
            or prep.get('interpolation') != 'bicubic'
            or prep.get('uses_pretrained_center_crop') is not False
            or prep.get('mean') != MEAN_LIST
            or prep.get('std') != STD_LIST):
        raise EfficientNetContractError('Unexpected preprocessing: unsafe to reuse thresholds')
    cfg = metadata['config'].get('normalization', {}).get('efficientnet_b0', {})
    if cfg.get('mean') != prep['mean'] or cfg.get('std') != prep['std']:
        raise EfficientNetContractError('Metadata normalization differs from train config')

    selected = threshold_artifact.get('thresholds', {})
    values, statuses = selected.get('values'), selected.get('status')
    if (not isinstance(values, list) or len(values) != len(IDS)
            or not isinstance(statuses, list) or len(statuses) != len(IDS)
            or any(type(v) not in (float, int) or not math.isfinite(v) or not .05 <= v <= .95
                   for v in values)
            or any(s != 'calibrated' for s in statuses)):
        raise EfficientNetContractError('Invalid calibration threshold values/status')

    checkpoint = directory / 'best.pt'
    chk = tc.get('checkpoint_sha256')
    if not isinstance(chk, str) or len(chk) != 64:
        raise EfficientNetContractError('Checkpoint checksum missing')
    if require_checkpoint:
        if not checkpoint.is_file():
            raise FileNotFoundError(f'best.pt missing: {checkpoint}')
        if file_sha256(checkpoint) != chk:
            raise EfficientNetContractError('best.pt SHA256 differs from thresholds.json; DO NOT infer')

    return dict(
        checkpoint=checkpoint,
        checkpoint_sha256=chk,
        dataset=tc['dataset'],
        attribute_mapping=[dict(index=i, attribute_id=IDS[i], name=attr_rows[i]['name'],
                                supercategory=attr_rows[i].get('supercategory'))
                           for i in range(len(IDS))],
        thresholds=[float(x) for x in values],
        train_contract=cc,
        inference_contract=tc.get('inference', {}),
        weak_label_notice='Weak-label predictions: hypothetical negatives were NOT human verified.',
    )


def prepare_image(crop_path: Path) -> np.ndarray:
    """Apply the training crop's 224x224 bicubic stretch and ImageNet normalization."""
    if not crop_path.is_file():
        raise FileNotFoundError(f'Missing garment crop: {crop_path}')
    with Image.open(crop_path) as image:
        rgb = image.convert('RGB').resize((224, 224), Image.Resampling.BICUBIC)
        normalized = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
    normalized = (normalized - MEAN) / STD
    if normalized.shape != (3, 224, 224) or not np.isfinite(normalized).all():
        raise EfficientNetContractError('Invalid normalized crop')
    return np.ascontiguousarray(normalized, dtype=np.float32)


def postprocess(probabilities: np.ndarray, specification: dict) -> list[dict]:
    values = np.asarray(probabilities, dtype=np.float32)
    mapping, thresholds = specification['attribute_mapping'], specification['thresholds']
    if values.shape != (len(IDS),) or not np.isfinite(values).all():
        raise EfficientNetContractError('Expected 19 finite sigmoid values')
    if not np.all((values >= 0) & (values <= 1)):
        raise EfficientNetContractError('Probabilities outside [0,1]')
    return [dict(attribute_id=attr['attribute_id'], attribute_name=attr['name'],
                 group=attr['supercategory'], score=float(values[i]), threshold=thresholds[i],
                 above_threshold=bool(float(values[i]) >= thresholds[i]))
            for i, attr in enumerate(mapping)]


def load_bbox_model(handoff_dir: Path, device_name: str = 'auto') -> dict:
    """Load the verified EfficientNet-B0 handoff once (E11: reusable by a long-lived worker).

    Revalidates the handoff before loading and uses torch weights_only=True.
    """
    specification = verify_handoff(handoff_dir)
    if device_name not in ('auto', 'cpu', 'cuda'):
        raise ValueError('device_name must be auto, cpu or cuda')
    import torch
    try:
        import timm
    except ImportError as exc:
        raise RuntimeError('Missing timm: install timm==1.0.30 in the chosen Python environment') from exc

    actual_device = 'cuda' if device_name == 'auto' and torch.cuda.is_available() else (
        'cpu' if device_name == 'auto' else device_name)
    if actual_device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')

    checkpoint = torch.load(specification['checkpoint'], map_location='cpu', weights_only=True)
    if (not isinstance(checkpoint, dict)
            or checkpoint.get('version') != 1
            or checkpoint.get('contract') != specification['train_contract']
            or not isinstance(checkpoint.get('model'), dict)
            or type(checkpoint.get('epoch')) is not int
            or checkpoint['epoch'] < 1
            or checkpoint.get('training_state', {}).get('best_epoch') != checkpoint['epoch']):
        raise EfficientNetContractError('Loaded model checkpoint does not match training/best-epoch contract')

    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=len(IDS))
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model.eval()
    model.requires_grad_(False)
    model.to(actual_device)

    runtime_warnings = []
    trained = specification['inference_contract']
    if torch.__version__ != trained.get('torch'):
        runtime_warnings.append(f'torch version differs: trained evaluator {trained.get("torch")}, current {torch.__version__}')
    if timm.__version__ != trained.get('timm'):
        runtime_warnings.append(f'timm version differs: trained evaluator {trained.get("timm")}, current {timm.__version__}')
    if actual_device != trained.get('device'):
        runtime_warnings.append(f'backend device differs: calibrated {trained.get("device")}, current {actual_device}')
    return dict(model=model, specification=specification, device=actual_device,
                amp=actual_device == 'cuda' and trained.get('amp') is True,
                runtime_warnings=runtime_warnings)


def predict_bbox_crops(loaded: dict, crop_paths: list[Path]) -> tuple[list[list[dict]], dict]:
    """Inference with an already loaded handoff model; identical math to infer_bbox_crops."""
    import torch
    model, specification = loaded['model'], loaded['specification']
    actual_device, use_amp = loaded['device'], loaded['amp']
    output = []
    batch_size = 8
    with torch.inference_mode():
        for start in range(0, len(crop_paths), batch_size):
            batch = np.stack([prepare_image(p) for p in crop_paths[start:start + batch_size]])
            tensor = torch.from_numpy(batch).to(actual_device)
            with torch.autocast(device_type='cuda', enabled=use_amp):
                logits = model(tensor)
            if logits.ndim != 2 or logits.shape[1] != len(IDS) or not torch.isfinite(logits).all():
                raise EfficientNetContractError('Invalid EfficientNet output shape or nonfinite logits')
            probabilities = torch.sigmoid(logits.float()).cpu().numpy()
            output.extend(postprocess(row, specification) for row in probabilities)

    return output, dict(device=actual_device, amp=use_amp,
                        checkpoint_sha256=specification['checkpoint_sha256'],
                        model=MODEL_NAME, attribute_count=len(IDS),
                        runtime_warnings=list(loaded['runtime_warnings']),
                        weak_label_notice=specification['weak_label_notice'])


def infer_bbox_crops(crop_paths: list[Path], handoff_dir: Path,
                     device_name: str = 'auto') -> tuple[list[list[dict]], dict]:
    """Perform actual model inference; returns per-garment 19-score predictions.

    Revalidates the handoff before loading and uses torch weights_only=True.
    Loads the model for this call only (unchanged EXP-017 behaviour).
    """
    return predict_bbox_crops(load_bbox_model(handoff_dir, device_name), crop_paths)
