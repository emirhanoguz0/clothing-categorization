"""D06 metadata routing only. Never opens images/checkpoints or invokes a model."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

from src.model_contracts.validation import DETECTOR_NAMES, SOURCE_CATEGORY_IDS
from src.pipeline.attribute_applicability import ORIGINAL_TO_MODEL, CLASS_NAMES
from src.subtype_models.cnn.labels import CNNLabelSpec
from src.subtype_models.transformer.labels import SubtypeLabelSpec
from .observation import validate_observation

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'd06-subtype-routing-v1'
NAMESPACE = 'project8-fashionpedia-v1'
HASH = re.compile(r'[0-9a-f]{64}\Z')
MODEL_KEYS = {'model_id','availability','checkpoint_sha256','taxonomy_version','class_order',
              'calibration_sha256','calibration_selected_on'}
INSTANCE_KEYS = {'garment_id','category_id','category_name','score','bbox_xyxy','mask_reference',
                 'requested_label','execution','result'}
POLICY_KEYS = {'version','taxonomy_version','pilot_taxonomy_version','detector_namespace',
               'pilot_class_order','taxonomy_class_order','parent_eligibility','mask_required',
               'training_ready','exp019_go','seg10_go','photo_stable'}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _fields(value, keys, reason):
    _require(isinstance(value, dict) and set(value) == keys, reason)


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _number(value, probability=False):
    try:
        return (type(value) in (int,float) and math.isfinite(value)
                and (not probability or 0 <= value <= 1))
    except OverflowError:
        return False


def _sha(value):
    return value is None or (isinstance(value,str) and HASH.fullmatch(value) is not None)


def load_policy():
    """Load the explicitly versioned local routing policy; no model dependencies."""
    value = json.loads((ROOT/'configs/d06_subtype_routing_v1.json').read_text(encoding='utf-8'))
    return _policy(value)


def _policy(value):
    _fields(value, POLICY_KEYS, 'INVALID_ROUTING_POLICY_FIELDS')
    taxonomy = json.loads((ROOT/'configs/subtype_taxonomy_v1.json').read_text(encoding='utf-8'))
    cnn, transformer = CNNLabelSpec(), SubtypeLabelSpec()
    _require(tuple(DETECTOR_NAMES) == tuple(CLASS_NAMES)
             and dict(zip(SOURCE_CATEGORY_IDS,range(len(DETECTOR_NAMES)))) == ORIGINAL_TO_MODEL,
             'DETECTOR_MAPPING_CONTRACT_DRIFT')
    _require(cnn.leaves == transformer.leaves and cnn.version == transformer.version,
             'PILOT_CONTRACT_DRIFT')
    _require(value['version'] == VERSION and value['detector_namespace'] == NAMESPACE
             and value['taxonomy_version'] == taxonomy['version'] == 'subtype-taxonomy-v1.0'
             and value['pilot_taxonomy_version'] == cnn.version
             and value['pilot_class_order'] == list(cnn.leaves)
             and value['taxonomy_class_order'] == [row['id'] for row in taxonomy['leaves']]
             and value['taxonomy_class_order'] == ['tee','hoodie','sweater','cardigan','tank','sweatshirt'],
             'ROUTING_POLICY_CONTRACT_MISMATCH')
    # Source category hints determine eligibility only, never training ground truth.
    top_name = 'top, t-shirt, sweatshirt'
    _require(top_name in DETECTOR_NAMES, 'TOP_PARENT_MAPPING_MISSING')
    top_id = SOURCE_CATEGORY_IDS[DETECTOR_NAMES.index(top_name)]
    for leaf in taxonomy['leaves']:
        source = leaf['sources'].get('fashionpedia') or leaf['sources'].get('fashionpedia_hint')
        if leaf['id'] in ('tee','hoodie','tank'):
            _require(source is not None and source['category_id'] == top_id,
                     'TAXONOMY_PARENT_MAPPING_DRIFT')
        if leaf['id'] in ('sweater','cardigan'):
            _require(source is not None and source['category_id'] not in SOURCE_CATEGORY_IDS,
                     'PROJECT8_COVERAGE_DRIFT')
    _require(value['parent_eligibility'] == {top_name:['tee','hoodie','tank','sweatshirt']}
             and type(value['mask_required']) is bool and value['training_ready'] is False
             and all(value[k] == 'PENDING' for k in ('exp019_go','seg10_go','photo_stable')),
             'UNSUPPORTED_ROUTING_POLICY')
    return copy.deepcopy(value)


def _model(value):
    _fields(value, MODEL_KEYS, 'INVALID_MODEL_FIELDS')
    _require(value['model_id'] in ('cnn_subtype','transformer_subtype')
             and value['availability'] in ('ready','checkpoint_missing','load_failed')
             and _text(value['taxonomy_version']) and _sha(value['checkpoint_sha256'])
             and _sha(value['calibration_sha256'])
             and (value['calibration_selected_on'] is None or _text(value['calibration_selected_on'])),
             'INVALID_MODEL_METADATA')
    order = value['class_order']
    _require(isinstance(order,list) and 0 < len(order) <= 64
             and all(_text(x) for x in order) and len(set(order)) == len(order), 'INVALID_MODEL_CLASS_ORDER')
    _require(value['availability'] != 'checkpoint_missing' or value['checkpoint_sha256'] is None,
             'CHECKPOINT_STATE_CONTRADICTION')


def _instance(value, model, policy):
    _fields(value, INSTANCE_KEYS, 'INVALID_INSTANCE_FIELDS')
    _require(_text(value['garment_id']) and _text(value['category_name'])
             and type(value['category_id']) is int and value['category_id'] >= 0
             and _number(value['score'],True), 'INVALID_DETECTOR_METADATA')
    _require(value['requested_label'] is None or (isinstance(value['requested_label'],str)
             and value['requested_label'] in policy['taxonomy_class_order'] + ['unknown','out_of_scope']),
             'INVALID_REQUESTED_LABEL')
    ref = value['mask_reference']
    if ref is not None:
        _require(isinstance(ref,str) and bool(ref) and '\\' not in ref and ':' not in ref,
                 'UNSAFE_MASK_REFERENCE')
        path = PurePosixPath(ref)
        _require(not path.is_absolute() and path.as_posix() == ref
                 and all(p not in ('.','..','') for p in path.parts)
                 and path.suffix.lower() in ('.png','.jpg','.jpeg'), 'UNSAFE_MASK_REFERENCE')
    _require(value['execution'] in ('not_run','completed','failed'), 'INVALID_EXECUTION_STATUS')
    result = value['result']
    _require((value['execution'] == 'completed') == (result is not None), 'RESULT_EXECUTION_MISMATCH')
    if result is not None:
        _require(model['availability'] == 'ready', 'RESULT_WITHOUT_READY_MODEL')
        _fields(result, {'kind','values','calibration_status','ambiguous'}, 'INVALID_RESULT_FIELDS')
        _require(result['kind'] in ('logits','probabilities')
                 and result['calibration_status'] in ('calibrated','uncalibrated','not_available')
                 and type(result['ambiguous']) is bool, 'INVALID_RESULT_METADATA')
        scores = result['values']
        _require(isinstance(scores,list) and len(scores) == len(model['class_order'])
                 and all(_number(x,result['kind']=='probabilities') for x in scores), 'INVALID_SCORES')
        if result['kind'] == 'probabilities':
            _require(abs(sum(scores)-1) <= 1e-6, 'INVALID_PROBABILITY_SUM')
        else:
            _require(result['calibration_status'] == 'uncalibrated', 'LOGITS_CANNOT_CLAIM_CALIBRATION')


def _bbox(value):
    return (isinstance(value,list) and len(value)==4 and all(_number(x) for x in value)
            and min(value) >= 0 and value[0] < value[2] and value[1] < value[3])


def route_instance(instance, model, *, detector_namespace, policy=None):
    """Return an auditable decision; execution and calibration are caller metadata, not performed here."""
    policy = load_policy() if policy is None else _policy(policy)
    _model(model); _instance(instance,model,policy)
    _require(_text(detector_namespace), 'INVALID_DETECTOR_NAMESPACE')
    sub = dict(status='unavailable',label_id=None,confidence=None,raw_scores={},model=None,
               taxonomy_version=None,calibration_status='not_available',abstain_reason=None)
    decision = dict(garment_id=instance['garment_id'],eligible=False,include_instance=True,
                    source_category_id=None,status='unavailable',reason=None,subtype=sub)

    def fallback(status, reason, *, include=True):
        decision.update(status=status,reason=reason,include_instance=include)
        sub.update(status=status,abstain_reason=reason,label_id=None,confidence=None)
        return decision

    if detector_namespace != policy['detector_namespace']:
        return fallback('unavailable','DETECTOR_NAMESPACE_UNSUPPORTED',include=False)
    cid = instance['category_id']
    _require(cid < len(DETECTOR_NAMES) and instance['category_name'] == DETECTOR_NAMES[cid],
             'PARENT_MAPPING_MISMATCH')
    decision['source_category_id'] = SOURCE_CATEGORY_IDS[cid]
    if not _bbox(instance['bbox_xyxy']):
        return fallback('unavailable','INVALID_BBOX',include=False)
    allowed = policy['parent_eligibility'].get(instance['category_name'])
    if allowed is None:
        return fallback('not_applicable','PARENT_OUT_OF_SCOPE')
    decision['eligible'] = True
    requested = instance['requested_label']
    if requested == 'out_of_scope':
        return fallback('not_applicable','REQUEST_OUT_OF_SCOPE')
    if requested == 'unknown':
        return fallback('unknown','REQUEST_UNKNOWN')
    if requested is not None and requested not in allowed:
        return fallback('unknown','PARENT_SUBTYPE_CONFLICT')
    if requested is not None and requested not in policy['pilot_class_order']:
        return fallback('unavailable','MODEL_LABEL_UNSUPPORTED')
    if policy['mask_required'] and instance['mask_reference'] is None:
        return fallback('unavailable','MASK_REQUIRED')
    if model['availability'] == 'checkpoint_missing' or model['checkpoint_sha256'] is None:
        return fallback('unavailable','CHECKPOINT_MISSING')
    if model['availability'] == 'load_failed':
        return fallback('unavailable','MODEL_LOAD_FAILED')
    if model['taxonomy_version'] != policy['pilot_taxonomy_version']:
        return fallback('unavailable','MODEL_TAXONOMY_MISMATCH')
    if model['class_order'] != policy['pilot_class_order']:
        return fallback('unavailable','MODEL_CLASS_ORDER_MISMATCH')
    if instance['execution'] != 'completed':
        return fallback('unavailable','MODEL_NOT_RUN' if instance['execution']=='not_run' else 'INFERENCE_FAILED')
    result = instance['result']
    sub.update(model=model['model_id'],taxonomy_version=model['taxonomy_version'],
               calibration_status='uncalibrated')
    if result['kind'] == 'probabilities':
        sub['raw_scores'] = dict(zip(model['class_order'],result['values']))
    if result['calibration_status'] != 'calibrated' or result['kind'] != 'probabilities':
        return fallback('unknown','UNCALIBRATED_OUTPUT')
    if model['calibration_sha256'] is None or model['calibration_selected_on'] != 'calibration':
        return fallback('unknown','CALIBRATION_UNAVAILABLE')
    sub['calibration_status'] = 'calibrated'
    scores = result['values']; maximum = max(scores)
    if result['ambiguous'] or scores.count(maximum) != 1:
        return fallback('unknown','AMBIGUOUS_RESULT')
    label = model['class_order'][scores.index(maximum)]
    if label not in allowed or (requested is not None and requested != label):
        return fallback('unknown','PARENT_SUBTYPE_CONFLICT')
    sub.update(status='predicted',label_id=label,confidence=maximum,
               calibration_status='calibrated',abstain_reason=None)
    decision.update(status='predicted',reason='CALIBRATED_RESULT')
    return decision


def route_frame(frame, model, *, policy=None):
    """Build a new E02 observation from strict D06 detector metadata; never invent instances."""
    policy = load_policy() if policy is None else _policy(policy)
    _model(model)
    _fields(frame, {'schema_version','image_id','source_kind','detector','instances'}, 'INVALID_FRAME_FIELDS')
    _require(frame['schema_version']=='d06-routing-input-v1' and _text(frame['image_id'])
             and frame['source_kind'] in ('mock','photo','video') and isinstance(frame['instances'],list),
             'INVALID_FRAME_METADATA')
    det = frame['detector']
    _fields(det, {'model','version','category_namespace','status','checkpoint_sha256','crop_policy'},
            'INVALID_DETECTOR_FIELDS')
    _require(all(_text(det[k]) for k in ('model','version','category_namespace','crop_policy'))
             and det['status'] in ('available','miss','unavailable') and _sha(det['checkpoint_sha256']),
             'INVALID_DETECTOR_METADATA')
    _require(det['status']=='available' or not frame['instances'], 'DETECTOR_STATUS_INSTANCE_CONTRADICTION')
    notes = [VERSION,'PARTIAL_TAXONOMY_COVERAGE:4_OF_6','training_ready=false',
             'EXP019-GO=PENDING','SEG10-GO=PENDING','PHOTO-STABLE=PENDING',
             'POLICY_SHA256:'+hashlib.sha256(json.dumps(policy,sort_keys=True,separators=(',',':')).encode()).hexdigest()]
    if frame['source_kind']=='mock':
        notes.append('SYNTHETIC_METADATA_NOT_REAL_INFERENCE')
    if det['category_namespace'] != policy['detector_namespace']:
        notes.append('DETECTOR_NAMESPACE_UNSUPPORTED')
    if not frame['instances']:
        notes.append('DETECTOR_UNAVAILABLE' if det['status']=='unavailable' else 'DETECTION_MISS')
    observations, decisions, seen = [], [], set()
    for item in frame['instances']:
        decision = route_instance(item,model,detector_namespace=det['category_namespace'],policy=policy)
        _require(item['garment_id'] not in seen, 'DUPLICATE_GARMENT_ID')
        seen.add(item['garment_id']); decisions.append(decision)
        if not decision['include_instance']:
            notes.append(decision['reason']+':'+item['garment_id'])
            continue
        warnings = [decision['reason'],'PARTIAL_TAXONOMY_COVERAGE:4_OF_6']
        if item['mask_reference'] is None:
            warnings.append('BBOX_ONLY_NO_MASK_PIXEL_VERIFICATION')
        if item['result'] is not None and item['result']['kind']=='logits':
            warnings.append('RAW_LOGITS_OMITTED_FROM_E02')
        observations.append(dict(garment_id=item['garment_id'],
            detector=dict(model=det['model'],version=det['version'],category_id=decision['source_category_id'],
                          category_name=item['category_name'],score=item['score'],
                          bbox_xyxy=copy.deepcopy(item['bbox_xyxy']),mask_reference=item['mask_reference']),
            subtype=copy.deepcopy(decision['subtype']),attributes=[],colors=[],warnings=warnings))
    used = any(d['subtype']['model'] is not None for d in decisions)
    observation = dict(schema_version='garment-observation-v1',image_id=frame['image_id'],
                       source_kind=frame['source_kind'],instances=observations,
                       provenance=dict(crop_policy=det['crop_policy'],detector_checkpoint_sha256=det['checkpoint_sha256'],
                                       subtype_checkpoint_sha256=model['checkpoint_sha256'] if used else None,
                                       attribute_checkpoint_sha256_by_model={},notes=notes))
    validate_observation(observation)
    return dict(schema_version=VERSION,observation=observation,decisions=decisions,
                training_ready=False,exp019_go='PENDING',seg10_go='PENDING',photo_stable='PENDING')
