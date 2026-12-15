"""Strict metadata validation; no tensor, image, model or checkpoint loading."""
import copy
import hashlib
import json
import math
from pathlib import Path

from src.subtype_data.manifest import safe_path, valid_sha
from src.subtype_models.cnn.labels import CNNLabelSpec
from .identity import canonical_bytes, make_binding, require, validate_binding

VERSION = 'f01-model-contracts-v1'
INPUT_VERSION = 'f01-model-input-v1'
LABELS = CNNLabelSpec().leaves
TAXONOMY = CNNLabelSpec().version
ROOT = Path(__file__).resolve().parents[2]
# B08: additive, versioned subtype taxonomies. The B01 pilot (4 leaves) stays the default for
# 'cnn_subtype'/'transformer_subtype'; the v10b EfficientNet-B0 subtype head publishes the
# 18-code class-structure-v1 order under its own model namespace and preprocessing reference.
CLASS_STRUCTURE_V1 = 'class-structure-v1'
_CLASS_STRUCTURE = json.loads((ROOT / 'configs/class_structure_v1.json').read_text(encoding='utf-8'))
CLASS_STRUCTURE_LABELS = tuple(c['code'] for c in _CLASS_STRUCTURE['classes'])
SUBTYPE_TAXONOMIES = {
    TAXONOMY: dict(labels=LABELS, preprocessing='configs/crop_preprocessing_v1.json'),
    CLASS_STRUCTURE_V1: dict(labels=CLASS_STRUCTURE_LABELS, preprocessing='configs/b08_subtype_preprocessing_v1.json'),
}
SUBTYPE_MODEL_TAXONOMY = {'cnn_subtype': TAXONOMY, 'transformer_subtype': TAXONOMY,
                          'efficientnet_b0_subtype_v10b': CLASS_STRUCTURE_V1,
                          'dinov2_vits14_subtype_v10b_ensemble': CLASS_STRUCTURE_V1}
# C08: a model whose preprocessing differs from its taxonomy default (DINOv2 ensemble: one member at 280 px).
SUBTYPE_MODEL_PREPROCESSING = {'dinov2_vits14_subtype_v10b_ensemble': 'configs/c08_dinov2_ensemble_preprocessing_v1.json'}
SUBTYPE_MODELS = set(SUBTYPE_MODEL_TAXONOMY)
DETECTOR_NAMES = ('shirt, blouse', 'top, t-shirt, sweatshirt', 'jacket', 'pants', 'shorts', 'skirt', 'coat', 'dress')
SOURCE_CATEGORY_IDS = (0, 1, 4, 6, 7, 8, 9, 10)
ATTRIBUTE_FILES = {'efficientnet_attribute19': 'configs/exp004_weak_policy_v1.draft.json',
                   'dinov2_attribute30': 'configs/attribute_mapping.json'}
PROVENANCE_FIELDS = {'checkpoint_sha256', 'preprocessing_version', 'preprocessing_sha256', 'crop_policy'}


def object_fields(value, fields, where):
    require(isinstance(value, dict) and set(value) == set(fields), where + ': exact fields required')
    return value


def text(value, where):
    require(isinstance(value, str) and bool(value.strip()), where + ': nonempty string required')


def number(value, where, probability=False):
    require(type(value) in (int, float) and math.isfinite(value), where + ': finite number required')
    require(not probability or 0 <= value <= 1, where + ': score outside [0,1]')


def metadata_file(name):
    raw = (ROOT / name).read_bytes()
    return json.loads(raw.decode('utf-8')), hashlib.sha256(raw).hexdigest()


def attribute_mapping(model):
    require(model in ATTRIBUTE_FILES, 'Unknown attribute model namespace')
    data, sha = metadata_file(ATTRIBUTE_FILES[model])
    if model == 'efficientnet_attribute19':
        ids = data['attribute_ids']
        require(len(ids) == 19 and data['version'] == 'exp004-category-proposal-weak-v1', 'Unsupported CNN attribute mapping')
    else:
        mapping = data['id_to_idx']
        require(data['num_attributes'] == 30 and sorted(mapping.values()) == list(range(30)), 'Invalid DINO attribute mapping')
        ids = [int(k) for k, v in sorted(mapping.items(), key=lambda kv: kv[1])]
    require(len(set(ids)) == len(ids) and all(type(x) is int and x >= 0 for x in ids), 'Invalid source attribute IDs')
    return ids, sha


def subtype_taxonomy(model_id):
    require(model_id in SUBTYPE_MODEL_TAXONOMY, 'Unknown subtype model namespace')
    version = SUBTYPE_MODEL_TAXONOMY[model_id]
    return version, SUBTYPE_TAXONOMIES[version]


def validate_provenance(value, available=True, subtype=False, taxonomy=TAXONOMY, preprocessing=None):
    object_fields(value, PROVENANCE_FIELDS, 'model provenance')
    if not available:
        require(all(v is None for v in value.values()), 'Unavailable model cannot claim artifact provenance')
        return
    require(valid_sha(value['checkpoint_sha256']) and valid_sha(value['preprocessing_sha256']), 'Missing checkpoint/preprocessing SHA')
    text(value['preprocessing_version'], 'preprocessing version'); text(value['crop_policy'], 'crop policy')
    if subtype:
        config, sha = metadata_file(preprocessing or SUBTYPE_TAXONOMIES[taxonomy]['preprocessing'])
        require((value['preprocessing_version'], value['preprocessing_sha256'], value['crop_policy']) ==
                (config['version'], sha, config['crop_policy_version']), 'A05 preprocessing reference mismatch')


def validate_calibration(value):
    object_fields(value, {'status', 'artifact_sha256', 'selected_on'}, 'calibration')
    require(value['status'] in {'calibrated', 'uncalibrated', 'not_available'}, 'Unknown calibration status')
    if value['status'] == 'calibrated':
        require(valid_sha(value['artifact_sha256']) and value['selected_on'] == 'calibration', 'Calibration artifact/split required')
    else:
        require(value['artifact_sha256'] is None and value['selected_on'] is None, 'Unverified calibration cannot invent an artifact')


def bound(value, expected):
    validate_binding(value)
    require(value == expected, 'Model/image/instance binding mismatch')


def validate_subtype(s, binding):
    object_fields(s, {'binding', 'model_id', 'status', 'class_id', 'label', 'class_order', 'taxonomy_version',
                     'scores', 'confidence', 'calibration', 'provenance', 'abstain_reason'}, 'subtype')
    bound(s['binding'], binding)
    require(s['model_id'] in SUBTYPE_MODELS, 'Subtype model/label order/taxonomy mismatch')
    taxonomy, spec = subtype_taxonomy(s['model_id'])
    labels = list(spec['labels'])
    count = len(labels)
    require(s['class_order'] == labels and s['taxonomy_version'] == taxonomy,
            'Subtype model/label order/taxonomy mismatch')
    require(s['status'] in {'predicted', 'unknown', 'unavailable', 'not_applicable'}, 'Invalid subtype state')
    inactive = s['status'] in {'unavailable', 'not_applicable'}
    validate_provenance(s['provenance'], not inactive, subtype=not inactive, taxonomy=taxonomy,
                        preprocessing=SUBTYPE_MODEL_PREPROCESSING.get(s['model_id']))
    validate_calibration(s['calibration'])
    score = object_fields(s['scores'], {'kind', 'values'}, 'subtype scores')
    require(score['kind'] in {'logits', 'probabilities', 'none'} and isinstance(score['values'], list), 'Invalid score kind/values')
    if inactive:
        require(score == dict(kind='none', values=[]) and s['calibration']['status'] == 'not_available', 'Unavailable subtype has scores')
    else:
        require(score['kind'] != 'none' and len(score['values']) == count,
                'Expected four subtype scores' if count == 4 else f'Expected {count} subtype scores')
        for v in score['values']:
            number(v, 'subtype score', score['kind'] == 'probabilities')
        if score['kind'] == 'probabilities':
            require(abs(sum(score['values']) - 1) <= 1e-6, 'Subtype probabilities do not sum to one')
        else:
            require(s['calibration']['status'] == 'uncalibrated', 'Raw logits are not calibrated probabilities')
    if s['status'] == 'predicted':
        require(type(s['class_id']) is int and 0 <= s['class_id'] < count and s['label'] == labels[s['class_id']], 'Subtype class ID/label mismatch')
        require(score['kind'] == 'probabilities' and s['calibration']['status'] == 'calibrated', 'Predicted subtype requires calibrated probabilities')
        index = max(range(count), key=score['values'].__getitem__)
        number(s['confidence'], 'subtype confidence', True)
        require(s['class_id'] == index and abs(s['confidence'] - score['values'][index]) < 1e-9
                and s['abstain_reason'] is None, 'Prediction/argmax/confidence mismatch')
    else:
        require(s['class_id'] is None and s['label'] is None and s['confidence'] is None, 'Abstaining subtype must not force a label')
        text(s['abstain_reason'], 'abstain reason')
    return s


def validate_attributes(a, binding):
    object_fields(a, {'binding', 'model_id', 'status', 'attribute_namespace', 'attribute_ids', 'mapping_sha256', 'scores',
                     'thresholds', 'decisions', 'ground_truth', 'ground_truth_references', 'calibration', 'provenance'}, 'attributes')
    bound(a['binding'], binding)
    ids, sha = attribute_mapping(a['model_id'])
    require(isinstance(a['attribute_ids'], list) and all(type(x) is int for x in a['attribute_ids']),
            'Attribute IDs must be exact integers')
    require(a['attribute_namespace'] == 'fashionpedia2020-attributes' and a['attribute_ids'] == ids
            and a['mapping_sha256'] == sha, 'Attribute ID/index mapping mismatch')
    require(a['status'] in {'available', 'unavailable'}, 'Invalid attribute availability')
    available = a['status'] == 'available'
    validate_provenance(a['provenance'], available); validate_calibration(a['calibration'])
    for key in ('scores', 'thresholds', 'decisions', 'ground_truth', 'ground_truth_references'):
        require(isinstance(a[key], list) and len(a[key]) == len(ids), 'Attribute vector size mismatch: ' + key)
    if not available:
        require(a['calibration']['status'] == 'not_available', 'Unavailable attribute model has calibration')
    for score, threshold, decision, gt, ref in zip(a['scores'], a['thresholds'], a['decisions'], a['ground_truth'], a['ground_truth_references']):
        if score is not None: number(score, 'attribute score', True)
        if threshold is not None: number(threshold, 'attribute threshold', True)
        require(decision in {'positive_weak', 'unknown', 'not_applicable', 'unavailable'}, 'Attribute decision cannot imply verified negative')
        require(gt in {'positive', 'negative', 'missing', 'unknown', 'not_applicable'}, 'Invalid ground truth state')
        if gt in {'positive', 'negative'}: text(ref, 'ground truth evidence reference')
        else: require(ref is None, 'Unverified GT cannot claim evidence')
        if not available:
            require(score is None and threshold is None and decision == 'unavailable', 'Unavailable model invented attribute scores')
        elif decision == 'positive_weak':
            require(score is not None and threshold is not None and score >= threshold
                    and a['calibration']['status'] == 'calibrated', 'Weak positive requires calibrated threshold')
        elif decision == 'not_applicable':
            require(score is None and threshold is None, 'Not-applicable attribute must not invent numeric evidence')
        else:
            require(decision != 'unavailable', 'Available model cannot use unavailable row state')


def validate_result(r):
    object_fields(r, {'schema_version', 'image', 'detector_run', 'instances', 'experiment_provenance',
                      'training_ready', 'exp019_go', 'seg10_go'}, 'F01 result')
    require(r['schema_version'] == VERSION, 'Unsupported F01 schema version')
    require(r['training_ready'] is False and r['exp019_go'] == r['seg10_go'] == 'PENDING', 'F01 cannot grant training GO')
    image = object_fields(r['image'], {'image_id', 'source_sha256', 'width', 'height', 'source_kind', 'detector_run_id'}, 'image')
    require(valid_sha(image['source_sha256']) and image['image_id'] == 'image:' + image['source_sha256'], 'Image SHA/ID mismatch')
    require(all(type(image[k]) is int and image[k] > 0 for k in ('width', 'height')), 'Invalid image dimensions')
    require(image['source_kind'] in {'mock', 'photo', 'video'}, 'Invalid source kind'); text(image['detector_run_id'], 'detector run ID')
    run = object_fields(r['detector_run'], {'model_id', 'version', 'status', 'provenance'}, 'detector run')
    require(run['model_id'] in {'rfdetr', 'yolo'} and run['status'] in {'available', 'miss', 'unavailable'}, 'Invalid detector run')
    text(run['version'], 'detector version'); validate_provenance(run['provenance'], run['status'] != 'unavailable')
    require(isinstance(r['instances'], list), 'Instances must be an array')
    require(bool(r['instances']) == (run['status'] == 'available'), 'Detector availability/instance count mismatch')
    if r['experiment_provenance'] is not None:
        ref = object_fields(r['experiment_provenance'], {'schema_version', 'record_sha256'}, 'F11 reference')
        require(ref['schema_version'] == 'experiment-provenance-v1' and valid_sha(ref['record_sha256']), 'Invalid F11 reference')
    seen = set()
    for i in r['instances']:
        object_fields(i, {'binding', 'instance_index', 'detector', 'subtypes', 'attributes', 'colors', 'warnings'}, 'instance')
        binding = make_binding(image['source_sha256'], image['detector_run_id'], i['instance_index'])
        bound(i['binding'], binding)
        require(binding['garment_id'] not in seen, 'Duplicate garment_id/instance index'); seen.add(binding['garment_id'])
        d = object_fields(i['detector'], {'binding', 'category_namespace', 'category_id', 'source_category_id',
             'category_name', 'parent_category', 'score', 'bbox_xyxy', 'mask_reference'}, 'detector')
        bound(d['binding'], binding)
        cid = d['category_id']
        require(type(cid) is int and 0 <= cid < 8 and d['category_namespace'] == 'project8-fashionpedia-v1', 'Invalid detector category namespace/index')
        require(type(d['source_category_id']) is int and d['source_category_id'] == SOURCE_CATEGORY_IDS[cid]
                and d['category_name'] == d['parent_category'] == DETECTOR_NAMES[cid], 'Detector/source/parent category mismatch')
        number(d['score'], 'detector confidence', True)
        box = d['bbox_xyxy']
        require(isinstance(box, list) and len(box) == 4, 'Invalid bbox shape')
        for x in box: number(x, 'bbox')
        require(0 <= box[0] < box[2] <= image['width'] and 0 <= box[1] < box[3] <= image['height'], 'Invalid bbox geometry')
        mask = d['mask_reference']
        require(mask is None or (safe_path(mask) and Path(mask).suffix.lower() in {'.png', '.jpg', '.jpeg'}), 'Unsafe mask reference')
        for field, validator in (('subtypes', validate_subtype), ('attributes', validate_attributes)):
            require(isinstance(i[field], list), 'Model results must be arrays')
            models = set()
            for value in i[field]:
                validator(value, binding)
                require(value['model_id'] not in models, 'Duplicate model namespace'); models.add(value['model_id'])
        require(isinstance(i['colors'], list), 'Colors must be an array')
        colors = set(); coverage = {}
        for c in i['colors']:
            object_fields(c, {'binding', 'name', 'coverage', 'method', 'status'}, 'color'); bound(c['binding'], binding)
            text(c['name'], 'color name'); text(c['method'], 'color method')
            key = c['name'], c['method']
            require(key not in colors, 'Duplicate color'); colors.add(key)
            require(c['status'] in {'estimated', 'unknown'}, 'Invalid color state')
            if c['status'] == 'estimated':
                number(c['coverage'], 'color coverage', True)
                coverage[c['method']] = coverage.get(c['method'], 0) + c['coverage']
            else: require(c['coverage'] is None, 'Unknown color has no measured coverage')
        require(all(v <= 1 + 1e-6 for v in coverage.values()), 'Color coverage exceeds image fraction')
        require(isinstance(i['warnings'], list) and all(isinstance(x, str) and x.strip() for x in i['warnings']), 'Invalid warnings')
    return r


def validate_input(v):
    object_fields(v, {'schema_version', 'model_id', 'bindings', 'shape', 'dtype', 'preprocessing', 'training_ready'}, 'model input')
    require(v['schema_version'] == INPUT_VERSION and v['model_id'] in SUBTYPE_MODELS and v['training_ready'] is False, 'Invalid input version/model/gate')
    require(isinstance(v['bindings'], list) and bool(v['bindings']), 'Empty input batch')
    seen = set()
    for b in v['bindings']:
        validate_binding(b); require(b['garment_id'] not in seen, 'Duplicate batch binding'); seen.add(b['garment_id'])
    require(isinstance(v['shape'], list) and all(type(x) is int for x in v['shape'])
            and v['shape'] == [len(v['bindings']), 3, 224, 224] and v['dtype'] == 'float32', 'Expected float32 [B,3,224,224]')
    validate_provenance(v['preprocessing'], subtype=True, taxonomy=subtype_taxonomy(v['model_id'])[0],
                        preprocessing=SUBTYPE_MODEL_PREPROCESSING.get(v['model_id']))
    return v


def canonical_result_bytes(value):
    validate_result(value)
    r = copy.deepcopy(value)
    r['instances'].sort(key=lambda i: i['instance_index'])
    for i in r['instances']:
        for field in ('subtypes', 'attributes'): i[field].sort(key=lambda x: x['model_id'])
        i['colors'].sort(key=lambda c: (c['name'], c['method']))
    return canonical_bytes(r)
