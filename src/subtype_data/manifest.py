"""A05 immutable metadata contract. Source labels and bbox semantics remain unverified."""

from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

VERSION = 'crop-subtype-manifest-v1'
CROP_POLICY = 'exp019-unshifted-half-open-rgb-v1'
SOURCE_CONVENTION = 'SOURCE_XYXY_ORIGIN_ENDPOINT_NOT_VERIFIED'
CLASS_NAMES = ('tee', 'hoodie', 'sweater', 'cardigan')
SOURCE_CLASSES = ('Tee', 'Hoodie', 'Sweater', 'Cardigan')
CATEGORY_IDS = (18, 10, 16, 6)
ROLES = ('train', 'calibration', 'validation', 'test')
PURPOSE_ROLES = {'training': 'train', 'calibration': 'calibration',
                 'model_selection': 'validation', 'final_evaluation': 'test'}
PREPROCESSING_CONFIG = 'crop_preprocessing_v1.json'
FIELDS = frozenset('manifest_version sample_id crop_id source_image_path source_image_sha256 '
    'decoded_rgb_sha256 source_category_id source_category_name subtype_class_id subtype_class_name '
    'original_split assigned_role source_bbox_xyxy bbox_xyxy bbox_coordinate_convention crop_bbox_xyxy '
    'crop_policy_version bbox_semantics_status image_width image_height exact_group_id product_group_id '
    'product_folder_proxy source_annotation_id provenance exclusion_status exclusion_reason label_status '
    'human_decision license_status quality_flags near_search_coverage training_ready training_eligible'.split())


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def safe_path(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value:
        return False
    p = PurePosixPath(value)
    reserved = {'CON', 'PRN', 'AUX', 'NUL'} | {f'{s}{i}' for s in ('COM', 'LPT') for i in range(1, 10)}
    return (not p.is_absolute() and str(p) == value and all(
        part not in {'.', '..', ''} and not part.endswith((' ', '.'))
        and part.split('.')[0].upper() not in reserved
        and not any(ord(c) < 32 or c in '<>"|?*' for c in part) for part in p.parts))


def sample_id(path):
    if not safe_path(path) or not path.startswith('img/') or not path.endswith('.jpg'):
        raise ValueError('Unsafe or unsupported source image path')
    return 'dfcap:' + hashlib.sha256(path.encode('utf-8')).hexdigest()


def convert_bbox(box, convention, width, height):
    """Explicit conversion only: no guessed origin, clamping, rounding or padding."""
    if (type(width) is not int or type(height) is not int or min(width, height) <= 0
            or not isinstance(box, (list, tuple)) or len(box) != 4
            or any(type(n) is not int for n in box)):
        raise ValueError('Invalid bbox or image dimensions')
    x1, y1, x2, y2 = box
    if convention == 'one_based_inclusive':
        x1 -= 1; y1 -= 1
    elif convention != 'zero_based_half_open':
        raise ValueError('Coordinate convention must be explicit')
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError('Bbox outside image or nonpositive area')
    return [x1, y1, x2, y2]


def crop_id(rgb_sha, box):
    if not valid_sha(rgb_sha):
        raise ValueError('Invalid decoded RGB hash')
    payload = dict(decoded_rgb_sha256=rgb_sha, crop_bbox_xyxy=list(box), crop_policy_version=CROP_POLICY)
    return 'dfcrop:' + hashlib.sha256(canonical_bytes(payload)).hexdigest()


def adapt_record(source, provenance):
    """Copy an EXP-019 source row; never correct coordinates, labels, roles or IDs."""
    if not isinstance(source['quality_flags'], list):
        raise ValueError('Source quality flags must be an array')
    i = SOURCE_CLASSES.index(source['source_class'])
    if (source['source_category_id'] != CATEGORY_IDS[i] or source['draft_class_index'] != i
            or source['manifest_version'] != 'exp019-crop-group-safe-source-label-draft-v1'
            or source['bbox_format'] != 'xyxy_exclusive'
            or source['training_ready'] is not False or source['training_eligible'] is not False
            or source['human_decision'] != 'UNREVIEWED' or source['source_annotation_id'] is not None):
        raise ValueError('Invalid EXP-019 source contract')
    box = list(source['bbox_xyxy'])
    r = dict(manifest_version=VERSION, sample_id=source['sample_id'],
        crop_id=crop_id(source['decoded_rgb_sha256'], box), source_image_path=source['source_path'],
        source_image_sha256=source['source_sha256'], decoded_rgb_sha256=source['decoded_rgb_sha256'],
        source_category_id=source['source_category_id'], source_category_name=source['source_class'],
        subtype_class_id=i, subtype_class_name=CLASS_NAMES[i], original_split=source['official_split'],
        assigned_role=source['assigned_role'], source_bbox_xyxy=box.copy(), bbox_xyxy=box.copy(),
        bbox_coordinate_convention=SOURCE_CONVENTION, crop_bbox_xyxy=box.copy(),
        crop_policy_version=CROP_POLICY, bbox_semantics_status='NOT_VERIFIED',
        image_width=source['image_width'], image_height=source['image_height'],
        exact_group_id=source['exact_group_id'], product_group_id='UNKNOWN',
        product_folder_proxy=source['product_folder_proxy'], source_annotation_id=None,
        provenance=json.loads(canonical_bytes(provenance)), exclusion_status=source['status'],
        exclusion_reason=source['exclusion_reason'], label_status=source['label_status'],
        human_decision=source['human_decision'], license_status=source['license_status'],
        quality_flags=list(source['quality_flags']), near_search_coverage=source['near_search_coverage'],
        training_ready=False, training_eligible=False)
    validate_record(r)
    return r


def validate_record(r):
    if not isinstance(r, dict) or set(r) != FIELDS:
        raise ValueError('Missing or extra manifest fields')
    if r['manifest_version'] != VERSION or r['crop_policy_version'] != CROP_POLICY:
        raise ValueError('Unsupported manifest/crop version')
    if r['sample_id'] != sample_id(r['source_image_path']):
        raise ValueError('Sample ID mismatch')
    if not valid_sha(r['source_image_sha256']) or not valid_sha(r['decoded_rgb_sha256']):
        raise ValueError('Invalid image hash')
    i = r['subtype_class_id']
    if type(i) is not int or not 0 <= i < 4 or (r['source_category_id'], r['source_category_name'], r['subtype_class_name']) != (CATEGORY_IDS[i], SOURCE_CLASSES[i], CLASS_NAMES[i]):
        raise ValueError('Class order/category mismatch')
    if type(r['source_category_id']) is not int:
        raise ValueError('Category ID must be integer')
    box = convert_bbox(r['source_bbox_xyxy'], 'zero_based_half_open', r['image_width'], r['image_height'])
    for field in ('bbox_xyxy', 'crop_bbox_xyxy'):
        if not isinstance(r[field], list):
            raise ValueError('Bbox fields must be integer arrays')
        convert_bbox(r[field], 'zero_based_half_open', r['image_width'], r['image_height'])
    if r['bbox_xyxy'] != box or r['crop_bbox_xyxy'] != box:
        raise ValueError('Original/provisional crop coordinates changed')
    if r['bbox_coordinate_convention'] != SOURCE_CONVENTION or r['bbox_semantics_status'] != 'NOT_VERIFIED':
        raise ValueError('Source coordinate semantics cannot be promoted')
    if r['exact_group_id'] != 'exact-rgb:' + r['decoded_rgb_sha256'] or r['crop_id'] != crop_id(r['decoded_rgb_sha256'], box):
        raise ValueError('Exact group/crop identity mismatch')
    if (r['product_group_id'] != 'UNKNOWN' or r['source_annotation_id'] is not None
            or r['product_folder_proxy'] != str(PurePosixPath(r['source_image_path']).parent)):
        raise ValueError('Invented annotation/product identity')
    if (r['training_ready'] is not False or r['training_eligible'] is not False
            or r['human_decision'] != 'UNREVIEWED' or r['license_status'] != 'NOT_VERIFIED'
            or r['label_status'] != 'SOURCE_ONLY_NOT_HUMAN_VERIFIED' or r['near_search_coverage'] != 'PARTIAL'):
        raise ValueError('Unverified evidence/training gate changed')
    if not isinstance(r['quality_flags'], list) or any(not isinstance(x, str) for x in r['quality_flags']):
        raise ValueError('Invalid quality flags')
    provenance = r['provenance']
    if (not isinstance(provenance, dict) or set(provenance) != {'source_record_reference', 'source_archive_sha256', 'source_metadata'}
            or not isinstance(provenance['source_record_reference'], str) or not provenance['source_record_reference']
            or not valid_sha(provenance['source_archive_sha256']) or not isinstance(provenance['source_metadata'], dict)
            or not provenance['source_metadata'] or not all(valid_sha(x) for x in provenance['source_metadata'].values())):
        raise ValueError('Missing or malformed provenance')
    if r['original_split'] not in ('train', 'val', 'test'):
        raise ValueError('Invalid original split')
    if r['exclusion_status'] == 'EXCLUDED_EXACT_LEAKAGE':
        if r['assigned_role'] is not None or r['exclusion_reason'] != 'LOWER_PRIORITY_SOURCE_SPLIT_SAME_EXACT_IMAGE':
            raise ValueError('Invalid exclusion')
    elif r['exclusion_status'] == 'DRAFT_SOURCE_LABEL_ONLY':
        expected = {'train': ('train', 'calibration'), 'val': ('validation',), 'test': ('test',)}
        if r['assigned_role'] not in expected[r['original_split']] or r['exclusion_reason'] is not None:
            raise ValueError('Role/source split mismatch')
    else:
        raise ValueError('Unknown exclusion status')
    return r


def validate_records(records):
    ids, paths, raw_roles, rgb_roles, raw_identity, crops = set(), set(), {}, {}, {}, {}
    rgb_dimensions = {}
    role_counts, class_counts = Counter(), Counter()
    excluded = aliases = total = 0
    for r in records:
        validate_record(r); total += 1
        sid, path, role = r['sample_id'], r['source_image_path'], r['assigned_role']
        if sid in ids or path.casefold() in paths:
            raise ValueError('Duplicate sample ID or casefold source path')
        ids.add(sid); paths.add(path.casefold())
        image_identity = (r['decoded_rgb_sha256'], r['image_width'], r['image_height'])
        dimensions = (r['image_width'], r['image_height'])
        if rgb_dimensions.setdefault(r['exact_group_id'], dimensions) != dimensions:
            raise ValueError('Inconsistent RGB group dimensions')
        previous = raw_identity.setdefault(r['source_image_sha256'], image_identity)
        if previous != image_identity:
            raise ValueError('Inconsistent raw SHA to RGB/dimension mapping')
        signature = (image_identity, tuple(r['crop_bbox_xyxy']), r['crop_policy_version'])
        crop = (signature, r['subtype_class_id'])
        if r['crop_id'] in crops:
            if crops[r['crop_id']][0] != signature:
                raise ValueError('crop ID collision')
            if crops[r['crop_id']][1] != r['subtype_class_id']:
                raise ValueError('Same crop has conflicting class labels')
            aliases += 1
        crops[r['crop_id']] = crop
        if role is None:
            excluded += 1
            continue
        for key, mapping in ((r['source_image_sha256'], raw_roles), (r['exact_group_id'], rgb_roles)):
            if key in mapping and mapping[key] != role:
                raise ValueError('Exact image cross-role leakage')
            mapping[key] = role
        role_counts[role] += 1; class_counts[(r['subtype_class_name'], role)] += 1
    return dict(records=total, retained=total-excluded, excluded=excluded, role_counts=dict(role_counts),
        class_role_counts={c: {role: class_counts[c, role] for role in ROLES} for c in CLASS_NAMES},
        unique_exact_groups=len(rgb_roles), crop_alias_records=aliases, unique_crops=len(crops), training_ready=False)


def write_jsonl(path, records):
    rows = sorted(records, key=lambda r: (r['source_image_path'], r['sample_id']))
    with Path(path).open('xb') as stream:
        for r in rows:
            validate_record(r)
            stream.write(canonical_bytes(r) + b'\n')
    return digest(path)


def _json_object(raw, description):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate {description} JSON key')
            result[key] = value
        return result

    value = json.loads(raw.decode('utf-8'), object_pairs_hook=unique_keys)
    if not isinstance(value, dict):
        raise ValueError(f'Expected {description} JSON object')
    return value


def _validate_bundle_preprocessing(directory, bundle):
    """Bind the bundle's config bytes to its pin and the existing four-class v1 contract."""
    hashes = bundle.get('artifact_hashes')
    if not isinstance(hashes, dict) or not valid_sha(hashes.get(PREPROCESSING_CONFIG)):
        raise ValueError('Missing or invalid preprocessing config SHA-256')
    try:
        raw = (directory / PREPROCESSING_CONFIG).read_bytes()
    except OSError as exc:
        raise ValueError('Missing or unreadable preprocessing config artifact') from exc
    if hashlib.sha256(raw).hexdigest() != hashes[PREPROCESSING_CONFIG]:
        raise ValueError('Preprocessing config artifact hash mismatch')
    config = _json_object(raw, 'preprocessing config')
    profile = dict(size=[224, 224], interpolation='bilinear', resize='stretch', padding=False,
                   mean=[.485, .456, .406], std=[.229, .224, .225])
    expected = dict(version='crop-preprocessing-v1', manifest_version=VERSION,
        class_order=list(CLASS_NAMES), crop_policy_version=CROP_POLICY,
        source_bbox_semantics='NOT_VERIFIED', train_augmentation='no-augmentation-v1',
        eval_augmentation='none', training_ready=False,
        profiles={name: profile for name in ('efficientnet_b0', 'dinov2_vits14')})
    if (config != expected or config.get('training_ready') is not False
            or bundle.get('crop_policy_version', CROP_POLICY) != CROP_POLICY):
        raise ValueError('Unsupported A05 preprocessing contract or class order')
    # JSON equality alone treats false/0 and true/1 as aliases.
    for configured in config['profiles'].values():
        if (configured['padding'] is not False
                or any(type(n) is not int for n in configured['size'])):
            raise ValueError('Unsupported A05 preprocessing contract field types')


def load_manifest(bundle_dir, role, *, purpose):
    """Read one role's metadata plus its pinned, validated v1 preprocessing config.

    This is metadata preparation, not authorization to train. Callers must respect
    training_ready=false and the separate EXP019-GO gate.
    """
    if role not in ROLES or PURPOSE_ROLES.get(purpose) != role:
        raise ValueError('Manifest purpose/role mismatch')
    directory = Path(bundle_dir)
    bundle = _json_object((directory / 'bundle.json').read_bytes(), 'manifest bundle')
    if bundle.get('manifest_version') != VERSION or bundle.get('training_ready') is not False:
        raise ValueError('Unsupported or promoted manifest bundle')
    _validate_bundle_preprocessing(directory, bundle)
    path = directory / f'{role}_manifest.jsonl'
    expected = bundle.get('artifact_hashes', {}).get(path.name)
    # Read once: the parsed bytes must be exactly the bytes whose hash was checked.
    raw = path.read_bytes()
    if not valid_sha(expected) or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Manifest artifact hash mismatch')
    rows = [json.loads(line) for line in raw.decode('utf-8').splitlines()]
    validate_records(rows)
    keys = [(r['source_image_path'], r['sample_id']) for r in rows]
    if keys != sorted(keys) or any(r['assigned_role'] != role for r in rows):
        raise ValueError('Manifest order or role mismatch')
    return rows
