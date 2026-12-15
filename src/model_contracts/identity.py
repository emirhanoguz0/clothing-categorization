"""Typed, deterministic inference identities. Never creates dataset sample/crop IDs."""
import hashlib
import json

from src.subtype_data.manifest import valid_sha


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def make_binding(source_sha256, detector_run_id, instance_index):
    require(valid_sha(source_sha256), 'Invalid image byte SHA-256')
    require(isinstance(detector_run_id, str) and bool(detector_run_id.strip()), 'Missing detector run identity')
    require(type(instance_index) is int and instance_index >= 0, 'Invalid instance index')
    image_id = 'image:' + source_sha256
    gid = 'garment:' + hashlib.sha256(canonical_bytes([image_id, detector_run_id, instance_index])).hexdigest()
    return dict(identity_kind='inference-instance-v1', image_id=image_id, garment_id=gid, instance_id=gid)


def validate_binding(value):
    require(isinstance(value, dict) and set(value) == {'identity_kind', 'image_id', 'garment_id', 'instance_id'},
            'Invalid inference binding fields')
    require(value['identity_kind'] == 'inference-instance-v1', 'Dataset/live identity types differ')
    for field, prefix in (('image_id', 'image:'), ('garment_id', 'garment:')):
        v = value[field]
        require(isinstance(v, str) and v.startswith(prefix) and valid_sha(v[len(prefix):]), 'Invalid ' + field)
    require(value['instance_id'] == value['garment_id'], 'Instance/garment identity mismatch')
    return value
