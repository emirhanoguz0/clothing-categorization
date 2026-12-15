"""Opt-in metadata adapters. Never load images, tensors, models or checkpoints."""
import copy

from src.subtype_data.manifest import validate_record, valid_sha
from .identity import make_binding, require
from .validation import (
    VERSION, LABELS, TAXONOMY, SUBTYPE_MODELS, DETECTOR_NAMES, SOURCE_CATEGORY_IDS,
    PROVENANCE_FIELDS, attribute_mapping, validate_input, validate_result,
    validate_subtype, validate_attributes, subtype_taxonomy,
)


def unavailable_subtype(binding, model_id, reason):
    taxonomy, spec = subtype_taxonomy(model_id)
    packet = dict(binding=copy.deepcopy(binding), model_id=model_id, status='unavailable',
                  class_id=None, label=None, class_order=list(spec['labels']), taxonomy_version=taxonomy,
                  scores=dict(kind='none', values=[]), confidence=None,
                  calibration=dict(status='not_available', artifact_sha256=None, selected_on=None),
                  provenance=dict.fromkeys(PROVENANCE_FIELDS), abstain_reason=reason)
    return validate_subtype(packet, binding)


def adapt_subtype_batch(inputs, values, *, kind, calibration, statuses=None):
    validate_input(inputs)
    require(isinstance(values, list) and len(values) == len(inputs['bindings']), 'Batch size mismatch')
    if statuses is None:
        statuses = ['unknown'] * len(values)
    require(isinstance(statuses, list) and len(statuses) == len(values), 'Status batch size mismatch')
    labels = subtype_taxonomy(inputs['model_id'])[1]['labels']
    count = len(labels)
    packets = []
    for binding, row, status in zip(inputs['bindings'], values, statuses):
        require(isinstance(row, list) and len(row) == count,
                'Expected four scores per row' if count == 4 else f'Expected {count} scores per row')
        require(status in {'unknown', 'predicted'}, 'Use explicit unavailable adapter for absent outputs')
        packet = unavailable_subtype(binding, inputs['model_id'], 'NO_ACCEPTANCE_DECISION')
        packet.update(status=status, scores=dict(kind=kind, values=copy.deepcopy(row)),
                      calibration=copy.deepcopy(calibration), provenance=copy.deepcopy(inputs['preprocessing']))
        if status == 'predicted':
            # Validation below checks types, calibration, range and score semantics.
            try:
                index = max(range(count), key=row.__getitem__)
            except TypeError as exc:
                raise ValueError('Invalid score vector') from exc
            packet.update(class_id=index, label=labels[index], confidence=row[index], abstain_reason=None)
        validate_subtype(packet, binding)
        packets.append(packet)
    return packets


def adapt_attribute_output(binding, model_id, scores, provenance, *, calibration,
                           thresholds=None, ground_truth=None, ground_truth_references=None):
    ids, sha = attribute_mapping(model_id)
    count = len(ids)
    require(isinstance(scores, list) and len(scores) == count, 'Attribute vector size mismatch')
    thresholds = [None] * count if thresholds is None else copy.deepcopy(thresholds)
    require(isinstance(thresholds, list) and len(thresholds) == count, 'Threshold vector size mismatch')
    packet = dict(binding=copy.deepcopy(binding), model_id=model_id, status='available',
                  attribute_namespace='fashionpedia2020-attributes', attribute_ids=ids, mapping_sha256=sha,
                  scores=copy.deepcopy(scores), thresholds=thresholds, decisions=['unknown'] * count,
                  ground_truth=['missing'] * count if ground_truth is None else copy.deepcopy(ground_truth),
                  ground_truth_references=[None] * count if ground_truth_references is None else copy.deepcopy(ground_truth_references),
                  calibration=copy.deepcopy(calibration), provenance=copy.deepcopy(provenance))
    # Validate numeric values before comparisons; booleans and NaN are rejected.
    validate_attributes(packet, binding)
    if calibration['status'] == 'calibrated':
        packet['decisions'] = ['positive_weak' if s is not None and t is not None and s >= t else 'unknown'
                               for s, t in zip(scores, thresholds)]
    validate_attributes(packet, binding)
    return packet


def join_components(result, *, subtypes=(), attributes=(), colors=()):
    validate_result(result)
    joined = copy.deepcopy(result)
    instances = {i['binding']['garment_id']: i for i in joined['instances']}
    for field, packets in (('subtypes', subtypes), ('attributes', attributes), ('colors', colors)):
        for packet in packets:
            require(isinstance(packet, dict) and isinstance(packet.get('binding'), dict), 'Missing component binding')
            target = instances.get(packet['binding'].get('garment_id'))
            require(target is not None, 'Unknown garment binding')
            target[field].append(copy.deepcopy(packet))
    return validate_result(joined)


def from_photo_segment(raw, *, source_sha256, detector_run_id, detector_provenance):
    require(isinstance(raw, dict) and raw.get('attribute_inference') == 'NOT_IMPLEMENTED', 'Unsupported segmentation report')
    require(isinstance(raw.get('detections'), list), 'Detections must be an array')
    result = dict(schema_version=VERSION,
                  image=dict(image_id='image:' + source_sha256, source_sha256=source_sha256,
                             width=raw['image_width'], height=raw['image_height'], source_kind='photo',
                             detector_run_id=detector_run_id),
                  detector_run=dict(model_id=raw['backend'], version=raw.get('version', 'NOT_RECORDED'),
                                    status='available' if raw['detections'] else 'miss',
                                    provenance=copy.deepcopy(detector_provenance)),
                  instances=[], experiment_provenance=None, training_ready=False, exp019_go='PENDING', seg10_go='PENDING')
    for index, source in enumerate(raw['detections']):
        require(type(source.get('instance_index')) is int and source['instance_index'] == index, 'Noncontiguous source instance index')
        cid = source['class_id']
        require(type(cid) is int and 0 <= cid < 8 and source['class_name'] == DETECTOR_NAMES[cid], 'Detector class mapping mismatch')
        require(type(source.get('mask_available')) is bool, 'Mask availability must be boolean')
        mask = source.get('binary_mask_crop')
        require(source['mask_available'] == (mask is not None), 'Mask flag/reference mismatch')
        binding = make_binding(source_sha256, detector_run_id, index)
        detector = dict(binding=copy.deepcopy(binding), category_namespace='project8-fashionpedia-v1',
                        category_id=cid, source_category_id=SOURCE_CATEGORY_IDS[cid],
                        category_name=source['class_name'], parent_category=source['class_name'],
                        score=source['confidence'], bbox_xyxy=copy.deepcopy(source['bbox_xyxy']), mask_reference=mask)
        result['instances'].append(dict(binding=binding, instance_index=index, detector=detector,
                                        subtypes=[], attributes=[], colors=[], warnings=[]))
    return validate_result(result)


def to_e02(result, *, subtype_model):
    """Loss-aware E02 v1 projection; callers retain the complete F01 source packet."""
    validate_result(result)
    require(subtype_model in SUBTYPE_MODELS, 'Explicit subtype model selection required')
    run = result['detector_run']
    notes = ['F01 projection: category_id uses Fashionpedia source IDs, not detector-local indices.',
             'F01 source is authoritative for per-model preprocessing, calibration artifacts and ground truth.']
    subtype_hashes, attribute_hashes = set(), {}
    projected = []
    for instance in result['instances']:
        warnings = list(instance['warnings'])
        detector = instance['detector']
        sub = next((s for s in instance['subtypes'] if s['model_id'] == subtype_model), None)
        if sub is None:
            sub = unavailable_subtype(instance['binding'], subtype_model, 'MODEL_RESULT_MISSING')
        if sub['provenance']['checkpoint_sha256'] is not None:
            subtype_hashes.add(sub['provenance']['checkpoint_sha256'])
        raw_scores = {}
        if sub['scores']['kind'] == 'probabilities':
            raw_scores = dict(zip(sub['class_order'], sub['scores']['values']))
        elif sub['scores']['kind'] == 'logits':
            warnings.append('Raw logits omitted: E02 v1 raw_scores accepts probabilities only; retain F01 source.')
        if len(instance['subtypes']) > 1:
            warnings.append('E02 v1 projects only the explicitly selected subtype model; retain all models in F01.')
        attrs = []
        for packet in instance['attributes']:
            hashes = attribute_hashes.setdefault(packet['model_id'], set())
            if packet['provenance']['checkpoint_sha256'] is not None:
                hashes.add(packet['provenance']['checkpoint_sha256'])
                require(len(hashes) <= 1, 'Conflicting attribute checkpoint for model: ' + packet['model_id'])
            if any(gt != 'missing' for gt in packet['ground_truth']):
                warnings.append('Attribute ground truth/evidence retained only in F01; never projected as model decisions.')
            for aid, score, threshold, decision in zip(packet['attribute_ids'], packet['scores'], packet['thresholds'], packet['decisions']):
                if score is None:
                    warnings.append(f'Missing numeric attribute score omitted: {packet["model_id"]}/{aid}; state retained in F01.')
                    continue
                attrs.append(dict(attribute_id=aid, model=packet['model_id'], raw_score=score,
                                  threshold=threshold, decision_status=decision))
        colors = []
        for color in instance['colors']:
            if color['coverage'] is None:
                warnings.append('Unknown color coverage omitted; state retained in F01.')
            else:
                colors.append({key: copy.deepcopy(color[key]) for key in ('name', 'coverage', 'method', 'status')})
        projected.append(dict(garment_id=instance['binding']['garment_id'],
            detector=dict(model=run['model_id'], version=run['version'], category_id=detector['source_category_id'],
                          category_name=detector['category_name'], score=detector['score'],
                          bbox_xyxy=copy.deepcopy(detector['bbox_xyxy']), mask_reference=detector['mask_reference']),
            subtype=dict(status=sub['status'], label_id=sub['label'], confidence=sub['confidence'], raw_scores=raw_scores,
                         model=sub['model_id'], taxonomy_version=sub['taxonomy_version'],
                         calibration_status=sub['calibration']['status'], abstain_reason=sub['abstain_reason']),
            attributes=attrs, colors=colors, warnings=warnings))

    def single_hash(hashes, label):
        if len(hashes) > 1:
            notes.append(f'Multiple {label} checkpoints: E02 single hash is null; retain per-model hashes in F01.')
        return next(iter(hashes)) if len(hashes) == 1 else None

    if run['status'] == 'unavailable':
        notes.append('Detector unavailable; E02 empty instances cannot distinguish unavailable from miss. Retain F01 status.')
    return dict(schema_version='garment-observation-v1', image_id=result['image']['image_id'],
                source_kind=result['image']['source_kind'], instances=projected,
                provenance=dict(crop_policy=run['provenance']['crop_policy'] or 'NOT_AVAILABLE',
                                detector_checkpoint_sha256=run['provenance']['checkpoint_sha256'],
                                subtype_checkpoint_sha256=single_hash(subtype_hashes, 'subtype'),
                                attribute_checkpoint_sha256_by_model={model: next(iter(hashes)) if hashes else None
                                                                      for model, hashes in sorted(attribute_hashes.items())},
                                notes=notes))


def _instance(result, garment_id):
    validate_result(result)
    instance = next((i for i in result['instances'] if i['binding']['garment_id'] == garment_id), None)
    require(instance is not None, 'Unknown garment identity')
    return instance


def bind_a05(result, garment_id, record, manifest_sha256):
    """Metadata assertion, not a claim that source coordinate semantics are verified."""
    instance = _instance(result, garment_id)
    validate_record(record)
    require(valid_sha(manifest_sha256), 'Manifest SHA required')
    require(record['assigned_role'] is not None and record['exclusion_status'] == 'DRAFT_SOURCE_LABEL_ONLY', 'Excluded A05 record')
    require(record['source_image_sha256'] == result['image']['source_sha256'], 'A05 source image mismatch')
    require((record['image_width'], record['image_height']) == (result['image']['width'], result['image']['height']), 'A05 dimensions mismatch')
    require(record['crop_bbox_xyxy'] == instance['detector']['bbox_xyxy'], 'A05 provisional crop bbox mismatch')
    return dict(binding=copy.deepcopy(instance['binding']), manifest_version=record['manifest_version'],
                manifest_sha256=manifest_sha256, sample_id=record['sample_id'], crop_id=record['crop_id'],
                assigned_role=record['assigned_role'], bbox_semantics_status=record['bbox_semantics_status'])


def to_f02_prediction(result, garment_id, model_id, a05_record, manifest_sha256):
    bound = bind_a05(result, garment_id, a05_record, manifest_sha256)
    instance = _instance(result, garment_id)
    sub = next((s for s in instance['subtypes'] if s['model_id'] == model_id), None)
    require(sub is not None and sub['scores']['kind'] == 'probabilities', 'F02 requires a probability vector, not logits')
    return dict(schema='subtype-predictions-v1', sample_id=bound['sample_id'], split=bound['assigned_role'],
                model=model_id, checkpoint_sha256=sub['provenance']['checkpoint_sha256'],
                class_order=list(sub['class_order']), scores=list(sub['scores']['values']),
                prediction=sub['label'] if sub['status'] == 'predicted' else 'unknown')
