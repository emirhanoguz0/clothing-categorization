"""E03 read-only presentation for E02 or D06 metadata; no inference/selection."""
from html import escape
import json
import math
from pathlib import Path

from .observation import validate_observation
from .subtype_routing import VERSION as ROUTING_VERSION
from src.model_contracts.validation import (
    CLASS_STRUCTURE_LABELS, CLASS_STRUCTURE_V1, DETECTOR_NAMES, SOURCE_CATEGORY_IDS,
)
from src.subtype_models.cnn.labels import CNNLabelSpec

PARENTS = dict(zip(SOURCE_CATEGORY_IDS, DETECTOR_NAMES))
PARENTS.update({2: 'sweater', 3: 'cardigan'})
PARENT_TR = {'shirt, blouse': 'Shirt / blouse', 'top, t-shirt, sweatshirt': 'Upper clothing',
             'jacket': 'Jacket', 'pants': 'Pants', 'shorts': 'Shorts', 'skirt': 'Skirt',
             'coat': 'Coat / overcoat', 'dress': 'Dress', 'sweater': 'Sweater', 'cardigan': 'Cardigan'}
LABEL_TR = {'tee': 'T-shirt', 'hoodie': 'Hooded top', 'sweater': 'Sweater', 'cardigan': 'Cardigan'}
PARENT_FOR_LABEL = {'tee': 1, 'hoodie': 1, 'sweater': 2, 'cardigan': 3}
# E16: additive support for the v10b EfficientNet-B0 subtype head (class-structure-v1, 18 codes).
# Names come from the locked class structure; parent compatibility is the top-level group
# (upper/lower/dress) of Emirhan's approved Fashionpedia category mapping. Not a class change.
V10B_MODEL = 'efficientnet_b0_subtype_v10b'
# C08: the DINOv2 ensemble publishes the same class-structure-v1 packets under its own namespace.
V10B_MODELS = {V10B_MODEL, 'dinov2_vits14_subtype_v10b_ensemble'}
_STRUCTURE = json.loads((Path(__file__).resolve().parents[2] / 'configs/class_structure_v1.json')
                        .read_text(encoding='utf-8'))
STRUCTURE_TR = {c['code']: c['en'] for c in _STRUCTURE['classes']}
DETECTOR_GROUP = {name: code.split('/')[0] for name, code in _STRUCTURE['fashionpedia_2020']['categories'].items()}
EXPERIMENTAL_MODELS = set(V10B_MODELS)
# E17: predicted always means calibrated (E02 validation rejects uncalibrated predictions).
STATES = {'predicted': 'Calibrated model prediction', 'unknown': 'Unknown',
          'unavailable': 'Unavailable', 'not_applicable': 'Not applicable'}
REASONS = {
    'MODEL_NOT_RUN': 'The subtype model was not run for this record.',
    'CHECKPOINT_MISSING': 'The subtype model weights record is missing.',
    'MODEL_LOAD_FAILED': 'The subtype model could not be loaded.',
    'INFERENCE_FAILED': 'The reported subtype run failed.',
    'UNCALIBRATED_OUTPUT': 'Calibration was not reported as verified; the raw score was not turned into a prediction.',
    'CALIBRATION_UNAVAILABLE': 'The calibration record is missing or is not from a suitable calibration split.',
    'PARENT_SUBTYPE_CONFLICT': 'The subtype conflicts with the detected parent class or the request.',
    'AMBIGUOUS_RESULT': 'The subtype result is ambiguous; no single label was selected.',
    'REQUEST_UNKNOWN': 'An unknown result was reported for the subtype.',
    'REQUEST_OUT_OF_SCOPE': 'The requested subtype is outside this scope.',
    'PARENT_OUT_OF_SCOPE': 'The subtype model is not applicable to this parent class.',
    'MODEL_LABEL_UNSUPPORTED': 'The requested label is not supported by the four-class pilot.',
    'MODEL_TAXONOMY_MISMATCH': 'The model taxonomy version does not match the pilot.',
    'MODEL_CLASS_ORDER_MISMATCH': 'The model class order does not match the pilot.',
    'DETECTOR_NAMESPACE_UNSUPPORTED': 'The detection model category namespace is not supported.',
    'INVALID_BBOX': 'This detection was left out of the result cards because of an invalid box.',
    'MASK_REQUIRED': 'The mask record required by this routing policy is missing.',
    'DETECTION_MISS': 'No garment was detected; no new garment record was produced.',
    'DETECTOR_UNAVAILABLE': 'The detection model is unavailable; detection is not assumed to have run.',
    'PARENT_METADATA_UNSUPPORTED': 'The parent ID and name are not recognized or do not match each other.',
    'MODEL_CONTRACT_UNSUPPORTED': 'The reported model, label or taxonomy does not match the four-class pilot.',
    'INCONSISTENT_PREDICTION': 'The prediction metadata is inconsistent; the subtype was not shown.',
    'CALIBRATED_RESULT': 'Model prediction reported as calibrated; not human approval.',
    # B08 adapter reasons (a ':<code>' suffix names the class; matched by prefix).
    'BELOW_CALIBRATED_THRESHOLD': 'Calibrated confidence is below this class B06 threshold; no subtype label was given and the parent is shown.',
    'CLASS_ABSTAIN_ALL_NO_FEASIBLE_SUPPORT': 'No safe threshold was found for this class in the B06 calibration; the model always abstains on this class.',
    'CLASS_NOT_SUPPORTED': 'This subtype class is not supported by the model (NOT_SUPPORTED); no label was given.',
    'CALIBRATION_PROFILE_UNAVAILABLE': 'The B06 calibration profile could not be verified; the raw score was not turned into a prediction.',
    'CHECKPOINT_SHA_MISMATCH': 'The subtype checkpoint SHA-256 does not match the pinned value; the model was not loaded.',
    'CHECKPOINT_SHA_NOT_PINNED': 'The subtype checkpoint SHA-256 was not pinned; the model was not loaded.',
    'CHECKPOINT_FORMAT_INVALID': 'The subtype checkpoint format or class order differs from what was expected; the model was not loaded.',
    'CHECKPOINT_IDENTITY_MISMATCH': 'The subtype checkpoint identity is not the expected v10b model; the model was not loaded.',
    'CHECKPOINT_STATE_INVALID': 'The subtype checkpoint weights could not be loaded.',
    'TORCH_UNAVAILABLE': 'The subtype model was not run because PyTorch was not found.',
    'NON_FINITE_MODEL_OUTPUT': 'The subtype model produced a non-finite output; no label was given.',
    'PREPROCESS_FAILED': 'The crop of this garment could not be prepared for the subtype model.',
}
# E17: top-level class-structure groups, used only to explain an existing parent/subtype mismatch.
GROUP_TR = {'upper': 'Upper clothing', 'lower': 'Lower clothing', 'dress': 'Dress'}
GATE_NOTICE = 'training_ready=false · EXP019-GO=PENDING · SEG10-GO=PENDING · PHOTO-STABLE=PENDING'


def _observation(value):
    if not isinstance(value, dict):
        raise ValueError('Expected E02 observation or D06 envelope')
    if value.get('schema_version') != ROUTING_VERSION:
        return validate_observation(value)
    keys = {'schema_version', 'observation', 'decisions', 'training_ready',
            'exp019_go', 'seg10_go', 'photo_stable'}
    if (set(value) != keys or value['training_ready'] is not False
            or any(value[k] != 'PENDING' for k in ('exp019_go', 'seg10_go', 'photo_stable'))
            or not isinstance(value['decisions'], list)):
        raise ValueError('Invalid D06 envelope or open gate')
    obs = validate_observation(value['observation'])
    included, seen = {}, set()
    decision_keys = {'garment_id', 'eligible', 'include_instance', 'source_category_id',
                     'status', 'reason', 'subtype'}
    for d in value['decisions']:
        if (not isinstance(d, dict) or set(d) != decision_keys
                or not isinstance(d['garment_id'], str) or not d['garment_id'].strip()
                or d['garment_id'] in seen or type(d['include_instance']) is not bool
                or type(d['eligible']) is not bool or d['status'] not in STATES
                or not isinstance(d['subtype'], dict) or d['subtype'].get('status') != d['status']
                or not isinstance(d['reason'], str) or not d['reason'].strip()):
            raise ValueError('Inconsistent D06 decision')
        seen.add(d['garment_id'])
        if d['include_instance']:
            included[d['garment_id']] = d
        elif d['status'] != 'unavailable':
            raise ValueError('Invalid dropped D06 decision')
    if set(included) != {g['garment_id'] for g in obs['instances']}:
        raise ValueError('D06 decision/observation identity mismatch')
    for g in obs['instances']:
        d = included[g['garment_id']]
        expected_reason = 'CALIBRATED_RESULT' if g['subtype']['status']=='predicted' else g['subtype']['abstain_reason']
        if (d['subtype'] != g['subtype'] or d['source_category_id'] != g['detector']['category_id']
                or d['reason'] != expected_reason):
            raise ValueError('D06 decision disagrees with observation')
    return obs


def _prediction_reason(g, provenance):
    """Display eligibility, not a new model calibration/accuracy certification."""
    sub, detector = g['subtype'], g['detector']
    if PARENTS.get(detector['category_id']) != detector['category_name']:
        return 'unknown', 'PARENT_METADATA_UNSUPPORTED'
    if sub['status'] != 'predicted':
        return sub['status'], sub['abstain_reason']
    if provenance['subtype_checkpoint_sha256'] is None:
        return 'unavailable', 'CHECKPOINT_MISSING'
    if sub['model'] in V10B_MODELS:
        labels = CLASS_STRUCTURE_LABELS
        if sub['taxonomy_version'] != CLASS_STRUCTURE_V1 or sub['label_id'] not in labels:
            return 'unknown', 'MODEL_CONTRACT_UNSUPPORTED'
        if sub['calibration_status'] != 'calibrated':
            return 'unknown', 'UNCALIBRATED_OUTPUT'
        if DETECTOR_GROUP.get(detector['category_name']) != sub['label_id'].split('/')[0]:
            return 'unknown', 'PARENT_SUBTYPE_CONFLICT'
    else:
        spec = CNNLabelSpec()
        labels = spec.leaves
        if (sub['model'] not in ('cnn_subtype', 'transformer_subtype')
                or sub['taxonomy_version'] != spec.version or sub['label_id'] not in spec.leaves):
            return 'unknown', 'MODEL_CONTRACT_UNSUPPORTED'
        if PARENT_FOR_LABEL[sub['label_id']] != detector['category_id']:
            return 'unknown', 'PARENT_SUBTYPE_CONFLICT'
    scores = sub['raw_scores']
    if sub['abstain_reason'] is not None:
        return 'unknown', 'INCONSISTENT_PREDICTION'
    # E02 permits no vector. Do not fabricate one or require new schema fields.
    if scores and (set(scores) != set(labels)
                   or not math.isclose(sum(scores.values()), 1, abs_tol=1e-6)
                   or not math.isclose(scores[sub['label_id']], sub['confidence'], abs_tol=1e-6)
                   or list(scores.values()).count(max(scores.values())) != 1
                   or scores[sub['label_id']] != max(scores.values())):
        return 'unknown', 'INCONSISTENT_PREDICTION'
    return 'predicted', 'CALIBRATED_RESULT'


def _explanation(reason):
    fallback = 'The detail was reported in the source metadata; fell back to the parent class.'
    if not isinstance(reason, str):
        return fallback
    return REASONS.get(reason) or REASONS.get(reason.split(':', 1)[0], fallback)


def _group_conflict(sub, detector, state, reason):
    """E17: explain, from existing evidence only, a v10b result whose top-level group disagrees
    with the detected parent. Never selects, reveals or invents a subtype label or confidence."""
    if sub['model'] not in V10B_MODELS or state == 'predicted' or not isinstance(reason, str):
        return None
    parent_group = DETECTOR_GROUP.get(detector['category_name'])
    if reason == 'PARENT_SUBTYPE_CONFLICT':
        code = sub['label_id']
    elif state == 'unknown' and ':' in reason:
        code = reason.split(':', 1)[1]
    else:
        return None
    if code not in STRUCTURE_TR or parent_group not in GROUP_TR:
        return None
    hint_group = code.split('/')[0]
    if hint_group == parent_group or hint_group not in GROUP_TR:
        return None
    return (f'For a garment detected as {GROUP_TR[parent_group]}, the classifier '
            f'gave a result pointing to {GROUP_TR[hint_group].lower()}. Because the main groups do not match, '
            'the subtype is not shown; the detected class is used.')


def display_id(position):
    """E17: short user-facing label; the full garment_id stays in metadata/technical details."""
    return f'Garment #{position}'


def present_result(value):
    """Return detached view metadata, preserving garment IDs/order without selection."""
    obs = _observation(value); provenance = obs['provenance']; cards = []
    for position, g in enumerate(obs['instances']):
        sub, det = g['subtype'], g['detector']
        state, reason = _prediction_reason(g, provenance)
        conflict = _group_conflict(sub, det, state, reason)
        known_parent = PARENTS.get(det['category_id']) == det['category_name']
        parent = PARENT_TR.get(det['category_name'], det['category_name']) if known_parent else det['category_name']
        title = parent
        if state == 'predicted':
            title = STRUCTURE_TR[sub['label_id']] if sub['model'] in V10B_MODELS else LABEL_TR[sub['label_id']]
        cards.append(dict(garment_id=g['garment_id'], title=title,
            parent=parent, source_parent=det['category_name'], parent_id=det['category_id'],
            state=state, reported_state=sub['status'], state_label=STATES[state],
            detector_confidence=det['score'], subtype_confidence=sub['confidence'] if state=='predicted' else None,
            reason=reason, explanation=_explanation(reason),
            summary=conflict or _explanation(reason), group_conflict=conflict is not None,
            display_id=display_id(position),
            detector_model=det['model'], detector_version=det['version'], subtype_model=sub['model'],
            taxonomy_version=sub['taxonomy_version'], calibration_status=sub['calibration_status'],
            experimental=sub['model'] in EXPERIMENTAL_MODELS, warnings=list(g['warnings'])))
    notes = list(provenance['notes'])
    messages = [REASONS[n.split(':', 1)[0]] for n in notes if n.split(':', 1)[0] in REASONS]
    if not cards and not messages:
        messages = ['There is no recorded garment; whether detection ran cannot be verified from this metadata.']
    return dict(image_id=obs['image_id'], source_kind=obs['source_kind'], cards=cards, messages=messages,
        notes=notes, crop_policy=provenance['crop_policy'],
        detector_checkpoint=provenance['detector_checkpoint_sha256'],
        subtype_checkpoint=provenance['subtype_checkpoint_sha256'])


def _e(value):
    return escape(str(value), quote=True)


def _percent(score):
    return f'{score*100:.1f}%' if score is not None else 'Not shown'


def _details(label, value):
    return f'<div><dt>{_e(label)}</dt><dd>{_e(value if value is not None else "No record")}</dd></div>'


def _section(view):
    cards = []
    for c in view['cards']:
        rows = [('Garment', c['display_id']), ('Parent class', c['parent']),
                ('Source parent / ID', f'{c["source_parent"]} / {c["parent_id"]}'),
                ('Detection confidence', _percent(c['detector_confidence'])),
                ('Subtype confidence', _percent(c['subtype_confidence'])),
                ]
        technical = [('Decision code', c['reason'] or 'REASON_NOT_PROVIDED'), ('Garment ID', c['garment_id']),
                ('Detection model', f'{c["detector_model"]} / {c["detector_version"]}'),
                ('Subtype model', c['subtype_model']), ('Taxonomy', c['taxonomy_version']),
                ('Calibration report', c['calibration_status']), ('Source subtype status', c['reported_state'])]
        extra = f'<p>{_e(c["explanation"])}</p>' if c['group_conflict'] else ''
        warnings = ''.join(f'<li>{_e(w)}</li>' for w in c['warnings'])
        cards.append(f'<article class="card"><span class="badge">{_e(c["state_label"])}</span>'
            f'<h3>{_e(c["title"])}</h3><p>{_e(c["summary"])}</p>'
            + '<dl>'+''.join(_details(k,v) for k,v in rows)+'</dl>'
            + '<details class="technical"><summary>Technical details</summary>' + extra
            + '<dl class="code">'+''.join(_details(k,v) for k,v in technical)+'</dl></details>'
            + (f'<details><summary>Source warnings</summary><ul>{warnings}</ul></details>' if warnings else '')+'</article>')
    source = 'Synthetic example · no real inference was run' if view['source_kind']=='mock' else 'Reported '+view['source_kind']+' metadata'
    messages = ''.join(f'<p class="notice">{_e(m)}</p>' for m in view['messages'])
    provenance = ''.join(_details(k,v) for k,v in [('Image ID',view['image_id']),('Source',source),
        ('Crop policy',view['crop_policy']),('Detection checkpoint SHA',view['detector_checkpoint']),
        ('Subtype checkpoint SHA',view['subtype_checkpoint'])])
    return (messages+'<div class="cards">'+''.join(cards)+'</div><details class="provenance">'
        '<summary>Source and usage limits</summary><dl>'+provenance+'</dl><ul>'
        + ''.join(f'<li>{_e(n)}</li>' for n in view['notes'])+'</ul></details>')


def _document(body):
    return ('''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Clothing Categorization · Garment results</title><style>
:root{color-scheme:light;font:16px/1.6 system-ui,sans-serif;color:#182b30;background:#f3f5f2}
*{box-sizing:border-box}body{margin:0}main{max-width:1140px;margin:auto;padding:38px 24px 60px}
.skip{position:absolute;top:-100px;background:white;padding:12px}.skip:focus{top:0}
h1{font-size:clamp(2rem,6vw,3.5rem);line-height:1.12;letter-spacing:-.045em;margin:12px 0 20px}
h2{font-size:1.5rem;margin:40px 0 16px}h3{font-size:1.65rem;line-height:1.2;margin:15px 0}
.eyebrow{letter-spacing:.12em;font-size:.75rem;font-weight:750;color:#36594d}
.intro{max-width:800px;color:#3a5156}.notice{border-left:4px solid #9b6d19;padding:12px 18px;background:#fff5dc}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:20px;margin:22px 0}
.card{background:white;border:1px solid #ccd8d0;border-radius:16px;padding:24px;min-width:0}
.badge{display:inline-block;font-size:.8rem;font-weight:700;border:1px solid #acbfb3;background:#eef4ed;border-radius:30px;padding:4px 12px}
dl{margin:20px 0 0}dl>div{border-top:1px solid #e0e6e1;padding:9px 0;display:grid;grid-template-columns:1fr 1.25fr;gap:12px}
dt{color:#465e5b;font-size:.85rem}dd{margin:0;font-weight:550}p,dd,li,.code{overflow-wrap:anywhere}
.code{font:12px/1.7 ui-monospace,monospace;color:#596b63}details{margin-top:20px}summary{cursor:pointer;padding:10px 0;font-weight:650}
summary:focus-visible,a:focus-visible{outline:3px solid #176c5c;outline-offset:4px}
.provenance{border:1px solid #cbd6ce;border-radius:12px;padding:10px 20px;background:#eaf0e8}
footer{margin-top:32px;font-size:.82rem;color:#465e5b}section{border-bottom:1px solid #ccd8d0;padding-bottom:24px}
@media(max-width:480px){main{padding:24px 16px}.card{padding:18px}dl>div{grid-template-columns:1fr;gap:3px}}
</style></head><body><a class="skip" href="#sonuclar">Skip to content</a><main id="sonuclar">
<div class="eyebrow">RESULT VIEW</div><h1>Garment results</h1>
<p class="intro">The subtype prediction name is shown if it was reported with trusted metadata. In other cases the parent class is shown.
Detection confidence, subtype confidence and raw attribute scores are different values.</p>
<p class="notice">A model prediction is not human approval. The calibration and checkpoint fields are reported metadata;
this screen does not provide file verification, an accuracy measurement or data-use permission. The SHA values of synthetic examples are representative.</p>
''' + body + '<footer><p>NOT_INTEGRATED · not connected to the EXP-018 and E07 selection flow.</p><p>'+GATE_NOTICE+'</p></footer></main></body></html>')


def render_result_html(value):
    """Standalone escaped, responsive, offline HTML without scripts/media requests."""
    return _document(_section(present_result(value)))


def render_examples_html(examples):
    """Render named synthetic scenarios, without combining their garment identities."""
    sections = []
    for example in examples:
        if not isinstance(example, dict) or set(example) != {'title', 'input'} or not isinstance(example['title'], str):
            raise ValueError('Invalid E03 example')
        obs = _observation(example['input'])
        if obs['source_kind'] != 'mock':
            raise ValueError('Demo requires synthetic mock metadata')
        sections.append('<section><h2>'+_e(example['title'])+'</h2>'+_section(present_result(example['input']))+'</section>')
    return _document('<h2>Synthetic scenarios</h2>'+''.join(sections))
