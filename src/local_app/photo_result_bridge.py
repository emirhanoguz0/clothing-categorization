"""E15 read-only EXP-013/E07 -> E03 presentation, without model execution.

Optional context uses E07's source_sha256/detector_run_id/observation contract.
observation may be D06's validated E02 output; no identity is inferred from an
annotation ID, filename, attribute score or checkpoint. Source hashes are caller
evidence, not independently rehashed image bytes by this metadata-only helper.
"""
from .instance_focus import focus_states
from .result_view import PARENT_TR, STATES, display_id, present_result
from src.model_contracts.validation import SOURCE_CATEGORY_IDS
from src.subtype_data.manifest import valid_sha


def photo_result_states(report: dict, context: dict | None = None) -> dict:
    """Return detached per-(sample,index) cards; reject conflicting attribution.

    Reuse the saved-report validator lazily to avoid an import cycle with the
    optional dashboard integration. Neither input is modified or read from disk.
    """
    from scripts.photo_dashboard import validate_result

    validate_result(report)
    context = {} if context is None else context
    if not isinstance(context, dict):
        raise ValueError('Invalid source context')
    if (report.get('detector_status') in ('miss', 'unavailable', 'error', 'failed')
            and report['instances']):
        raise ValueError('Unavailable detector contains instances')
    for image in report['images']:
        sid = image['sample_id']
        ctx = context.get(sid)
        if ctx is None:
            continue
        # Also check empty images: E07 has no instance loop in that case.
        if (not isinstance(ctx, dict) or not valid_sha(ctx.get('source_sha256'))
                or not isinstance(ctx.get('detector_run_id'), str)
                or not ctx['detector_run_id'].strip()
                or image.get('source_sha256', report.get('source_image_sha256')) != ctx['source_sha256']):
            raise ValueError('Invalid or mismatched source context')
    states = focus_states(report, context)
    cards_by_id = {}
    for image in report['images']:
        sid = image['sample_id']
        ctx = context.get(sid)
        if ctx is None:
            continue
        obs = ctx.get('observation')
        if obs is not None:
            view = present_result(obs)
            expected = {state['garmentId'] for (sample, _), state in states.items() if sample == sid}
            if (view['image_id'] != 'image:' + ctx['source_sha256']
                    or {c['garment_id'] for c in view['cards']} != expected):
                raise ValueError('Observation identity mismatch')
            cards_by_id.update({c['garment_id']: c for c in view['cards']})

    result = {}
    for row in report['instances']:
        key = (row['sample_id'], row['instance_index'])
        state, seg = states[key], row['segmentation']
        parent = PARENT_TR[seg['class_name']]
        card = cards_by_id.get(state['garmentId'])
        if card is not None:
            # EXP-013 class_id is a contiguous model index; E02 category_id is
            # the original Fashionpedia ID. Never compare these as one namespace.
            if card['parent_id'] != SOURCE_CATEGORY_IDS[seg['class_id']]:
                raise ValueError('Observation parent namespace mismatch')
            obs = context[row['sample_id']]['observation']
            item = next(g for g in obs['instances'] if g['garment_id'] == state['garmentId'])
            mask = item['detector']['mask_reference']
            expected_mask = f"samples/{row['sample_id']}/instances/instance_{row['instance_index']:03d}_masked.png"
            if mask is not None and (seg.get('mask_available') is False or mask != expected_mask):
                raise ValueError('Observation mask attribution mismatch')
            # Only E03's presentation eligibility can expose a subtype label.
            details = {k: card[k] for k in ('title', 'parent', 'state', 'state_label',
                       'reason', 'explanation', 'summary', 'group_conflict',
                       'detector_confidence', 'subtype_confidence')}
            details.update(reported_state=card['reported_state'])
            # E16: experimental models (v10b) are visibly marked with their OOD limitation.
            if card.get('experimental'):
                from .photo_subtype import EXPERIMENTAL_LABEL, EXPERIMENTAL_NOTICE
                details.update(experimental=EXPERIMENTAL_LABEL, experimental_notice=EXPERIMENTAL_NOTICE,
                               subtype_model=card['subtype_model'],
                               calibration_status=card['calibration_status'])
        else:
            details = dict(title=parent, parent=parent, state='unavailable',
                state_label=STATES['unavailable'], reason='NO_SUBTYPE_INFERENCE',
                explanation='The subtype model was not run on this photo; the parent class is shown.',
                summary='The subtype model was not run on this photo; the parent class is shown.',
                group_conflict=False, detector_confidence=seg['confidence'], subtype_confidence=None)
        # E17: the full garment_id is kept verbatim for JSON/technical details; the panel shows
        # only a short instance label and a Turkish identity status.
        bound = bool(state['garmentId'])
        result[key] = dict(viewKey=state['viewKey'], garment_id=state['garmentId'],
                           identityStatus='source-bound' if bound else 'unverified',
                           display_id=display_id(row['instance_index']),
                           identity_label='Identity verified' if bound else 'Identity not verified',
                           **details)
    return result
