"""E11 experimental webcam tracking profiles; pure data, no model imports.

A profile only decides WHICH existing model stages run and the RF-DETR input
geometry. It never changes the 8-class taxonomy, the 0.4 detector threshold,
EfficientNet weak-label thresholds or any checkpoint. A stage a profile skips is
reported as ``unavailable`` (reason ``SKIPPED_BY_PROFILE``); no earlier/cached
attribute is ever shown in its place. ``detailed`` runs exactly the EXP-017
three-model pipeline (RF-DETR square tiling -> EfficientNet19 -> DINOv2-30).

Latency notes are filled from the E11 CPU benchmark (docs/E11_WEBCAM_PERFORMANCE.md);
they describe one machine and are not FPS or quality guarantees.
"""
from __future__ import annotations

PROFILE_VERSION = 'e11-profile-v1'
DEFAULT_PROFILE = 'detailed'
SKIPPED = 'SKIPPED_BY_PROFILE'

PROFILES: dict[str, dict] = {
    'fast': {
        'label_tr': 'Fast', 'detector_tiling': 'off',
        'efficientnet': False, 'dinov2': False,
        'description_tr': ('RF-DETR only, full frame (no tiling). Garment class and box; '
                           'EfficientNet and DINOv2 features are not run (unavailable).'),
    },
    'balanced': {
        'label_tr': 'Balanced', 'detector_tiling': 'off',
        'efficientnet': True, 'dinov2': False,
        'description_tr': ('RF-DETR full frame + EfficientNet 19 weak-label attributes. '
                           'DINOv2 30 attributes are not run (unavailable).'),
    },
    'detailed': {
        'label_tr': 'Detailed', 'detector_tiling': None,  # photo_segment default (square)
        'efficientnet': True, 'dinov2': True,
        'description_tr': ('The same three models as the current photo analysis: RF-DETR (square tiles) + '
                           'EfficientNet 19 + DINOv2 30.'),
    },
}
for _base in ('fast', 'balanced', 'detailed'):
    PROFILES[_base]['subtype'] = False
    # Model-list UI: the same stages plus the C08 DINOv2 subtype ensemble on every detected box.
    PROFILES[_base + '_subtype'] = dict(PROFILES[_base], subtype=True,
                                        label_tr=PROFILES[_base]['label_tr'] + ' + subtype',
                                        description_tr=PROFILES[_base]['description_tr'] +
                                        ' Also the DINOv2 C08 subtype ensemble (18 codes).')


def get_profile(name: str | None) -> dict:
    """Return a copy of a known profile; unknown names are rejected, never mapped."""
    key = DEFAULT_PROFILE if name is None else name
    if not isinstance(key, str) or key not in PROFILES:
        raise ValueError('Unknown E11 profile')
    profile = dict(PROFILES[key], name=key, version=PROFILE_VERSION)
    if profile['dinov2'] and not profile['efficientnet']:
        raise ValueError('DINOv2 reuses the EfficientNet intermediate contract')
    return profile


def stage_plan(name: str | None) -> dict:
    """Machine-readable stage list for reports: ran / unavailable per model stage."""
    profile = get_profile(name)
    return {
        'profile': profile['name'], 'version': PROFILE_VERSION,
        'rfdetr': {'status': 'run', 'tiling': profile['detector_tiling'] or 'square'},
        'efficientnet': {'status': 'run'} if profile['efficientnet'] else
        {'status': 'unavailable', 'reason': SKIPPED},
        'dinov2': {'status': 'run'} if profile['dinov2'] else
        {'status': 'unavailable', 'reason': SKIPPED},
        'subtype': {'status': 'run'} if profile['subtype'] else
        {'status': 'unavailable', 'reason': SKIPPED},
    }
