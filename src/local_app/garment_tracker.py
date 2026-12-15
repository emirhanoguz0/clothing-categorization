"""E10 experimental session-local garment tracking; pure Python, no model imports.

Scope (#110 ``E10_LOCAL_PROTO_DEV=GO``): a user-started local webcam run analyses
a few frames one at a time with the existing photo pipeline; this module only
associates the per-frame detector output.

* ``track_id`` (``T1``, ``T2`` ...) is a temporary label of ONE tracking run. It is
  not an E02/F01 ``garment_id`` (that stays per-frame, source-bound evidence) and
  is never persisted, re-used across runs or treated as a dataset identity.
* Association is deterministic: bbox IoU against a motion-predicted box, centre
  distance normalised by garment size, size-ratio gate and parent-class
  compatibility (``configs/class_structure_v1.json`` upper/lower/dress groups).
  One detection <-> at most one track per frame (greedy over a total order).
* A missed frame never mints a new ID: confirmed tracks become ``lost`` for up to
  ``max_misses`` analysed frames before ending. Unconfirmed one-frame tracks are
  dropped instead of inflating ID counts.
* Subtype/attribute states are copied verbatim per frame (``unknown``,
  ``unavailable``, abstain reasons, uncalibrated statuses). No cross-frame vote
  turns them into a calibrated label; a track shows a subtype label only when
  every frame that has one reported the same ``predicted`` label.

Masks are not used (bbox only); no ground truth exists for webcam frames, so
``id_switches`` is computable only for synthetic sequences with known identity.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math

from .result_view import DETECTOR_GROUP, PARENT_TR

TRACK_VERSION = 'e10-track-v1'
MAX_FRAMES = 10
STATE_TR = {'tentative': 'New (unverified)', 'confirmed': 'Tracking',
            'lost': 'Temporarily lost', 'ended': 'Ended'}
NOTICES = (
    'EXPERIMENTAL E10 tracking: the track ID is a temporary label belonging only to this tracking session; it is not a garment_id.',
    'Matching relies only on box geometry and parent class agreement; mask and appearance similarity are not used.',
    'There is no human ground truth for webcam frames; the ID-switch count is measured only in synthetic tests.',
    'Subtype/attribute uncertainties are kept per frame; no calibrated label is produced by voting across frames.',
)


@dataclass(frozen=True)
class TrackerConfig:
    iou_gate: float = 0.2            # minimum IoU (vs predicted or last box) ...
    center_gate: float = 0.6         # ... or centre distance / garment size
    size_ratio_max: float = 3.0      # area ratio gate (both directions)
    group_penalty: float = 0.15      # different parent within the same upper/lower/dress group
    change_iou: float = 0.6          # incompatible parent only above this IoU (category change)
    change_penalty: float = 0.35
    miss_penalty: float = 0.05
    max_misses: int = 2              # analysed frames a confirmed track may be missing
    min_hits: int = 2                # frames before a track counts as confirmed
    history: int = 6                 # bounded per-track class/subtype history
    ambiguity_margin: float = 0.08   # runner-up cost within this margin -> flagged
    class_stable_share: float = 0.6
    max_tracks: int = 32


def _box(value) -> tuple[float, float, float, float]:
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
            or value[0] >= value[2] or value[1] >= value[3]):
        raise ValueError('Invalid bbox_xyxy')
    return tuple(float(v) for v in value)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0


def _center(b):
    return ((b[0]+b[2]) / 2, (b[1]+b[3]) / 2)


def _area(b):
    return (b[2]-b[0]) * (b[3]-b[1])


def _subtype(value) -> dict:
    """Copy only the E02 subtype fields needed for display; never upgrade a state."""
    if not isinstance(value, dict):
        return {'status': 'unavailable', 'label_id': None, 'confidence': None,
                'calibration_status': 'not_available', 'abstain_reason': 'NO_SUBTYPE_INFERENCE'}
    status = value.get('status') if value.get('status') in (
        'predicted', 'unknown', 'unavailable', 'not_applicable') else 'unavailable'
    predicted = status == 'predicted'
    return {'status': status, 'label_id': value.get('label_id') if predicted else None,
            'confidence': value.get('confidence') if predicted else None,
            'calibration_status': value.get('calibration_status', 'not_available'),
            'abstain_reason': value.get('abstain_reason')}


def frame_detections(report: dict, subtype_observation: dict | None = None,
                     detector_run_id: str | None = None) -> list[dict]:
    """Machine-readable result.json (+ optional E02 subtype file) -> tracker input.

    The E02 subtype row is attached only through the F01/E07 binding of
    (source SHA, detector run, instance index); never by list position or bbox.
    """
    if not isinstance(report, dict) or not isinstance(report.get('instances'), list):
        raise ValueError('Invalid result report')
    by_gid = {}
    if subtype_observation is not None and detector_run_id:
        from src.model_contracts.identity import make_binding
        sha = report.get('source_image_sha256')
        by_gid = {g['garment_id']: g for g in subtype_observation.get('instances', [])
                  if isinstance(g, dict) and isinstance(g.get('garment_id'), str)}
    detections = []
    for row in report['instances']:
        seg = row.get('segmentation') or {}
        gid, sub = None, None
        if by_gid:
            gid = make_binding(sha, detector_run_id, row['instance_index'])['garment_id']
            sub = (by_gid.get(gid) or {}).get('subtype')
        detections.append({
            'instance_index': row['instance_index'], 'parent': seg.get('class_name'),
            'score': seg.get('confidence'), 'bbox_xyxy': list(seg.get('bbox_xyxy') or []),
            'garment_id': gid, 'subtype': _subtype(sub),
            'attribute_status': {k: (row.get(k) or {}).get('status', 'unavailable')
                                 for k in ('efficientnet', 'dinov2')},
        })
    return detections


class _Track:
    def __init__(self, number: int, det: dict, frame: int, cfg: TrackerConfig):
        self.number, self.cfg = number, cfg
        self.box = det['_box']
        self.velocity = (0.0, 0.0)
        self.first = self.last = frame
        self.hits, self.misses, self.state = 1, 0, 'tentative'
        self.classes = deque([det['parent']], maxlen=cfg.history)
        self.subtypes = deque([dict(det['subtype'], frame=frame)], maxlen=cfg.history)
        self.attr = det['attribute_status']
        self.score = det['score']
        self.ambiguous = self.class_changes = self.recoveries = 0
        self.step_total = 0.0

    @property
    def track_id(self):
        return f'T{self.number}'

    def predicted(self, frame: int):
        gap = frame - self.last
        dx, dy = (v * gap for v in self.velocity)
        return (self.box[0]+dx, self.box[1]+dy, self.box[2]+dx, self.box[3]+dy)

    def update(self, det: dict, frame: int, ambiguous: bool):
        old, gap = self.box, max(1, frame - self.last)
        (ox, oy), (nx, ny) = _center(old), _center(det['_box'])
        # Damped constant-velocity estimate; reduces jitter-driven overshoot.
        self.velocity = (0.5*self.velocity[0] + 0.5*(nx-ox)/gap, 0.5*self.velocity[1] + 0.5*(ny-oy)/gap)
        scale = math.sqrt(max(_area(old), 1e-9))
        self.step_total += math.hypot(nx-ox, ny-oy) / scale
        if self.classes and det['parent'] != self.classes[-1]:
            self.class_changes += 1
        if self.state == 'lost':
            self.recoveries += 1
        self.box, self.last, self.score = det['_box'], frame, det['score']
        self.classes.append(det['parent'])
        self.subtypes.append(dict(det['subtype'], frame=frame))
        self.attr = det['attribute_status']
        self.hits += 1
        self.misses = 0
        self.ambiguous += int(ambiguous)
        self.state = 'confirmed' if self.hits >= self.cfg.min_hits else 'tentative'

    def summary(self) -> dict:
        votes = Counter(self.classes)
        # Deterministic: highest count, then most recent occurrence.
        order = list(self.classes)
        parent, count = max(votes.items(), key=lambda kv: (kv[1], max(i for i, c in enumerate(order) if c == kv[0])))
        statuses = Counter(s['status'] for s in self.subtypes)
        labels = {s['label_id'] for s in self.subtypes if s['status'] == 'predicted'}
        consistent = (next(iter(labels)) if len(labels) == 1 and statuses['predicted'] == len(self.subtypes)
                      else None)
        return {
            'track_id': self.track_id, 'state': self.state, 'state_label': STATE_TR[self.state],
            'parent': parent, 'parent_tr': PARENT_TR.get(parent, parent),
            'class_stable': count / len(self.classes) >= self.cfg.class_stable_share,
            'class_votes': dict(sorted(votes.items())), 'class_changes': self.class_changes,
            'first_frame': self.first, 'last_frame': self.last, 'hits': self.hits, 'misses': self.misses,
            'recoveries': self.recoveries, 'ambiguous_matches': self.ambiguous,
            'last_bbox_xyxy': [round(v, 2) for v in self.box], 'last_score': self.score,
            'mean_step': round(self.step_total/(self.hits-1), 4) if self.hits > 1 else None,
            'subtype': {'history': [dict(s) for s in self.subtypes],
                        'status_counts': dict(sorted(statuses.items())),
                        'consistent_predicted_label': consistent,
                        'note': ('Same calibrated prediction in all frames' if consistent else
                                 'Uncertain/missing across frames; no single calibrated label was given')},
            'attribute_status': dict(self.attr),
        }


class GarmentTracker:
    """One tracking run; frames must be fed in capture order, one at a time."""

    def __init__(self, config: TrackerConfig | None = None, max_frames: int | None = MAX_FRAMES):
        if max_frames is not None and not 1 <= max_frames <= MAX_FRAMES:
            raise ValueError('max_frames out of range')
        self.cfg = config or TrackerConfig()
        self.max_frames = max_frames
        self.reserved = 0                 # frames accepted for upload (incl. in-flight)
        self.frame = 0                    # frames processed (success or failure)
        self.next_number = 1
        self.tracks: list[_Track] = []
        self.ended: deque[dict] = deque(maxlen=MAX_FRAMES)
        self.frames: deque[dict] = deque(maxlen=MAX_FRAMES)
        self.totals = Counter()
        self.timed_frames = 0
        self.analysis_seconds = 0.0

    # -- budget (called by the HTTP layer before a frame is uploaded) --------------
    def reserve(self) -> bool:
        if self.max_frames is not None and self.reserved >= self.max_frames:
            return False
        self.reserved += 1
        return True

    def release(self) -> None:
        """Undo a reservation whose upload never started a model job."""
        self.reserved = max(self.frame, self.reserved - 1)

    # -- association ----------------------------------------------------------------
    def _cost(self, track: _Track, det: dict):
        box, pred = det['_box'], track.predicted(self.frame)
        overlap = max(iou(pred, box), iou(track.box, box))
        (px, py), (dx, dy) = _center(pred), _center(box)
        scale = math.sqrt(max(min(_area(track.box), _area(box)), 1e-9))
        dist = math.hypot(px-dx, py-dy) / scale
        ratio = _area(box) / max(_area(track.box), 1e-9)
        if not (1/self.cfg.size_ratio_max <= ratio <= self.cfg.size_ratio_max):
            return None
        if overlap < self.cfg.iou_gate and dist > self.cfg.center_gate:
            return None
        last = track.classes[-1]
        if det['parent'] == last:
            penalty = 0.0
        elif DETECTOR_GROUP.get(det['parent'], '?') == DETECTOR_GROUP.get(last, '!'):
            penalty = self.cfg.group_penalty
        elif overlap >= self.cfg.change_iou:
            penalty = self.cfg.change_penalty
        else:
            return None
        return 0.6*(1-overlap) + 0.4*min(dist, 1.0) + penalty + self.cfg.miss_penalty*track.misses

    def update(self, detections: list[dict], *, timing: dict | None = None,
               result_url: str | None = None) -> dict:
        if self.max_frames is not None and self.frame >= self.max_frames:
            raise ValueError('Tracking frame budget exhausted')
        dets = []
        for d in detections:
            d = dict(d, _box=_box(d['bbox_xyxy']))
            if not isinstance(d.get('parent'), str) or not d['parent']:
                raise ValueError('Missing parent class')
            d['subtype'] = _subtype(d.get('subtype'))  # never trust an un-normalised state
            d.setdefault('attribute_status', {})
            dets.append(d)
        self.frame += 1
        frame = self.frame
        live = [t for t in self.tracks if t.state != 'ended']
        pairs = []
        for t in live:
            for j, d in enumerate(dets):
                cost = self._cost(t, d)
                if cost is not None:
                    pairs.append((round(cost, 9), t.number, j))
        pairs.sort()
        used_t, used_d, matches = set(), set(), {}
        for cost, number, j in pairs:
            if number in used_t or j in used_d:
                continue
            used_t.add(number); used_d.add(j)
            # Ambiguous if another free-at-the-time candidate was nearly as good.
            rivals = [c for c, n, k in pairs if (n == number) != (k == j)
                      and c - cost <= self.cfg.ambiguity_margin]
            matches[number] = (j, bool(rivals))
        events = Counter()
        assigned = {}
        uncertain = set()
        for t in live:
            if t.number in matches:
                j, ambiguous = matches[t.number]
                was_lost = t.state == 'lost'
                before = t.class_changes
                t.update(dets[j], frame, ambiguous)
                assigned[j] = t.track_id
                if ambiguous:
                    uncertain.add(j)
                events['matched'] += 1
                events['recovered'] += int(was_lost)
                events['ambiguous'] += int(ambiguous)
                events['class_changes'] += t.class_changes - before
            else:
                t.misses += 1
                if t.state == 'tentative' or t.misses > self.cfg.max_misses:
                    events['dropped' if t.state == 'tentative' else 'ended'] += 1
                    t.state = 'ended'
                    if t.hits >= self.cfg.min_hits:
                        self.ended.append(t.summary())
                else:
                    t.state = 'lost'
                    events['lost'] += 1
        for j, d in enumerate(dets):
            if j in used_d:
                continue
            if sum(t.state != 'ended' for t in self.tracks) >= self.cfg.max_tracks:
                events['overflow'] += 1
                continue
            t = _Track(self.next_number, d, frame, self.cfg)
            self.next_number += 1
            self.tracks.append(t)
            assigned[j] = t.track_id
            events['new'] += 1
        self.tracks = [t for t in self.tracks if t.state != 'ended']
        self.totals.update(events)
        record = {'frame': frame, 'status': 'analysed', 'detections': len(dets),
                  'assignments': [{'instance_index': d.get('instance_index', j), 'track_id': assigned.get(j),
                                   'garment_id': d.get('garment_id'), 'ambiguous': j in uncertain}
                                  for j, d in enumerate(dets)],
                  'events': dict(sorted((+events).items())), 'timing': dict(timing or {}),
                  'result_url': result_url}
        self._record(record)
        return record

    def record_failure(self, code: str, timing: dict | None = None) -> dict:
        """A failed analysis is NOT an empty frame: tracks are neither aged nor matched."""
        if self.max_frames is not None and self.frame >= self.max_frames:
            raise ValueError('Tracking frame budget exhausted')
        self.frame += 1
        record = {'frame': self.frame, 'status': 'failed', 'error_code': code, 'detections': None,
                  'assignments': [], 'events': {}, 'timing': dict(timing or {}), 'result_url': None}
        self._record(record)
        self.totals['failed_frames'] += 1
        return record

    def _record(self, record: dict) -> None:
        self.frames.append(record)
        duration = record['timing'].get('analysis_seconds')
        if type(duration) in (int, float):
            self.timed_frames += 1
            self.analysis_seconds += duration

    def snapshot(self) -> dict:
        return {
            'version': TRACK_VERSION, 'experimental': True, 'max_frames': self.max_frames,
            'frames_analysed': self.frame,
            'frames_remaining': self.max_frames - self.reserved if self.max_frames is not None else None,
            'tracks': [t.summary() for t in self.tracks],
            'ended_tracks': list(self.ended),
            'frames': [dict(f) for f in self.frames],
            'metrics': {
                'tracks_created': self.next_number - 1, 'active_tracks': len(self.tracks),
                'matched': self.totals['matched'], 'new': self.totals['new'],
                'lost_events': self.totals['lost'], 'recovered': self.totals['recovered'],
                'ended': self.totals['ended'], 'dropped_unconfirmed': self.totals['dropped'],
                'ambiguous_matches': self.totals['ambiguous'], 'class_changes': self.totals['class_changes'],
                'failed_frames': self.totals['failed_frames'], 'overflow': self.totals['overflow'],
                'analysis_seconds_total': round(self.analysis_seconds, 3) if self.timed_frames else None,
                'analysis_seconds_mean': round(self.analysis_seconds/self.timed_frames, 3) if self.timed_frames else None,
                'id_switches': 'NOT_MEASURED_NO_GT',
            },
            'notices': list(NOTICES),
        }


def id_switches(sequence: list[dict]) -> dict:
    """Synthetic evaluation only: sequence of {gt_id: track_id|None} per frame.

    Counts an ID switch when a ground-truth object is matched to a different
    track than its previous matched track, and fragments when a matched object
    becomes unmatched while still present.
    """
    last, gap, switches, fragments, matched = {}, set(), 0, 0, 0
    for frame in sequence:
        for gt, track in frame.items():
            if track is None:
                if gt in last and gt not in gap:
                    fragments += 1
                    gap.add(gt)
                continue
            gap.discard(gt)
            matched += 1
            if gt in last and last[gt] != track:
                switches += 1
            last[gt] = track
    return {'id_switches': switches, 'fragments': fragments, 'matched': matched}
