"""PHOTO-CLASS-01 #217: pure parent-category guard rules (no model, no I/O).

Only :func:`class_ambiguity` is used outside the offline analysis: photo_segment's opt-in
``--experimental-class-ambiguity`` records it per garment (metadata only, the detector label
is never changed). The ``RULES`` table holds every candidate measured in
evidence/PHOTO-STABLE/PARENT_CLASS_2026-11-10.md, including the rejected v10b-based ones.

A kept RF-DETR8 garment carries its detector class/score, the score-summed class vote
of the overlapping raw pool (``vote_sum``: {class_id: sum of scores}) and the existing
v10b EfficientNet-B0 subtype adapter output on its bbox crop (``v10b``: status, label,
calibrated probabilities over class-structure-v1 codes). The rules only map existing
evidence to ``keep`` / ``abstain`` / ``relabel``; they hold no photo-specific logic
(colour, position) and no tuned threshold: the only constant is a simple majority (0.5).
"""
from __future__ import annotations

# Detector 8-class ids (scripts/e18_court_core.CLASSES order) and their class-structure-v1 group.
DET_GROUP = {0: "upper", 1: "upper", 2: "upper", 3: "lower", 4: "lower", 5: "lower", 6: "upper", 7: "dress"}

# class-structure-v1 code -> detector class id (configs/class_structure_v1.json fashionpedia_2020
# categories/nicknames read in reverse; sweater/cardigan are 'top' in the 8-class detector space).
V10B_TO_DET = {
    "upper/tee": 1, "upper/tank": 1, "upper/hoodie": 1, "upper/sweater": 1, "upper/cardigan": 1,
    "upper/shirt": 0,
    "upper/jacket": 2, "upper/jacket/denim": 2, "upper/jacket/leather": 2, "upper/jacket/blazer": 2,
    "upper/coat": 6,
    "lower/trousers": 3, "lower/trousers/jeans": 3, "lower/leggings": 3, "lower/sweatpants": 3,
    "lower/shorts": 4, "lower/skirt": 5, "dress": 7,
}
MAJORITY = 0.5


def v10b_top(v):
    """(code, probability) of the highest calibrated v10b class, or None."""
    probs = (v or {}).get("probs")
    if not probs:
        return None
    code = max(probs, key=probs.get)
    return code, float(probs[code])


def v10b_parent_mass(v):
    """Calibrated v10b probability summed per detector class id."""
    mass = {}
    for code, p in ((v or {}).get("probs") or {}).items():
        det = V10B_TO_DET.get(code)
        if det is not None:
            mass[det] = mass.get(det, 0.0) + float(p)
    return mass


def v10b_parent(v):
    """Detector class the v10b output supports by simple majority of calibrated mass, else None."""
    mass = v10b_parent_mass(v)
    if not mass:
        return None
    det = max(mass, key=mass.get)
    return det if mass[det] > MAJORITY else None


def vote_winner(vote_sum):
    if not vote_sum:
        return None
    k = max(vote_sum, key=lambda c: (vote_sum[c], -int(c)))
    return int(k)


def _keep():
    return {"action": "keep"}


def vote_ambiguity(vote_sum, class_id):
    """Strongest other class's summed pool score divided by the kept class's summed score."""
    vote_sum = vote_sum or {}
    kept = float(vote_sum.get(str(class_id), 0.0))
    alt = max((float(v) for c, v in vote_sum.items() if int(c) != int(class_id)), default=0.0)
    if kept <= 0:
        return float("inf") if alt > 0 else 0.0
    return alt / kept


def class_ambiguity(kept: dict, pool: list, class_names, iou: float = 0.5) -> dict:
    """PHOTO-CLASS-01 opt-in metadata for one kept detection.

    ``pool`` holds the pre-NMS rows (``mask``, ``confidence``, ``class_id``; all windows,
    every score the detector returned). Rows whose mask IoU with the kept mask is >= ``iou``
    vote for their class with their score. ``flagged`` is True when another class holds at
    least half (``MAJORITY``) of the kept class's summed score. Never relabels.
    """
    import numpy as np
    km = np.asarray(kept["mask"], dtype=bool)
    sums = {}
    for row in pool:
        m = np.asarray(row["mask"], dtype=bool)
        if m.shape != km.shape:
            raise ValueError("pool mask shape differs from the kept mask")
        inter = np.logical_and(m, km).sum()
        if inter and inter / np.logical_or(m, km).sum() >= iou:
            sums[int(row["class_id"])] = sums.get(int(row["class_id"]), 0.0) + float(row["confidence"])
    sums.setdefault(int(kept["class_id"]), float(kept["confidence"]))
    vote = {str(c): v for c, v in sums.items()}
    ratio = vote_ambiguity(vote, kept["class_id"])
    alts = [c for c in sums if c != int(kept["class_id"])]
    alt = max(alts, key=lambda c: (sums[c], -c)) if alts else None
    return {"flagged": bool(ratio >= MAJORITY), "ratio": round(float(ratio), 4),
            "alternative_class_name": None if alt is None else class_names[alt],
            "class_vote": {class_names[c]: round(v, 4) for c, v in sorted(sums.items(), key=lambda x: -x[1])}}


def rule_vote_ambiguity_abstain(r):
    """Abstain (keep the garment, withhold the parent label) when another class holds at least
    half of the kept class's summed pool score: the detector itself is split."""
    if vote_ambiguity(r.get("vote_sum"), r["class_id"]) >= MAJORITY:
        return {"action": "abstain"}
    return _keep()


def rule_vote(r):
    """Relabel to the class with the largest summed pool score (detector-only evidence)."""
    w = vote_winner(r.get("vote_sum"))
    return _keep() if w is None or w == r["class_id"] else {"action": "relabel", "class_id": w}


def rule_v10b_group_abstain(r):
    """Abstain when the v10b majority parent lies in another top-level group (E17 conflict)."""
    p = v10b_parent(r.get("v10b"))
    if p is None or DET_GROUP[p] == DET_GROUP[r["class_id"]]:
        return _keep()
    return {"action": "abstain"}


def rule_v10b_parent_abstain(r):
    """Abstain when the v10b majority parent differs from the detector class."""
    p = v10b_parent(r.get("v10b"))
    return _keep() if p is None or p == r["class_id"] else {"action": "abstain"}


def rule_v10b_vote_relabel(r):
    """Relabel only when two independent signals agree: the v10b majority parent differs from
    the detector class AND the detector's own raw pool also proposes that class with a
    larger summed score. Otherwise keep."""
    p = v10b_parent(r.get("v10b"))
    vs = r.get("vote_sum") or {}
    if p is None or p == r["class_id"]:
        return _keep()
    if vs.get(str(p), 0.0) > vs.get(str(r["class_id"]), 0.0):
        return {"action": "relabel", "class_id": p}
    return _keep()


def rule_v10b_vote_guard(r):
    """``rule_v10b_vote_relabel`` and, when the signals do not agree but v10b's majority
    parent is in another group, abstain instead of keeping the detector label."""
    d = rule_v10b_vote_relabel(r)
    if d["action"] == "relabel":
        return d
    return rule_v10b_group_abstain(r)


def rule_v10b_vote_present(r):
    """Relabel to the v10b majority parent when the detector pool contains that class at all."""
    p = v10b_parent(r.get("v10b"))
    if p is None or p == r["class_id"]:
        return _keep()
    return {"action": "relabel", "class_id": p} if str(p) in (r.get("vote_sum") or {}) else _keep()


RULES = {
    "oy_belirsizligi_cekimser": rule_vote_ambiguity_abstain,
    "oy_toplami": rule_vote,
    "v10b_grup_cekimser": rule_v10b_group_abstain,
    "v10b_ana_cekimser": rule_v10b_parent_abstain,
    "v10b_ve_oy_duzelt": rule_v10b_vote_relabel,
    "v10b_ve_oy_duzelt_grup_cekimser": rule_v10b_vote_guard,
    "v10b_havuzda_varsa_duzelt": rule_v10b_vote_present,
}
RULE_DOC = {k: (f.__doc__ or "").split("\n")[0].strip() for k, f in RULES.items()}
