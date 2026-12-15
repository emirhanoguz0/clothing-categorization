"""B06 post-hoc scalar temperature and empirical abstention on calib only.

No model fitting or F05 verified-label claim: v10b's automatic labels stay proxies.
"""
from __future__ import annotations

import math
import numpy as np

from src.evaluation.selective_risk import confidence_curve, reliability_bins
from .metrics import confusion

SCHEMA = "b06-exp019-calibration-v1"


def validate(logits, labels, active_indices):
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    active = list(active_indices)
    if (x.ndim != 2 or not len(x) or not np.isfinite(x).all()
            or y.shape != (len(x),) or y.dtype.kind not in "iu"
            or not active or len(set(active)) != len(active)
            or any(type(i) is not int or not 0 <= i < x.shape[1] for i in active)
            or not np.isin(y, active).all()):
        raise ValueError("Requires finite logits, supported integer labels and unique active indices")
    return x, y.astype(np.int64), active


def probabilities(logits, temperature, active_indices):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    x = np.asarray(logits, dtype=np.float64)
    z = x[:, active_indices] / temperature
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    out = np.zeros_like(x)
    out[:, active_indices] = p
    return out


def fit_temperature(logits, labels, active_indices, *, role):
    if role != "calib":
        raise ValueError("Temperature fitting requires calib; val/test/train forbidden")
    x, y, active = validate(logits, labels, active_indices)
    z = x[:, active]
    z = z - z.max(axis=1, keepdims=True)
    truth = z[np.arange(len(y)), [active.index(int(i)) for i in y]]

    def derivative(beta):
        scores = z * beta
        p = np.exp(scores)
        p /= p.sum(axis=1, keepdims=True)
        return float(np.mean((p * z).sum(axis=1) - truth))

    # NLL is convex in inverse temperature. Fixed bounds T in [0.05, 20].
    lo, hi = .05, 20.0
    for _ in range(64):
        mid = (lo + hi) / 2
        if derivative(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 1 / ((lo + hi) / 2)


def select_threshold(confidence, correct, max_risk, min_support):
    if not math.isfinite(max_risk) or not 0 <= max_risk <= 1 or min_support < 1:
        raise ValueError("Invalid risk/support policy")
    curve = confidence_curve(list(map(float, confidence)), list(map(bool, correct)))
    feasible = [p for p in curve if p["covered"] >= min_support and p["risk"] <= max_risk]
    best = max(feasible, key=lambda p: (p["covered"], -p["threshold"])) if feasible else None
    # JSON null explicitly means reject-all, including confidence=1.
    return dict(threshold=best["threshold"] if best else None,
                status="SELECTED" if best else "ABSTAIN_ALL_NO_FEASIBLE_SUPPORT",
                support=len(confidence), covered=best["covered"] if best else 0,
                risk=best["risk"] if best else None), curve


def accepted(confidence, predictions, profile):
    """Pure application rule. Unknown is a decision, never a new taxonomy code."""
    result = np.zeros(len(confidence), dtype=bool)
    for i, (score, pred) in enumerate(zip(confidence, predictions)):
        threshold = profile["class_thresholds"][str(int(pred))]["threshold"]
        result[i] = threshold is not None and score >= threshold
    return result


def summary(prob, y, mask=None, n_bins=15):
    pred = prob.argmax(1)
    conf = prob.max(1)
    correct = pred == y
    mask = np.ones(len(y), dtype=bool) if mask is None else mask
    bins, ece = reliability_bins(conf.tolist(), correct.tolist(), n_bins)
    # Stable NLL is computed separately from logits by the report builder.
    return dict(n=len(y), accuracy=float(correct.mean()) if len(y) else None,
                mean_confidence=float(conf.mean()) if len(y) else None, ece=ece,
                brier=float(np.mean(np.sum((prob - np.eye(prob.shape[1])[y]) ** 2, axis=1))) if len(y) else None,
                covered=int(mask.sum()), abstained=int((~mask).sum()),
                coverage=float(mask.mean()) if len(y) else None,
                selective_risk=float((~correct[mask]).mean()) if mask.any() else None,
                reliability_bins=bins)


def nll(logits, labels, active, temperature):
    z = logits[:, active] / temperature
    z -= z.max(axis=1, keepdims=True)
    idx = [active.index(int(i)) for i in labels]
    return float(np.mean(np.log(np.exp(z).sum(1)) - z[np.arange(len(labels)), idx]))


def calibrate(logits, labels, provenance, spec, active_indices, *, role, context,
              max_risk=.1, min_support=50, n_bins=15):
    x, y, active = validate(logits, labels, active_indices)
    if x.shape[1] != spec.num_classes or len(provenance) != len(y):
        raise ValueError("Taxonomy/provenance shape mismatch")
    if any(p not in ("human", "auto_keep", "auto_relabel") for p in provenance):
        raise ValueError("Unknown label provenance")
    temperature = fit_temperature(x, y, active, role=role)
    raw = probabilities(x, 1., active)
    scaled = probabilities(x, temperature, active)
    pred, conf = scaled.argmax(1), scaled.max(1)
    correct = pred == y
    global_rule, curve = select_threshold(conf, correct, max_risk, min_support)
    thresholds = {}
    for i in range(spec.num_classes):
        rows = pred == i
        rule, _ = select_threshold(conf[rows], correct[rows], max_risk, min_support)
        if i not in active:
            rule["status"] = "NOT_SUPPORTED"
        thresholds[str(i)] = rule
    profile = dict(schema=SCHEMA, role=role, context=context, class_codes=list(spec.codes),
                   active_indices=active, temperature=temperature, temperature_bounds=[.05, 20.],
                   objective="unweighted unsmoothed multiclass NLL on calib proxy labels",
                   max_empirical_risk=max_risk, min_predicted_class_support=min_support, n_bins=n_bins,
                   class_thresholds=thresholds, global_threshold=global_rule,
                   decision="calibrated max probability >= predicted-class threshold; null -> unknown",
                   integration="OFFLINE_CANDIDATE_B08_NOT_INTEGRATED")
    mask = accepted(conf, pred, profile)
    stages = {"raw": summary(raw, y, n_bins=n_bins),
              "temperature": summary(scaled, y, n_bins=n_bins),
              "class_abstain": summary(scaled, y, mask, n_bins)}
    stages["raw"]["nll"] = nll(x, y, active, 1.)
    stages["temperature"]["nll"] = nll(x, y, active, temperature)
    groups = {}
    prov = np.asarray(provenance)
    for group in ("human", "auto_keep", "auto_relabel"):
        rows = prov == group
        groups[group] = dict(raw=summary(raw[rows], y[rows], n_bins=n_bins),
                             calibrated=summary(scaled[rows], y[rows], mask[rows], n_bins))
    class_rows = []
    for i, code in enumerate(spec.codes):
        rows = y == i
        selected = rows & mask
        predicted = pred == i
        tp = int((rows & predicted).sum())
        class_rows.append(dict(code=code, status="ACTIVE" if i in active else "NOT_SUPPORTED",
                               support=int(rows.sum()), predicted=int(predicted.sum()),
                               f1=2 * tp / (int(rows.sum()) + int(predicted.sum())) if rows.any() or predicted.any() else None,
                               covered=int(selected.sum()),
                               threshold=thresholds[str(i)]["threshold"],
                               threshold_status=thresholds[str(i)]["status"]))
    report = dict(schema=SCHEMA, context=context, stages=stages, by_provenance=groups,
                  per_class=class_rows, coverage_risk=curve,
                  raw_coverage_risk=confidence_curve(raw.max(1).tolist(), (raw.argmax(1) == y).tolist()),
                  confusion=confusion(y, pred, spec.num_classes).tolist(),
                  scope="APPARENT_CALIBRATION_PROXY_LABEL_METRICS_ONLY",
                  ood="NOT_EVALUATED", independent_holdout="NOT_RUN", test="NOT_RUN",
                  limitations=["Temperature and thresholds fitted and measured on the same calib rows",
                               "Automatic labels are not verified truth; human support may be zero",
                               "Empirical risk is not a future-risk guarantee; groups/near-duplicates not established",
                               "Unknown means low-confidence abstention; OOD detection not validated"])
    return profile, report
