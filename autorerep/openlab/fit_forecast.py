"""Training-only forecast of the Top-1 difference for an out-of-fold edit.

The prediction is conditional on transfer of the observed error process. Without
assumptions about the next population, even the sign is unidentified.
"""

import numpy as np
from scipy.special import betaincinv

from .fit_diagnostics import _inputs, _probabilities, _stress


def _deletions(change, ids):
    """Remove each block from the measured rows. No refitting."""
    counts = np.bincount(ids)
    totals = np.bincount(ids, weights=change)
    deleted = (change.sum() - totals) / (len(change) - counts)
    return float(deleted.min()), float(deleted.max())


def forecast(y, baseline, candidate, groups, folds, *, tried=1):
    """Estimate paired accuracy gain in fractions. No test inputs or selection veto.

    The three outcomes are a correction, an introduced mistake and unchanged
    correctness. Smooth their frequencies with half an observation each, using
    group-size effective sample size to avoid counting clones as independent.
    Bonferroni tails on the two marginal Beta distributions cover both rates
    under this working model. Widen for search, omitted blocks and class mix.
    """
    if isinstance(tried, bool) or not isinstance(tried, (int, np.integer)) or tried < 1:
        raise ValueError(
            "tried must count all examined candidates, including this one."
        )
    tried = int(tried)
    y, base, group, classes, counts, _ = _inputs(y, baseline, groups)
    n = len(y)
    trial = _probabilities(candidate, n)
    if trial.shape != base.shape:
        raise ValueError("Both arms must use the same class columns.")
    folds = np.asarray(folds)
    if folds.shape != y.shape or folds.dtype.kind not in "iu":
        raise ValueError("Supply an integer fold ID per training row.")
    ids, fold = np.unique(folds, return_inverse=True)
    _, first, sizes = np.unique(group, return_index=True, return_counts=True)
    if len(ids) < 2 or np.any(fold[first[group]] != fold):
        raise ValueError("Use at least two group-disjoint outer folds.")

    change = (trial.argmax(1) == y).astype(int) - (base.argmax(1) == y)
    raw = float(change.mean())
    effective = n**2 / float(sizes.astype(float) @ sizes)
    point = raw * effective / (effective + 1.5)
    # Union bound over four one-sided tails per candidate. Adaptive reuse
    # cannot be corrected by knowing the number of candidates alone.
    tail = 0.05 / (4 * tried)
    rates = np.array([(change > 0).mean(), (change < 0).mean()])
    a, b = 0.5 + effective * rates, 1.0 + effective * (1 - rates)
    lower = betaincinv(a, b, tail)
    upper = 1 - betaincinv(b, a, tail)
    stationary_low = float(lower[0] - upper[1])
    stationary_high = float(upper[0] - lower[1])

    fold_delta = np.bincount(fold, weights=change) / np.bincount(fold)
    fold_low, fold_high = float(fold_delta.min()), float(fold_delta.max())
    drop_low, drop_high = _deletions(change, fold)
    group_low, group_high = _deletions(change, group)
    class_delta = np.bincount(y, weights=change)[classes] / counts
    mix_low = _stress(counts, class_delta, 1)[0]
    mix_high = _stress(counts, class_delta, -1)[0]
    missing = len(classes) != base.shape[1]
    # Shift the sampling band by the empirical mix offsets. Block deletion
    # contrasts are separate scenarios, not independent random errors.
    low = max(-1.0, min(stationary_low + mix_low - raw, drop_low, group_low))
    high = min(1.0, max(stationary_high + mix_high - raw, drop_high, group_high))

    reasons = []
    if fold_low < 0 < fold_high:
        reasons.append("The effect changes sign across folds.")
    if raw and drop_low <= 0 <= drop_high:
        reasons.append("Removing a fold can erase the observed direction.")
    if raw and group_low <= 0 <= group_high:
        reasons.append("Removing one group can erase the observed direction.")
    if raw and mix_low <= 0 <= mix_high:
        reasons.append(
            "A class mixture in the stress range can erase the gain or loss."
        )
    fragile = bool(reasons)
    if missing:
        reasons.append(
            "Some classes have no training examples. Their effects are unknown."
        )
    if not change.any():
        reasons.append(
            "No observed corrections or harms. The unseen rates remain uncertain."
        )
    if low <= 0 <= high:
        reasons.append("The sensitivity range includes zero.")
    confidence = "fragile" if fragile else "limited" if reasons else "consistent"
    advice = "retain" if raw <= 0 else "challenge" if fragile or missing else "compare"
    return {
        "point": point,
        "low": low,
        "high": high,
        "raw": raw,
        "tried": tried,
        "n": n,
        "groups": len(sizes),
        "effective_groups": effective,
        "discordant_groups": int(np.unique(group[change != 0]).size),
        "stationary_low": stationary_low,
        "stationary_high": stationary_high,
        "folds": len(ids),
        "fold_low": fold_low,
        "fold_high": fold_high,
        "leave_one_fold_low": drop_low,
        "leave_one_fold_high": drop_high,
        "leave_one_group_low": group_low,
        "leave_one_group_high": group_high,
        "mix_low": mix_low,
        "mix_high": mix_high,
        "balanced": None if missing else float(class_delta.mean()),
        "unrestricted_low": -1.0 if missing else float(class_delta.min()),
        "unrestricted_high": 1.0 if missing else float(class_delta.max()),
        "direction": "positive" if raw > 0 else "negative" if raw < 0 else "flat",
        "confidence": confidence,
        "advice": advice,
        "reasons": reasons,
        "scope": (
            "Training folds only. Point assumes training class mix and stable conditional "
            "effects, with half a count per paired outcome at group-size effective N. "
            "Sensitivity uses marginal Beta tails 0.05/(4*tried), deleting one group or "
            "fold, and class masses 0.5 to 1.5 times observed. Unrestricted mix holds "
            "class effects fixed. No calibrated test coverage or correction for adaptive "
            "reuse, prior checkpoint exposure, refitting or within-class shifts."
        ),
    }
