"""Fit-only classification diagnostics, conditional on the supplied predictions.

Labels index probability columns. Each row contributes once to every point estimate.
No fitting, data loading, model selection or access to a final evaluation set.
"""

import numpy as np
from scipy.spatial.distance import cdist

_BOOTSTRAPS = 4096
_PERMUTATIONS = 499
_FLOOR = 1e-15


def _probabilities(values, n):
    p = np.asarray(values)
    if p.ndim != 2 or p.shape[0] != n or p.shape[1] < 2 or p.dtype.kind not in "fiu":
        raise ValueError(
            "Expected a numeric N by K matrix of class probabilities, K >= 2."
        )
    p = p.astype(float, copy=False)
    if (
        not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
        or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Probability rows must be finite, nonnegative and sum to one.")
    return p


def _targets(y, groups):
    y = np.asarray(y)
    if y.ndim != 1 or y.size == 0 or y.dtype.kind not in "biu":
        raise ValueError("Use a nonempty integer label vector.")
    groups = np.asarray(groups)
    if (
        groups.shape != y.shape
        or groups.dtype.kind not in "biufUS"
        or (groups.dtype.kind == "f" and not np.isfinite(groups).all())
    ):
        raise ValueError("Supply one valid group ID per row.")
    _, group = np.unique(groups, return_inverse=True)
    return y, group


def _inputs(y, probabilities, groups):
    y, group = _targets(y, groups)
    p = _probabilities(probabilities, len(y))
    if y.min() < 0 or y.max() >= p.shape[1]:
        raise ValueError("Each label must index a probability column.")
    y = y.astype(int, copy=False)
    classes, counts = np.unique(y, return_counts=True)
    warnings = []
    if len(classes) < p.shape[1]:
        warnings.append(
            "Class summaries cover observed labels only. No inference for absent classes."
        )
    return y, p, group, classes, counts, warnings


def _loss(y, p):
    return float(-np.log(np.maximum(p[np.arange(len(y)), y], _FLOOR)).mean())


def _mean(values):
    return float(values.mean()) if values.size else None


def _neighbors(x, y, group, rng):
    """One cross-group edge per row, independent of labels even under distance ties."""
    n = len(y)
    nearest = np.empty(n, dtype=int)
    separation = np.full(n, np.nan)
    order = rng.permutation(n)
    reference = x[order]
    if n >= 4096:
        from .distance_blocks import by_class

        return by_class(x, reference, y, group, order)
    ties = 0
    # A bounded distance block avoids materializing an N by N matrix.
    block = max(1, 1_000_000 // n)
    for start in range(0, n, block):
        rows = slice(start, start + block)
        distances = cdist(x[rows], reference)
        distances[group[rows, None] == group[order]] = np.inf
        closest = distances.argmin(axis=1)
        nearest[rows] = order[closest]
        ties += int(
            ((distances == distances.min(axis=1, keepdims=True)).sum(axis=1) > 1).sum()
        )
        same = y[rows, None] == y[order]
        a = distances.min(axis=1, where=same, initial=np.inf)
        b = distances.min(axis=1, where=~same, initial=np.inf)
        valid = np.isfinite(a) & np.isfinite(b) & ((a + b) > 0)
        separation[rows][valid] = (b[valid] - a[valid]) / (a[valid] + b[valid])
    return nearest, separation[np.isfinite(separation)], ties


def _permutation(y, group, nearest, rng):
    """Permute entire label blocks among equal-size groups, preserving row order."""
    sizes = np.bincount(group)
    rows = np.split(np.argsort(group, kind="stable"), sizes.cumsum()[:-1])
    blocks = []
    for size in np.unique(sizes):
        block = np.stack([rows[i] for i in np.flatnonzero(sizes == size)])
        if np.any(y[block] != y[block[0]]):
            blocks.append(block)
    if not blocks:
        return None, None
    observed = int(np.sum(y == y[nearest]))
    null = np.empty(_PERMUTATIONS, dtype=int)
    shuffled = y.copy()
    for i in range(len(null)):
        for block in blocks:
            shuffled[block] = y[rng.permutation(block, axis=0)]
        null[i] = np.sum(shuffled == shuffled[nearest])
    return float((1 + np.sum(null >= observed)) / (len(null) + 1)), float(
        null.mean() / len(y)
    )


def _center(features, n):
    x = np.asarray(features)
    if (
        x.ndim != 2
        or x.shape[0] != n
        or x.shape[1] == 0
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
    ):
        raise ValueError("Features must be a finite N by D matrix.")
    # One global rescaling leaves Euclidean neighbors and variance shares invariant.
    x = x.astype(float, copy=True)
    # Remove constant coordinates before scaling to preserve small varying coordinates.
    x[:, x.max(axis=0) == x.min(axis=0)] = 0
    x /= np.abs(x).max() or 1.0
    x -= x[0].copy()
    x -= x.mean(axis=0)
    return x


def same_class_neighbors(y, features, groups, seed) -> np.ndarray:
    """Per-row cross-group agreement using exactly the profile's tie rule."""
    y, group = _targets(y, groups)
    x = _center(features, len(y))
    if not group.max() or not x.any():
        raise ValueError(
            "Cross-group agreement requires multiple groups and varying features."
        )
    nearest, _, _ = _neighbors(x, y, group, np.random.default_rng(seed))
    return y[nearest] == y


def profile(y, probabilities, features, groups, seed, *, diagnostics=None):
    """Profile fit geometry and errors. Neighbor labels never enter the edge search."""
    y, p, group, classes, counts, warnings = _inputs(y, probabilities, groups)
    rng = np.random.default_rng(seed)
    x = _center(features, len(y))
    singular = np.linalg.svd(x, compute_uv=False)
    rank = int(np.sum(singular > singular[0] * max(x.shape) * np.finfo(float).eps))
    between = effective_rank = accuracy_nn = p_value = null_mean = None
    separation = np.empty(0)
    shares = np.empty(0)
    ties = 0
    if rank:
        variance = singular**2
        total = variance.sum()
        shares = variance[:rank] / total
        effective_rank = float(np.exp(-np.dot(shares, np.log(shares))))
        scatter = sum(
            n * np.sum(x[y == label].mean(axis=0) ** 2)
            for label, n in zip(classes, counts, strict=True)
        )
        between = float(np.clip(scatter / total, 0, 1))
    else:
        warnings.append(
            "Constant features. Variance ratios and neighbor geometry are undefined."
        )
    if len(counts) == 1:
        warnings.append(
            "Only one observed class. No between-class discrimination can be assessed."
        )
    if not group.max():
        warnings.append("Only one group. Cross-group neighbors are undefined.")
    elif rank:
        nearest, separation, ties = _neighbors(x, y, group, rng)
        if diagnostics is not None:
            diagnostics["same_class"] = y[nearest] == y
        accuracy_nn = float(np.mean(y[nearest] == y))
        p_value, null_mean = _permutation(y, group, nearest, rng)
        if ties:
            warnings.append(
                "Nearest-distance ties use one seeded random ordering independent of labels."
            )
        if p_value is None:
            warnings.append(
                "No distinct label blocks can be exchanged among equal-size groups."
            )
        if len(separation) < len(y):
            warnings.append(
                "Separation excludes rows without both neighbor types or with zero distance sum."
            )
    pred = p.argmax(axis=1)
    correct = pred == y
    top = np.partition(p, -2, axis=1)[:, -2:]
    margin = p[np.arange(len(y)), y] - np.where(correct, top[:, 0], top[:, 1])
    bins = []
    for low, high in ((0, 0.5), (0.5, 0.8), (0.8, 1.0)):
        mask = (top[:, 1] >= low) & ((top[:, 1] < high) if high < 1 else True)
        bins.append(
            {
                "low": low,
                "high": high,
                "n": int(mask.sum()),
                "error": _mean(~correct[mask]),
            }
        )
    return {
        "scope": "Fit only. Geometry can reflect earlier supervised fitting. No independent performance claim.",
        "n": len(y),
        "groups": int(group.max() + 1),
        "seed": int(seed),
        "classes": classes.tolist(),
        "class_support": counts.tolist(),
        "accuracy": float(correct.mean()),
        "loss": _loss(y, p),
        "class_error": [_mean(~correct[y == c]) for c in classes],
        "confidence_bins": bins,
        "bin_rule": "Left inclusive; final bin includes 1.",
        "margin": {
            "definition": "True probability minus largest rival.",
            "mean": _mean(margin),
            "correct": _mean(margin[correct]),
            "incorrect": _mean(margin[~correct]),
            "ties": int((margin == 0).sum()),
        },
        "rank": rank,
        "effective_rank": effective_rank,
        "variance_shares_top8": shares[:8].tolist(),
        "between_ratio": between,
        "within_ratio": 1 - between if between is not None else None,
        "neighbor_accuracy": accuracy_nn,
        "neighbor_ties": ties,
        "neighbor_separation": _mean(separation),
        "separation_rows": len(separation),
        "distance": "Cross-group Euclidean. Separation = (nearest other-class distance minus nearest same-class distance) / their sum.",
        "permutation_p": p_value,
        "permutation_mean": null_mean,
        "permutations": _PERMUTATIONS if p_value is not None else 0,
        "null": "Upper-tail nearest-label agreement, plus-one correction. Fixed features and edges. Assumes exchangeable equal-size group label blocks in within-group row order.",
        "warnings": warnings,
    }


def boundary_geometry(y, vectors, probabilities, folds, limit=6):
    """On the most confused pairs, is the hidden contrast stable or easily reversed?

    Fit the axis and midpoint without each fold. Only then check the sign against
    the true class. It is a diagnostic witness, never an input to query inference.
    """
    x = _center(vectors, len(y))
    p = _probabilities(probabilities, len(y))
    y, folds = np.asarray(y), np.asarray(folds)
    best = p.argmax(1)
    pairs, counts = np.unique(
        np.sort(np.stack([y, best], axis=1)[y != best], axis=1),
        axis=0,
        return_counts=True,
    )
    rows = []
    for i in np.argsort(-counts, kind="stable")[:limit]:
        a, b = pairs[i]
        involved = (y == a) | (y == b)
        error = involved & (best != y) & ((best == a) | (best == b))
        signs = np.zeros(len(y))
        alignment = []
        for fold in np.unique(folds):
            train, query = folds != fold, folds == fold
            if not all((train & (y == c)).any() for c in (a, b)):
                continue
            u, v = (x[train & (y == c)].mean(0) for c in (a, b))
            axis = u - v
            signed = (x[query] - (u + v) / 2) @ axis
            signs[query] = np.where(y[query] == a, signed, -signed)
            if all((query & (y == c)).any() for c in (a, b)):
                direction = x[query & (y == a)].mean(0) - x[query & (y == b)].mean(0)
                scale = np.linalg.norm(axis) * np.linalg.norm(direction)
                if scale:
                    alignment.append(float(np.clip(axis @ direction / scale, -1, 1)))
        valid = error & (p[:, a] > 0) & (p[:, b] > 0)
        gap = np.abs(np.log(p[valid, a]) - np.log(p[valid, b]))
        rows.append(
            {
                "pair": [int(a), int(b)],
                "errors": int(error.sum()),
                "median_wrong_log_gap": float(np.median(gap)) if gap.size else None,
                "axis_cosines": alignment,
                "correct_axis_on_errors": int(np.sum(error & (signs > 0))),
                "wrong_axis_on_correct": int(
                    np.sum(involved & (best == y) & (signs < 0))
                ),
                "correct_at_risk": int(np.sum(involved & (best == y))),
                "ties": int(np.sum(involved & (signs == 0))),
            }
        )
    return {
        "definition": "Pairs ranked by observed mutual confusions. Each training fold uses the other folds' mean-difference axis and midpoint. Cosine compares that axis to the withheld pair difference. Correct axis on errors counts pair mistakes whose features favor the true side. Wrong axis on correct counts baseline-correct examples on the wrong side. Other classes could still win. Descriptive only, no attribution or selection target.",
        "pairs": rows,
    }


def _interval(change, group, rng):
    sums = np.bincount(group, weights=change)
    sizes = np.bincount(group)
    sampled = np.empty(_BOOTSTRAPS)
    block = max(1, 1_000_000 // len(sizes))
    for start in range(0, _BOOTSTRAPS, block):
        rows = sampled[start : start + block]
        selected = rng.integers(len(sizes), size=(len(rows), len(sizes)))
        rows[:] = sums[selected].sum(axis=1) / sizes[selected].sum(axis=1)
    return np.quantile(sampled, [0.025, 0.975]).tolist()


def _stress(counts, class_delta, direction):
    """Exact extrema of a linear contrast over a box intersected with the simplex."""
    # In units of 1/(2N), each class starts at n_c and may gain up to 2*n_c.
    # Any mass assigned to a worse class before saturating a better one can be moved.
    free = int(counts.sum())
    mass = counts.copy()
    for i in np.argsort(direction * class_delta, kind="stable"):
        step = min(free, 2 * int(counts[i]))
        mass[i] += step
        free -= step
        if free == 0:
            break
    weights = mass / mass.sum()
    gain = float(weights @ class_delta)
    return (gain if abs(gain) > 1e-15 else 0.0), weights.tolist()


def break_even(counts, gains):
    """Minimum total variation in class masses needed to reach zero net gain.

    For fixed class effects, maximally close the gap per unit of mass by
    transferring probability from the strongest remaining donor to the worst
    class. All donor capacities sum to exactly the recipient's free capacity.
    """
    mass = np.asarray(counts, dtype=float) / np.sum(counts)
    effect = np.asarray(gains, dtype=float)
    gap = float(mass @ effect)
    if abs(gap) <= 1e-14:
        return 0.0, mass.tolist()
    if gap < 0:
        effect, gap = -effect, -gap
    worst = int(effect.argmin())
    if effect[worst] > 0:
        return None, None
    moved = 0.0
    for donor in np.argsort(-effect, kind="stable"):
        slope = effect[donor] - effect[worst]
        if slope <= 0 or gap <= 1e-14:
            break
        step = min(mass[donor], gap / slope)
        mass[donor] -= step
        mass[worst] += step
        moved += step
        gap -= slope * step
    return float(moved), mass.tolist()


def error_profile(n, correct, fixed, harmed):
    """Counterfactual gain e*r - (1-e)*h at baseline error prevalence e."""
    mistakes = n - correct
    repair = fixed / mistakes if mistakes else None
    damage = harmed / correct if correct else None
    return {
        "mistakes": mistakes,
        "correct": correct,
        "fixed": fixed,
        "harmed": harmed,
        "repair_rate": repair,
        "damage_rate": damage,
        "break_even_error": (
            damage / (repair + damage)
            if repair is not None and damage is not None and repair + damage
            else None
        ),
    }


def error_shift(stats, result):
    """Separate baseline difficulty shift from changes in conditional response."""
    fit = error_profile(
        stats["n"],
        round(stats["n"] * stats["baseline"]),
        stats["improved"],
        stats["harmed"],
    )
    test = error_profile(
        result["n"], result["baseline"]["correct"], result["improved"], result["harmed"]
    )
    estimate = None
    if fit["repair_rate"] is not None and fit["damage_rate"] is not None:
        estimate = (
            fit["repair_rate"] * test["mistakes"] - fit["damage_rate"] * test["correct"]
        ) / result["n"]
    return {
        "fit": fit,
        "test": test,
        "reweighted": estimate,
        "remaining": None if estimate is None else result["delta"] - estimate,
    }


def transport(benchmark):
    """Read-only decomposition after scoring. Never estimate target priors for selection."""
    if benchmark.get("status") != "scored" or benchmark.get("metric") != "accuracy":
        return None
    q = benchmark.get("inquiry", {})
    selected = q.get("selection", {}).get("id")
    row = next((r for r in q.get("trials", []) if r["id"] == selected), None)
    result = benchmark.get("result") or {}
    classes = result.get("per_class") or []
    if not row or not classes or result.get("n") != benchmark.get("test_count"):
        return None
    stats = row["stats"]
    if stats["classes"] != list(range(len(classes))):
        return None
    support = np.asarray(stats["class_support"], dtype=float)
    observed = np.array([c["n"] for c in classes], dtype=float)
    if (
        len(support) != len(classes)
        or len(stats["class_delta"]) != len(classes)
        or (support <= 0).any()
        or (observed < 0).any()
        or observed.sum() != result["n"]
        or support.sum() != benchmark["train_count"]
    ):
        return None
    train = support / support.sum()
    test = observed / observed.sum()
    gain = float(stats["delta"])
    reweighted = float(test @ stats["class_delta"])
    actual = float(result["delta"])
    return {
        "selected": selected,
        "training_delta": gain,
        "reweighted_delta": reweighted,
        "mix_effect": reweighted - gain,
        "residual": actual - reweighted,
        "actual_delta": actual,
        **({"error_shift": error_shift(stats, result)} if "formal" in row else {}),
        "reversed": gain * actual < 0,
        "tv": float(np.abs(train - test).sum() / 2),
        "scope": "After scoring only. Hold per-class training-fold effects fixed and replace class weights. Residual includes changes within classes, sampling and refitting. Descriptive, not causal.",
    }


def impact(baseline, candidate):
    """Measure the operator at the output, independent of labels or the proposed title."""
    p = _probabilities(baseline, len(baseline))
    q = _probabilities(candidate, len(p))
    if p.shape != q.shape or not len(p):
        raise ValueError("Compare the same queries and class columns.")
    gap = np.abs(p - q)
    changed = int(np.count_nonzero(p.argmax(1) != q.argmax(1)))
    tv = float(np.mean(gap.sum(axis=1)) / 2)
    peak = float(gap.max())
    return {
        "n": len(p),
        "changed_labels": changed,
        "mean_tv": tv,
        "max_probability_change": peak,
        # Display cue only, never a scientific threshold or an equivalence test.
        "near_identity": changed == 0 and max(tv, peak) <= 1e-5,
    }


def compare(y, baseline, candidate, groups, folds, seed):
    """Compare aligned, out-of-fold predictions without refitting or inspecting a test set."""
    y, base, group, classes, counts, warnings = _inputs(y, baseline, groups)
    trial = _probabilities(candidate, len(y))
    if trial.shape != base.shape:
        raise ValueError("Both prediction matrices must use the same class columns.")
    folds = np.asarray(folds)
    if folds.shape != y.shape or folds.dtype.kind not in "iu":
        raise ValueError("Supply exactly one integer outer fold per row.")
    ids, positions = np.unique(folds, return_inverse=True)
    if len(ids) < 2:
        raise ValueError("Out-of-fold comparison requires at least two folds.")
    _, first = np.unique(group, return_index=True)
    if np.any(positions[first[group]] != positions):
        raise ValueError("A group cannot span outer folds.")
    hit0 = base.argmax(axis=1) == y
    hit1 = trial.argmax(axis=1) == y
    change = hit1.astype(int) - hit0
    delta = float(change.mean())
    group_count = len(first)
    low, high = _interval(change, group, np.random.default_rng(seed))
    class_delta = np.array([change[y == c].mean() for c in classes])
    fold_counts = np.bincount(positions)
    fold_delta = np.bincount(positions, weights=change) / fold_counts
    stress_low, lower = _stress(counts, class_delta, 1)
    stress_high, upper = _stress(counts, class_delta, -1)
    radius, mix = break_even(counts, class_delta)
    reversal = (delta > 0 and stress_low < 0) or (delta < 0 and stress_high > 0)
    base_loss = _loss(y, base)
    trial_loss = _loss(y, trial)
    if group_count < 20:
        warnings.append("Few groups. The percentile interval may have poor coverage.")
    if len(classes) == 1:
        warnings.append(
            "Only one observed class. Class prior stress cannot test a shift."
        )
    if reversal:
        warnings.append(
            "The accuracy difference changes sign within the class prior bounds."
        )
    if np.any(class_delta < 0):
        warnings.append("Accuracy decreased for at least one observed class.")
    if fold_delta.min() < 0 < fold_delta.max():
        warnings.append("The accuracy difference changes sign across outer folds.")
    if trial_loss > base_loss:
        warnings.append("Candidate log loss increased.")
    movement = impact(base, trial)
    if movement["near_identity"]:
        warnings.append(
            "Nearly unchanged predictions. Inspect the executed source before interpreting a null result as a test of the proposed operator."
        )
    return {
        "impact": movement,
        "scope": "Fit-only, out-of-fold predictions. Fold membership is checked; training isolation cannot be inferred from predictions. No adjustment for model selection or refitting.",
        "n": len(y),
        "groups": group_count,
        "seed": int(seed),
        "baseline": float(hit0.mean()),
        "candidate": float(hit1.mean()),
        "delta": delta,
        "improved": int((change > 0).sum()),
        "harmed": int((change < 0).sum()),
        "low": low,
        "high": high,
        "bootstrap_draws": _BOOTSTRAPS,
        "interval": "95% percentile interval for row-weighted top-1 difference. Resample independent groups with replacement, keeping paired predictions fixed.",
        "baseline_loss": base_loss,
        "candidate_loss": trial_loss,
        "loss_delta": trial_loss - base_loss,
        "loss_rule": "Mean negative natural log of true-class probability, floor 1e-15. Candidate minus baseline; lower is better.",
        "classes": classes.tolist(),
        "class_support": counts.tolist(),
        "class_delta": class_delta.tolist(),
        "class_improved": [int(np.sum(change[y == c] > 0)) for c in classes],
        "class_harmed": [int(np.sum(change[y == c] < 0)) for c in classes],
        "fold_ids": ids.tolist(),
        "fold_support": fold_counts.tolist(),
        "fold_delta": fold_delta.tolist(),
        "stress_low": stress_low,
        "stress_high": stress_high,
        "stress_low_prior": lower,
        "stress_high_prior": upper,
        "stress_reversal": reversal,
        "break_even_tv": radius,
        "break_even_prior": mix,
        "break_even_rule": "Smallest class mass reassignment yielding zero gain, beyond the bounded stress range if needed. Null means no tie possible by reweighting observed classes alone. Hypothetical mixture, never a target estimate.",
        "stress_rule": "Exact top-1 difference bounds holding observed per-class differences fixed. Each class mass ranges from 0.5 to 1.5 times its empirical prior, jointly summing to one. No uncertainty or within-class shift modeled.",
        "warnings": warnings,
    }
