"""Training-only stress tests of a learned representation edit, in accuracy fractions."""

import math

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from .fit_diagnostics import _probabilities
from .fit_forecast import forecast

RESPONSES = ("outward_base", "outward_edit", "inward_base", "inward_edit")


def comparison(forecasts, chosen):
    """Show the opportunity cost of a choice without overriding the experimenter."""
    best = max(value["point"] for value in forecasts.values())
    data = []
    for key, value in forecasts.items():
        r = value["generalization"]
        data.append(
            {
                "id": key,
                "point": value["point"],
                "raw": value["raw"],
                "stable_fixes": r["stable_fixes"],
                "stable_harms": r["stable_harms"],
                "unstable_n": r["unstable_n"],
                "tail_delta": r["tail_delta"],
                "inward": r["inward_delta"],
                "outward": r["outward_delta"],
                "null": r["control_delta"],
            }
        )
    return {
        "reference": chosen,
        "highest": [k for k, v in forecasts.items() if v["point"] == best],
        "gap_to_best": best - forecasts[chosen]["point"],
        "alternatives": data,
    }


def neighborhood(vectors, y, groups, folds):
    """A query's anchor is a row number in its own fitting complement, never a test row."""
    x = np.asarray(vectors, float)
    if x.ndim != 2 or len(x) != len(y) or not np.isfinite(x).all():
        raise ValueError("Expected aligned, finite training activations.")
    unit = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)
    anchors = np.empty(len(x), int)
    vote = np.empty(len(x), int)
    distance = np.empty(len(x))
    for fold in np.unique(folds):
        dev = folds != fold
        ref = unit[dev]
        labels, group = y[dev], groups[dev]
        rows = np.flatnonzero(~dev)
        if not len(ref) or np.intersect1d(group, groups[~dev]).size:
            raise ValueError("Reference and held-out groups must be disjoint.")
        if len(ref) >= 2048:
            from .distance_blocks import distinct_top

            for pos, nn, costs in distinct_top(unit[rows], ref, group):
                i = rows[pos]
                anchors[i] = nn[0]
                distance[i] = costs.mean() / 2
                counts = np.bincount(labels[nn].astype(int))
                vote[i] = next(k for k in labels[nn] if counts[k] == counts.max())
            continue
        # At most one vote per reference group. Stable order for equal distances.
        for start in range(0, len(rows), 128):
            idx = rows[start : start + 128]
            d = cdist(unit[idx], ref, metric="sqeuclidean") * 0.5
            for i, costs in zip(idx, d, strict=True):
                order = np.argsort(costs, kind="stable")
                first = np.unique(group[order], return_index=True)[1]
                nn = order[np.sort(first)[:5]]
                anchors[i] = nn[0]
                distance[i] = costs[nn].mean()
                counts = np.bincount(labels[nn].astype(int))
                vote[i] = next(k for k in labels[nn] if counts[k] == counts.max())
    return {"anchor": anchors, "vote": vote, "distance": distance}


def origin(y, p, zones):
    """Observations that can suggest a failure hypothesis before the first edit."""
    pred = p.argmax(1)
    wrong = pred != y
    conflict = pred != zones["vote"]
    u = (rankdata(zones["distance"]) - 0.5) / len(y)
    top = np.partition(p, -2, axis=1)[:, -2:]
    gap = top[:, 1] - top[:, 0]

    def subset(mask):
        return {
            "n": int(mask.sum()),
            "errors": int(wrong[mask].sum()),
            "median_margin": float(np.median(gap[mask])) if mask.any() else None,
        }

    return {
        "distant": subset(u >= 0.75),
        "nearer": subset(u < 0.75),
        "conflict": subset(conflict),
        "agreement": subset(~conflict),
        "neighbor_repairs": int(np.sum(wrong & (zones["vote"] == y))),
        "both_wrong": int(np.sum(wrong & (zones["vote"] != y))),
        "scope": "Neighbor votes use fold complements. Prediction provenance is given by the parent profile or panel. Disagreement is a hypothesis cue. Tied distances use midranks.",
    }


def project(pairs, probes, zones, null, tried):
    """Standardize repairs and harms separately, then shrink noisy signed effects."""
    y, b, a, g, f = (
        pairs[k] for k in ("truth", "baseline", "candidate", "groups", "folds")
    )
    result = forecast(y, b, a, g, f, tried=tried)
    n = len(y)
    distance, vote = zones["distance"], zones["vote"]
    if (
        distance.shape != (n,)
        or vote.shape != (n,)
        or not np.isfinite(distance).all()
        or np.any(distance < 0)
        or np.any((vote < 0) | (vote >= b.shape[1]))
    ):
        raise ValueError("Invalid training neighborhood.")

    def winners(p):
        if p.shape != b.shape:
            raise ValueError(
                "Pressure measurements must share the training labels and class columns."
            )
        return _probabilities(p, n).argmax(1)

    base = np.stack(
        [winners(p) for p in (b, probes["outward_base"], probes["inward_base"])]
    )
    edited = np.stack(
        [winners(p) for p in (a, probes["outward_edit"], probes["inward_edit"])]
    )
    error = base != y
    change = (edited == y).astype(int) - (~error)
    d = change[0]
    u = (rankdata(distance) - 0.5) / n
    far = u >= 0.75
    conflict = base[0] != vote
    weight = (0.5 + u) / n
    mass = np.array([0.5, 0.25, 0.25])[:, None] * weight
    # Reweight error prevalence without changing the treatment assignment.
    # At an unobserved conditional rate the corresponding scenario mass is zero.
    contribution = np.zeros(n)
    cells = []
    for flag in (False, True):
        mask = conflict == flag
        if not mask.any():
            continue
        m = weight[mask].sum()
        e = float((weight[mask] @ (error[:2, mask].mean(0))) / m)
        rates = []
        for at_risk, target in ((error, e), (~error, 1 - e)):
            exposure = mass[:, mask] * at_risk[:, mask]
            total = float(exposure.sum())
            if not total:
                rates.append(None)
                continue
            local = (exposure * change[:, mask]).sum(0) / total
            rates.append(abs(float(local.sum())))
            contribution[mask] += m * target * local
        cells.append(
            {
                "conflict": flag,
                "n": int(mask.sum()),
                "error_share": e,
                "repair_rate": rates[0],
                "damage_rate": rates[1],
                "mass": float(m),
            }
        )
    mu = float(contribution.sum())
    _, group = np.unique(g, return_inverse=True)
    residual = np.bincount(group, weights=contribution - weight * mu)
    count = len(residual)
    sampling = float((residual @ residual) * count / (count - 1))
    scenario = change @ weight
    drift = float(np.var(scenario))
    denom = mu * mu + (1 + math.log(tried)) * (sampling + drift)
    reliability = mu * mu / denom if denom > 0 else 0.0
    point = mu * reliability

    def gain(mask):
        return float(d[mask].mean()) if mask.any() else None

    inward, outward = float(change[2].mean()), float(change[1].mean())
    risk = {
        "previous_point": result["point"],
        "transported": mu,
        "reliability": reliability,
        "sampling_variance": sampling,
        "environment_variance": drift,
        "tail_n": int(far.sum()),
        "tail_delta": gain(far),
        "core_delta": gain(~far),
        "outward_delta": outward,
        "inward_delta": inward,
        "stable_fixes": int(np.all(change == 1, axis=0).sum()),
        "stable_harms": int(np.all(change == -1, axis=0).sum()),
        "fixes": int((d == 1).sum()),
        "harms": int((d == -1).sum()),
        "errors": int(error[0].sum()),
        "correct": int((~error[0]).sum()),
        "vulnerable_n": int(conflict.sum()),
        "vulnerable_errors": int(error[0, conflict].sum()),
        "vulnerable_delta": gain(conflict),
        "agreement_delta": gain(~conflict),
        "control_delta": float((winners(null) == y).mean() - (~error[0]).mean()),
        "unstable_n": int(np.any(change != d, axis=0).sum()),
        "scenarios": [float(x) for x in scenario],
        "strata": cells,
        "scope": "Cross-fitted training observations only. Shift toward/away from the closest fitting activation by 20% of the difference. Stress labels are assumed stable, not newly observed. No target priors, test inputs or calibration guarantee.",
    }
    low = min(result["low"], outward, inward, float(scenario.min()), mu, point)
    high = max(result["high"], outward, inward, float(scenario.max()), mu, point)
    if min(inward, outward, result["raw"]) < 0 < max(inward, outward, result["raw"]):
        result["reasons"].append(
            "The signed response reverses under local representation shift."
        )
        result["confidence"] = "fragile"
    if low <= 0 <= high and result["confidence"] == "consistent":
        result["confidence"] = "limited"
        result["reasons"].append("The extrapolation envelope includes zero.")
    result.update(
        generalization=risk,
        point=point,
        low=low,
        high=high,
        direction="positive" if point > 0 else "negative" if point < 0 else "flat",
        advice="retain" if point <= 0 else "compare" if low > 0 else "challenge",
        scope="Fit-only standardized error response under local extrapolation, with paired group and scenario variance shrinkage. Sensitivity envelope includes the previous class-mix stress and the perturbation scenarios. Adaptive use and manifold assumptions preclude coverage guarantees.",
    )
    return result
