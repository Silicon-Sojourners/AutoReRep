"""Local response to a representation edit on paired training folds only.

For p(t) = softmax(z(t)), centering log p(t) recovers centered z(t).
Extrapolate z(0) + z'(0) from two small probes, without using labels or the
unit-dose result. Compare to the delivered edit and two measured controls.
This describes the readout, not the causal origin of an error or test accuracy.
"""

import numpy as np


def _flips(y, before, after):
    right, now = before == y, after == y
    fixed, lost = int((now & ~right).sum()), int((right & ~now).sum())
    return {
        "changed": int((before != after).sum()),
        "improved": fixed,
        "harmed": lost,
        "delta": (fixed - lost) / len(y) if len(y) else None,
    }


def _median(x):
    return float(np.median(x)) if x.size else None


def _center(p):
    z = np.log(p)
    return z - z.mean(axis=1, keepdims=True)


def _unique_top(z):
    pair = np.partition(z, -2, axis=1)[:, -2:]
    return (pair[:, 1] - pair[:, 0]) > 1e-12


def _forecast(labels, orig, z, local):
    """Linear extrapolations on the same paired rows, never extra model runs."""
    path = []
    for dose in (0.25, 0.5, 1.0, 1.5):
        scores = z + dose * local
        path.append(
            {
                "dose": dose,
                **_flips(labels, orig, scores.argmax(1)),
                "ties": int((~_unique_top(scores)).sum()),
            }
        )
    return path


def analyze(y, baseline, candidate, plus, minus, reverse, null, geometry, epsilon=0.1):
    """Arms at 0, 1, ±epsilon, -1 and a norm-matched scrambled direction.

    Geometry contains ||h|| and ||edit|| per row. Ratios and cosines report
    medians, excluding undefined terms. Top-1 controls retain *all* examples.
    """
    y, geometry = np.asarray(y), np.asarray(geometry, dtype=float)
    if y.ndim != 1 or not y.size or y.dtype.kind not in "biu":
        raise ValueError("Expected integer class IDs.")
    n = len(y)
    if (
        geometry.shape != (n, 2)
        or not np.isfinite(geometry).all()
        or geometry.min() < 0
        or not np.sqrt(np.finfo(float).eps) <= epsilon < 1
    ):
        raise ValueError(
            "Use finite nonnegative norm pairs and a small positive probe."
        )
    arms = [
        np.asarray(p, dtype=float)
        for p in (baseline, candidate, plus, minus, reverse, null)
    ]
    base, full, pos, neg, rev, shuffled = arms
    for p in arms:
        if (
            p.ndim != 2
            or p.shape != base.shape
            or p.shape[0] != n
            or p.shape[1] < 2
            or p.min() < 0
            or p.max() > 1
            or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("Expected aligned N by K class probability matrices.")
    if y.min() < 0 or y.max() >= base.shape[1]:
        raise ValueError("Label outside the class axis.")

    warnings = []
    h, step = geometry.T
    with np.errstate(over="ignore"):
        displacement = step[h > 0] / h[h > 0]
    displacement = displacement[np.isfinite(displacement)]
    if len(displacement) != n:
        warnings.append("Undefined relative hidden displacements excluded.")
    # A zero probability erases the associated score. Flooring it could
    # manufacture a large derivative or suggest a spurious alignment.
    valid = np.logical_and.reduce([(p > 0).all(1) for p in (base, pos, neg, full)])
    z, zp, zm, z1 = (_center(p[valid]) for p in (base, pos, neg, full))
    local = (zp - zm) / (2 * epsilon)
    unique = _unique_top(z) & _unique_top(z + local) & _unique_top(z1)
    labels = y[valid][unique]
    if len(labels) < n:
        warnings.append(
            f"Local comparison excludes {int((~valid).sum())} zero-probability "
            f"and {int((~unique).sum())} tied top-score rows. Full counts use argmax."
        )
    z, local, z1 = z[unique], local[unique], z1[unique]
    actual = z1 - z
    orig, predicted, observed = (a.argmax(1) for a in (z, z + local, z1))
    path = _forecast(labels, orig, z, local)
    if any(point["ties"] for point in path):
        warnings.append("Tied local dose forecasts use argmax on the same paired rows.")
    by_class = []
    for label in np.unique(labels[(orig == labels) != (predicted == labels)]):
        rows = labels == label
        counts = _flips(labels[rows], orig[rows], predicted[rows])
        by_class.append(
            {
                "label": int(label),
                "n": int(rows.sum()),
                "improved": counts["improved"],
                "harmed": counts["harmed"],
            }
        )

    def norm(x):
        return np.linalg.norm(x, axis=1)

    size, linear, measured = map(norm, (z, local, actual))
    directional = (linear > 1e-12) & (measured > 1e-12)
    cosine = (local[directional] * actual[directional]).sum(1) / (
        linear[directional] * measured[directional]
    )
    if not directional.any():
        warnings.append("No resolvable pair of nonzero directions.")
    moved = measured > 1e-12
    relative_error = norm(local[moved] - actual[moved]) / measured[moved]

    # Test every challenger, including classes below the original runner-up.
    row = np.arange(len(labels))
    gap = z[row, orig, None] - z
    push = local - local[row, orig, None]
    doses = np.divide(gap, push, out=np.full_like(gap, np.inf), where=push > 0)
    crossing = doses.min(1)
    changed = observed != orig
    harmed = changed & (orig == labels)
    fixed = changed & (observed == labels)
    shifts = actual[row, observed] - actual[row, orig]
    examples = []
    for mask in (harmed, fixed, changed & ~harmed & ~fixed):
        if not mask.any():
            continue
        # First disagreement in each category, otherwise first example.
        missed = mask & (observed != predicted)
        i = np.flatnonzero(missed if missed.any() else mask)[0]
        examples.append(
            {
                "from": int(orig[i]),
                "to": int(observed[i]),
                "truth": int(labels[i]),
                "predicted": int(predicted[i]),
                "gap": float(gap[i, observed[i]]),
                "predicted_push": float(push[i, observed[i]]),
                "push": float(shifts[i]),
            }
        )
    before = base.argmax(1)
    for name, control in (("reverse", rev), ("scrambled", shuffled)):
        if np.array_equal(full, control):
            warnings.append(
                f"Candidate and {name} control have identical probabilities."
            )
    return {
        "n": n,
        "resolved": len(labels),
        "epsilon": float(epsilon),
        "displacement_ratio": _median(displacement),
        "score_ratio": _median(measured / size),
        "predicted_score_ratio": _median(linear / size),
        "direction_n": int(directional.sum()),
        "cosine": _median(cosine.clip(-1, 1)),
        "relative_error": _median(relative_error),
        "predicted": _flips(labels, orig, predicted),
        "predicted_by_class": by_class,
        "dose_path": path,
        "observed": _flips(labels, orig, observed),
        "matched_changes": int((changed & (observed == predicted)).sum()),
        "first_crossing": _median(crossing[predicted != orig]),
        "harm_gap": _median(gap[row, observed][harmed]),
        "harm_push": _median(shifts[harmed]),
        "actual": _flips(y, before, full.argmax(1)),
        "reverse": _flips(y, before, rev.argmax(1)),
        "null": _flips(y, before, shuffled.argmax(1)),
        "examples": examples,
        "warnings": warnings,
    }
