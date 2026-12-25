"""Host recomputation from paired predictions on development rows only."""

from pathlib import Path

import numpy as np


def _pair(reference, candidate, lower):
    gain = reference - candidate if lower else candidate - reference
    if not np.isfinite([reference, candidate, gain]).all():
        raise ValueError("Nonfinite metric or improvement.")
    return {
        "reference": float(reference),
        "candidate": float(candidate),
        "gain": float(gain),
    }


def _aurc(y, arm):
    if arm.shape != (len(y), 2):
        raise ValueError("AURC requires [predicted class ID, risk] for each row.")
    label, risk = arm.T
    if np.any(label < 0) or np.any(label != np.floor(label)):
        raise ValueError("Expected nonnegative integer class predictions.")
    # The expected error at each position in a tie block is its mean error.
    _, index, counts = np.unique(risk, return_inverse=True, return_counts=True)
    rates = np.bincount(index, weights=label != y) / counts
    errors = np.repeat(rates, counts)
    k = np.arange(1, len(y) + 1)
    return (
        np.mean(np.cumsum(errors) / k),
        np.mean(np.cumsum(errors[::-1]) / k),
        bool(np.any(counts > 1)),
    )


def measure(base, raw, metric):
    """Pool original fit labels and two arms, with positive gain for improvement.

    raw contains exactly row (an integer permutation of 0..N-1), reference and
    candidate. For accuracy and macro_f1 both arms are finite [N,C] scores in the
    same class order, y uses class IDs 0..C-1. For aurc both arms have columns
    [predicted class ID, risk], low risk first. For mae and rmse both arms match
    y exactly in shape. All metrics are in native units, rates as fractions.
    """
    metric = str(metric).strip().lower().replace("-", "_")
    if metric not in ("accuracy", "macro_f1", "aurc", "mae", "rmse"):
        raise ValueError(
            "Unsupported metric. Use accuracy, macro_f1, aurc, mae or rmse."
        )
    with np.load(Path(base) / "explore/fit.npz", allow_pickle=False) as fit:
        y = fit.get("y")
        groups = fit.get("groups")
    if y is None or not y.ndim or not y.size:
        raise ValueError(
            "Development labels are unavailable. Target benefit is unidentified."
        )
    n = len(y)
    if set(raw) != {"row", "reference", "candidate"}:
        raise ValueError("Supply only row, reference and candidate.")
    row, reference, candidate = (
        np.asarray(raw[k]) for k in ("row", "reference", "candidate")
    )
    if row.shape != (n,) or row.dtype.kind not in "iu":
        raise ValueError("Expected one integer row ID per fit row.")
    order = np.argsort(row)
    if not np.array_equal(row[order], np.arange(n)):
        raise ValueError("Each fit row must appear exactly once.")
    if reference.shape != candidate.shape or reference.shape[:1] != (n,):
        raise ValueError("Both arms must have the same shape and cover every row.")
    if any(
        x.dtype.kind not in "iufb" or not np.isfinite(x).all()
        for x in (reference, candidate, y)
    ):
        raise ValueError("Expected finite real predictions and labels.")
    ref, cand = reference[order], candidate[order]
    lower = metric in ("mae", "rmse", "aurc")
    result = {"metric": metric, "rows": n, "lower_is_better": lower, "groups": None}
    scope = "Pooled development rows only. Training exclusions and group independence are unverified. No target extrapolation."

    if metric in ("accuracy", "macro_f1", "aurc") and (
        y.ndim != 1 or y.dtype.kind not in "iu" or y.min() < 0
    ):
        raise ValueError("Expected a vector of nonnegative integer class IDs.")
    if metric in ("accuracy", "macro_f1"):
        from .direction import pooled_classification

        table = pooled_classification(y, ref, cand)
        scores = table["right"][metric], table["left"][metric]
        result.update(classes=table["classes"], represented=table["represented"])
        if metric == "macro_f1":
            scope += " All score columns count, with zero for absent classes. Per-group F1 values cannot be averaged to recover this score."
    elif metric == "aurc":
        a, rev_a, tie_a = _aurc(y, ref)
        b, rev_b, tie_b = _aurc(y, cand)
        scores = a, b
        result.update(
            reverse=_pair(rev_a, rev_b, lower),
            ties={"reference": tie_a, "candidate": tie_b},
            changed_predictions=int(np.count_nonzero(ref[:, 0] != cand[:, 0])),
        )
        scope += (
            " Mean cumulative error over k/N for k=1..N, ascending risk, averaged over ties. "
            "Reverse order is a sensitivity check. Other integration rules may differ. "
            "Changes in class predictions can confound ranking effects."
        )
    else:
        if ref.shape != y.shape:
            raise ValueError(
                "Regression predictions must match y without broadcasting."
            )
        with np.errstate(over="raise", invalid="raise"):
            try:
                errors = [
                    np.abs(x.astype(float) - y.astype(float)) for x in (ref, cand)
                ]
                scores = [
                    e.mean() if metric == "mae" else np.sqrt(np.square(e).mean())
                    for e in errors
                ]
            except FloatingPointError as exc:
                raise ValueError("Nonfinite regression loss.") from exc
        if metric == "rmse":
            scope += (
                " Root taken after pooling squared errors over all outputs and rows."
            )
    result.update(_pair(*scores, lower))
    if groups is not None:
        if (
            groups.shape != (n,)
            or groups.dtype.kind not in "iufUS"
            or (groups.dtype.kind == "f" and not np.isfinite(groups).all())
        ):
            raise ValueError("Invalid development groups.")
        _, idx, count = np.unique(groups, return_inverse=True, return_counts=True)
        result.update(groups=len(count), singleton_groups=int((count == 1).sum()))
        # Only additive row scores have a direct equal-group counterpart here.
        if metric in ("accuracy", "mae"):
            rows = (
                [(v.argmax(axis=1) == y) for v in (ref, cand)]
                if metric == "accuracy"
                else [e.reshape(n, -1).mean(axis=1) for e in errors]
            )
            result["equal_group"] = _pair(
                *(np.mean(np.bincount(idx, weights=v) / count) for v in rows), lower
            )
            scope += " Equal-group averaging weights each group once and may change the estimand."
        else:
            scope += " Group counts describe coverage only."
    else:
        scope += " No public grouping information."
    return {**result, "scope": scope}
