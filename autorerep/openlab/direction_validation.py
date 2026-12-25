"""Fit-only, paired response at signed doses and a forecast for new initializations.

Model-authored equations are compiled here, but only the offline worker evaluates
them. Predictions for the replication mean never see a replication checkpoint.
"""

import ast
from math import log

import numpy as np

from .derivation import program

DOSES = {
    "reverse": -1,
    "opposite_half": -0.5,
    "minus": -0.1,
    "plus": 0.1,
    "half": 0.5,
    "candidate": 1,
}


def _equations(rows):
    """Accept a final expression, explicit return, or single named final value."""
    if not rows:
        return [], "()"
    last = ast.parse(rows[-1].strip()).body
    if len(last) == 1:
        node = last[0]
        if isinstance(node, (ast.Return, ast.Expr)) and node.value is not None:
            return rows[:-1], ast.unparse(node.value)
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            return rows[:-1], ast.unparse(node.value)
    raise ValueError(
        "End witness equations with one tensor expression, e.g. 'return step', or a single assignment."
    )


def witness_source(query, fit=()):
    if not query:
        raise ValueError(
            "Provide witness=[named tensor equations..., final delta expression] independently deriving the expected signed displacement from state and h. For a correction use retest_of to reuse the original witness."
        )
    text = program(*_equations(fit), *_equations(query), unpack=True)
    return text + f"\nindependent_fit = {bool(fit)!r}\n"


def duplicate(candidate, reference):
    def body(text):
        fn = next(
            n
            for n in ast.parse(text).body
            if isinstance(n, ast.FunctionDef) and n.name == "displacement"
        )
        return [ast.dump(n) for n in fn.body if not isinstance(n, ast.Expr)]

    return body(candidate) == body(reference)


def agreement(measure):
    """Norms of h, actual, reference, difference, sum. Report sign apart from scale."""
    if (
        measure.ndim != 2
        or measure.shape[1] != 5
        or not np.isfinite(measure).all()
        or (measure < 0).any()
    ):
        raise ValueError("Expected five nonnegative finite activation lengths.")
    h, actual, ref, difference, total = measure.astype(float).T
    allowance = 1e-7 * h + 1e-4 * ref
    active, predicted = actual > 1e-7 * h, ref > 1e-7 * h
    both = active & predicted
    cosine = np.divide(
        total**2 - difference**2, 4 * actual * ref, where=both, out=np.zeros(len(h))
    )
    mismatch = difference > allowance
    invalid = np.flatnonzero(mismatch)
    examples = sorted(invalid, key=lambda i: -difference[i])[:2]
    return {
        "checked": len(h),
        "mismatch": int(mismatch.sum()),
        "reversed": int((both & (cosine < -1e-4)).sum()),
        "active_disagreements": int((active != predicted).sum()),
        "observed": int(both.sum()),
        "examples": [
            {
                "row": int(i),
                "actual": float(actual[i]),
                "expected": float(ref[i]),
                "error": float(difference[i]),
                "cosine": float(np.clip(cosine[i], -1, 1)) if both[i] else None,
            }
            for i in examples
        ],
    }


def _panels(folder, seeds):
    identity = None
    for i, seed in enumerate(seeds):
        path = folder / f"seed-{seed}" if i else folder
        with np.load(path / "paired.npz", allow_pickle=False) as pairs:
            keys = [pairs[k] for k in ("truth", "groups", "folds")]
            if identity is not None and any(
                not np.array_equal(x, z) for x, z in zip(identity, keys, strict=True)
            ):
                raise ValueError(
                    "Mismatched training identities, folds or labels across seeds."
                )
            identity = keys
            yield path, seed, pairs


def diagnose(folder, seeds):
    rows, errors, fixes, harms = [], [], [], []
    for path, seed, pairs in _panels(folder, seeds):
        with (
            np.load(path / "operator.npz") as controls,
            np.load(path / "counterfactual.npz") as doses,
        ):
            y = pairs["truth"]
            ok = pairs["baseline"].argmax(1) == y
            a = agreement(doses["witness"])
            np.testing.assert_allclose(
                doses["witness"][:, :2], controls["geometry"], atol=1e-6, rtol=1e-5
            )
            curve = {}
            for key in DOSES:
                pred = (
                    pairs[key]
                    if key in pairs
                    else controls[key]
                    if key in controls
                    else doses[key]
                )
                right = pred.argmax(1) == y
                curve[key] = {
                    "fixes": int((right & ~ok).sum()),
                    "harms": int((ok & ~right).sum()),
                    "delta": float(right.mean() - ok.mean()),
                }
                if key == "candidate":
                    errors.append(~ok)
                    fixes.append(right & ~ok)
                    harms.append(~right & ok)
            rows.append(dict(seed=seed, **a, curve=curve))

    def mean(key):
        return float(np.mean([r["curve"][key]["delta"] for r in rows]))

    def shared(masks):
        return int(np.logical_and.reduce(masks).sum())

    source = (folder / "math_witness.py").read_text(encoding="utf8")
    return dict(
        rows=rows,
        seeds=len(rows),
        shared_errors=shared(errors),
        shared_fixes=shared(fixes),
        shared_harms=shared(harms),
        half_mean=mean("half"),
        reverse_mean=mean("reverse"),
        reverse_wins=sum(
            r["curve"]["reverse"]["delta"] > r["curve"]["candidate"]["delta"]
            for r in rows
        ),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "checked",
                "mismatch",
                "reversed",
                "observed",
                "active_disagreements",
            )
        },
        independent_fit="independent_fit = True" in source,
        identical_expression=duplicate(
            (folder / "candidate.py").read_text(encoding="utf8"), source
        ),
        scope="Training folds only. Signed dose t uses the same displacement h+t*d. Witness tests a second executable equation, not the meaning of prose. A shared fitted state does not check the fit derivation. Missing activity and identical expressions cannot establish agreement independently.",
    )


def forecast(folder, seeds, tried):
    """Shrink the paired seed-mean gain by group, seed, fold and transport uncertainty."""
    gains, shifted = [], []
    for path, _, pairs in _panels(folder, seeds):
        y, groups, folds = (pairs[k] for k in ("truth", "groups", "folds"))

        def delta(before, after, y=y):
            return (after.argmax(1) == y).astype(float) - (before.argmax(1) == y)

        gains.append(delta(pairs["baseline"], pairs["candidate"]))
        with np.load(path / "stress.npz", allow_pickle=False) as stress:
            shifted.append(
                [
                    delta(stress[k + "_base"], stress[k + "_edit"]).mean()
                    for k in ("inward", "outward")
                ]
            )
    gain = np.stack(gains)
    by_seed = gain.mean(1)
    paired = gain.mean(0)
    raw = float(paired.mean())
    _, group = np.unique(groups, return_inverse=True)
    residual = np.bincount(group, weights=(paired - raw) / len(paired))
    by_fold = np.array([paired[folds == fold].mean() for fold in np.unique(folds)])
    sampling = float((residual @ residual) * len(residual) / (len(residual) - 1))
    seed_var = float(np.var(by_seed, ddof=1))
    fold_var = float(np.var(by_fold, ddof=1) / len(by_fold))
    drift = float(np.mean((np.array(shifted) - by_seed[:, None]) ** 2))
    # Fold dispersion and clustered sampling can describe the same sampling noise.
    risk = (max(sampling, fold_var) + seed_var + drift) * (1 + log(tried))
    reliability = raw**2 / (raw**2 + risk) if raw else 0.0
    return {
        "raw": raw,
        "point": raw * reliability,
        "reliability": reliability,
        "worst_seed": float(by_seed.min()),
        "worst_fold": float(by_fold.min()),
        "group_variance": sampling,
        "fold_variance": fold_var,
        "seed_variance": seed_var,
        "stress_mse": drift,
        "candidates": tried,
        "scope": "Pre-test heuristic for the mean effect on unseen readout seeds. The paired image is the sampling unit. Not a confidence interval or a claim of calibration.",
    }


def estimates(root, rows, seeds, pending=None):
    return {
        r["id"]: forecast(
            pending if pending is not None and r is rows[-1] else root / r["id"],
            seeds,
            len(rows),
        )
        for r in rows
    }


def validate(root, row, seeds):
    path = root / row["id"]
    expected = row["operator"]["prediction"]["witness"]
    if (path / "math_witness.py").read_text(encoding="utf8") != expected:
        raise ValueError("The mathematical witness changed.")
    if diagnose(path, seeds) != row["direction_check"]:
        raise ValueError("The signed dose and witness observations changed.")
