"""Training-only witnesses for recurring mistakes across classifier initializations.

The outer split applies to the representation as well as to the readout. In
particular, out-of-fold mistakes from the *other* folds must never be used to
fit directions: their models may have been trained on the current query labels.
"""

import numpy as np
from threadpoolctl import threadpool_limits

from .fit_diagnostics import _probabilities, _targets


def _unit(x):
    """Scale before normalizing to avoid overflow. Leave unobserved directions zero."""
    x = x.astype(float, copy=False)
    scale = np.abs(x).max(axis=1, keepdims=True)
    u = x / np.where(scale > 0, scale, 1)
    length = np.linalg.norm(u, axis=1, keepdims=True)
    return u / np.where(length > 0, length, 1)


def compare_spaces(y, vectors, groups, weights, pairs):
    """Keep activation centers, affine row dot products and their cosines distinct."""
    classes = int(np.max(y)) + 1
    w = np.asarray(weights)
    if w.ndim != 2 or w.shape[0] != classes or not np.isfinite(w).all():
        raise ValueError("Require one finite readout row per class.")
    centers = _means(np.asarray(vectors, dtype=float), y, groups, classes)
    a, b = _unit(centers), _unit(w)
    indices = {(int(p["truth"]), int(p["rival"])) for p in pairs}

    def maximum(x):
        # Compute small blocks so a large class vocabulary need not allocate K².
        best = None
        for start in range(0, classes, 128):
            block = x[start : start + 128] @ x.T
            block[np.tri(len(block), classes, k=start, dtype=bool)] = -np.inf
            block[:, ~x.any(1)] = -np.inf
            block[~x[start : start + 128].any(1)] = -np.inf
            i, j = np.unravel_index(block.argmax(), block.shape)
            if np.isfinite(block[i, j]) and (not best or best[0] < block[i, j]):
                best = (float(block[i, j]), int(i) + start, int(j))
        if best:
            indices.add((best[1], best[2]))
            return best[0]
        return None

    def cosine(x, i, j):
        return float(x[i] @ x[j]) if x[i].any() and x[j].any() else None

    with threadpool_limits(limits=1, user_api="blas"):
        max_center = maximum(a)
        max_readout = maximum(b)
    rows = []
    for i, j in sorted(indices):
        rows.append(
            {
                "classes": [i, j],
                "feature_center_cosine": cosine(a, i, j),
                "readout_row_cosine": cosine(b, i, j),
                "readout_raw_dot": float(w[i].astype(float) @ w[j].astype(float)),
            }
        )
    return {
        "max_center_cosine": max_center,
        "max_readout_cosine": max_readout,
        "examples": rows,
        "scope": "Descriptive full training only. Center directions at this hidden site and rows of the affine readout live in different spaces, even at equal width. A dot product of unnormalized weights is not a cosine. Verify which matrix supports a claim before deriving an edit.",
    }


def _means(x, labels, groups, classes):
    """Each distinct group has equal weight within each represented class."""
    _, index, sizes = np.unique(
        np.column_stack((labels, groups)),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    weights = 1 / sizes[index]
    sums = np.zeros((classes, x.shape[1]))
    np.add.at(sums, labels, x * weights[:, None])
    return (
        sums / np.maximum(1, np.bincount(labels, weights, minlength=classes))[:, None]
    )


def _winner(similarity, labels):
    """Abstain when different classes tie, including canceled/zero directions."""
    ix = np.arange(len(similarity))
    best = similarity.argmax(1)
    score = similarity[ix, best]
    result = labels[best]
    similarity[labels[None, :] == result[:, None]] = -np.inf
    return np.where(score - similarity.max(1) > 1e-10, result, -1)


def _contrast(x, y, groups, fit, query, classes):
    """Geometry depends only on support labels and the query representation."""
    z = _unit(x)
    valid = z.any(1)
    train = fit & valid
    labels = y[train]
    witness = np.full((2, len(z)), -1, int)
    if len(np.unique(labels)) != classes:
        return witness, None
    ref = z[train]
    centers = _means(ref, labels, groups[train], classes)
    offset = (centers**2).sum(1) / 2
    ids = np.flatnonzero(query & valid)
    # Bound temporary similarity storage independently of the number of queries.
    chunk = max(1, (12_000_000 if len(ref) >= 4096 else 512_000) // len(ref))
    for i in range(0, len(ids), chunk):
        rows = ids[i : i + chunk]
        witness[0, rows] = _winner(z[rows] @ centers.T - offset, np.arange(classes))
        witness[1, rows] = _winner(z[rows] @ ref.T, labels)
    return witness, (z, valid, centers)


def _angle(probe, query, cohort, protected, groups, target, rival):
    """Compare the support axis to an error-vs-protected contrast **after** fitting."""
    if probe is None:
        return None
    z, valid, centers = probe
    ids = query & valid & (cohort | protected)
    errors = cohort[ids].astype(int)
    if not errors.any() or errors.all():
        return None
    safe, missed = _means(z[ids], errors, groups[ids], 2)
    axis = centers[target] - centers[rival]
    separation = missed - safe
    denom = np.linalg.norm(axis) * np.linalg.norm(separation)
    if denom < 1e-12:
        return None
    return float(np.clip(axis @ separation / denom, -1, 1))


def _structure(y, probabilities, folds, groups, limit):
    pred = probabilities.argmax(2)
    correct = pred == y
    stable = correct.all(0)
    common = ~correct.any(0)
    top = probabilities.max(2)
    unique = (probabilities == top[:, :, None]).sum(2) == 1
    same = common & unique.all(0) & (pred == pred[0]).all(0)
    truth = np.take_along_axis(probabilities, y[None, :, None], axis=2)
    second = common & unique.all(0) & ((probabilities >= truth).sum(2) == 2).all(0)
    summary = {
        "n": len(y),
        "groups": len(np.unique(groups)),
        "common_errors": int(common.sum()),
        "stable_correct": int(stable.sum()),
        "unstable": int((~stable & ~common).sum()),
        "same_rival": int(same.sum()),
        "runner_up_all": int(second.sum()),
        "top_tie_any": int((~unique.all(0)).sum()),
        "pairs": [],
    }
    pairs, counts = np.unique(
        np.column_stack((y[same], pred[0, same])), axis=0, return_counts=True
    )
    masks = []
    for i in np.argsort(-counts, kind="stable")[:limit]:
        a, b = map(int, pairs[i])
        cohort = same & (y == a) & (pred[0] == b)
        protected = stable & (y == b)
        masks.append((cohort, protected))
        summary["pairs"].append(
            {
                "truth": a,
                "rival": b,
                "errors": int(cohort.sum()),
                "groups": len(np.unique(groups[cohort])),
                "folds": len(np.unique(folds[cohort])),
                "reverse_errors": int((same & (y == b) & (pred[0] == a)).sum()),
                "protected": int(protected.sum()),
                "runner_up_all": int((cohort & second).sum()),
                "median_gap": float(np.median(top[:, cohort] - truth[:, cohort, 0])),
            }
        )
    return summary, masks, pred, stable, common


def _exposure(winner, pred, y, stable, common):
    """Outcomes of a diagnostic preference, never a deployed classifier."""
    resolved = winner >= 0
    original = pred == y
    new = np.where(resolved, winner, pred) == y
    fixed = ~original & new
    harmed = original & ~new
    change = fixed.astype(int) - harmed
    return {
        "resolved_all": int(resolved.all(0).sum()),
        "assessed_errors": int((common & resolved.all(0)).sum()),
        "assessed_correct": int((stable & resolved.any(0)).sum()),
        "shared_fixes": int((common & fixed.all(0)).sum()),
        "stable_at_risk": int((stable & harmed.any(0)).sum()),
        "stable_harms": int((stable & harmed.all(0)).sum()),
        "fixes": fixed.sum(1).tolist(),
        "harms": harmed.sum(1).tolist(),
        "worst_delta": float(change.mean(1).min()),
    }


def analyze(
    y,
    probabilities,
    vectors,
    folds,
    groups=None,
    *,
    seeds=None,
    representation="fixed",
    limit=3,
):
    """Summarize aligned S × N × K development-fold predictions, never held-out seeds.

    fixed: N × D or S × N × D frozen features independent of downstream labels.
    fold: S × F × N × D. For each sorted fold, *all* rows in the coordinate
    system of that fold's complement-trained checkpoint, with no query fit.
    descriptive: label-fitted or unknown feature provenance. No transfer estimate.
    """
    y, groups = _targets(y, np.arange(len(y)) if groups is None else groups)
    y = y.astype(int)
    ids = np.asarray(folds)
    if ids.shape != y.shape or ids.dtype.kind not in "iu" or ids.min() < 0:
        raise ValueError("Expected one nonnegative outer fold ID per row.")
    parts = np.unique(ids)
    unique_pairs = np.unique(np.column_stack((ids, groups)), axis=0)
    if len(parts) < 2 or len(unique_pairs) != len(np.unique(groups)):
        raise ValueError("Require at least two group-disjoint training folds.")
    p = np.asarray(probabilities)
    if p.ndim != 3 or p.shape[0] < 2 or y.min() < 0 or y.max() >= p.shape[-1]:
        raise ValueError(
            "Expected multiple development seeds with aligned class probabilities."
        )
    p = np.stack([_probabilities(row, len(y)) for row in p])
    seeds = list(range(len(p))) if seeds is None else list(seeds)
    if (
        len(seeds) != len(p)
        or any(not isinstance(k, (int, np.integer)) for k in seeds)
        or len(set(seeds)) != len(p)
    ):
        raise ValueError("Supply distinct development seeds, in prediction order.")
    summary, masks, pred, stable, common = _structure(y, p, ids, groups, limit)
    summary.update(seeds=[int(s) for s in seeds], representation=representation)
    if representation == "descriptive":
        return {
            **summary,
            "transport": None,
            "scope": "Development-fold errors only. No geometry transfer estimate for label-fitted or unverified features.",
        }
    x = np.asarray(vectors)
    if representation == "fixed":
        shapes = [(len(y),), (len(p), len(y))]
    elif representation == "fold":
        shapes = [(len(p), len(parts), len(y))]
    else:
        raise ValueError(
            "Expected fixed, fold or descriptive representation provenance."
        )
    if (
        x.shape[:-1] not in shapes
        or not x.shape[-1]
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
    ):
        raise ValueError(
            "Expected aligned finite feature vectors in the declared coordinate system."
        )
    witnesses = np.empty((2, len(p), len(y)), int)
    angles = np.full((len(masks), len(p), len(parts)), np.nan)
    with threadpool_limits(limits=6 if len(y) >= 4096 else 1, user_api="blas"):
        for f, fold in enumerate(parts):
            query = ids == fold
            for s in range(1 if x.ndim == 2 else len(p)):
                block = x if x.ndim == 2 else x[s] if x.ndim == 3 else x[s, f]
                w, probe = _contrast(block, y, groups, ~query, query, p.shape[2])
                witnesses[:, s, query] = w[:, query]
                for i, (mask, safe) in enumerate(masks):
                    pair = summary["pairs"][i]
                    cosine = _angle(
                        probe, query, mask, safe, groups, pair["truth"], pair["rival"]
                    )
                    if cosine is not None:
                        angles[i, s, f] = cosine
    if x.ndim == 2:
        witnesses[:, 1:] = witnesses[:, :1]
        angles[:, 1:] = angles[:, :1]
    global_, local = witnesses
    g, l = (global_ == y).all(0), (local == y).all(0)
    observed = (witnesses >= 0).all((0, 1))
    opposed = ((global_ == pred) & (local == y) | (local == pred) & (global_ == y)).all(
        0
    )
    summary["transport"] = {
        "global": _exposure(global_, pred, y, stable, common),
        "local": _exposure(local, pred, y, stable, common),
        "both_fix": int((common & g & l).sum()),
        "global_only": int((common & observed & g & ~l).sum()),
        "local_only": int((common & observed & l & ~g).sum()),
        "opposed": int((common & opposed).sum()),
    }
    for pair, (mask, safe), cosine in zip(summary["pairs"], masks, angles, strict=True):
        valid = np.isfinite(cosine).all(0)
        pair.update(
            comparable_folds=int(valid.sum()),
            aligned_folds=int((cosine > 1e-10).all(0).sum()),
            opposed_folds=int((cosine < -1e-10).all(0).sum()),
            median_cosine=float(np.median(cosine[:, valid])) if valid.any() else None,
        )
        for name, witness in zip(("global", "local"), witnesses, strict=True):
            target = witness == pair["truth"]
            pair[name] = {
                "toward_truth": int((mask & target.all(0)).sum()),
                "protected_at_risk": int((safe & target.any(0)).sum()),
            }
    summary["scope"] = (
        "Development folds only. Global nearest group-balanced class mean and local nearest vector "
        "on unit features use complement labels. Ties, missing classes or zero vectors abstain. "
        "Potential fixes/harms if following each geometric preference, no actual edits. "
        "Shared means every seed, at risk means any. Opposed means one favors truth and the other "
        "the wrong winner on each seed. Pair cosine compares the support truth-minus-rival axis "
        "to common-error minus stable-correct rival means within the omitted fold. "
        "Pairs selected descriptively; no significance or causality claim."
    )
    return summary
