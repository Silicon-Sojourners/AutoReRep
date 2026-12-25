"""Read-only replay of training neighborhoods and projected transfer from archived probes.

No benchmark I/O, no model imports, no execution of candidate code. This checks what
the archived responses imply, not whether an artificial shift preserves the label.
"""

from collections import Counter, defaultdict
from math import fsum, log
from statistics import pvariance

import numpy as np
from scipy.spatial.distance import cdist

from autorerep.local import read_json
from tools.audit_values import require


def anchors(x, y, g, folds):
    """Rebuild reference indices by walking nearest rows, skipping repeated groups."""
    x = x.astype(np.float64)
    x /= np.clip(np.linalg.norm(x, axis=1), 1e-15, None)[:, None]
    refs = np.empty_like(y, dtype=int)
    vote = np.empty_like(refs)
    distance = np.empty_like(y, dtype=float)
    for block in np.unique(folds):
        train = np.flatnonzero(folds != block)
        queries = np.flatnonzero(folds == block)
        require(
            len(train) > 0 and set(g[train]).isdisjoint(g[queries]),
            "Reference groups overlap",
        )
        if len(train) > 2048:
            from threadpoolctl import threadpool_limits

            # Independent exhaustive search. Consider enough neighbors to cover
            # every repeated group, then re-evaluate distances in source order.
            length = min(5 + len(train) - len(np.unique(g[train])), len(train))
            unit = x[train]
            norm = (unit**2).sum(1)
            with threadpool_limits(limits=6, user_api="blas"):
                for i in range(0, len(queries), 160):
                    query = queries[i : i + 160]
                    d = x[query] @ unit.T
                    d *= -2
                    d += norm
                    for row, costs in zip(query, d, strict=True):
                        boundary = np.partition(costs, length - 1)[length - 1]
                        ids = np.flatnonzero(
                            costs <= boundary + 256 * np.finfo(float).eps * x.shape[1]
                        )
                        exact = cdist(x[row : row + 1], unit[ids], "sqeuclidean")[0]
                        keep = []
                        seen = set()
                        for pos in np.argsort(exact, kind="stable"):
                            group = g[train[ids[pos]]]
                            if group not in seen:
                                keep.append(pos)
                                seen.add(group)
                            if len(keep) == 5:
                                break
                        refs[row] = ids[keep[0]]
                        distance[row] = exact[keep].mean() / 2
                        vote[row] = Counter(y[train[ids[keep]]]).most_common(1)[0][0]
            continue
        for row in queries:
            cost = cdist(x[row : row + 1], x[train], "sqeuclidean")[0]
            indices = []
            seen = set()
            for j in np.argsort(cost, kind="stable"):
                group = g[train[j]]
                if group not in seen:
                    indices.append(j)
                    seen.add(group)
                if len(indices) == 5:
                    break
            refs[row] = indices[0]
            distance[row] = cost[indices].mean() / 2
            vote[row] = Counter(y[train[indices]]).most_common(1)[0][0]
    return refs, vote, distance


def scenarios(folder, row, pairs, *, layer_cache=None):
    from tools.audit_prospective import _difference

    y, b, a, g, f = [
        pairs[k] for k in ("truth", "baseline", "candidate", "groups", "folds")
    ]
    receipts = read_json(folder / "receipts.json")
    require(
        len(receipts) == len(np.unique(f))
        and all(
            r.get("neighborhood_shifts") == [-0.2, 0.2] and r["training_controls"]
            for r in receipts
        ),
        "Missing training-only shift receipts",
    )
    layer_file = folder.parent / f"layer{row['layer_id']}.npz"
    # One independent reconstruction for a fixed layer and its original assignment.
    if layer_cache is not None and layer_file in layer_cache:
        expected, previous = layer_cache[layer_file]
        require(
            all(np.array_equal(a, b) for a, b in zip(expected, (y, g, f), strict=True)),
            "Changed assignment for a repeated layer",
        )
        refs, votes, distances = previous
    else:
        with np.load(layer_file, allow_pickle=False) as layer:
            refs, votes, distances = anchors(layer["vectors"], y, g, f)
        if layer_cache is not None:
            layer_cache[layer_file] = ((y, g, f), (refs, votes, distances))
    with np.load(folder / "stress.npz", allow_pickle=False) as archive:
        require(
            set(archive.files)
            == {
                "anchor",
                "vote",
                "distance",
                "outward_base",
                "outward_edit",
                "inward_base",
                "inward_edit",
            },
            "Unexpected stress fields",
        )
        for field, wanted in (
            ("anchor", refs),
            ("vote", votes),
            ("distance", distances),
        ):
            require(np.array_equal(wanted, archive[field]), "Wrong reference " + field)
        bases = [b, archive["outward_base"], archive["inward_base"]]
        candidates = [a, archive["outward_edit"], archive["inward_edit"]]
    with np.load(folder / "operator.npz", allow_pickle=False) as controls:
        null = float(_difference(y, b, controls["null"]).mean())
    require(
        all(p.shape == b.shape for p in bases + candidates), "Changed class columns"
    )
    changes = np.stack(
        [_difference(y, src, dst) for src, dst in zip(bases, candidates, strict=True)]
    )
    mistakes = np.stack([src.argmax(1) != y for src in bases])
    return measure(changes, mistakes, distances, votes != b.argmax(1), g, null)


def measure(changes, mistakes, distances, conflict, groups, null):
    """Accumulate exposure and conditional net changes one observation at a time."""
    n = len(groups)
    order = np.sort(distances)
    u = (
        np.searchsorted(order, distances, "left")
        + np.searchsorted(order, distances, "right")
    ) / (2 * n)
    far = u >= 0.75
    w = (u + 0.5) / n
    d = changes[0]
    cells = []
    attribution = np.zeros(n)
    for state in (False, True):
        rows = np.flatnonzero(conflict == state)
        if not len(rows):
            continue
        m = fsum(w[rows])
        e = fsum(w[j] for j in rows for k in range(2) if mistakes[k, j]) / (2 * m)
        cell = {"conflict": state, "n": len(rows), "mass": m, "error_share": e}
        for kind, risk, prevalence in (
            ("repair_rate", True, e),
            ("damage_rate", False, 1 - e),
        ):
            contributions = [
                (j, w[j] * prob, int(changes[k, j]))
                for j in rows
                for k, prob in enumerate((0.5, 0.25, 0.25))
                if mistakes[k, j] == risk
            ]
            total = fsum(v for _, v, _ in contributions)
            cell[kind] = (
                fsum(v * abs(delta) for _, v, delta in contributions) / total
                if total
                else None
            )
            for j, v, delta in contributions:
                attribution[j] += v * delta * m * prevalence / total
        cells.append(cell)
    mu = fsum(attribution)
    residual = defaultdict(float)
    for group, v, weight in zip(groups, attribution, w, strict=True):
        residual[group] += v - weight * mu
    sampling = (
        fsum(v * v for v in residual.values()) * len(residual) / (len(residual) - 1)
    )
    scenarios = [fsum(row * w) for row in changes]

    def avg(mask):
        return float(d[mask].mean()) if mask.any() else None

    return {
        "transported": mu,
        "sampling_variance": sampling,
        "environment_variance": pvariance(scenarios),
        "tail_n": int(far.sum()),
        "tail_delta": avg(far),
        "core_delta": avg(~far),
        "outward_delta": float(changes[1].mean()),
        "inward_delta": float(changes[2].mean()),
        "stable_fixes": int((changes.sum(0) == 3).sum()),
        "stable_harms": int((changes.sum(0) == -3).sum()),
        "fixes": int((d == 1).sum()),
        "harms": int((d == -1).sum()),
        "errors": int(mistakes[0].sum()),
        "correct": int(n - mistakes[0].sum()),
        "vulnerable_n": int(conflict.sum()),
        "vulnerable_errors": int((mistakes[0] & conflict).sum()),
        "vulnerable_delta": avg(conflict),
        "agreement_delta": avg(~conflict),
        "control_delta": null,
        "unstable_n": int((np.ptp(changes, axis=0) > 0).sum()),
        "scenarios": scenarios,
        "strata": cells,
    }


def update(old, observations):
    r = {**observations, "previous_point": old["point"]}
    mu = r["transported"]
    noise = (r["sampling_variance"] + r["environment_variance"]) * (
        1 + log(old["tried"])
    )
    r["reliability"] = mu * mu / (mu * mu + noise) if mu or noise else 0.0
    point = mu * r["reliability"]
    signed = [r["inward_delta"], r["outward_delta"], old["raw"]]
    values = [*signed, *r["scenarios"], mu, point]
    lo = min(old["low"], *values)
    hi = max(old["high"], *values)
    confidence = old["confidence"]
    if min(signed) < 0 < max(signed):
        confidence = "fragile"
    elif lo <= 0 <= hi and confidence == "consistent":
        confidence = "limited"
    return {
        **old,
        "generalization": r,
        "point": point,
        "low": lo,
        "high": hi,
        "confidence": confidence,
        "advice": "retain" if point <= 0 else "compare" if lo > 0 else "challenge",
        "direction": "positive" if point > 0 else "negative" if point < 0 else "flat",
    }
