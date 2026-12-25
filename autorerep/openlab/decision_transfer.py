"""Expose implicit decision substitution instead of rewarding a large movement.

Use only already-recorded complement neighbors, held training probabilities and
paired labels. Test-time predictions are never consulted by this module.
"""

import numpy as np


def dependence(y, before, after, proxy):
    """Distinguish moving toward a proxy from beating the proxy itself."""
    change = before != after
    relevant = before != proxy
    protected = relevant & (before == y)
    actionable = relevant & (proxy == y)
    adopt = (after == proxy) & relevant
    wrong = before != y
    fixes = int((wrong & (after == y)).sum())
    harms = int((~wrong & (after != y)).sum())
    rate = fixes / wrong.sum() if wrong.any() else None
    risk = harms / (~wrong).sum() if (~wrong).any() else None
    threshold = (
        None
        if rate is None or risk is None or not (rate + risk)
        else float(risk / (rate + risk))
    )
    return dict(
        agreement=float((after == proxy).mean()),
        original_agreement=float((before == proxy).mean()),
        changes=int(change.sum()),
        adopted=int(adopt.sum()),
        opportunities=int(actionable.sum()),
        adopted_correct=int((actionable & adopt).sum()),
        protected=int(protected.sum()),
        protected_lost=int((protected & (after != y)).sum()),
        proxy_advantage=float((proxy == y).mean() - (before == y).mean()),
        advantage_beyond_proxy=float((after == y).mean() - (proxy == y).mean()),
        break_even_original_error=threshold,
        original_error=float(wrong.mean()),
    )


def attribution(folder, seeds):
    """Did the same edit replace the readout at half dose? Was the replacement safer?"""
    results = []
    for i, seed in enumerate(seeds):
        root = folder / f"seed-{seed}" if i else folder
        with (
            np.load(root / "paired.npz", allow_pickle=False) as p,
            np.load(root / "stress.npz", allow_pickle=False) as s,
            np.load(root / "counterfactual.npz", allow_pickle=False) as c,
        ):
            y, groups, folds = p["truth"], p["groups"], p["folds"]
            before = p["baseline"].argmax(1)
            after = p["candidate"].argmax(1)
            half = c["half"].argmax(1)
            nearest = np.empty_like(y)
            deltas = []
            anchors = s["anchor"]
            for fold in np.unique(folds):
                q = folds == fold
                if np.intersect1d(groups[q], groups[~q]).size or np.any(
                    (anchors[q] < 0) | (anchors[q] >= (~q).sum())
                ):
                    raise ValueError("Invalid complement anchor or shared group.")
                nearest[q] = y[~q][anchors[q]]
                deltas.append(
                    float((after[q] == y[q]).mean() - (before[q] == y[q]).mean())
                )
            results.append(
                dict(
                    seed=seed,
                    folds=deltas,
                    half_vs_full_disagreement=int((half != after).sum()),
                    nearest=dependence(y, before, after, nearest),
                    vote=dependence(y, before, after, s["vote"]),
                )
            )
    return {
        "rows": results,
        "mixed_folds": any(
            min(row["folds"]) < 0 < max(row["folds"]) for row in results
        ),
        "scope": "Exploratory train-fold only. Nearest and five-group vote use complement labels only. Agreement is descriptive, not proof of implementation. The break-even error assumes fixed repair and damage rates.",
    }
