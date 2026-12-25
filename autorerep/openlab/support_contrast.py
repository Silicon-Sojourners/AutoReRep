"""Distinguish dependence on the fitting set from changes to the trained predictor.

A uses all training rows for the checkpoint and operator. B keeps the checkpoint
and excludes the query fold from the operator. C excludes it from both. These
are paired training diagnostics, never three independent samples.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..local import read_json, save_json
from . import benchmark_score as scoring
from . import repoexec
from .direction_validation import _panels


def measure(agent, folder, seeds):
    """B reuses the full checkpoint. Use the same fold plan and code as C."""
    from .fit_measurement import _fit, fold_plan

    x, y, groups = _fit(agent)
    ids = np.load(agent.base / "fit_inquiry/folds.npy", allow_pickle=False)
    if not np.array_equal(ids, fold_plan(y, groups, agent.s["seed"])):
        raise ValueError("Invalid query groups for the support contrast.")
    out = folder / "full_train"
    receipts = []
    with TemporaryDirectory(dir=agent.base) as tmp:
        tree = Path(tmp) / "tree"
        repoexec.prepare(agent.base / "original", tree)
        repoexec.write(tree, "candidate.py", repoexec.read(folder, "candidate.py"))
        for seed in seeds:
            k = int(y.max()) + 1
            edited = np.empty((len(y), k))
            for fold in np.unique(ids):
                mask = ids == fold
                with TemporaryDirectory(dir=tmp) as work:
                    mount = Path(work) / "split"
                    mount.mkdir()
                    np.savez(mount / "fit.npz", X=x[~mask], y=y[~mask])
                    np.savez(mount / "query.npz", X=x[mask])
                    pred, receipt = scoring._run(
                        agent,
                        tree,
                        mount,
                        "candidate",
                        probe=True,
                        replica=seed,
                        fold=-1,
                    )
                    scoring.probabilities(pred, int(mask.sum()), k)
                    edited[mask] = pred
                    receipts.append(
                        dict(receipt, excluded=int(fold), query=int(mask.sum()))
                    )
            np.savez_compressed(
                out / f"complement-{seed}.npz", candidate=edited, folds=ids
            )
    save_json(out / "complement.json", receipts)
    return summarize(folder, seeds)


def unique_prediction(scores):
    return (scores == scores.max(-1, keepdims=True)).sum(-1) == 1


def error_partition(y, full, crossfit):
    """Which apparent problems are also present on the deployed checkpoint?"""
    left, right = full.argmax(1), crossfit.argmax(1)
    a, c = left != y, right != y
    return {
        "both_wrong": int((a & c).sum()),
        "same_rival": int(
            (
                a
                & c
                & (left == right)
                & unique_prediction(full)
                & unique_prediction(crossfit)
            ).sum()
        ),
        "full_only": int((a & ~c).sum()),
        "fold_only": int((~a & c).sum()),
        "both_correct": int((~a & ~c).sum()),
    }


def summarize(folder, seeds):
    """Recompute the paired decomposition from the raw training records."""
    root = folder / "full_train"
    receipts = read_json(root / "complement.json")
    rows = []
    expected = []
    for _, seed, pairs in _panels(folder, seeds):
        with (
            np.load(root / f"seed-{seed}.npz", allow_pickle=False) as a,
            np.load(root / f"complement-{seed}.npz", allow_pickle=False) as b,
        ):
            if any(
                not np.array_equal(a[k], pairs[k]) for k in ("truth", "groups")
            ) or not np.array_equal(b["folds"], pairs["folds"]):
                raise ValueError("Full and withheld training rows must match.")
            y, groups, folds = pairs["truth"], pairs["groups"], pairs["folds"]
            for f in np.unique(folds):
                mask = folds == f
                if np.intersect1d(groups[mask], groups[~mask]).size:
                    raise ValueError("A query group was used to fit its own contrast.")
                expected.append((seed, -1, int(f), int(mask.sum())))
            base, old = a["baseline"], pairs["baseline"]
            all_edit, masked_edit, fold_edit = (
                a["candidate"],
                b["candidate"],
                pairs["candidate"],
            )
            for p in (base, old, all_edit, masked_edit, fold_edit):
                scoring.probabilities(p, len(y), base.shape[1])
            ok, cross = base.argmax(1) == y, old.argmax(1) == y
            full = all_edit.argmax(1) == y
            excluded = masked_edit.argmax(1) == y
            reduced = fold_edit.argmax(1) == y
            delta = float((excluded.astype(int) - ok).mean())
            fixes, harms = ~ok & excluded, ok & ~excluded
            rows.append(
                dict(
                    seed=seed,
                    baseline=float(ok.mean()),
                    candidate=float(excluded.mean()),
                    delta=delta,
                    improved=int(fixes.sum()),
                    harmed=int(harms.sum()),
                    support_gap=float((full.astype(int) - excluded).mean()),
                    checkpoint_gap=delta - float((reduced.astype(int) - cross).mean()),
                    changed_without_fold=int(
                        (all_edit.argmax(1) != masked_edit.argmax(1)).sum()
                    ),
                    lost_fixes=int((~ok & full & ~excluded).sum()),
                    retained_fixes=int((~ok & full & excluded).sum()),
                    harms_on_stable_correct=int((harms & cross).sum()),
                    baseline_errors=error_partition(y, base, old),
                )
            )
    if [
        (r["replica"], r["withheld_fold"], r["excluded"], r["query"]) for r in receipts
    ] != expected:
        raise ValueError("The support contrast changed its seed or group schedule.")
    return dict(
        rows=rows,
        mean=float(np.mean([r["delta"] for r in rows])),
        support_gap=float(np.mean([r["support_gap"] for r in rows])),
        checkpoint_gap=float(np.mean([r["checkpoint_gap"] for r in rows])),
        scope="B keeps the full checkpoint but excludes query groups from operator fitting. "
        "A-B also changes support size and composition. B-C changes the predictor and "
        "can change the fitted operator through it. Neither gap isolates self-memorization. "
        "Use matched rows, never extrapolate these gaps to test accuracy.",
    )


def verify(folder, row, seeds):
    from .full_training import validate

    if validate(folder, seeds) != row.get("full_training"):
        raise ValueError("Full training measurements changed.")
    if len(seeds) > 1 and summarize(folder, seeds) != row.get("support_contrast"):
        raise ValueError("The full checkpoint contrast changed.")
