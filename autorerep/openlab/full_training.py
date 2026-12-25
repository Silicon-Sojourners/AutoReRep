"""The original training population at its registered operating point.

Only development initializations enter these diagnostics. Every query was
available during fitting, so a correction here can come from memorization.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..local import read_json, save_json
from . import benchmark_score as scoring
from . import direction_validation, repoexec
from .error_geometry import _structure
from .fit_measurement import _fit

_SCOPE = (
    "Full supervised training set, including each query during fitting. "
    "Use these measurements to localize failures and inspect the actual training "
    "regime. Self-inclusion can reward memorization. No estimate of generalization."
)


def _check_panel(agent, seeds):
    plan = agent.s["source_protocol"].get("seed_panel")
    q = agent.s["benchmark"]["inquiry"]
    registered = plan["development"] if plan else [agent.s["seed"]]
    if (
        not q.get("full_training")
        or not seeds
        or list(seeds) != registered
        or plan
        and (
            list(seeds) != q["development_seeds"]
            or set(seeds).intersection(plan["replication"])
        )
    ):
        raise ValueError(
            "Use exactly the registered development seeds for full training."
        )


def _checkpoint(agent, seed):
    if agent.s["source_protocol"].get("seed_panel"):
        return dict(replica=seed, fold=-1)
    return {}


def _reference(agent, seed, x, y, groups):
    # This predicts with the unhooked original. Unlike a layer capture, the
    # order check and physical batch shape match each candidate's training run.
    path = agent.base / "fit_inquiry" / f"full_reference-{seed}"
    batch = scoring._batch(agent.s)
    if not path.is_dir():
        with TemporaryDirectory(dir=path.parent) as tmp:
            mount = Path(tmp) / "data"
            mount.mkdir()
            np.savez(mount / "query.npz", X=x)
            base, receipt = scoring._run(
                agent,
                agent.base / "original",
                mount,
                "baseline",
                probe=True,
                **_checkpoint(agent, seed),
            )
            scoring.probabilities(base, len(y), int(y.max()) + 1)
            out = Path(tmp) / "reference"
            out.mkdir()
            np.savez(out / "paired.npz", truth=y, groups=groups, baseline=base)
            save_json(out / "receipt.json", {**receipt, "batch": batch, "seed": seed})
            repoexec.rename(out, path)
    receipt = read_json(path / "receipt.json")
    with np.load(path / "paired.npz", allow_pickle=False) as z:
        if (
            receipt["seed"] != seed
            or receipt.get("withheld_fold") != _checkpoint(agent, seed).get("fold")
            or receipt["batch"] != batch
            or not np.array_equal(z["truth"], y)
            or not np.array_equal(z["groups"], groups)
        ):
            raise ValueError("The full-training reference no longer matches the study.")
        return z["baseline"], receipt


def _metrics(p, y):
    scoring.probabilities(p, len(y), int(y.max()) + 1)
    scores = p.astype(float)
    scores /= scores.sum(1, keepdims=True)
    ix = np.arange(len(y)), y
    true = scores[ix]
    scores[ix] = -np.inf
    margin = true - scores.max(1)
    correct = p.argmax(1) == y
    loss = float(-np.log(np.maximum(true, 1e-15)).mean())
    return correct, loss, margin


def _baseline(seed, y, p):
    ok, loss, margin = _metrics(p, y)
    summary = dict(
        seed=seed,
        baseline=float(ok.mean()),
        correct_before=int(ok.sum()),
        errors_before=int((~ok).sum()),
        loss_before=loss,
        margin_before=float(margin.mean()),
    )
    return summary, ok, margin


def references(agent, seeds, x, y, groups, *, captured=None):
    """Original full-checkpoint predictions, always aligned to the registered rows."""
    _check_panel(agent, seeds)
    if len(seeds) == 1 and captured is not None:
        return captured[None]
    return np.stack([_reference(agent, seed, x, y, groups)[0] for seed in seeds])


def profile(seeds, baselines, y, groups, folds):
    """Locate persistent errors on full checkpoints without labels from any holdout."""
    rows = [_baseline(seed, y, p)[0] for seed, p in zip(seeds, baselines, strict=True)]
    summary, *_ = _structure(y, baselines, folds, groups, limit=3)
    return {
        **summary,
        "rows": rows,
        "shared_errors": summary["common_errors"],
        "scope": _SCOPE,
    }


def error_overlap(y, seeds, full, crossfit):
    """Match problems on the unchanged checkpoint before choosing any operator."""
    from .support_contrast import error_partition, unique_prediction

    rows = [
        dict(seed=seed, **error_partition(y, a, b))
        for seed, a, b in zip(seeds, full, crossfit, strict=True)
    ]
    left, right = full.argmax(2), crossfit.argmax(2)
    a, b = left != y, right != y
    both = (a & b).all(0)
    shared = dict(
        both_wrong=int(both.sum()),
        both_correct=int((~a & ~b).all(0).sum()),
        full_only=int((a & ~b).all(0).sum()),
        fold_only=int((~a & b).all(0).sum()),
        same_rival=int(
            (
                both
                & (left == left[0]).all(0)
                & (right == left[0]).all(0)
                & unique_prediction(full).all(0)
                & unique_prediction(crossfit).all(0)
            ).sum()
        ),
        unstable=int(((a != a[0]) | (b != b[0])).any(0).sum()),
    )
    return {
        "rows": rows,
        "shared": shared,
        "scope": (
            "Same training rows before intervention. Shared requires all seeds in one "
            "error category. Unstable counts rows that switch categories. Same rival "
            "is a subset of both wrong, requiring a common prediction throughout. "
            "Fold omission changes checkpoint fitting data and query exposure together."
        ),
    }


def measure(agent, folder, seeds):
    """Refit the registered operator on every training row and query those same rows."""
    _check_panel(agent, seeds)
    x, y, groups = _fit(agent)
    out = folder / "full_train"
    out.mkdir()
    receipts = []
    with TemporaryDirectory(dir=agent.base) as tmp:
        tree = Path(tmp) / "tree"
        repoexec.prepare(agent.base / "original", tree)
        verify = bool(agent.s["benchmark"]["inquiry"].get("direction_validation"))
        repoexec.write(tree, "candidate.py", repoexec.read(folder, "candidate.py"))
        if verify:
            repoexec.write(
                tree, "math_witness.py", repoexec.read(folder, "math_witness.py")
            )
        for seed in seeds:
            mount = Path(tmp) / f"seed-{seed}" / "data"
            mount.mkdir(parents=True)
            np.savez(mount / "query.npz", X=x)
            np.savez(mount / "fit.npz", X=x, y=y)
            base, original = _reference(agent, seed, x, y, groups)
            probes = {}
            pred, edited = scoring._run(
                agent,
                tree,
                mount,
                "candidate",
                probe=True,
                operator_probes=probes,
                **_checkpoint(agent, seed),
            )
            receipts.append(
                {"baseline": original, "candidate": edited, "verify": verify}
            )
            np.savez(
                out / f"seed-{seed}.npz",
                truth=y,
                groups=groups,
                baseline=base,
                candidate=pred,
                **probes,
            )
    save_json(out / "receipts.json", receipts)
    return validate(folder, seeds)


def _trial(y, p, seed, verify):
    row, ok, margin = _baseline(seed, y, p["baseline"])
    now, loss, new_margin = _metrics(p["candidate"], y)
    fixes, harms = ~ok & now, ok & ~now
    shift = new_margin - margin
    witness = None
    if verify:
        witness = direction_validation.agreement(p["witness"])
        if (
            witness["checked"] != len(y)
            or p["geometry"].shape != (len(y), 2)
            or not np.allclose(p["witness"][:, :2], p["geometry"], atol=1e-6, rtol=1e-5)
        ):
            raise ValueError("Full-training witness does not match measured geometry.")
    curve = {}
    doses = (
        direction_validation.DOSES
        if verify
        else ("reverse", "minus", "plus", "candidate")
    )
    for key in (*doses, "null"):
        pred = p[key]
        scoring.probabilities(pred, len(y), int(y.max()) + 1)
        right = pred.argmax(1) == y
        curve[key] = {
            "fixes": int((right & ~ok).sum()),
            "harms": int((ok & ~right).sum()),
            "delta": float((right.astype(int) - ok).mean()),
        }
    row.update(
        candidate=float(now.mean()),
        correct_after=int(now.sum()),
        errors_after=int((~now).sum()),
        delta=curve["candidate"]["delta"],
        improved=int(fixes.sum()),
        harmed=int(harms.sum()),
        loss_after=loss,
        loss_delta=loss - row["loss_before"],
        margin_after=float(new_margin.mean()),
        margin_delta=float(shift.mean()),
        error_margin_delta=float(shift[~ok].mean()) if (~ok).any() else None,
        correct_margin_delta=float(shift[ok].mean()) if ok.any() else None,
        curve=curve,
        witness=witness,
    )
    return row, ~ok, fixes, harms


def validate(folder, seeds):
    """Rebuild the in-sample summary from aligned observations, without executing code."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct full-training seeds.")
    out = folder / "full_train"
    receipts = read_json(out / "receipts.json")
    rows, errors, fixes, harms = [], [], [], []
    for seed, receipt in zip(seeds, receipts, strict=True):
        base, edit = receipt["baseline"], receipt["candidate"]
        plan = len(seeds) > 1
        if (
            base["seed"] != seed
            or any(
                r.get("replica") != (seed if plan else None)
                or r.get("withheld_fold") != (-1 if plan else None)
                for r in (base, edit)
            )
            or any(base[k] != edit[k] for k in ("device", "loaded_parameters"))
            or not edit["training_controls"]
        ):
            raise ValueError(
                "Expected the same full checkpoint, device and training probes."
            )
        with np.load(out / f"seed-{seed}.npz", allow_pickle=False) as p:
            if not rows:
                y, groups = p["truth"], p["groups"]
            elif not np.array_equal(y, p["truth"]) or not np.array_equal(
                groups, p["groups"]
            ):
                raise ValueError("Full-training identities differ across seeds.")
            row, wrong, fixed, lost = _trial(y, p, seed, receipt["verify"])
            rows.append(row)
            errors.append(wrong)
            fixes.append(fixed)
            harms.append(lost)

    return dict(
        scope=_SCOPE,
        n=len(y),
        rows=rows,
        mean=float(np.mean([r["delta"] for r in rows])),
        shared_errors=int(np.logical_and.reduce(errors).sum()),
        shared_fixes=int(np.logical_and.reduce(fixes).sum()),
        shared_harms=int(np.logical_and.reduce(harms).sum()),
        checked=sum(r["witness"]["checked"] for r in rows if r["witness"]),
        mismatch=sum(r["witness"]["mismatch"] for r in rows if r["witness"]),
    )
