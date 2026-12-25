"""Development-only sensitivity of competing predictions and one-class rankings."""

import ast
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def compare_contexts(first, second, context):
    """Only different predictions that survive both comparisons can transfer."""
    a, b = first["observed"], second["observed"]
    unusable = {"identical", "constant", "unstable"}
    if a in unusable or b in unusable:
        state = "inconclusive"
    elif {a, b} == {"higher", "lower"}:
        state = "reversal"
    elif a != b:
        state = "context_dependent"
    elif first["numerical_match"] is None:
        state = "neither_predicted"
    else:
        state = "agreement_on_fit"
    return {
        "context": context,
        "status": state,
        "observed": b,
        "difference": second["difference"],
        "deletion_range": second["deletion_range"],
        "numerical_match": second["numerical_match"],
        "scope": "Matched development contexts. Target transfer remains unidentified.",
    }


def applies(folder, metric, source):
    """One-class ranking on continuous feature vectors with a separate development role."""
    if metric.lower() not in {"roc_auc", "auroc", "auc", "average_precision", "auprc"}:
        return False
    f = Path(folder)
    if not (f / "validation.npz").is_file():
        return False
    try:
        defs = ast.parse(source).body
        if not any(
            isinstance(d, ast.FunctionDef)
            and d.name == "predict"
            and len(d.args.args) >= 3
            for d in defs
        ):
            return False
        with np.load(f / "fit.npz", allow_pickle=False) as fit:
            y = fit["y"]
            if not y.size or y.ndim != 1 or len(np.unique(y)) != 1:
                return False
            x = fit["X"]
        return (
            x.ndim == 2 and len(x) == len(y) and x.dtype.kind == "f" and x.shape[1] >= 4
        )
    except (OSError, KeyError, SyntaxError, ValueError):
        return False


def program(path):
    # No holdout, scores, previous operators or task-specific coordinates.
    return f"""import numpy as np, inspect, importlib.util, json
spec=importlib.util.spec_from_file_location('under_study', {path!r})
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
fit=np.load('/data/fit.npz',allow_pickle=False)
X,y=fit['X'],fit['y']
Q=np.load('/data/validation.npz',allow_pickle=False)['X']
assert Q.ndim==2 and Q.shape[1]==X.shape[1] and len(Q)>=8
args=[X,y]
if list(inspect.signature(m.predict).parameters)[2].lower() in ('g','groups'):
    args.append(fit['groups'])
Q=Q[:128].copy()
# Direction comes from an independent draw of a real development residual.
# Match perturbation norm in training-standardized units in each feature stratum.
scale=X.std(0)
valid=np.flatnonzero(scale>0)
assert len(valid)>=4
blocks=np.array_split(valid[np.argsort(scale[valid],kind='stable')], 4)
rng=np.random.default_rng(6391)
r=X[rng.integers(len(X),size=len(Q))]-X.mean(0)
cases=[Q]
for indices in [valid,*blocks]:
    delta=np.zeros_like(Q)
    d=r[:,indices]/scale[indices]
    d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
    delta[:,indices]=d*scale[indices]*np.sqrt(len(valid))
    z=Q+delta
    z[:,X.min(0)>=0]=np.maximum(z[:,X.min(0)>=0],0)
    cases.append(z)
def score(q):
    a=np.asarray(m.predict(*args,q.copy()))
    assert a.shape==(len(q),) and np.isfinite(a).all()
    return a
s=score(np.vstack(cases)).reshape(len(cases),len(Q))
alone=score(Q)
# Probe local dependence of the deployed scorer, independent of the claimed budget.
# An inactive column at these points is not proof that execution omits it.
subset=Q[:min(5,len(Q))]
width=X.shape[1]
if width<=1024:
    raw=np.repeat(subset[None,:,:],width,axis=0)
    j=np.arange(width)
    raw[j,:,j]+=np.maximum(scale,1e-8)[:,None]
    shifted=score(raw.reshape(-1,width)).reshape(width,len(subset))
    used=np.flatnonzero(np.any(~np.isclose(shifted,alone[:len(subset)],rtol=1e-6,atol=1e-9),axis=1))
else:
    used=None
stats=[]
for z in cases[1:]:
    norm=np.linalg.norm((z[:,valid]-Q[:,valid])/scale[valid],axis=1)
    out=np.mean(np.any((z<X.min(0)) | (z>X.max(0)),axis=1))
    stats.append([float(norm.min()),float(np.median(norm)),float(out)])
extra=None
if used is not None and 0<len(used)<width and {path!r}!='reference.py':
    from pathlib import Path
    if Path('reference.py').is_file():
        spec=importlib.util.spec_from_file_location('_reference', 'reference.py')
        base=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(base)
        fill=np.broadcast_to(X.mean(0),Q.shape).copy()
        fill[:,used]=Q[:,used]
        def evaluate(rows):
            a=np.asarray(base.predict(*args,rows.copy()))
            assert a.shape==(len(Q),) and np.isfinite(a).all()
            return a.tolist()
        extra=[evaluate(Q),evaluate(fill),score(fill).tolist()]
print(json.dumps([s.tolist(),alone.tolist(),None if used is None else used.tolist(),stats,width,extra],allow_nan=False))"""


def _rho(a, b):
    if not np.ptp(a) or not np.ptp(b):
        return None
    return round(float(np.corrcoef(rankdata(a), rankdata(b))[0, 1]), 5)


def rank_fidelity(reference, candidate):
    """Retain ties separately. Agreement with a reference is not target validity."""
    ref, score = (np.asarray(x, dtype=float) for x in (reference, candidate))
    if (
        ref.ndim != 1
        or ref.shape != score.shape
        or not 2 <= len(ref) <= 128
        or not np.isfinite([ref, score]).all()
    ):
        raise ValueError("Expected aligned finite development scores.")
    i, j = np.triu_indices(len(ref), 1)
    order = np.sign(ref[i] - ref[j])
    changed = order * np.sign(score[i] - score[j])
    return {
        "rows": len(ref),
        "comparable_pairs": int(np.count_nonzero(order)),
        "reversed": int((changed < 0).sum()),
        "ties_created": int(((changed == 0) & (order != 0)).sum()),
        "spearman": _rho(ref, score),
    }


def restriction(output):
    """Measure an operator on observed and completed inputs using an actual reference."""
    if len(output) < 6 or output[5] is None:
        return None
    true, filled, probe = output[5]
    raw = output[1]
    return {
        "observed": rank_fidelity(true, raw),
        "restricted": rank_fidelity(filled, probe),
        "sensitivity": rank_fidelity(raw, probe),
        "scope": "Real development rows vs replacing empirically unresponsive columns with training means. reference.py is an investigator-supplied comparator, not truth. A changed operator can make the comparator irrelevant.",
    }


def compare_revisions(stress_dir, history, current):
    """Use the first full-input revision as a fixed reference across real rows."""
    rows = [
        r
        for r in history
        if r["path"] == current["path"]
        and r.get("proxy_audit", {}).get("responsive") is not None
    ]
    if len(rows) < 2 or rows[-1]["id"] != current["id"]:
        return

    def cost(r):
        return r["proxy_audit"]["responsive"]

    reference = next(
        (r for r in rows[:-1] if cost(r) == r["proxy_audit"]["available"]), None
    )
    if not reference:
        return

    def scores(r):
        data = json.loads((stress_dir / r["id"] / "proxy_vectors.json").read_bytes())
        return data[1]

    original = scores(reference)
    result = {
        "anchor": reference["id"],
        "current": rank_fidelity(original, scores(current)),
        "scope": "Natural development rows only. A restricted identity on fabricated inputs need not preserve their ordering. The first full-input revision is a reference, not truth. Match actual costs and compare alternatives before interpreting proxy gains.",
    }
    prior = next(
        (r for r in reversed(rows[:-1]) if cost(r) == cost(current) and r != reference),
        None,
    )
    if prior:
        result.update(
            comparator=prior["id"],
            same_responsive_count=rank_fidelity(original, scores(prior)),
        )
    return result


def summarize(folder, output):
    """Separate natural rank preservation from synthetic matched sensitivity."""
    scores, alone = (np.asarray(x, dtype=float) for x in output[:2])
    with np.load(folder / "fit.npz", allow_pickle=False) as fit:
        x = fit["X"]
    with np.load(folder / "validation.npz", allow_pickle=False) as dev:
        q = dev["X"][:128]
    if (
        scores.shape != (6, len(q))
        or alone.shape != (len(q),)
        or len(q) < 8
        or not np.isfinite(scores).all()
        or not np.isfinite(alone).all()
    ):
        raise ValueError(
            "One finite score per natural or perturbed development row required."
        )
    scale = x.std(0)
    keep = scale > 0
    z = (q[:, keep] - x[:, keep].mean(0)) / scale[keep]
    # Different legitimate notions of rarity can disagree even for genuine observations.
    radius = np.linalg.norm(z, axis=1)
    tail = np.abs(z).max(axis=1)
    changes = scores[1:] - scores[0]
    rates = (np.mean(changes > 0, axis=1) + 0.5 * np.mean(changes == 0, axis=1)).round(
        5
    )
    inactive = [
        int(i)
        for i, v in enumerate(changes[1:])
        if np.allclose(v, 0, atol=1e-10, rtol=0)
    ]
    risk = []
    coverage = {}
    if len(output) > 2:
        indices, stats, width = output[2:5]
        if (
            width != x.shape[1]
            or np.shape(stats) != (5, 3)
            or not np.isfinite(stats).all()
        ):
            raise ValueError("Mismatched intervention profile.")
        coverage["perturbations"] = np.round(stats, 4).tolist()
        if indices is not None:
            if len(set(indices)) != len(indices) or not all(
                type(i) is int and 0 <= i < width for i in indices
            ):
                raise ValueError("Invalid feature index.")
            coverage.update(
                responsive=len(indices),
                available=width,
                observed_inactive_fraction=1 - len(indices) / width,
            )
            if len(indices) == width:
                risk.append("all_features_required")
            elif indices:
                coverage["completion"] = completion_gap(x, q, indices)
    if not np.allclose(scores[0], alone, atol=1e-7, rtol=1e-6):
        risk.append("batch_dependence")
    if np.ptp(alone) == 0:
        risk.append("constant_ranking")
    if inactive:
        risk.append("blind_strata")
    if min(rates) < 0.5 < max(rates):
        risk.append("direction_reversal")
    return {
        **coverage,
        "n": len(q),
        "risk": risk,
        "blind_strata": inactive,
        "rank_vs_radius": _rho(alone, radius),
        "rank_vs_extreme": _rho(alone, tail),
        "reference_agreement": _rho(radius, tail),
        "global_response": float(rates[0]),
        "stratum_response": rates[1:].tolist(),
        "interpretation": "No target positives. Compare natural ranks to standardized radius and max absolute z. Paired response is P(score rises) with half ties under a training-residual displacement, globally then in four feature strata ordered by training dispersion. Perturbations give minimum/median realized norm and fraction beyond any observed training range. Sensitivity to single coordinates is a lower bound on needed features only for a pointwise deterministic scorer. Check the actual source against ALL original resource constraints before submission. Unresponsive columns may still be computed. Blind strata can indicate compression or a shortcut. Compare matched-cost rivals on natural variation. Neither reference is truth. No estimate of target AUROC.",
    }


def completion_gap(x, q, indices):
    """How unlike real inputs is mean-filling the discarded information?"""
    mu, sd = x.mean(0), x.std(0)
    missing = np.setdiff1d(np.flatnonzero(sd > 0), indices)
    if not len(missing) or x.shape[1] > 1024:
        return None
    z = (x - mu) / np.where(sd > 0, sd, 1)
    w = (q - mu) / np.where(sd > 0, sd, 1)
    a = z[:, indices]
    linear = np.linalg.lstsq(a, z[:, missing], rcond=None)[0]
    actual = w[:, missing]
    imputed = w[:, indices] @ linear
    return {
        "omitted": len(missing),
        "mean_fill_mse": float(np.mean(actual**2)),
        "linear_fill_mse": float(np.mean((actual - imputed) ** 2)),
        "scope": "Standardized reconstruction errors on real development inputs. Only fit rows estimate the linear predictor. Not a prediction of the target effect.",
    }
