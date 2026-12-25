"""Probes for square score maps. Synthetic inputs do not estimate accuracy."""

import ast
import math
import re

import numpy as np


def applicable(contract, source):
    """Only schedule a probe for a declared raw multiclass score interface."""
    if not re.search(r"\b(?:logits?|class scores?)\b", contract, re.IGNORECASE):
        return False
    try:
        definitions = ast.parse(source).body
    except SyntaxError:
        return False
    return any(
        isinstance(f, ast.FunctionDef)
        and f.name == "predict"
        and [
            a.arg.lower()
            for a in f.args.args[: len(f.args.args) - len(f.args.defaults)]
        ]
        in (["x", "y", "q"], ["x", "y", "groups", "q"], ["x", "y", "g", "q"])
        for f in definitions
    )


def summarize(scores):
    """Assess actual responses, separately from the conditional norm argument."""
    y = np.asarray(scores, dtype=float)
    if y.ndim != 2 or not 2 <= y.shape[1] <= 128 or not np.isfinite(y).all():
        raise ValueError("A finite score matrix is required.")
    k = y.shape[1]
    if len(y) != 3 * k + 1:
        raise ValueError("The map did not preserve the class-score shape.")
    bias = y[0] - y[0].mean()
    rows = y[1:].reshape(3, k, k)
    centered = rows - rows.mean(axis=2, keepdims=True)
    residual = centered - bias
    radii = np.linalg.norm(residual, axis=2)
    margins = np.diagonal(centered, axis1=1, axis2=2) - np.where(
        np.eye(k, dtype=bool), -np.inf, centered
    ).max(axis=2)
    bound = float(radii.max())
    deficit = bias.max() - bias
    # For a known global radius R, Cauchy-Schwarz gives h_i-h_j <= sqrt(2)*R.
    # Samples alone cannot establish that global premise.
    return {
        "scales": [1, 32, 10000],
        "classes": k,
        "strongest_margins": margins[-1].round(6).tolist(),
        "failed_dominant_inputs": np.flatnonzero(margins[-1] <= 0).tolist(),
        "never_won_on_axis": np.flatnonzero(margins.max(axis=0) <= 0).tolist(),
        "radius_by_scale": radii.max(axis=1).round(7).tolist(),
        "largest_offset_gap": float(deficit.max()),
        "conditional_exclusions": np.flatnonzero(
            deficit > math.sqrt(2) * bound + 1e-9
        ).tolist(),
        "interpretation": "Synthetic score vectors only. Test whether dominant options remain selectable. For output b+h(x), with b the centered zero-input response, if the observed maximum centered residual norm R is a GLOBAL upper bound then b_j-b_i > sqrt(2)*R excludes i. Derive R from actual code before claiming impossibility. A targeted suppression or a domain mismatch may be intentional. Never infer task accuracy.",
    }


def program(path, contract=""):
    # The host supplies only the ordinary development mount, never a query file.
    one_seed = bool(
        re.search(r"\b(?:single|one|per)[ -]seed\b", contract, re.IGNORECASE)
        and re.search(r"\b(?:2[- ]?d|matri(?:x|ces))\b", contract, re.IGNORECASE)
    )
    return f"""import importlib.util,inspect,json,numpy as np
spec=importlib.util.spec_from_file_location('_score_map', {path!r})
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
f=np.load('/data/fit.npz',allow_pickle=False)
y=f['y']
assert y.ndim==1 and y.dtype.kind in 'iu'
k=len(np.unique(y))
assert 2<=k<=40 and np.array_equal(np.unique(y),np.arange(k))
X=f['X']
if {one_seed!r} and X.ndim==3 and X.shape[0]==len(y) and X.shape[-1]==k:
    X=X[:,0,:]
Q=np.vstack([np.zeros((1,k))]+[s*np.eye(k) for s in (1,32,10000)])
args=[X,y]
if list(inspect.signature(mod.predict).parameters)[2].lower() in ('g','groups'):args.append(f['groups'])
try:
    raw=np.asarray(mod.predict(*args,Q))
    if raw.shape!=Q.shape or not np.isfinite(raw).all():
        raise ValueError(f'expected finite query scores, got shape {{raw.shape}}')
except Exception as exc:
    raise ValueError(f'development X={{X.shape}}, synthetic Q={{Q.shape}}: {{exc}}') from exc
print(json.dumps(raw.tolist(),allow_nan=False))"""
