"""V2 site instrumentation. Keep the original task score and the operator claim distinct."""

import ast
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from . import repoexec

TRACE = "site_trace"
P_ARMS = ("specialist", "confirmation")
E_ARMS = ("candidate", "control")

TRIAL = """
Read /data/fit.npz (X,y) and /data/query.npz (X only). Use the original checkpoint
and training seeds, no query fitting, and predict each sample independently in order.
Call arrsite.save(baseline=base, control=ctrl, candidate=cand, reference=ref) once,
with raw predictions in target shape or [N,C] classification probabilities. Preserve
the original baseline and include a serious independent reference. The helper produces
the two signed signal inputs from the registered readout. Keep the original task metric
and protection constraints. Only the independent held-out test can verify this direction.
"""

GUIDE = """
V2 functional protocol only (D uses the ordinary interface). Include site_test in test_hypothesis
for F. Set source to a Python file seen in the cited grounding command. Define one module-level
readout function in that same file. It maps the actual activation to a meaningful scalar per
query row. Both the specialist and independent confirmation should move that mediator in the
registered direction relative to the original activation. Register the minimum change and
largest permissible RMS step per example in advance. Optional split registers an X feature
cut for a claim required in both strata. Never use a scored panel to define a split.
In that source, import arrsite (in /data, add sys.path.insert(0, '/data') first) and use
z = arrsite.apply(before, transformed, arm, readout) at ONE common line. Use its RETURN
as input to downstream code. Avoid in-place edits. Call only for query samples in row order,
exactly once per sample for arm='specialist' and 'confirmation' during P, 'candidate' and
'control' during E/T. Keep the same source and readout. Never instrument fit or baseline.
Finish with arrsite.save(**predictions) INSTEAD of np.savez, same keys as usual except
omit candidate_signal and control_signal (computed for you). On pilot a host bypass will
make apply return before. Both instrumented outputs must then change, all other arms must
stay fixed, and for E both bypassed arms must reproduce the original baseline.
For direction, specify step: sign and minimum change of candidate-vs-control readout, max_step
within tested bounds, and match_fraction (max relative RMS step mismatch on each pair,
less than 1). Keep sign and invariants fixed. The trace tests reachability, not causality.
"""


class Split(BaseModel):
    feature: int = Field(
        ge=0, description="Column of X flattened after the sample axis."
    )
    cutoff: float = Field(allow_inf_nan=False)
    meaning: str = Field(
        min_length=1, description="Why both strata must support the claim."
    )


class Effect(BaseModel):
    model_config = ConfigDict(
        allow_inf_nan=False, extra="forbid", str_strip_whitespace=True
    )
    sign: Literal["higher", "lower"]
    minimum: float = Field(
        ge=0, description="Required signed mediator change in native units."
    )
    max_step: float = Field(
        gt=0, description="Maximum per-example RMS change of the activation."
    )


class SiteTest(Effect):
    source: str = Field(
        min_length=1, description="Observed relative Python path for the operation."
    )
    readout: str = Field(min_length=1, description="Top-level function name in source.")
    units: str = Field(
        min_length=1, description="Definition and units of the scalar mediator."
    )
    split: Split | None = None


class Step(Effect):
    match_fraction: float = Field(
        ge=0, lt=1, description="Allowed |rms1-rms2|/max(rms1,rms2)."
    )


def source_body(tree, plan):
    path = plan["source"]
    source = repoexec.read(tree, path)
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(
            "Fix the instrumented Python source before registration."
        ) from exc
    matches = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == plan["readout"]
    ]
    if len(matches) != 1:
        raise ValueError("Define one named module-level readout function in " + path)
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "apply"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "arrsite"
    ]
    if len(calls) != 1 or not calls[0].args:
        raise ValueError(
            "Use one shared arrsite.apply(before, after, arm, readout) call."
        )
    call = calls[0]
    scope = tuple(
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and node.lineno <= call.lineno <= node.end_lineno
    )
    return scope, ast.dump(call.args[0]), ast.dump(matches[0])


def bind(s, site_test, tree):
    from .hub_routing import snapshot

    route = snapshot(s)
    if not route["eligible"] or route["id"] != s["routes"][-1]["id"]:
        raise ValueError(
            "Revisit the active F bundle before testing. " + route["reason"]
        )
    plan = site_test.model_dump()
    h = next(x for x in s["hypotheses"] if x["id"] == s["routes"][-1]["hypothesis"])
    site, source = h["site"], plan["source"]
    seen = []
    for o in s["grounding"]["observations"]:
        if o["id"] not in h["observations"] or site not in o["sites"]:
            continue
        receipt = s["commands"][o["command"] - 1]
        if not receipt["returncode"] and source in receipt.get("executed_files", []):
            seen.append(o["id"])
    if not seen:
        raise ValueError(
            "Bind the operator to a Python source executed by the cited site observation."
        )
    source_body(tree, plan)
    return dict(plan, site=site, observations=seen)


def mount(path, plan, arms, bypass=False):
    cfg = {k: plan[k] for k in ("source", "readout")}
    (path / "site.json").write_text(
        json.dumps(dict(cfg, arms=arms, bypass=bypass)), encoding="utf8"
    )
    (path / "arrsite.py").write_bytes(
        Path(__file__).with_name("_site_guest.py").read_bytes()
    )


def read_trace(outputs, result, plan, x, ids):
    n = len(ids)
    trace = outputs.pop(TRACE, None)
    if (
        trace is None
        or trace.shape != (n, 9)
        or plan["source"] not in result.get("executed_files", [])
    ):
        raise ValueError(
            "Missing paired activation trace. Use arrsite.apply and arrsite.save in the registered source."
        )
    if (
        np.any(trace[:, 8] != trace[0, 8])
        or trace[0, 8] < 1
        or np.any(trace[:, [2, 3, 6, 7]] < 0)
    ):
        raise ValueError("Invalid activation trace or mixed call locations.")
    for left, right in ((0, 4), (3, 7)):
        if not np.allclose(trace[:, left], trace[:, right], rtol=1e-5, atol=1e-6):
            raise ValueError(
                "Use the same original pre-operation activations in matched arms."
            )
    if split := plan.get("split"):
        x = x.reshape(len(x), -1)
        if split["feature"] >= x.shape[1]:
            raise ValueError("Registered feature is outside the original input shape.")
        column = x[ids, split["feature"]]
        trace = np.column_stack((trace, column > split["cutoff"]))
    return trace


def confirm_bypass(tree, request, folder, raw, arms, log):
    """Run the registered guest with just the site's local operation switched off."""
    from .repojudge import _arrays

    path = folder / "data"
    mount(path, request["site_test"], arms, bypass=True)
    muted = folder / "identity.npz"
    run = repoexec.run(
        tree,
        request["command"],
        request["resources"],
        readonly={"data": path},
        prediction_file=muted,
    )
    if run["returncode"]:
        raise ValueError("The site bypass failed on technical inputs.")
    inactive = _arrays(muted, measurements=(*raw, TRACE))
    if set(inactive) != set(raw) | {TRACE}:
        raise ValueError("The identity replay changed the output schema.")
    log["bypass"] = bypass_check(raw, inactive, arms)
    log["seconds"] = (log.get("seconds") or 0) + (run.get("seconds") or 0)
    if run.get("peak_mb") is not None:
        log["peak_mb"] = max(log.get("peak_mb") or 0, run["peak_mb"])


def bypass_check(first, muted, arms):
    """Without changing inputs, replace the local operator by the identity on pilot only."""
    effects = {}
    for name in first:
        if name in (TRACE, "candidate_signal", "control_signal"):
            continue
        a, b = first[name], muted[name]
        same = a.shape == b.shape and np.allclose(a, b, rtol=1e-5, atol=1e-6)
        if name in arms:
            if same or a.shape != b.shape:
                raise ValueError(
                    f"Bypassing the site did not change matched {name} outputs."
                )
            if arms == E_ARMS and not np.allclose(
                b, first["baseline"], rtol=1e-5, atol=1e-6
            ):
                raise ValueError(
                    "Bypassed candidate and control must recover original baseline predictions."
                )
            effects[name] = float(np.max(np.abs(a.astype(float) - b)))
        elif not same:
            raise ValueError("Bypass changed an unrelated output: " + name)
    return effects


def strata(trace, groups):
    if trace.shape[1] == 9:
        return []
    upper = trace[:, 9].astype(bool)
    if np.intersect1d(groups[upper], groups[~upper]).size:
        raise ValueError("The registered split divides an independent sampling group.")
    return [("at_or_below", ~upper), ("above", upper)]


def assess(trace, groups, plan, family):
    """Use equal-weight groups and simultaneous, signed bootstrap limits in mediator units."""
    from .hypothesis import intervals

    left, right = trace[:, 2], trace[:, 6]
    step = max(left.max(), right.max())
    scale = np.maximum(left, right)
    error = np.divide(
        np.abs(left - right), scale, out=np.zeros_like(scale), where=scale > 0
    )
    matched = "match_fraction" in plan
    columns = (
        [trace[:, 1] - trace[:, 5]]
        if matched
        else [trace[:, 1] - trace[:, 0], trace[:, 5] - trace[:, 4]]
    )
    _, idx, count = np.unique(groups, return_inverse=True, return_counts=True)
    grouped = np.column_stack(
        [np.bincount(idx.reshape(-1), weights=v) / count for v in columns]
    )
    grouped *= 1 if plan["sign"] == "higher" else -1
    lo, hi, _ = intervals(grouped, 0.025 / (family * len(columns)))
    issues = []
    if step > plan["max_step"]:
        issues.append("exceeded registered activation step")
    if min(left.max(), right.max()) == 0:
        issues.append("inactive operator")
    if matched and error.max() > plan["match_fraction"]:
        issues.append("unmatched control strength")
    state = (
        "invalid"
        if issues
        else "contradicted"
        if np.any(hi < plan["minimum"])
        else "confirmed"
        if len(count) >= 2 and np.all(lo > plan["minimum"])
        else "unresolved"
    )
    return {
        "state": state,
        "source": plan["source"],
        "line": int(trace[0, 8]),
        "site": plan["site"],
        "sign": plan["sign"],
        "units": plan["units"],
        "minimum": plan["minimum"],
        "low": lo.tolist(),
        "high": hi.tolist(),
        "delta": grouped.mean(0).tolist(),
        "max_step": float(step),
        "max_mismatch": float(error.max()) if matched else None,
        "summary": ", ".join(issues)
        if issues
        else "Paired mediator prediction " + state,
    }


def verify_step(raw, truth, groups, proposal, metric, family, target):
    from . import repoaudit, repojudge

    plan, trace = proposal["site_test"], raw[TRACE]
    if not (
        np.array_equal(raw["candidate_signal"], trace[:, 1])
        and np.array_equal(raw["control_signal"], trace[:, 5])
    ):
        raise ValueError("Reported signals differ from the instrumented site.")
    bins = strata(trace, groups)
    adjusted = family * (len(bins) + 1)
    outcome = assess(trace, groups, plan, adjusted)
    scopes = []
    for label, mask in bins:
        row = {
            "scope": label,
            "n_groups": len(np.unique(groups[mask])),
            "direction": None,
        }
        if row["n_groups"] >= 2:
            score = repoaudit.audit(
                metric,
                {k: raw[k][mask] for k in repojudge.ARMS},
                truth[mask],
                groups[mask],
                adjusted,
                target,
            )
            local = assess(trace[mask], groups[mask], plan, adjusted)
            row.update(
                direction=score["direction"],
                validity=score["validity"],
                mediator=local["state"],
            )
        scopes.append(row)
    blocked = outcome["state"] != "confirmed" or any(
        r["direction"] != 1 or r.get("mediator") != "confirmed" for r in scopes
    )
    return {
        "mechanism_check": outcome,
        "scope_checks": scopes,
        "verification_blocked": blocked,
    }
