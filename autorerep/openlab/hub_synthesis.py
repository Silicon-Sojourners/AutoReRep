"""Paired fit-only interaction checks for a proposed two-unit synthesis.

The host recomputes the four-arm contrast. It cannot infer a mechanism or
validate implementation fidelity from the investigator's fit arrays.
"""

from typing import Literal

import numpy as np
from langchain.tools import tool
from pydantic import BaseModel, Field

from ..local import read_json, save_json
from . import repojudge


class Synthesis(BaseModel):
    """Optional new interaction prediction. Absent for a simple engineering combination."""

    a: int = Field(ge=0, description="Read source index for operation A.")
    b: int = Field(ge=0, description="Different read source index for operation B.")
    a_only: str
    b_only: str
    joint: str = Field(
        description="Predicted effect beyond the two components acting separately."
    )
    falsifier: str
    scope: str
    metric: str = Field(description="Common observable and units for all four arms.")
    reduction: Literal["mean", "ratio_of_sums"] = "mean"
    direction: Literal["positive", "negative"]
    minimum: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Minimum meaningful absolute interaction.",
    )


def bind(state, proposal, keys):
    """Freeze read sources and scope before any measurement."""
    cards = {state["cards"][key]["index"]: key for key in keys}
    if not {proposal.a, proposal.b} <= cards.keys():
        raise ValueError("Read and cite both source indices in the design.")
    sources = [cards[proposal.a], cards[proposal.b]]
    if len({state["cards"][key]["unit_id"] for key in sources}) < 2:
        raise ValueError("Use two different units for a cross-unit prediction.")
    if not all(
        x.strip()
        for x in (
            proposal.a_only,
            proposal.b_only,
            proposal.joint,
            proposal.falsifier,
            proposal.metric,
            proposal.scope,
        )
    ):
        raise ValueError(
            "Specify all three predictions, scope, common units and falsifier."
        )
    if proposal.joint.strip().casefold() in {
        proposal.a_only.strip().casefold(),
        proposal.b_only.strip().casefold(),
    }:
        raise ValueError(
            "State a new joint prediction, or omit synthesis for an engineering combination."
        )
    return {
        **proposal.model_dump(),
        "sources": sources,
        "hypothesis": state["active_hypothesis"],
        "task_version": state["grounding"]["version"],
        "arms": ["reference", "a", "b", "joint"],
    }


def attach(state, design, proposal, keys):
    if state.get("kernel_version") != 2:
        return
    if proposal:
        design["synthesis"] = bind(state, proposal, keys)
    elif (plan := design.get("bundle", {}).get("synthesis")) and set(
        plan["sources"]
    ) <= set(keys):
        design["synthesis"] = plan


def assess(path):
    """Recompute from the saved preregistration, receipt and paired fit outputs."""
    from .cycle import failed_probe
    from .discrimination import fit_groups

    protocol = read_json(path / "protocol.json")
    receipt = read_json(path / "receipt.json")
    plan = protocol["synthesis"]
    if failed_probe(receipt):
        raise ValueError("The fit command failed. Repair the implementation.")
    arrays = repojudge._arrays(path / "reading.npz", measurements={"values", "rows"})
    if set(arrays) != {"values", "rows"}:
        raise ValueError("Return both values and per-arm original fit row keys.")
    keys = arrays["rows"]
    groups = fit_groups(path.parent)
    if (
        keys.shape != (len(groups), 4)
        or keys.dtype.kind not in "iu"
        or not np.all(keys == np.arange(len(groups))[:, None])
    ):
        raise ValueError("Use each original fit row once in source order in every arm.")
    _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if len(counts) < 2:
        raise ValueError("At least two independent fit groups are needed.")
    x = arrays["values"].astype(float)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        if plan["reduction"] == "ratio_of_sums":
            if x.shape != (*keys.shape, 2) or np.any(x[:, :, 1] < 0):
                raise ValueError(
                    "Each arm requires a numerator and nonnegative denominator per row."
                )
            totals = np.zeros((len(counts), 4, 2))
            np.add.at(totals, index, x)
            all_rows = totals.sum(axis=0)
            remaining = all_rows - totals
            if np.any(remaining[:, :, 1] <= 0):
                raise ValueError("A ratio is undefined after omitting one group.")
            scores = all_rows[:, 0] / all_rows[:, 1]
            removed = remaining[:, :, 0] / remaining[:, :, 1]
        else:
            if x.shape != keys.shape:
                raise ValueError("Supply one value per fit row and arm for the mean.")
            means = np.zeros((len(counts), 4))
            np.add.at(means, index, x)
            means /= counts[:, None]
            scores = means.mean(axis=0)
            removed = (means.sum(axis=0) - means) / (len(means) - 1)
        contrast = np.array([1.0, -1.0, -1.0, 1.0])
        delta = float(scores @ contrast)
        sensitivity = removed @ contrast
    if not np.isfinite(delta) or not np.isfinite(sensitivity).all():
        raise ValueError("Nonfinite host contrast.")
    sign = 1 if plan["direction"] == "positive" else -1
    return {
        "scope": plan["scope"],
        "rows": len(keys),
        "groups": len(counts),
        "metric": plan["metric"],
        "scores": dict(zip(plan["arms"], scores.tolist(), strict=True)),
        "interaction": delta,
        "prediction_met": sign * delta > plan["minimum"],
        "deletion_range": [float(sensitivity.min()), float(sensitivity.max())],
        "robust_to_one_group": bool((sign * sensitivity > plan["minimum"]).all()),
        "interpretation": "Fit diagnostic only. No independent evidence or causal attribution.",
    }


def check_tool(agent, keep):
    """Offer the fit check only for a current, explicitly declared synthesis."""
    s = agent.s
    if (
        s.get("kernel_version") != 2
        or s["stage"] not in ("Experiment","Method Router")
        or not any(t.name == "shell" for t in keep)
    ):
        return None
    work = s.get("study_results") or s.get("benchmark")
    design = (work.get("design") or {}) if work else (s.get("routes") or [{}])[-1]
    plan = design.get("synthesis")
    if (
        not plan
        or plan["hypothesis"] != s["active_hypothesis"]
        or plan["task_version"] != s["grounding"]["version"]
    ):
        return None

    @tool
    def check_synthesis(command: str):
        """Run a fit-only 2x2 diagnostic. Write np.savez(os.environ["ARR_PROBE"], rows=r, values=x).
        Columns are reference, A, B, joint. Return original zero-based fit row IDs per arm as r[N,4]
        and measurements x[N,4] or x[N,4,2] for ratio_of_sums numerator/denominator pairs.
        Use all fit rows in order. Host checks alignment and recomputes (joint-B)-(A-reference),
        under equal group means or the declared ratio of sums. Never a formal intervention."""
        from .hub_probes import execute_probe
        from .repo_views import scrub

        history = s["hub"].setdefault("syntheses", [])
        key = f"J{1 + len(history)}"
        path = agent.base / key
        protocol = {"id": key, "synthesis": plan, "command": scrub(command)}
        save_json(path / "protocol.json", protocol)
        result = execute_probe(agent, keep, path, command, array=True)
        row = {"id": key, "synthesis": plan, "source": result["command_id"]}
        try:
            row["measurement"] = assess(path)
        except (ValueError, OSError, KeyError, FloatingPointError) as exc:
            row["error"] = str(exc)
        save_json(path / "audit.json", row)
        history.append(row)
        return row

    return check_synthesis
