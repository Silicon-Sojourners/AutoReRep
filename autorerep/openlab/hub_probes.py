"""Fit-only instruments. The sandbox obtains readings, the host judges the premise.

O records a local observation. K changes method eligibility only. Neither can
establish a functional claim or spend a sealed panel.
"""

import json
import re
from typing import Literal
from uuid import uuid4

import numpy as np
from langchain.tools import tool
from pydantic import BaseModel, ConfigDict, Field

from ..local import read_json, save_json
from . import repojudge
from .repo_views import scrub

Reduction = Literal[
    "scalar", "mean", "min", "max", "rms", "max_abs", "group_mean", "spectral_norm"
]


class Readout(BaseModel):
    """Read the named quantity from the final JSON object or ARR_PROBE NPZ."""

    model_config = ConfigDict(extra="forbid")
    field: str = Field(default="statistic", pattern=r"^[A-Za-z_]\w*$")
    reduction: Reduction = "scalar"
    unit: str = "native"
    site: str = ""
    domain: Literal["real", "boolean", "probability", "nonnegative"] = "real"
    use_npz: bool = False
    oracle: bool = Field(
        default=False,
        description="True when labels choose a per-query parameter or output.",
    )
    check: Literal["value", "formula_error", "local_error"] = "value"
    step: float | None = Field(default=None, gt=0, allow_inf_nan=False)


def _number_array(value, name):
    data = np.asarray(value)
    if not data.size or data.dtype.kind not in "biuf" or not np.isfinite(data).all():
        raise ValueError(f"{name} requires nonempty, finite real observations.")
    return data


def _reduce(x, reduction, groups=None):
    if reduction == "scalar":
        if x.size != 1:
            raise ValueError(
                "A vector needs a preregistered reduction; no element was selected."
            )
        return float(x.item())
    if reduction == "group_mean":
        g = np.asarray(groups)
        if x.ndim != 1 or g.shape != x.shape or g.dtype.kind not in "uiUS":
            raise ValueError(
                "group_mean requires paired vectors of readings and integer or text groups."
            )
        _, ids, counts = np.unique(g, return_inverse=True, return_counts=True)
        return float(np.mean(np.bincount(ids, weights=x) / counts))
    if reduction == "spectral_norm":
        if x.ndim != 2:
            raise ValueError("spectral_norm requires a matrix.")
        return float(np.linalg.norm(x, ord=2))
    if reduction == "rms":
        return float(np.sqrt(np.mean(np.square(x))))
    if reduction == "max_abs":
        return float(np.max(np.abs(x)))
    return float({"mean": np.mean, "min": np.min, "max": np.max}[reduction](x))


def _unique(fields):
    if len(dict(fields)) != len(fields):
        raise ValueError("Duplicate field in the final object.")
    return dict(fields)


def _parse(output, field):
    line = output.strip().splitlines()[-1] if output.strip() else ""
    if line.startswith("{"):
        return json.loads(line, object_pairs_hook=_unique)
    # V1 numeric output and a single explicitly named value remain unambiguous.
    names = (
        r"(?:PROBE_STAT|STATISTIC|RESULT)" if field == "statistic" else re.escape(field)
    )
    text = re.sub(rf"^{names}(?:\s*[:=]\s*|\s+)", "", line, flags=re.IGNORECASE)
    if text == line and field != "statistic":
        raise ValueError(f"Expected the registered field {field!r}.")
    if text.lower() in ("true", "false"):
        return {field: text.lower() == "true"}
    try:
        return {field: float(text)}
    except ValueError as exc:
        raise ValueError(
            f'End with one number or a JSON object naming "{field}". No value guessed.'
        ) from exc


def _read(path, receipt, plan):
    if plan.use_npz:
        return repojudge._arrays(
            path / "reading.npz",
            measurements={plan.field, "groups", "predicted", "minus", "reported"},
        )
    return _parse(receipt.get("output", ""), plan.field)


def _assess(k, readings, plan):
    if plan.field not in readings:
        raise ValueError(f"Missing preregistered field {plan.field!r}.")
    x = _number_array(readings[plan.field], plan.field)
    is_boolean = x.dtype.kind == "b" or plan.domain == "boolean"
    x = x.astype(float, copy=False)
    if is_boolean and not np.isin(x, [0, 1]).all():
        raise ValueError("A boolean reading must use 0 or 1.")
    if plan.domain in ("nonnegative", "probability") and x.min() < 0:
        raise ValueError("Negative value outside the preregistered domain.")
    if plan.domain == "probability" and x.max() > 1:
        raise ValueError("Probability exceeds 1.")
    facts = {"shape": list(x.shape), "reading": "ok"}
    if plan.check != "value":
        # Compare the executed and predicted effects pointwise, before reduction.
        predicted = _number_array(readings.get("predicted"), "predicted")
        if plan.check == "local_error":
            minus = _number_array(readings.get("minus"), "minus")
            if x.shape != minus.shape or not plan.step:
                raise ValueError("Use paired +/- readings and specify a positive step.")
            x = (x - minus) / (2 * plan.step)
        if x.shape != predicted.shape or plan.field in ("predicted", "minus"):
            raise ValueError(
                "Declare distinct, exactly aligned observed and predicted tensors."
            )
        facts["opposite_signs"] = int(
            np.count_nonzero(np.sign(x) == -np.sign(predicted))
            - np.count_nonzero((x == 0) & (predicted == 0))
        )
        x = np.abs(x - predicted)
    value = _reduce(x, plan.reduction, readings.get("groups"))
    if not np.isfinite(value):
        raise ValueError("Nonfinite host statistic.")
    facts["value"] = value
    if "reported" in readings and plan.field != "reported":
        reported = _reduce(_number_array(readings["reported"], "reported"), "scalar")
        if not np.isclose(reported, value, atol=1e-10, rtol=1e-8):
            facts["reported_discrepancy"] = {"reported": reported, "host": value}
    lo, hi = k["minimum"], k["maximum"]
    if plan.oracle:
        return dict(
            **facts,
            error="Oracle diagnostic only. Replace truth-dependent selection with an observable rule.",
        )
    if (
        plan.check == "value"
        and (is_boolean or plan.domain == "probability")
        and plan.reduction != "spectral_norm"
        and lo <= 0
        and hi >= 1
    ):
        return dict(
            **facts,
            error="Every possible reading passes. Register a discriminating condition.",
        )
    return dict(**facts, status="confirmed" if lo <= value <= hi else "falsified")


def assess_premise(path):
    """Repeat the original reduction from its saved output, without running code."""
    from .cycle import failed_probe

    k = read_json(path / "protocol.json")
    receipt = read_json(path / "receipt.json")
    k.update(source=receipt["command_id"], execution="failed", reading="missing")
    if failed_probe(receipt):
        k["error"] = (
            "Execution failed. Repair the fit probe under the original criterion."
        )
    else:
        k.update(execution="ok", reading="invalid")
        plan = Readout(**k["readout"])
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                k.update(_assess(k, _read(path, receipt, plan), plan))
        except (
            ValueError,
            FloatingPointError,
            OverflowError,
            np.linalg.LinAlgError,
        ) as exc:
            k["error"] = str(exc)
    if "error" in k and k["reading"] != "ok":
        k["error"] += (
            f" Repair with retry_of={k['id']}. Tail: "
            + receipt.get("output", "")[-160:]
        )
    return k


def execute_probe(agent, keep, path, command, array=True):
    """Use only the existing fit shell. A fresh output path prevents stale reads."""
    from .cycle import failed_probe

    shell = next(t for t in keep if t.name == "shell")
    filename = f"arr_reading_{uuid4().hex}.npz"
    prefix = f"export ARR_PROBE=/work/{filename}\n" if array else ""
    result = shell.invoke({"command": f"set -o pipefail\n{prefix}{command}"})
    if array and not failed_probe(result):
        file = agent.root / filename
        if file.is_file() and not file.is_symlink():
            file.replace(path / "reading.npz")
    save_json(path / "receipt.json", result)
    return result


def premise_tool(agent, keep):
    s = agent.s

    @tool
    def prerequisite(
        method: str,
        condition: str,
        command: str,
        minimum: float,
        maximum: float,
        retry_of: str = "",
        readout: Readout | None = None,
    ):
        """Check one mathematical premise on fit, not a research claim. Register finite bounds before running Bash. End with one number, or a JSON object using readout.field (default statistic). For arrays set reduction; group_mean requires groups. For large arrays set use_npz and np.savez(os.environ["ARR_PROBE"], statistic=x). For formula_error include predicted; local_error uses statistic=f(+step), minus=f(-step), predicted=derivative. Reduce absolute errors, e.g. max_abs. Specify domain and oracle honestly. retry_of preserves method, condition, readout and bounds."""
        if method in s["cards"]:
            method = s["cards"][method]["method_id"]
        if method not in {c["method_id"] for c in s["cards"].values()}:
            raise ValueError(f"Unknown method {method}. Read its card first.")
        if retry_of:
            old = next((k for k in s["prerequisites"] if k["id"] == retry_of), None)
            if (
                not old
                or old["method"] != method
                or old["hypothesis"] != s["active_hypothesis"]
                or old["status"] != "unresolved"
            ):
                raise ValueError(
                    "Retry only an unresolved measurement on the same hypothesis and method."
                )
            condition, minimum, maximum = (
                old["condition"],
                old["minimum"],
                old["maximum"],
            )
            readout = Readout(**old.get("readout", {}))
        if (
            not condition.strip()
            or not command.strip()
            or not np.isfinite([minimum, maximum]).all()
            or minimum > maximum
        ):
            raise ValueError(
                "Supply a command, scientific condition and finite ordered bounds."
            )
        plan = readout or Readout()
        if plan.check == "local_error" and not plan.step:
            raise ValueError("Declare the local positive step before running.")
        if plan.site and plan.site not in s["grounding"]["model"]["sites"]:
            raise ValueError(
                "Use an observed site. Extend the fit trace with observe_site first."
            )
        protocol = {
            "id": f"K{len(s['prerequisites']) + 1}",
            "hypothesis": s["active_hypothesis"],
            "method": method,
            "condition": condition,
            "command": scrub(command),
            "minimum": minimum,
            "maximum": maximum,
            "status": "unresolved",
            "retry_of": retry_of,
            "readout": plan.model_dump(),
        }
        path = agent.base / protocol["id"]
        save_json(path / "protocol.json", protocol)
        execute_probe(agent, keep, path, command, plan.use_npz)
        k = assess_premise(path)
        save_json(path / "audit.json", k)
        s["prerequisites"].append(k)
        return k

    return prerequisite


def observation_tool(agent, keep):
    from .cycle import failed_probe
    from .hub_observe import assess_site, observation_command

    @tool
    def observe_site(
        site: str,
        question: str,
        unit: str,
        axes: list[str],
        preprocessing: str,
        setup: str,
        reduction: Reduction = "mean",
        observation_type: Literal["array", "torch"] = "array",
        call: int = 1,
        slot: int = 0,
        paired_to: str = "",
    ):
        """Add a fit-only O observation after grounding. Supply Python setup defining keys (unique /data/fit.npz row indices) and values (array with rows first) for a grounded site. For torch define keys, model.eval(), args tuple, optional kwargs. Supply actual get_submodule path, one-based call and zero-based tensor output slot. Trace verifies returned data path and compares original, instrumented and identity-replaced outputs. paired_to=O ID requires the same rows in the same order and preprocessing. Use only for local diagnosis, never as causal proof."""
        state = agent.s
        card = state["grounding"]
        sites = card["model"]["sites"]
        if observation_type == "array" and site not in sites:
            raise ValueError(
                "Measure an existing grounded array site. Only actual Torch calls add module paths."
            )
        if observation_type == "torch" and state.get("study_results"):
            raise ValueError(
                "Frozen input projects cannot infer original internal sites. Observe an accessible array."
            )
        if (
            call < 1
            or slot < 0
            or not axes
            or not all(
                x.strip() for x in [site, question, unit, preprocessing, setup, *axes]
            )
        ):
            raise ValueError(
                "Specify a site, question, axes, unit, preprocessing, setup and valid call/slot."
            )
        observations = card["observations"]
        plan = {
            "site": site,
            "question": question,
            "unit": unit,
            "axes": axes,
            "preprocessing": preprocessing,
            "card_version": card.get("version"),
            "observation_type": observation_type,
            "call": call,
            "slot": slot,
            "reduction": reduction,
            "paired_to": paired_to,
        }
        if paired_to:
            partner = next((o for o in observations if o["id"] == paired_to), None)
            if (
                not partner
                or not partner.get("artifact")
                or partner.get("card_version") != plan["card_version"]
            ):
                raise ValueError(
                    "Use a previous observe_site ID on the same card with saved row keys."
                )
            plan["paired_artifact"] = partner["artifact"]
        probes = state.setdefault("site_probes", [])
        path = agent.base / "observations" / f"probe-{len(probes) + 1}"
        save_json(path / "protocol.json", dict(**plan, setup=scrub(setup)))
        result = execute_probe(agent, keep, path, observation_command(plan, setup))
        audit = dict(**plan, command=result["command_id"], device=result.get("device"))
        try:
            if failed_probe(result):
                raise ValueError("Fit observation failed. " + result["output"][-300:])
            baseline = state.get("project", {}).get("pretrained", {}).get("baseline")
            if (
                observation_type == "torch"
                and baseline
                and result.get("loaded_parameters", 0) < baseline["parameters"]
            ):
                raise ValueError(
                    "Load the complete original checkpoint in the trace command."
                )
            audit.update(assess_site(agent.base, path))
        except (ValueError, OSError, OverflowError, np.linalg.LinAlgError) as exc:
            audit.update(status="unresolved", error=str(exc))
        else:
            audit.update(
                id=f"O{len(observations) + 1}",
                title=question,
                status="observed",
                finding=f"Fit {site}: {reduction} = {audit['value']:.8g} {unit}",
                sites=[site],
                source=scrub(setup)[:260],
                output=result["output"][-1000:],
            )
            # Task cards stay as grounded. Only the working view grows new observations.
            model = dict(card["model"], sites=list(dict.fromkeys([*sites, site])))
            state["grounding"] = dict(
                card, model=model, observations=[*observations, audit]
            )
        save_json(path / "audit.json", audit)
        probes.append(audit)
        return audit

    return observe_site
