"""Replay the scientist's choice of signed dose, preserving all other definitions."""

import ast
import math
from copy import deepcopy

from ..local import read_json
from . import repoexec
from .direction_validation import _equations


def scale_source(code, dose):
    tree = ast.parse(code)
    (fn,) = [
        v
        for v in tree.body
        if isinstance(v, ast.FunctionDef) and v.name == "displacement"
    ]
    if (
        not isinstance(fn.body[-1], ast.Return)
        or sum(isinstance(n, ast.Return) for n in ast.walk(fn)) != 1
    ):
        raise ValueError(
            "Only a single final displacement expression can be rescaled mechanically. Register the piecewise program yourself."
        )
    output = fn.body[-1]
    output.value = ast.BinOp(
        left=output.value, op=ast.Mult(), right=ast.Constant(value=dose)
    )
    return ast.unparse(tree) + "\n"


def transform(code, law, dose):
    if not math.isfinite(dose) or dose == 0:
        raise ValueError("Use a finite nonzero signed dose.")
    updated = deepcopy(law)
    if updated.get("direction") not in ("increase", "decrease"):
        raise ValueError("A control has no oriented formula.")
    if dose == 1:
        return code, updated
    code = scale_source(code, dose)
    if dose < 0:
        updated["direction"] = (
            "decrease" if law["direction"] == "increase" else "increase"
        )
    if abs(dose) != 1:
        steps = law["step"]
        rows, expr = _equations([steps] if isinstance(steps, str) else steps)
        try:
            coefficient = float(expr)
        except ValueError:
            coefficient = None
        if not rows and coefficient is not None and law.get("step_rule") == "constant":
            value = coefficient * abs(dose)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Rescaled step must be finite and positive.")
            updated["step"] = repr(value)
        else:
            updated["step"] = [*rows, f"({expr})*{abs(dose)!r}"]
    return code, updated


def arguments(
    agent,
    source,
    dose,
    reason,
    expectation,
    rival,
    min_fixes,
    max_harms,
    min_specificity,
):
    b = agent.s["benchmark"]
    q = b["inquiry"]
    folder = agent.base / "fit_inquiry"
    choices = [*q.get("training_probes", []), *q["trials"]]
    old = next((r for r in choices if r["id"] == source), None)
    if not old or old["full_training"]["mismatch"] or not reason.strip():
        raise ValueError(
            "Choose a T/D with an aligned full-training reference and explain why the sign or step should change."
        )
    if source.startswith("D") and not any(
        c["id"] == source and c["status"] == "passed"
        for c in q["math_review"]["checks"]
    ):
        raise ValueError(
            "Repair the original equation before using its signed transform."
        )
    original = read_json(folder / source / "prediction.json")
    if (
        original["site"] != q["profile"]["site"]
        or original["cards"] != b["design"]["cards"]
    ):
        raise ValueError("Replay requires the same site and research units.")
    op = original["operator"]
    pred = op["prediction"]
    program, new_law = transform(
        repoexec.read(folder / source, "candidate.py"), pred["law"], dose
    )
    params = deepcopy(pred.get("constraints", {}))
    if "activity_rule" in params:
        # Constraints are serialized in parsed form, the tool accepts the grammar.
        params["activity_rule"] = " ".join(map(str, params["activity_rule"]))
    for key in ("active_band", "shift_band", "max_switch_rank"):
        if key in pred:
            params[key] = pred[key]
    for key in ("active_scale", "shift_band"):
        if params.get(key):
            params[key] = [v * abs(dose) for v in params[key]]
    formal = original["formal"]
    # Supplied by the researcher; no pass or choice is inferred from a dose curve.
    spec = dict(
        title=f"{source} × {dose:+g} · {original['title']}",
        equation=f"$d_{{new}} = ({dose!r}) d_{{{source}}}$ where the source equation is {op['equation']}",
        assumptions=f"{reason} Source domain and limitations: {op['assumptions']}",
        expectation=expectation,
        rival=rival,
        transfers=[op["unit_links"][key] for key in original["cards"]],
        card_steps=formal["bindings"],
        innovations=formal["proposed_contributions"],
        min_fixes=min_fixes,
        max_harms=max_harms,
        min_specificity=min_specificity,
        law=new_law,
        witness_fit=pred["reference_fit"],
        **params,
    )
    if lead := next(
        (
            t
            for t in q["math_review"]["leads"]
            if t["source"] == source and t["dose"] == dose and t["status"] == "pending"
        ),
        None,
    ):
        spec["answers_lead"] = lead["id"]
    return program, spec


def contrasts(q):
    """Identify the single coefficient change a failed trial meant to test.

    A difference in the support fit is not silently called a dosage change.
    The new experiment explicitly fixes the support to the validated source.
    """
    state = q.get("math_review") or {}
    checks = state.get("checks", [])
    if len(checks) < 2 or not checks[-1].get("mismatches"):
        return []
    if len(checks) != len(q.get("trials", [])) or any(
        check["id"] != row["id"] for check, row in zip(checks, q["trials"])
    ):
        return []
    target = q["trials"][-1]

    def scalar(row):
        law = deepcopy(row["operator"]["prediction"]["law"])
        sign = {"increase": 1, "decrease": -1}[law.pop("direction")]
        steps = law.pop("step")
        step = float(steps[0] if isinstance(steps, list) and len(steps) == 1 else steps)
        if step <= 0:
            raise ValueError
        gain = step * sign
        if not gain or not math.isfinite(gain) or law["step_rule"] != "constant":
            raise ValueError
        return law, gain

    items = []
    for r, c in zip(q["trials"][:-1], checks[:-1], strict=True):
        if (
            c["status"] != "passed"
            or r["site"] != target["site"]
            or r["cards"] != target["cards"]
        ):
            continue
        try:
            a, old = scalar(r)
            b, new = scalar(target)
        except (KeyError, ValueError, TypeError):
            continue
        if a == b and old != new and math.isfinite(new / old) and new / old != 0:
            items.append(
                {
                    "source": r["id"],
                    "dose": new / old,
                    "tested_coefficient": old,
                    "intended_coefficient": new,
                    "unsupported_trial": target["id"],
                }
            )
    return items
