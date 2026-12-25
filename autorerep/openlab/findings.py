"""Read the paired advantage separately from the predeclared scientific decision."""

from math import isfinite


def gain_floor(effect, margin):
    """Remove subtraction noise when displaying the registered gain threshold."""
    minimum = effect - margin
    return 0.0 if abs(minimum) < 1e-12 else minimum


def panel(e):
    """Undo the shift by the design minimum, keeping the exact simultaneous interval."""
    if e.get("kind") != "hypothesis" or e.get("n_groups", 0) < 10:
        return {}
    checks = {x["name"]: x for x in e.get("checks", [])}
    controls = [c for k, c in checks.items() if k.startswith("control_")]
    broken = [c["name"] for c in controls if c["high"] < 0]
    issues = [k for k, c in checks.items() if c["low"] <= 0]
    repair = e.get("validity") == "X"
    design = {
        "status": "repair"
        if repair
        else "precision"
        if e.get("validity") == "U"
        else "ready",
        "issues": issues,
        "action": (
            "Rebuild the paired null. Move predicted changes to a directional comparison. "
            "Test exchangeability and variation on fit before using new groups."
            if broken
            else "Inspect the measurement and repeat the technical checks on fit."
            if repair
            else "Separate uncertainty about the minimum gain from baseline adequacy and null precision."
            if e.get("validity") == "U"
            else "Use the functional decision and guard metrics to choose the next experiment."
        ),
    }
    if issues == ["baseline"] and e.get("validity") == "U":
        design["action"] = (
            "Both null bounds and the gain passed. The rival did not establish its absolute "
            "performance floor. Check its implementation, calibration and uncertainty on fit. "
            "Keep the floor fixed and compare with a credible rival on new groups."
        )
    elif "increment" in issues and e.get("validity") == "U":
        design["action"] = (
            "Distinguish the gain over zero from the minimum required gain. Investigate heterogeneous "
            "effects, rival adequacy and uncertainty with fit data before committing new groups."
        )
    out = {"design": design}
    # A failed null limits attribution. A corrupt/degenerate measurement, an
    # arbitrary label-free instrument or absent scores cannot support performance.
    metric = e.get("scoring")
    means = e.get("means", {})
    c = checks.get("increment")
    if (
        not c
        or metric in (None, "measured")
        or not {"specialist", "baseline"} <= means.keys()
        or (repair and (not broken or "failed control" not in e.get("summary", "")))
    ):
        return out
    effect = means["specialist"] - means["baseline"]
    minimum = gain_floor(effect, c["margin"])
    low, high = c["low"] + minimum, c["high"] + minimum
    if not all(map(isfinite, (effect, minimum, low, high))) or low > high:
        return out
    out["performance"] = {
        "status": (
            "supported"
            if low > 0 and effect > 0
            else "negative"
            if high < 0 and effect < 0
            else "promising"
            if effect > 0
            else "uncertain"
        ),
        "metric": metric,
        "effect": effect,
        "minimum": minimum,
        "low": low,
        "high": high,
    }
    return out


def aggregate(evidence, target="untested"):
    """An inventory of signals, not a pooled test across different estimands."""
    signals = {
        e["id"]: signal["status"]
        for e in evidence
        if (signal := panel(e).get("performance"))
    }
    positive = [k for k, v in signals.items() if v == "supported"]
    states = set(signals.values())
    status = (
        "mixed"
        if positive and "negative" in states
        else "supported"
        if positive
        else "negative"
        if "negative" in states
        else "promising"
        if "promising" in states
        else "uncertain"
        if signals
        else "unavailable"
    )
    return {"status": status, "panels": positive, "target": target}


def performance(s):
    target = (
        "supported"
        if s.get("validated")
        else "tested"
        if s["project"].get("holdout_used")
        else "untested"
    )
    return aggregate(s.get("evidence", []), target)


def update(s):
    """Persist the derived index without editing a protocol, raw outcome or verdict."""
    for e in s["evidence"]:
        e.update(panel(e))
    s["performance"] = performance(s)
    return s["performance"]


def next_question(s):
    """Bounded next actions based on remaining independent samples and evidence."""
    trials = [e for e in s["evidence"] if e.get("kind") == "hypothesis"]
    if not trials:
        return {}
    recent = trials[-1]
    left = s["hypothesis_panels"] - len(trials)
    available = s["panels"] - len(s["evaluations"])
    if s["project"].get("holdout_used"):
        step = "Report the frozen target, including guard trade-offs. Never reopen it."
    elif s["stage"] == "Method Router":
        step = (
            "You are already in Method Router. Use route_methods for this design. "
            "If the claim changed use hypothesize with H/P parents, not repeated rerouting."
        )
    elif s["stage"] == "Experiment":
        step = (
            "Implement the chosen route. If a prior panel still needs repair, address it here. "
            "Check the current program in rehearsal, then register when ready."
        )
    elif s["stage"] == "Exploration":
        step = "Record the changed assumption and link the measured parents with hypothesize."
    elif s["stage"] == "Intervention":
        step = "Run the proposed change against the original, control and reference. Inspect all guard metrics."
    elif s.get("evaluations") and available > 0 and s.get("directions"):
        step = (
            "Use the remaining E opportunity for a substantive matched alternative if it can "
            "improve the goal or address a weakness. Preserve the best frozen candidate."
        )
    elif available > 0 and any(p.get("gate") for p in trials):
        step = "Check the trace, register direction, rehearse on fit and test the intervention on E."
    elif left > 0:
        step = (
            "Act now via revisit. Revise the claim with parent IDs if the measurement tests a "
            "different mechanism. Otherwise reroute the controls. Reuse working code and observations. "
            "P is not the final target. Rehearse the changed instrument on fit."
        )
    else:
        step = (
            "Report the signals and remaining weaknesses. No reuse of a scored panel."
        )
    return dict(
        project_signal=performance(s),
        last_panel=recent["id"],
        **panel(recent),
        next_step=step,
    )
