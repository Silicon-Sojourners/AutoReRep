"""Evidence first. The researcher chooses the question; only recorded tests can raise a claim."""

from copy import deepcopy
from typing import Literal

from langchain.tools import tool

from . import cycle, hub_measure, hub_routing


def start(s):
    s["hub"] = {"status": "exploring", "decisions": []}


def policy(validity, direction, gate=False):
    if validity == "X":
        return "repair"
    if validity != "V":
        return "check"
    if direction == -1:
        return "narrow"
    if direction == 0:
        return "discriminate"
    return "validate" if gate else "expand"


def record(s, evidence, *, trial, audit, parents, gate=False, controls=()):
    """One numbered decision per receipt, also used by the formal panel path."""
    hub = s["hub"]
    rows = hub["decisions"]
    for row in rows:
        if row["evidence"] == evidence["id"]:
            return row
    validity, direction, level = (
        evidence.get(k) for k in ("validity", "direction", "level")
    )
    if validity != "V":
        direction = level = None
    action = policy(validity, direction, gate)
    row = {
        "id": f"J{len(rows) + 1}",
        "trial": trial,
        "evidence": evidence["id"],
        "hypothesis": evidence["hypothesis"],
        "parents": list(dict.fromkeys(parents)),
        "validity": validity,
        "direction": direction,
        "level": level,
        "action": action,
        "reason": evidence["summary"],
        "gate": gate,
        "allowed": [],
        "audit": audit,
        "controls": list(controls),
    }
    rows.append(row)
    return row


def panel(s, evidence):
    """Existing P/E/T assays remain the authority for functional / actionable evidence."""
    if "hub" not in s:
        return
    gate = evidence["kind"] == "hypothesis" and cycle.can_intervene(s, evidence)
    row = record(
        s,
        evidence,
        trial=evidence.get("direction_id", evidence["id"]),
        parents=evidence.get("parents", [evidence["hypothesis"]]),
        audit={
            k: evidence[k]
            for k in ("n", "n_groups", "checks", "stage")
            if k in evidence
        },
        gate=gate,
    )
    if (
        evidence.get("validity") == "V"
        and evidence.get("direction") == 1
        and evidence.get("level") == "A"
        and evidence.get("direction_id") in s["validated"]
    ):
        s["hub"]["status"] = "validated"
        row.update(action="validate", choice="freeze")
    else:
        options = cycle.intervention_options(s) if gate else []
        available = any(o["evidence_id"] == evidence["id"] for o in options)
        row["allowed"] = ["revise", "switch", "close"] + (
            ["validate"] if available else []
        )


def follow(s, choice, rationale, next_hypothesis=None, *, parent=None, selected=None):
    """Record the actual transition from an audited finding, never a proposed plan."""
    hub = s.get("hub")
    if not hub or s.get("study_results"):
        return
    if choice == "close" and hub["status"] not in ("validated", "reported"):
        hub.update(status="closed", reason=rationale)
    if not hub["decisions"]:
        return
    row = next(
        (
            j
            for j in reversed(hub["decisions"])
            if parent is None or j["evidence"] == parent
        ),
        None,
    )
    if not row:
        return
    action = dict(choice=choice, rationale=rationale)
    if next_hypothesis:
        action["next_hypothesis"] = next_hypothesis
    if selected:
        action["selected"] = selected
    if "choice" not in row:
        row.update(action)
    elif parent:
        row.setdefault("revisits", []).append(
            {**action, "after": hub["decisions"][-1]["id"]}
        )


def benchmark(s, reading, *, final=False):
    """Preserve the original split. Diagnostics and benchmark scores never authorize F/A."""
    hub = s.get("hub")
    branch = reading.get("hypothesis") or s.get("active_hypothesis")
    if not hub or not branch:
        return
    key = "F1" if final else reading["id"]
    defect = any(
        (reading.get(k) or {}).get("mismatch")
        for k in ("direction_check", "full_training")
    )
    audit = {
        k: reading[k]
        for k in (
            "observed",
            "supported",
            "threshold",
            "delta",
            "low",
            "high",
            "n",
            "groups",
            "improved",
            "harmed",
        )
        if k in reading
    }
    audit["scope"] = "target" if final else "training"
    validity, direction = ("X" if defect else "U"), None
    seeds = (s.get("benchmark") or {}).get("seed_review") if final else None
    if seeds:
        rep = seeds["replication"]
        audit = dict(
            scope="replication",
            groups=reading.get("groups"),
            n=reading.get("n"),
            delta=rep["mean"],
            low=rep["low"],
            high=rep["high"],
            replication=rep,
        )
    if (
        final
        and not defect
        and (audit.get("groups") or 0) >= 10
        and audit.get("low") is not None
        and audit.get("high") is not None
    ):
        if (
            audit["low"] > 0
            and audit["delta"] > 0
            and (not seeds or rep["all_supported"])
        ):
            validity, direction = "V", 1
        elif (
            audit["high"] < 0
            and audit["delta"] < 0
            and (not seeds or (rep["n"] > 0 and rep["positive"] == 0))
        ):
            validity, direction = "V", -1
    text = (
        "Original test score only. Check guards and seed replication separately."
        if final
        else "The measured operation disagrees with its specification. Repair before selection."
        if defect
        else "Training diagnostic. Inspect the forecast, control and seed evidence before selection."
    )
    if seeds:
        text = "Held-out seeds only. Intervals use shared test groups. Inspect seed disagreement before interpreting the mean."
    item = dict(
        id=key,
        hypothesis=branch,
        summary=text,
        validity=validity,
        direction=direction,
        level="D" if validity == "V" else None,
    )
    row = record(s, item, trial=key, audit=audit, parents=[branch, key])
    if final:
        row.update(choice="close", rationale=text)
        hub.update(status="reported", reason=text)
    else:
        row["allowed"] = ["revise", "continue", "control"] + (
            [] if defect else ["freeze"]
        )
    return row


def plan(s, indices, derivation, rival, falsifier, role, expected, limitation):
    """Bind an operational prediction to one task, one hypothesis and read sources."""
    if not all(v.strip() for v in (derivation, rival, falsifier)):
        raise ValueError("Specify the operator, rival and an observable refutation.")
    bundle = hub_routing.snapshot(s)
    h = cycle.hypothesis(s, s["active_hypothesis"])
    hub = s["hub"]
    last = hub["decisions"][-1] if hub["decisions"] else {}
    if last.get("choice") in ("control", "confirm"):
        role = "control" if last["choice"] == "control" else "confirmation"
    if (
        role == "confirmation"
        and bundle["eligible"]
        and bundle["units"][2] not in indices
    ):
        raise ValueError("Cite the confirmation source of the active route.")
    if (
        role == "specialist"
        and bundle["eligible"]
        and bundle["units"][0] not in indices
    ):
        raise ValueError("Cite the specialist source of the active route.")
    if not bundle["eligible"]:
        bundle["limitation"] = limitation.strip() or bundle["reason"]
    return dict(
        hypothesis=h["id"],
        site=h["site"],
        task_version=s["grounding"]["version"],
        units=indices,
        derivation=derivation,
        rival=rival,
        falsifier=falsifier,
        role=role,
        expected=expected,
        bundle=bundle,
        parents=[h["id"], *([last["id"]] if last else [])],
    )


def _protocol(s, trial, identity, final):
    return {
        "id": identity,
        "stage": "target" if final else "fit",
        "task_version": trial.get("task_version"),
        "hypothesis": trial["hypothesis"],
        "source": trial["id"],
        "site": trial.get("site"),
        "role": trial.get("role"),
        "prediction": trial.get("expected"),
        "unit_keys": trial["units"],
        "metric": s["project"]["metric"],
        "higher": s["study_results"]["higher"],
        "criterion": "Paired registered score, interval and guards. Performance only.",
        "route": (trial.get("bundle") or {}).get("id"),
        "forecast": s["study_results"].get("forecast") if final else trial["forecast"],
    }


def seal(s, trial, final=False):
    """Freeze before inference. Unsupported mechanisms never receive an intervention gate."""
    key = "I1" if final else trial["id"]
    if not final and trial.get("bundle", {}).get("eligible"):
        current = hub_routing.snapshot(s)
        if not current["eligible"] or trial["bundle"]["id"] != current["id"]:
            trial["bundle"] = {
                **trial["bundle"],
                "eligible": False,
                "limitation": "Route changed or lost a premise before measurement.",
            }
    return deepcopy(_protocol(s, trial, key, final))


def audit_trial(agent, trial, *, final=False):
    s = agent.s
    b, hub = s["study_results"], s["hub"]
    key = "I1" if final else trial["id"]
    if existing := next((r for r in hub["decisions"] if r["trial"] == key), None):
        return existing
    h = cycle.hypothesis(s, trial["hypothesis"])
    result = hub_measure.assess(agent, trial, final=final)
    # A common-fit comparison can test a rival, but cannot provide independent confirmation.
    controls = []
    if not final:
        previous = [t for t in b["trials"] if t["id"] != key]
        for old in previous:
            if old["hypothesis"] == h["id"] or old is previous[-1]:
                comparison = hub_measure.contrast(agent, trial, old["id"])
                controls.append(
                    {
                        **comparison,
                        "reference": old["id"],
                        "comparison_scope": "paired_fit_only",
                        "formal_control": False,
                        "role": old.get("role", "exploration"),
                    }
                )
    validity = result["validity"]
    sign = result["direction"] if validity == "V" else None
    expected = trial.get("expected", "better")
    predicted = {"better": 1, "worse": -1, "unchanged": 0}[expected]
    # A negative control may do exactly what was forecast without improving the task.
    direction = sign
    result["prediction_match"] = None if sign is None else sign == predicted
    auxiliary = trial.get("role") in ("control", "confirmation") or predicted != 1
    if sign and not result.get("stable"):
        validity, direction = "U", None
    scope = "Target" if final else "Fit-only"
    reason = f"{scope} comparison against the original. {result['reason']}"
    if result["prediction_match"] is False:
        reason += " The predeclared direction was not observed."
    if auxiliary:
        reason += " Auxiliary comparison. This does not confirm the mechanism."
    item = {
        "id": "I1" if final else f"E{len(hub['decisions']) + 1}",
        "kind": "performance",
        "hypothesis": h["id"],
        "direction_id": trial["id"],
        "parents": [h["id"], trial["id"]],
        "site": h["site"],
        "stage": "target" if final else "fit",
        "summary": reason,
        "validity": validity,
        "direction": direction,
        "level": "D" if validity == "V" else None,
        "gate": False,
        "reviewed": True,
        "n": result.get("n"),
        "n_groups": result.get("n_groups"),
        "verdict": {1: "support", -1: "delimit", 0: "inconclusive"}.get(
            direction, "invalid" if validity == "X" else "unresolved"
        ),
    }
    s["evidence"].append(item)
    row = record(
        s,
        item,
        trial=key,
        audit=result,
        parents=[*item["parents"], item["id"]],
        controls=controls,
    )
    row["role"] = trial.get("role", "exploration")
    row["auxiliary"] = auxiliary
    if auxiliary and validity == "V":
        row["action"] = "discriminate"
    if final:
        item["reviewed"] = False
        h["target_direction"] = direction
        if not auxiliary:
            h["status"] = {1: "provisional", -1: "limited", 0: "inconclusive"}.get(
                direction, "unresolved"
            )
        hub.update(
            status="reported",
            reason="The original target was scored once. No independent functional panel was established for this operator.",
        )
        row.update(choice="close", rationale=hub["reason"])
        return row
    # Keep conflicts and imprecision; never rewrite the scientific statement in place.
    history = [
        j
        for j in hub["decisions"]
        if j["hypothesis"] == h["id"] and not j.get("auxiliary")
    ]
    signs = {j["direction"] for j in history if j["direction"] is not None}
    if {1, -1} <= signs:
        h["status"] = "unresolved"
        if validity == "V":
            row.update(
                action="discriminate",
                reason=reason + " Conflicting observations. Separate the mechanisms.",
            )
    elif -1 in signs:
        h["status"] = "limited"
    elif 1 in signs:
        h["status"] = "provisional"
    else:
        h["status"] = "inconclusive" if 0 in signs else "unresolved"
    remaining = s["rounds"] - len(b["trials"])
    if remaining > 0:
        row["allowed"] = ["revise", "control", "confirm"]
        if any(other["id"] != h["id"] for other in s["hypotheses"]):
            row["allowed"].append("switch")
        if row["action"] not in ("narrow", "discriminate"):
            row["allowed"].append("continue")
    if len(b["trials"]) >= min(2, s["rounds"]) and any(
        j["validity"] != "X" for j in hub["decisions"]
    ):
        row["allowed"].append("freeze")
    row["allowed"].append("close")
    hub.update(pending=row["id"], status="deciding")
    return row


def scorecard(s):
    """Use the independent replay, never scores transcribed by the investigator."""
    study = s.get("study_results") or {}
    audits = {
        j["trial"]: j
        for j in s.get("hub", {}).get("decisions", [])
        if not j.get("reopened_from")
    }
    choices = []
    for t in study.get("trials", []):
        j = audits.get(t["id"], {})
        a = j.get("audit", {})
        if j.get("validity") == "X" or a.get("candidate") is None:
            continue
        choices.append(
            dict(
                id=t["id"],
                decision=j["id"],
                hypothesis=t["hypothesis"],
                role=t.get("role"),
                **{
                    k: a.get(k)
                    for k in (
                        "scope",
                        "n",
                        "baseline",
                        "candidate",
                        "guard_ok",
                        "interval",
                    )
                },
            )
        )
    return sorted(
        choices, key=lambda x: x["candidate"], reverse=study.get("higher", True)
    )


def choose(s, choice, rationale, target=""):
    hub, b = s["hub"], s["study_results"]
    row = hub["decisions"][-1]
    if (
        row["id"] != hub.get("pending")
        or choice not in row["allowed"]
        or not rationale.strip()
    ):
        raise ValueError(f"Explain one available transition: {row['allowed']}.")
    hid = row["hypothesis"]
    if choice == "switch" and (target == hid or not cycle.hypothesis(s, target)):
        raise ValueError(
            "Select a different existing H ID or propose a revised explanation."
        )
    if s.get("kernel_version") == 2:
        row["measured_choices"] = scorecard(s)
    row.update(choice=choice, rationale=rationale)
    hub.pop("pending")
    hub.update(status="exploring")
    if choice == "close":
        hub.update(status="closed", reason=rationale)
        b.update(status="closed")
        s.update(status="completed", conclusion=rationale, summary=rationale)
        return "Branch closed without opening the target."
    if choice == "freeze":
        hub.update(status="frozen")
        return "Selected for independent performance measurement."
    b.pop("design", None)
    s["current"] = row["id"]
    if choice == "revise":
        s["revisiting"] = row["trial"]
        hub["revising"] = row["id"]
        return cycle.switch(s, "Exploration")
    if choice == "switch":
        hid = target
    s["current"] = s["active_hypothesis"] = row["next_hypothesis"] = hid
    return cycle.switch(s, "Method Router")


def decision_tool(s):
    if s.get("kernel_version") == 2:

        @tool
        def hub_decision(
            choice: Literal[
                "switch", "revise", "control", "confirm", "continue", "close"
            ],
            rationale: str,
            target: str = "",
            forgo_target: bool = False,
            observed_leader: str = "",
        ):
            """Choose the next experiment. For final scoring call freeze_selection directly. close explicitly forgoes an unused target with no selection. If freeze is available, set forgo_target=true and identify the observed_leader D ID by the audited primary score in measured_choices. This is a factual check, not a requirement to select the leader. switch uses target H. Justify from measured outcomes."""
            row = s["hub"]["decisions"][-1]
            if choice == "close" and "freeze" in row["allowed"]:
                card = scorecard(s)
                leaders = [
                    v["id"] for v in card if v["candidate"] == card[0]["candidate"]
                ]
                if (
                    not forgo_target
                    or target
                    or (leaders and observed_leader not in leaders)
                ):
                    raise ValueError(
                        f"Unused target. Host paired fit readings in primary order: {card}. Reconcile the actual D identifiers. For target scoring use freeze_selection. To abstain supply observed_leader, forgo_target=true and no target. No choice has been committed."
                    )
            return choose(s, choice, rationale, target)

        return hub_decision

    @tool
    def hub_decision(
        choice: Literal["switch", "revise", "control", "confirm", "continue", "close"],
        rationale: str,
        target: str = "",
    ):
        """Choose the next decision-changing test, not the algorithm. switch: target another existing H ID.
        revise: replace or split the explanation next with hypothesize. control: nuisance or ablation.
        confirm: distinct mechanism under different assumptions. continue: refine the same question.
        close: abstain without target access if no test is worthwhile. For final scoring call
        freeze_selection instead. Give your evidence, rival prediction and stopping rationale."""
        return choose(s, choice, rationale, target)

    return hub_decision


def context(s):
    hub = s["hub"]
    return {
        "status": hub["status"],
        "current_decision": hub["decisions"][-1] if hub["decisions"] else None,
        "history": [
            {
                k: j.get(k)
                for k in (
                    "id",
                    "trial",
                    "hypothesis",
                    "action",
                    "choice",
                    "next_hypothesis",
                    "rationale",
                )
            }
            for j in hub["decisions"][:-1]
        ],
        "active_bundle": hub_routing.snapshot(s)
        if s.get("active_hypothesis")
        else None,
        "prerequisites": [
            {k: v for k, v in probe.items() if k != "command"}
            for probe in cycle.checked_prerequisites(s)
            if probe["hypothesis"] == s.get("active_hypothesis")
        ],
        "formal_panels": s.get("hypothesis_panels", 0),
        **(
            {"source_eligibility": hub_routing.suggestions(s)}
            if s.get("stage") == "Method Router" and s.get("cards")
            else {}
        ),
        "branch_under_revision": hub.get("revising"),
    }
