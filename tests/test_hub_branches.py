"""Exercise post-audit decisions. Independent numeric scoring is tested separately."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from autorerep.openlab import cycle
from autorerep.openlab import decision_hub as hub


@pytest.fixture
def agent(monkeypatch):
    s = {
        "grounding": {
            "version": 1,
            "observations": [{"id": "O1", "sites": ["layer"], "command": 1}],
            "model": {"sites": ["layer"]},
        },
        "commands": [
            {"returncode": 0, "output": "observed", "executed_files": ["model.py"]}
        ],
        "project": {"metric": "top1", "holdout_used": False},
        "study_results": {"trials": [], "higher": True, "status": "exploring"},
        "hypotheses": [
            {"id": "H1", "site": "layer", "observations": ["O1"], "status": "active"},
            {"id": "H2", "site": "layer", "observations": ["O1"], "status": "open"},
        ],
        "active_hypothesis": "H1",
        "evidence": [],
        "route": [],
        "routes": [],
        "prerequisites": [],
        "validated": [],
        "rounds": 4,
        "stage": "Evidence Hub",
        "status": "running",
    }
    hub.start(s)

    def assess(agent, trial, final=False):
        return agent.receipt.copy()

    def contrast(agent, trial, ref):
        assert ref != trial["id"]
        return {"validity": "U", "direction": None, "reason": "same panel"}

    monkeypatch.setattr(hub.hub_measure, "assess", assess)
    monkeypatch.setattr(hub.hub_measure, "contrast", contrast)
    return SimpleNamespace(s=s)


def measure(a, sign, validity="V", expected="better", stable=True, final=False):
    s = a.s
    b = s["study_results"]
    if final:
        trial = next(t for t in b["trials"] if t["id"] == b["selected"])
    else:
        design = hub.plan(
            s,
            ["U/M"],
            "operator",
            "rival",
            "failure",
            "specialist",
            expected,
            "No functional panel.",
        )
        trial = {
            "id": f"D{len(b['trials']) + 1}",
            "forecast": "fit forecast",
            "analysis": "interpreted",
            **design,
        }
        trial["protocol"] = hub.seal(s, trial)
        b["trials"].append(trial)
    a.receipt = {
        "validity": validity,
        "direction": sign,
        "reason": "measured",
        "guard_ok": True,
        "stable": stable,
        "scope": "target" if final else "cross_fit",
        "n": 30,
        "n_groups": 30,
    }
    return hub.audit_trial(a, trial, final=final)


@pytest.mark.parametrize(
    "validity,sign,verdict,action,status",
    [
        ("V", 1, "support", "expand", "provisional"),
        ("V", -1, "delimit", "narrow", "limited"),
        ("V", 0, "inconclusive", "discriminate", "inconclusive"),
        ("U", None, "unresolved", "check", "unresolved"),
        ("X", None, "invalid", "repair", "unresolved"),
    ],
)
def test_fit_evidence_can_never_unlock_formal_intervention(
    agent, validity, sign, verdict, action, status
):
    s = agent.s
    row = measure(agent, sign, validity)
    assert (row["direction"], row["action"]) == (sign, action)
    assert s["evidence"][0]["verdict"] == verdict
    assert s["hypotheses"][0]["status"] == status
    assert row["level"] == ("D" if validity == "V" else None)
    assert not row["gate"] and not s["validated"] and "freeze" not in row["allowed"]
    if action in ("narrow", "discriminate"):
        assert "continue" not in row["allowed"]
    assert hub.audit_trial(agent, s["study_results"]["trials"][0]) == row
    assert len(s["evidence"]) == len(s["hub"]["decisions"]) == 1


def test_instability_is_visible_but_cannot_raise_the_evidence_level(agent):
    row = measure(agent, 1, stable=False)
    assert row["audit"]["direction"] == 1
    assert (row["validity"], row["direction"], row["level"]) == ("U", None, None)
    assert row["action"] == "check"


def test_revision_attaches_observation_parent_measurement_and_decision(agent):
    s = agent.s
    prior = measure(agent, -1)
    tool = hub.decision_tool(s)
    tool.invoke({"choice": "revise", "rationale": "Narrow the failure to a subgroup."})
    assert (
        s["stage"] == "Exploration"
        and hub.context(s)["branch_under_revision"] == prior["id"]
    )
    hypothesis = cycle._discovery_tools(agent, [])[1]
    child = {
        "claim": "narrow effect",
        "estimand": "margin",
        "site": "layer",
        "prediction": "positive",
        "falsifier": "negative",
        "observations": ["O1"],
    }
    hypothesis.invoke({"hypotheses": [child], "parents": [], "choose_index": 0})
    new = s["hypotheses"][-1]
    assert set(new["parents"]) == {"H1", "D1", "E1"}
    assert new["observations"] == ["O1"] and prior["next_hypothesis"] == "H3"
    assert "revising" not in s["hub"] and s["stage"] == "Method Router"
    row = measure(agent, 1)
    assert row["hypothesis"] == "H3"
    assert s["study_results"]["trials"][1]["parents"] == ["H3", "J1"]
    assert s["hypotheses"][0]["status"] == "limited"
    assert hub.context(s)["history"][0]["next_hypothesis"] == "H3"


def test_invalid_switch_or_repeated_decision_does_not_change_scientific_record(agent):
    s = agent.s
    row = measure(agent, -1)
    before = deepcopy(s)
    for action, target in (
        ("switch", "H1"),
        ("switch", "H404"),
        ("continue", ""),
        ("freeze", ""),
    ):
        with pytest.raises(ValueError):
            hub.choose(s, action, "invalid", target)
        assert s == before
    hub.choose(s, "switch", "Separate rivals.", "H2")
    assert s["active_hypothesis"] == row["next_hypothesis"] == "H2"
    with pytest.raises(ValueError):
        hub.choose(s, "switch", "replay", "H1")
    measure(agent, 1)
    assert s["hypotheses"][0]["status"] == "limited"
    assert s["hypotheses"][1]["status"] == "provisional"


@pytest.mark.parametrize("validity,action", [("X", "repair"), ("U", "check")])
def test_conflict_does_not_hide_invalid_or_imprecise_later_test(
    agent, validity, action
):
    s = agent.s
    measure(agent, 1)
    hub.choose(s, "continue", "Re-estimate in another direction.")
    second = measure(agent, -1)
    assert (
        second["action"] == "discriminate"
        and second["controls"][0]["reference"] == "D1"
    )
    assert second["controls"][0]["formal_control"] is False
    hub.choose(s, "confirm", "Test independent assumptions.")
    third = measure(agent, None, validity)
    assert s["study_results"]["trials"][-1]["role"] == "confirmation"
    assert s["hypotheses"][0]["status"] == "unresolved"
    assert third["action"] == action
    assert not any(r["gate"] for r in s["hub"]["decisions"])


def test_expected_damage_of_control_is_not_evidence_against_specialist(agent):
    s = agent.s
    measure(agent, 1)
    hub.choose(s, "control", "Disrupt the measured relation.")
    second = measure(agent, -1, expected="worse")
    assert second["auxiliary"] and second["audit"]["prediction_match"]
    assert second["role"] == "control" and second["direction"] == -1
    assert second["action"] == "discriminate" and not second["gate"]
    assert s["hypotheses"][0]["status"] == "provisional"


def test_invalid_only_budget_exhaustion_closes_without_exposing_target(agent):
    s = agent.s
    s["rounds"] = 1
    row = measure(agent, None, "X")
    assert row["allowed"] == ["close"]
    hub.choose(s, "close", "No admissible comparison remains.")
    assert s["status"] == "completed" and s["hub"]["status"] == "closed"
    assert not s["project"]["holdout_used"] and not s["validated"]


def test_confirmation_binds_its_own_source_and_preserves_the_frozen_design(
    agent, monkeypatch
):
    s = agent.s
    measure(agent, 1)
    hub.choose(s, "confirm", "Test another assumption.")
    bundle = {"id": "R1", "eligible": True, "units": ["U/M", "U/B", "U/C"]}
    monkeypatch.setattr(hub.hub_routing, "snapshot", lambda _: deepcopy(bundle))
    args = ("operator", "rival", "failure", "specialist", "better", "")
    with pytest.raises(ValueError, match="confirmation source"):
        hub.plan(s, ["U/M"], *args)
    plan = hub.plan(s, ["U/C"], *args)
    trial = {**plan, "id": "D2", "forecast": "forecast A"}
    protocol = hub.seal(s, trial)
    trial["units"].append("U/M")
    trial["forecast"] = "forecast B"
    assert protocol["unit_keys"] == ["U/C"]
    assert protocol["forecast"] == "forecast A"
    assert protocol["role"] == "confirmation" and protocol["route"] == "R1"


def test_target_refutation_revises_status_without_reopening_design(agent):
    s = agent.s
    s["rounds"] = 1
    measure(agent, 1)
    b = s["study_results"]
    hub.choose(s, "freeze", "Freeze the only measured candidate.")
    b.update(selected="D1", forecast="test forecast")
    b["target_protocol"] = hub.seal(s, b["trials"][0], True)
    assert b["target_protocol"]["forecast"] == "test forecast"
    row = measure(agent, -1, final=True)
    assert row["allowed"] == [] and row["choice"] == "close"
    assert s["hub"]["status"] == "reported" and not s["validated"]
    assert s["hypotheses"][0]["status"] == "limited"
    assert row["direction"] == -1 and row["level"] == "D"


def test_real_site_trace_and_admitted_evidence_required_to_promote_formal_panel(agent):
    s = agent.s
    s.update(intent="intervene", panels=1)
    evidence = {
        "id": "P1",
        "kind": "hypothesis",
        "hypothesis": "H1",
        "site": "layer",
        "summary": "measured",
        "gate": True,
        "validity": "V",
        "direction": 1,
        "level": "F",
    }
    s["evidence"].append(evidence)
    hub.panel(s, evidence)
    assert not s["hub"]["decisions"][0]["gate"]
    second = {
        **evidence,
        "id": "P2",
        "telemetry": [{"stage": "diagnosis", "executed_files": ["model.py"]}],
    }
    s["evidence"].append(second)
    hub.panel(s, second)
    assert (
        s["hub"]["decisions"][1]["gate"]
        and "validate" in s["hub"]["decisions"][1]["allowed"]
    )
    independent = {
        **second,
        "id": "T1",
        "kind": "intervention",
        "direction_id": "D1",
        "level": "A",
    }
    s["validated"].append("D1")
    hub.panel(s, {**independent, "id": "T0", "direction": -1})
    assert s["hub"]["status"] != "validated"
    hub.panel(s, independent)
    assert s["hub"]["status"] == "validated"
