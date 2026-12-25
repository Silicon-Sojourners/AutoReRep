"""The same experiment can suggest a gain and still need a better control."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from autorerep.local import save_json
from autorerep.openlab import (
    cycle,
    extension,
    findings,
    hypothesis,
    repoagent,
    workbench,
)
from autorerep.server import summary


def test_repair_keeps_exact_fit_arguments_only_until_success_or_reroute():
    import json

    args = {"rehearsal": True, "command": "python draft.py", "sign": "lower"}
    failed = {
        "tool": "evaluate",
        "node": "D1",
        "summary": "Retry · evaluate",
        "detail": json.dumps(args) + "\n\nWrong signal shape",
    }
    s = {"stage": "Intervention", "current": "D1", "events": [failed]}
    assert repoagent.rehearsal_retry(s)["failed_fit_arguments"] == args
    assert repoagent.rehearsal_retry(s)["host_error"] == "Wrong signal shape"
    for next_event in ("direction", "revisit", "evaluate"):
        s["events"] = [failed, {"tool": next_event, "summary": "OK"}]
        assert repoagent.rehearsal_retry(s) is None
    for changed in (
        {"node": "D2"},
        {"tool": "test_hypothesis"},
        {"detail": '{"rehearsal":false}'},
        {"detail": "unstructured"},
    ):
        s["events"] = [{**failed, **changed}]
        assert repoagent.rehearsal_retry(s) is None


def test_intervention_alignment_uses_the_rehearsed_entry_once_per_direction():
    frame = {"role": "Intervention"}
    s = {
        "stage": "Intervention",
        "current": "D1",
        "routes": [{"id": "R1"}],
        "events": [
            {
                "tool": "evaluate",
                "node": "D1",
                "summary": "Fit rehearsal · Evaluate",
                "detail": '{"command":"python /work/change.py"}\n\n{"primary_gains":{"baseline":0.04}}',
            }
        ],
    }
    assert repoagent.intervention_draft(s, frame) == "change.py"
    assert repoagent.intervention_draft(s, {**frame, "checked_direction": "D1"}) is None
    s["current"] = "D2"
    assert repoagent.intervention_draft(s, frame) is None


def test_shell_written_measurement_is_reviewed():
    calls = [
        {
            "name": "shell",
            "args": {
                "command": "cd /work && timeout 290 python -u r8_run.py | tail -16"
            },
        },
        {
            "name": "test_hypothesis",
            "args": {"command": "python3 /work/probes/model.py query"},
        },
    ]
    assert list(repoagent.executable_draft({"turns": [{"calls": calls}]})) == [
        "probes/model.py",
        "r8_run.py",
    ]


def test_observed_loss_advantage_does_not_imply_accuracy_gain(tmp_path):
    from autorerep.openlab.repoaudit import describe_probes

    e = dict(panel(validity="X"), scoring="neg_log_loss", n=10, n_groups=10)
    s = study(e)
    s["project"]["metric"] = "accuracy"
    (tmp_path / "P1").mkdir()
    y = np.array([0, 1] * 5)
    onehot = np.eye(2)[y]
    rival = onehot * 0.10 + 0.45
    sp = onehot * 0.98 + 0.01
    sp[0] = [0.49, 0.51]
    np.savez(
        tmp_path / "P1" / "raw.npz",
        truth=y,
        specialist=sp,
        baseline=rival,
        confirmation=onehot,
        control=sp,
        control_reference=sp + 1e-6,
    )
    describe_probes(tmp_path, s)
    gains = e["task_scores"]["gains"]
    pair = e["task_scores"]["control_exposure"][0]
    assert pair["exact_matches"] == {"A": "specialist"}
    assert pair["mean_abs_change"] == pytest.approx(1e-6)
    assert gains["accuracy"] == pytest.approx(-0.1) and gains["log_loss"] > 0
    assert e["validity"] == "X" and e["direction"] is None and not e["gate"]
    assert "truth" not in e["task_scores"] and "Post-hoc" in e["task_scores"]["scope"]
    assert "Post-hoc" in workbench.report(s)
    assert not (tmp_path / "private").exists()
    s["evidence"] = [dict(panel(), id="P2"), dict(panel(), id="T1")]
    describe_probes(tmp_path, s)
    assert all("task_scores" not in e for e in s["evidence"])


def test_prerequisite_recovery_changes_question_once_not_verdict():
    s = study(panel())
    s["active_hypothesis"] = "H1"
    s["events"] = [
        {
            "tool": "route_methods",
            "summary": "Retry · route_methods",
            "detail": "args\n\nK1 falsified a prerequisite of M1 on H1.",
        }
        for _ in range(3)
    ]

    def event(tool, *args):
        s["events"].append({"tool": tool, "summary": args[0]})

    a = SimpleNamespace(s=s, event=event, active={"turns": []})
    assert cycle.reconsider_premise(a)
    assert s["stage"] == "Exploration"
    assert not cycle.reconsider_premise(a)
    assert s["evidence"] == [panel()] and len(s["hypotheses"]) == 1


def panel(pid="P1", effect=0.94, minimum=0.5, lo=0.495, hi=1.41, validity="U"):
    return {
        "id": pid,
        "kind": "hypothesis",
        "hypothesis": "H1",
        "validity": validity,
        "direction": None,
        "gate": False,
        "n_groups": 140,
        "scoring": "psnr",
        "site": "head",
        "means": {"baseline": 24.0, "specialist": 24.0 + effect},
        "summary": "failed control" if validity == "X" else "precision",
        "checks": [
            {
                "name": "increment",
                "margin": effect - minimum,
                "low": lo - minimum,
                "high": hi - minimum,
            },
            {
                "name": "control_1_lower",
                "margin": 0.1,
                "low": -0.3 if validity == "X" else 0.05,
                "high": -0.03 if validity == "X" else 0.18,
            },
        ],
    }


def study(*evidence):
    return {
        "id": "test",
        "project": {
            "id": "test",
            "holdout_used": False,
            "metric": "mae",
            "dataset": "example",
        },
        "title": "A",
        "engine": "openlab",
        "model": "model",
        "status": "completed",
        "stage": "complete",
        "last_stage": "Experiment",
        "lab": {"kind": "autonomous"},
        "intent": "intervene",
        "evidence": list(evidence),
        "directions": [],
        "evaluations": [],
        "validated": [],
        "hypothesis_panels": 2,
        "panels": 2,
        "rounds": 4,
        "notes": [],
        "commands": [],
        "route": [],
        "routes": [],
        "prerequisites": [],
        "grounding": {},
        "frames": [{"role": "Experiment", "turns": []}],
        "events": [],
        "current": "H1",
        "goal": "reduce error",
        "summary": "A",
        "conclusion": "earlier finding",
        "hypotheses": [
            {
                "id": "H1",
                "status": "unresolved",
                "claim": "test",
                "site": "head",
                "prediction": "gain",
                "falsifier": "no effect",
            }
        ],
    }


@pytest.mark.parametrize(
    "e, expected, design",
    [
        (panel(), "supported", "precision"),
        (
            panel(effect=0.14, minimum=0, lo=0.063, hi=0.218, validity="X"),
            "supported",
            "repair",
        ),
        (
            panel(effect=0.043, minimum=0.12, lo=-0.134, hi=0.216, validity="X"),
            "promising",
            "repair",
        ),
        (
            panel(effect=0.219, minimum=0.12, lo=0.118, hi=0.321, validity="X"),
            "supported",
            "repair",
        ),
        (panel(effect=-0.2, minimum=0, lo=-0.6, hi=-0.01), "negative", "precision"),
        (panel(effect=-0.2, minimum=0, lo=-0.6, hi=0.3), "uncertain", "precision"),
    ],
)
def test_signal_and_attribution_are_orthogonal(e, expected, design):
    s = study(e)
    formal = deepcopy(e)
    findings.update(s)
    assert s["performance"]["status"] == expected
    assert e["performance"]["status"] == expected
    assert e["design"]["status"] == design
    assert all(e[k] == v for k, v in formal.items())
    assert not cycle.can_intervene(s, e)
    assert hypothesis.claim_status(s["hypotheses"][0], s["evidence"]) == "unresolved"
    assert s["performance"]["target"] == "untested"
    assert repoagent.best(s) is None


def test_public_fields_and_resume_preserve_the_frozen_data():
    s = study(panel(validity="X"))
    before = deepcopy(s)
    view = repoagent.visible(s)
    assert s == before
    assert (
        summary(s)["performance"]
        == view["performance"]
        == view["hypotheses"][0]["performance"]
    )
    assert view["evidence"][0]["performance"]["low"] == pytest.approx(0.495)
    assert "Performance signal · supported" in workbench.report(view)
    assert (
        "性能信号获支持" in cycle.facts_summary(s)["zh"]
        and "对照待修订" in cycle.facts_summary(s)["zh"]
    )
    cycle.continue_study(s, s["goal"])
    assert (
        s["stage"] == "Evidence Hub" and s["notes"][-1]["report"] == "earlier finding"
    )
    assert "revisit" in findings.next_question(s)["next_step"]
    cycle.switch(s, "Method Router")
    assert "route_methods" in findings.next_question(s)["next_step"]
    assert s["evidence"][0]["validity"] == "X"


def test_intervention_failure_limits_implementation_not_another_operator():
    p = panel(validity="V")
    p.update(
        level="F",
        direction=1,
        gate=True,
        telemetry=[{"stage": "diagnosis", "executed_files": ["head.py"]}],
    )
    s = study(p)
    s["grounding"] = {"observations": [{"id": "O1", "sites": ["head"], "command": 1}]}
    s["commands"] = [
        {"output": "result", "returncode": 0, "executed_files": ["head.py"]}
    ]
    s["hypotheses"][0]["observations"] = ["O1"]
    s["evidence"].append(
        {
            "id": "E1",
            "kind": "intervention",
            "direction": -1,
            "level": "F",
            "hypothesis": "H1",
        }
    )
    assert cycle.can_intervene(s, p)
    s["evidence"].append(dict(p, id="P2", direction=-1))
    assert not cycle.can_intervene(s, p)


def test_no_gain_manufactured_for_label_free_failure_or_broken_measurement():
    for e in (
        dict(panel(), scoring="measured"),
        dict(panel(), n_groups=1),
        dict(panel(validity="X"), summary="degenerate arm"),
        dict(panel(), checks=[]),
    ):
        assert "performance" not in findings.panel(e)
        assert findings.performance(study(e))["status"] == "unavailable"
    s = study(panel(), panel("P2", effect=-1, lo=-2, hi=-0.3))
    assert findings.performance(s) == {
        "status": "mixed",
        "panels": ["P1"],
        "target": "untested",
    }


def test_fresh_panels_never_reassign_old_queries_or_reopen_the_target(tmp_path):
    private = tmp_path / "private"
    private.mkdir()
    role = np.repeat(["fit", "pilot", "diagnosis", "target"], 10)

    def batch(start, roles):
        x = np.arange(start, start + len(roles))
        return {"X": x[:, None], "y": x, "groups": x, "role": roles}

    np.savez(private / "data.npz", **batch(0, role))
    np.save(private / "T1.npy", np.arange(30, 40))
    save_json(
        tmp_path / "manifest.json",
        {"project": "test", "panels": [{"id": "P3", "groups": 10}]},
    )
    s = study(panel())
    np.savez(tmp_path / "P3.npz", **batch(35, np.repeat("diagnosis", 10)))
    with pytest.raises(ValueError, match="overlapping"):
        extension.attach(tmp_path, s, tmp_path)
    np.savez(tmp_path / "P3.npz", **batch(40, np.repeat("diagnosis", 10)))
    extension.attach(tmp_path, s, tmp_path)
    assert s["panels"] == 2 and s["hypothesis_panels"] == 3
    assert extension.panel_files(tmp_path, s, 2)[1] == private / "data.npz"
    ids, data = extension.panel_files(tmp_path, s, 3)
    assert np.array_equal(np.load(ids), np.arange(40, 50))
    with np.load(data) as z:
        np.testing.assert_array_equal(z["role"][:40], role)
        assert set(z["role"][np.load(ids)]) == {"diagnosis"}
        assert set(z["role"][np.load(private / "T1.npy")]) == {"target"}
    with pytest.raises(ValueError):
        extension.attach(tmp_path, s, tmp_path)
