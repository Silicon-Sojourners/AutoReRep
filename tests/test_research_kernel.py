"""Cross-route invariants, measured discrimination and recovery tests for V2."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from autorerep.local import save_json
from autorerep.openlab import (
    cycle,
    decision_hub,
    knowledge_reuse,
)
from autorerep.openlab import discrimination as probes
from autorerep.openlab import research_kernel as kernel
from autorerep.openlab.research_record import checkpoint, project


@pytest.fixture
def state():
    s = {
        "id": "a" * 32,
        "project": {"id": "sensor", "metric": "mse"},
        "status": "running",
        "stage": "Method Router",
        "intent": "intervene",
        "grounding": {
            "version": 2,
            "model": {"modifiable": ["head"]},
            "observations": [{"id": "O1", "finding": "measured"}],
        },
        "active_hypothesis": "H1",
        "events": [],
        "updated_at": "t1",
        "hypotheses": [
            {"id": f"H{i}", "task_version": 2, "prediction": f"prediction {i}"}
            for i in (1, 2)
        ],
        "evidence": [],
        "evaluations": [],
        "directions": [],
        "commands": [],
        "hypothesis_panels": 2,
        "panels": 1,
    }
    kernel.start(s)
    decision_hub.start(s)
    return s


def design(**kw):
    fields = {
        "question": "Does the contrast change?",
        "rival": "H2",
        "primary_prediction": "higher",
        "rival_prediction": "lower",
        "left": "no intervention",
        "right": "alternative",
        "margin": 0.1,
        "unit": "MAE",
        "readout": "absolute_error",
        "justification": "Resolution specified by experiment.",
        "consequence": "Narrow the claim after a negative reading.",
        "program": "print('fit only')",
    }
    return probes.Contrast(**{**fields, **kw})


def test_structural_capabilities_and_foreign_ownership(state):
    state["project"]["assessment_id"] = state["id"]
    state["evidence"] = [{"id": "P1", "kind": "hypothesis"}]
    assert kernel.capabilities(state)["functional_left"] == 1
    assert kernel.capabilities(state)["intervention_left"] == 1
    state["intent"] = "optimize"
    assert kernel.capabilities(state)["target"] == "unavailable"
    state["project"]["assessment_id"] = "other"
    assert not kernel.capabilities(state)["intervention_left"]
    assert kernel.capabilities(state)["target"] == "sealed"
    for key in ("study_results", "benchmark"):
        s = {**state, key: {"status": "exploring"}}
        assert kernel.capabilities(s)["ceiling"] == "D"
        assert not kernel.capabilities(s)["functional_left"]


def test_legal_prediction_and_reversible_branches(state):
    with pytest.raises(ValueError, match="same observation"):
        design(primary_prediction="lower")
    with pytest.raises(ValueError):
        probes.register(state, design(rival="H1"))
    claim = SimpleNamespace(
        scope="shared sample site",
        prediction="prediction 1",
        combination=["H1", "H2"],
        falsifier="zero",
    )
    with pytest.raises(ValueError, match="new falsifiable"):
        kernel.joint_parents(state, claim)
    claim.prediction = "non-additive"
    assert kernel.joint_parents(state, claim) == ["H1", "H2"]
    state["hypotheses"][0]["task_version"] = 1
    with pytest.raises(ValueError, match="Re-ground"):
        kernel.joint_parents(state, claim)


def test_actual_program_predeclared_group_mean_and_time_scoped_replay(
    tmp_path, state, monkeypatch
):
    checkpoint(state)
    q = probes.register(state, design())
    (tmp_path / "work").mkdir()
    (tmp_path / "explore").mkdir()
    np.savez(
        tmp_path / "explore/fit.npz",
        X=np.arange(4),
        y=np.array([0.0, 1, 1, 0]),
        groups=np.array([1, 1, 2, 3]),
    )
    (tmp_path / "explore/pilot.npz").touch()

    def execute(root, cmd, resources, readonly, prediction_file):
        assert cmd == "python fit_contrast.py"
        assert (root / "fit_contrast.py").read_text() == q["program"]
        assert sorted(f.name for f in readonly["data"].iterdir()) == ["fit.npz"]
        assert (tmp_path / "private/Q1.json").is_file()
        assert not q.get("result")
        np.savez(
            prediction_file, row=np.arange(4), left=[0, 1, 4, 3], right=[0, 1, 1, 0]
        )
        return {"returncode": 0, "device": "cpu"}

    agent = SimpleNamespace(
        base=tmp_path,
        s=state,
        root=tmp_path / "work",
        resources=dict,
        event=lambda *args: state["events"].append(args),
        save=lambda: checkpoint(state),
    )
    monkeypatch.setattr(probes.repoexec, "run", execute)
    assert kernel.next_node(agent) == "measure"
    probes.measure(agent, q)
    result = q["result"]
    assert result["difference"] == pytest.approx(2.0)
    assert result["deletion_range"] == [1.5, 3]
    assert result["consistent_with"] == "H1"
    assert not state["evidence"]
    knowledge_reuse.draft(state, q)
    kernel.advance(state, "H1", "test_hypothesis", {"rehearsal": True})
    assert "decision" not in q
    kernel.advance(
        state,
        "H1",
        "design_experiment",
        {"derivation": "Compare to a different nuisance"},
    )
    checkpoint(state)
    assert project(state, 0)["nodes"] == []
    assert not project(state, 1)["comparisons"]
    assert project(state, 2)["comparisons"][0]["status"] == "running"
    assert "result" not in project(state, 2)["comparisons"][0]
    assert "program" not in project(state)["comparisons"][0]
    assert (
        project(state, 3)["comparisons"][0]["decision"]["action"] == "design_experiment"
    )
    with pytest.raises(ValueError):
        project(state, 4)
    monkeypatch.setattr(
        probes.repoexec,
        "run",
        lambda *a, **k: pytest.fail("Repeated a measured probe."),
    )
    q["status"] = "running"
    probes.measure(agent, q)
    assert q["result"] == result
    (tmp_path / "private/Q1.npz").unlink()
    q["status"] = "running"
    probes.measure(agent, q)
    assert q["status"] == "error" and not state["evidence"]
    assert "result" not in q and "decision" not in q


def test_host_scoring_ignores_logit_scale_and_rejects_row_swaps(state):
    q = probes.register(state, design(readout="accuracy"))
    a = np.array([[0.0, 1], [0, 1], [1, 0]])
    v = {"row": np.arange(3), "left": a * 100, "right": a}
    r = probes.assess(q, v, np.arange(3), np.array([1, 1, 0]))
    assert r["observed"] == "equivalent" and r["difference"] == 0
    with pytest.raises(ValueError, match="row keys"):
        probes.assess(
            q, dict(v, row=np.array([1, 0, 2])), np.arange(3), np.array([1, 1, 0])
        )
    q["readout"] = "custom"
    r = probes.assess(
        q,
        {"row": np.arange(3), "left": np.arange(3) + 100, "right": np.arange(3)},
        np.arange(3),
    )
    assert r["numerical_match"] == "H1" and not r["consistent_with"]
    assert not state["evidence"]


def test_reopen_preserves_abstention_and_no_recycling_target(state):
    s = state
    s["study_results"] = {
        "status": "exploring",
        "trials": [{"id": "D1", "hypothesis": "H1"}, {"id": "D2", "hypothesis": "H1"}],
        "higher": True,
    }
    for n in (1, 2):
        s["hub"]["decisions"].append(
            {
                "id": f"J{n}",
                "evidence": f"E{n}",
                "hypothesis": "H1",
                "trial": f"D{n}",
                "validity": "V",
                "level": "D",
                "audit": {"candidate": 4 - n},
                "allowed": ["close", "freeze"],
            }
        )
    s["hub"]["pending"] = "J2"
    s.update(goal="Maximize accuracy", minutes=7, elapsed=180)
    s["hub"]["decisions"][0]["rationale"] = "Misread the two scores"
    handoff = kernel.submission(s)
    assert handoff["remaining_seconds"] == 240
    assert [item["id"] for item in handoff["measured_choices"]] == ["D1", "D2"]
    assert "Misread" not in str(handoff)
    assert handoff["new_fit_designs_available"] == 0
    assert handoff["host_evaluations_available"] == 1
    close = {
        "choice": "close",
        "rationale": "No claim is justified",
        "forgo_target": True,
        "observed_leader": "D2",
    }
    with pytest.raises(ValueError, match="Host paired fit"):
        decision_hub.decision_tool(s).invoke(close)
    decision_hub.decision_tool(s).invoke(dict(close, observed_leader="D1"))
    first = deepcopy(s["hub"]["decisions"][-1])
    assert kernel.can_reopen_selection(s)
    assert not kernel.can_reopen_selection({**s, "retired": True})
    assert not kernel.reopen_selection(s, "")
    assert kernel.reopen_selection(s, "Revisit available decision")
    assert kernel.submission(s)["reason_to_reconsider"] == "Revisit available decision"
    assert not kernel.can_reopen_selection(s)
    assert first == s["hub"]["decisions"][-2]
    assert s["hub"]["pending"] == "J3"
    assert s["hub"]["decisions"][-1]["allowed"] == ["freeze", "close"]
    decision_hub.decision_tool(s).invoke(dict(close, observed_leader="D1"))
    assert not kernel.reopen_selection(s, "Again")
    s["hub"]["decisions"].pop()
    s["study_results"]["target_protocol"] = {"id": "I1"}
    assert not kernel.reopen_selection(s, "Try again")


def test_legacy_projection_no_regrading_or_typed_collisions(state):
    state.pop("kernel_version")
    state.pop("inquiry_log")
    state["evaluations"] = [{"id": "I1", "verdict": "supported"}]
    state["evidence"] = [{"id": "I1", "validity": "U", "level": "A", "direction": 1}]
    before = deepcopy(state)
    old = project(state)
    assert old["kernel"] == 1
    pairs = [r for r in old["nodes"] if r["id"] == "I1"]
    assert len({r["ref"] for r in pairs}) == 2
    assert all(x.get("level") is None for x in pairs)
    assert state == before


def test_replay_columns_are_stable_when_observations_arrive_late(state):
    checkpoint(state)
    state["grounding"]["observations"].append({"id": "O2", "finding": "new reading"})
    checkpoint(state)
    assert project(state, 2)["nodes"] == project(state)["nodes"]
    assert "O2" not in {n["id"] for n in project(state, 1)["nodes"]}


def test_private_ideas_do_not_carry_outcomes_or_grades(tmp_path, state):
    key = "b" * 32
    prior = deepcopy(state)
    prior.update(id=key, status="completed", project={"id": "different"})
    prior["inquiry_log"]["insights"] = [
        {
            "id": "L1",
            "question": "Geometry?",
            "idea": "Inspect alignment",
            "finding": "sensitive outcome",
            "level": "F",
        }
    ]
    path = tmp_path / key / "run.json"
    save_json(path, prior)
    agent = SimpleNamespace(s=state, ws=SimpleNamespace(runs=tmp_path))
    tool = knowledge_reuse.borrow_tool(agent)
    rows = tool.invoke({"query": "alignment"})
    assert "finding" not in rows[0] and "level" not in rows[0]
    tool.invoke(
        {
            "query": "alignment",
            "origin": rows[0]["origin"],
            "local_prediction": "lower drift",
        }
    )
    assert not state["evidence"] and state["inquiry_log"]["borrowed"]
    prior.update(isolate_study=True)
    save_json(path, prior)
    assert not knowledge_reuse.candidates(agent, "alignment")


def test_trial_idea_carries_falsifier_but_no_result_into_another_project(
    tmp_path, state
):
    previous = deepcopy(state)
    previous.update(id="c" * 32, status="completed", project={"id": "different"})
    trial = {
        "id": "D3",
        "hypothesis": "H1",
        "formula": "Measure alignment",
        "next_step": "Test the rival",
        "falsifier": "No change after rotation",
    }
    audit = {
        "scope": "cross_fit",
        "baseline": 0.7,
        "candidate": 0.91,
        "guard_ok": False,
    }
    row = {"id": "J2", "trial": "D3", "validity": "X", "audit": audit}
    previous["hub"].update(decisions=[row], pending="J2")
    knowledge_reuse.draft_trial(previous, trial)
    assert not previous["inquiry_log"]["insights"]
    row["validity"] = "V"
    knowledge_reuse.draft_trial(previous, trial)
    knowledge_reuse.draft_trial(previous, trial)
    (item,) = previous["inquiry_log"]["insights"]
    assert item["counterexample"] == trial["falsifier"]
    assert item["measurement"]["guard_ok"] is False
    save_json(tmp_path / previous["id"] / "run.json", previous)
    agent = SimpleNamespace(s=state, ws=SimpleNamespace(runs=tmp_path))
    (lead,) = knowledge_reuse.candidates(agent, "alignment")
    assert lead["idea"] == "Measure alignment" and "0.91" not in str(lead)
    state["isolate_study"] = True
    assert not knowledge_reuse.candidates(agent, "alignment")


def test_independent_design_consulted_once_per_branch(state):
    s = state
    tools = cycle._discovery_tools(SimpleNamespace(s=s), [])
    assert tools[-1].name == "prerequisite"
    assert kernel.next_node(SimpleNamespace(s=s)) == "designer"
    s["inquiry_log"]["consulted"]["H1"] = "Missing contrast"
    assert kernel.next_node(SimpleNamespace(s=s)) is None


def test_completion_inventory_is_advisory_and_only_once(state):
    state.update(minutes=14, elapsed=468, cards={"c": {"method_id": "M-F01-001"}})
    check = kernel.check_completion(state)
    assert check["remaining_seconds"] == 372
    assert check["read_method_ids"] == ["M-F01-001"]
    assert not kernel.check_completion(state)
    assert not state["evidence"] and not state["evaluations"]


def test_separate_measurement_review_recovers_after_save(state, monkeypatch):
    agent = SimpleNamespace(s=state, save=lambda: checkpoint(state))
    q = probes.register(state, design())
    monkeypatch.setattr(
        probes,
        "measure",
        lambda a, r: r.update(status="measured", result={"interpretation": "fit only"}),
    )
    kernel.measure(agent)
    agent.s = deepcopy(state)
    assert kernel.next_node(agent) == "review_pair"
    monkeypatch.setattr(probes, "critique", lambda a, r: r.update(advisory={"line": 1}))
    kernel.review_pair(agent)
    assert len(agent.s["inquiry_log"]["insights"]) == 1
    assert kernel.next_node(agent) != "review_pair"
    assert q.get("review_pending") and "advisory" not in q
    agent.s["grounding"]["version"] += 1
    assert kernel.active_comparison(agent.s) is None


def test_target_claim_never_reexecutes_an_interrupted_submission(tmp_path, monkeypatch):
    from autorerep.openlab import registered, registered_agent

    trial = {"id": "D1", "code": "unused", "hypothesis": "H1"}
    b = {"status": "frozen", "selected": "D1", "trials": [trial], "test_count": 6}
    s = {
        "kernel_version": 2,
        "study_results": b,
        "project": {"metric": "mae"},
        "evidence": [],
        "evaluations": [],
    }
    agent = SimpleNamespace(
        s=s, base=tmp_path, save=lambda: None, event=lambda *a, **kw: None
    )
    monkeypatch.setattr(
        registered, "measure", lambda *a, **kw: pytest.fail("Reissued an exposed panel")
    )
    private = tmp_path / "private"
    folder = private / "predictions"
    folder.mkdir(parents=True)
    (private / "I1.claim").write_text("D1")
    registered_agent.complete(agent)
    assert s["pause_reason"] == "target_interrupted"
    assert not s["evidence"]
    np.savez(
        private / "target.npz",
        X=np.ones((6, 2)),
        y=np.ones((6, 2)),
        groups=np.arange(6),
    )
    np.save(folder / "reference-target.npy", np.zeros((6, 2)))
    np.save(folder / "I1.npy", np.ones((6, 2)))
    registered_agent.complete(agent)
    assert b["final"]["candidate"] == 0 and b["final"]["baseline"] == 1
    assert len(s["evaluations"]) == 1
