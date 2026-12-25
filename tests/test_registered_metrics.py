"""Numerical and workflow invariants for the workbench observation interfaces."""

from types import SimpleNamespace

import numpy as np
import pytest

from autorerep.local import save_json
from autorerep.openlab import registered, registered_agent
from autorerep.openlab.project_result import project_result
from autorerep.openlab.registered import folds
from autorerep.openlab.registered_agent import current_turns
from autorerep.openlab.registered_data import compare


def test_rare_motion_does_not_leak_through_neighbors():
    g = np.arange(31)
    partitions = list(folds("pose_rms", g, g))
    assert sorted(np.concatenate([q for _, q in partitions])) == list(g)
    for fit, q in partitions:
        assert (abs(fit[:, None] - q) > 1).all()


def test_single_trajectory_is_not_cross_fit():
    idx = np.arange(5)
    parts = list(folds("point_error", idx, np.zeros(len(idx))))
    assert len(parts) == 1
    fit, q = parts[0]
    np.testing.assert_array_equal(fit, q)


def test_full_gallery_and_ties():
    labels = np.array([1, 0])
    gallery = np.array([0, 1, 0, 1])
    before = np.zeros((2, 4))
    after = np.array([[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0]])
    r = compare(
        "retrieval_map",
        before,
        labels,
        before,
        after,
        np.arange(2),
        final=True,
        gallery=gallery,
    )
    assert r["baseline"] == pytest.approx(100 * (0.5 + (1 + 2 / 3) / 2) / 2)
    assert r["candidate"] == 100
    assert r["details"]["precision_at_1"] == [50.0, 100.0]
    assert r["wins"] == 2


def test_fit_gallery_excludes_all_held_back_items():
    gallery = np.array([1, 0, 1, 0])
    p = np.array([[0.0, 1.0, np.nan, np.nan], [np.nan, np.nan, 1.0, 0.0]])
    y = np.array([0, 1])
    r = compare("retrieval_map", p, y, p, p, np.arange(2), final=False, gallery=gallery)
    assert r["candidate"] == 100.0
    with pytest.raises(ValueError, match="Gallery"):
        compare(
            "retrieval_map",
            p,
            y,
            p,
            np.nan_to_num(p),
            np.arange(2),
            final=False,
            gallery=gallery,
        )


def test_classification_never_optimizes_temperature_on_test_labels():
    p = np.eye(4)
    y = np.arange(4)
    with pytest.raises(ValueError, match="calibration"):
        compare("top1", p, y, p, p, y, final=True)
    r = compare("top1", p, y, p, p, y, final=True, scales=[1.0, 2.0])
    assert r["details"]["scales"] == [1.0, 2.0]
    assert r["details"]["cross_entropy"][0] > r["details"]["cross_entropy"][1]
    assert r["interval"] == [0.0, 0.0]


def test_temperature_reports_peak_harm_separately_from_mean_gain():
    y = np.tile([1.0, 0.0, 0.0, 0.0], (12, 1))
    a = y + np.array([0.0, 1.0, 1.0, 1.0])
    b = y + np.array([1.0, 0.0, 0.0, 0.0])
    r = compare("mae", a, y, a, b, np.arange(len(y)), final=True)
    assert r["details"]["peak_mae"] == [0.0, 1.0]
    assert not r["details"]["guard_ok"]
    result = project_result(
        {
            "status": "completed",
            "study_results": {
                "metric": "mae",
                "unit": "°C",
                "higher": False,
                "final": r,
            },
        }
    )
    assert result["delta"] == result["low"] == result["high"] == 0.5
    assert result["status"] == "positive"  # direction alone, not a supported claim
    r["candidate"] = r["baseline"]
    assert (
        project_result(
            {
                "status": "completed",
                "study_results": {
                    "metric": "mae",
                    "unit": "°C",
                    "higher": False,
                    "final": r,
                },
            }
        )["status"]
        == "flat"
    )


def test_restricted_tool_history_does_not_replay_stale_shell_calls():
    turns = [
        {
            "calls": [{"name": "shell"}, {"name": "read_units"}],
            "results": ["abc", "unit"],
        }
    ]
    assert current_turns(turns, {"read_units"}) == [
        {"calls": [{"name": "read_units"}], "results": ["unit"]}
    ]
    assert current_turns(turns, {"interpret_trial"}) == []
    assert len(turns[0]["calls"]) == 2


def test_synthesis_after_repeated_probes_reopens_after_a_measurement():
    from autorerep.openlab.registered_agent import synthesis_due

    history = [
        {"calls": [{"name": "additional_probe"}, {"name": "shell"}]} for _ in range(3)
    ]
    agent = SimpleNamespace(s={"stage": "Experiment"}, active={"turns": history})
    assert synthesis_due(agent)
    history.append({"calls": [{"name": "measure_candidate"}]})
    assert not synthesis_due(agent)
    history.extend(history[:2])
    assert not synthesis_due(agent)


def test_fit_failure_survives_probe_history_until_measurement(tmp_path):
    from autorerep.openlab.registered_agent import repair_context

    (tmp_path / "draft.py").write_text("def predict(X,y,Q): pass", encoding="utf8")
    turns = [
        {
            "calls": [{"name": "measure_candidate", "args": {"entry": "draft.py"}}],
            "results": ["IndexError at line 12"],
        },
        *[{"calls": [{"name": "shell"}], "results": ["ok"]} for _ in range(10)],
    ]
    trials = []
    agent = SimpleNamespace(
        root=tmp_path,
        s={"stage": "Experiment", "study_results": {"trials": trials}},
        active={"turns": turns},
    )
    repair = repair_context(agent)
    assert repair["latest_failures_first"] == [
        {"entry": "draft.py", "error": "IndexError at line 12"}
    ]
    assert "predict" in repair["current_entry_contents"]
    trials.append({"id": "D1"})
    assert repair_context(agent) is None
    trials[0]["analysis"] = "valid"
    turns.append({"calls": [{"name": "interpret_trial"}], "results": ["ok"]})
    assert repair_context(agent) is None


def test_rejected_or_skipped_calls_do_not_close_the_sandbox(tmp_path):
    history = [
        {
            "calls": [
                {"name": "additional_probe"},
                {"name": "shell"},
                {"name": "measure_candidate"},
            ],
            "results": [
                "This tool is unavailable in the current role.",
                "Skipped. Read the result.",
                "Context changed. Later calls skipped.",
            ],
        }
        for _ in range(5)
    ]
    agent = SimpleNamespace(
        root=tmp_path,
        s={"stage": "Experiment", "study_results": {"trials": []}, "rounds": 2},
        active={"turns": history},
    )
    shell = SimpleNamespace(name="shell")
    (note,) = current_turns(history, {"additional_probe", "measure_candidate"})
    assert "additional_probe" in note["note"] and "shell" not in note["note"]
    assert registered_agent.repair_context(agent) is None
    assert shell in registered_agent.actions(agent, [shell], None, None)


def test_resume_after_score_commit_recovers_earlier_selection(tmp_path, monkeypatch):
    trials = [
        {
            "id": f"D{i}",
            "hypothesis": f"H{i}",
            "code": f"source {i}",
            "units": [f"unit{i}"],
            "derivation": f"derivation {i}",
            "rival": "rival",
            "falsifier": "counter",
        }
        for i in (1, 2)
    ]
    b = {
        "trials": trials,
        "selected": "D1",
        "status": "frozen",
        "design": trials[-1],
        "test_count": 6,
    }
    events = []
    state = {
        "study_results": b,
        "stage": "Experiment",
        "project": {},
        "evidence": [],
        "evaluations": [],
        "active_hypothesis": "H2",
        "files": [],
        "minutes": 30,
        "elapsed": 0,
        "hypotheses": [],
        "cards": {},
    }
    agent = SimpleNamespace(
        s=state,
        base=tmp_path,
        event=lambda name, *args, **kwargs: events.append(name),
        save=lambda: None,
        resources=dict,
    )
    monkeypatch.setattr(
        registered,
        "measure",
        lambda *a, **kw: pytest.fail("Duplicate target evaluation"),
    )
    path = tmp_path / "private" / "I1.json"
    result = {"n": 6, "n_groups": 3, "scope": "target"}
    save_json(path, {"selected": "D2", "result": result})
    with pytest.raises(ValueError, match="frozen selection"):
        registered_agent.complete(agent)
    save_json(path, {"selected": "D1", "result": result})
    registered_agent.complete(agent)
    registered_agent.complete(agent)
    assert events == ["evaluate_target"]
    assert b["final"] == result
    assert state["active_hypothesis"] == "H1"
    assert state["evidence"][0]["direction_id"] == "D1"
    assert len(state["evaluations"]) == 1
    review = registered_agent.context(agent)
    assert review["design"]["units"] == ["unit1"]
    assert review["design"]["derivation"] == "derivation 1"
    assert review["trials"][0]["code"] == "source 1"
    assert "code" not in review["trials"][1]


def test_prediction_write_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "reference-fit.npy"
    registered._save_prediction(path, np.array([3, 4]))

    def fail_write(name, values, **kwargs):
        name.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(np, "save", fail_write)
    with pytest.raises(OSError, match="disk full"):
        registered._save_prediction(path, np.array([5, 6]))
    np.testing.assert_array_equal(np.load(path), [3, 4])
    assert list(tmp_path.iterdir()) == [path]
