from types import SimpleNamespace

import numpy as np
import pytest

from autorerep.openlab import premise_lab as lab
from autorerep.openlab import repoexec, research_kernel, research_record, score_geometry


def axes(k):
    return np.vstack([np.zeros((1, k))] + [m * np.eye(k) for m in (1, 32, 10000)])


def test_score_geometry_distinguishes_an_axis_observation_from_an_impossibility():
    a = axes(4)
    assert score_geometry.summarize(a)["failed_dominant_inputs"] == []
    q = a - a.mean(1, keepdims=True)
    h = q / np.maximum(1e-12, np.linalg.norm(q, axis=1, keepdims=True))
    y = h + [0, 0.6, 1.5, 1.9]
    row = score_geometry.summarize(y)
    assert row["failed_dominant_inputs"] == [0, 1]
    assert row["conditional_exclusions"] == [0]
    assert row["radius_by_scale"] == [1, 1, 1]
    assert score_geometry.summarize(y + np.arange(len(y))[:, None])[
        "conditional_exclusions"
    ] == [0]
    with pytest.raises(ValueError):
        score_geometry.summarize(y[1:])


def test_score_contract_accepts_optional_config_and_avoids_image_inputs():
    source = "def predict(X,y,Q,scale=2): return Q*scale"
    assert score_geometry.applicable("raw logit matrix", source)
    assert not score_geometry.applicable("unlabelled RGB images", source)
    assert not score_geometry.applicable("logit matrix", "invalid (")


def test_geometry_respects_single_seed_call_and_independent_query_size(
    tmp_path, monkeypatch
):
    import io
    import json
    import runpy
    from contextlib import redirect_stdout

    module = tmp_path / "candidate.py"
    module.write_text(
        "def predict(X,y,groups,Q):\n"
        "    assert X.shape == (12,3) and len(groups)==12\n"
        "    return Q\n",
        encoding="utf8",
    )
    data = {"X": np.ones((12, 2, 3)), "y": np.arange(12) % 3, "groups": np.arange(12)}
    monkeypatch.setattr(np, "load", lambda *a, **kw: data)

    def run(script):
        path = tmp_path / "probe.py"
        path.write_text(script, encoding="utf8")
        runpy.run_path(str(path))

    prog = score_geometry.program(str(module), "2D logits for a SINGLE seed")
    with redirect_stdout(io.StringIO()) as stdout:
        run(prog)
    assert np.array_equal(json.loads(stdout.getvalue()), axes(3))
    with pytest.raises(ValueError, match="development X=.*12, 2, 3"):
        run(score_geometry.program(str(module)))
    module.write_text("def predict(X,y,g,Q): return X\n", encoding="utf8")
    with pytest.raises(ValueError, match=r"X=\(12, 3\), synthetic Q=\(10, 3\)"):
        run(prog)


def test_paired_readout_checks_each_value_and_direction():
    for kind, pair in [
        ("at_least", [[1, 2], [0, 3]]),
        ("at_most", [[0, 3], [1, 2]]),
        ("equal", [[1, 2], [1, 3]]),
    ]:
        r = lab.assess(lab.paired_margins(pair, kind, 1e-6))
        assert r["failing_indices"] == [1]
    assert (
        lab.assess(lab.paired_margins([[3, 1], [3, 1]], "equal", 1e-6))["violations"]
        == 0
    )
    with pytest.raises(ValueError):
        lab.paired_margins([[1, 2], [1]], "equal", 0)


@pytest.mark.parametrize(
    "values", [[], [True], [float("inf")], [float("nan")], [[1, 2]], ["0"]]
)
def test_malformed_measurement_cannot_certify(values):
    with pytest.raises(ValueError):
        lab.assess(values)


def test_infrastructure_failure_is_not_negative_evidence():
    s = {"kernel_version": 2, "status": "running"}
    assert not repoexec.pause_for_engine(
        s,
        {
            "returncode": 125,
            "executed_files": ["user.py"],
            "output": "error during connect:",
        },
    )
    assert repoexec.pause_for_engine(
        s, {"returncode": 125, "output": "dockerDesktopLinuxEngine 500"}
    )
    assert s["status"] == "paused" and s["pause_reason"] == "executor_unavailable"


def mock_agent(tmp_path):
    state = {
        "project": {"data_note": "Use /work/mod.py"},
        "status": "running",
        "minutes": 2,
        "goal": "Preserve a unit response.",
        "elapsed": 0,
        "events": [],
        "stage": "Exploration",
        "files": ["mod.py"],
        "cards": {},
        "updated_at": "now",
    }
    research_kernel.start(state)
    root = tmp_path / "work"
    root.mkdir()
    (root / "mod.py").write_text("def f(): return 0")
    spec = {
        "premise": "Unit response",
        "scope": "local",
        "failure": "wrong sign",
        "program": "import mod; actual=[mod.f()];expected=[1]",
        "relation": "equal",
        "tolerance": 1e-9,
    }
    return SimpleNamespace(
        s=state,
        root=root,
        base=tmp_path,
        event=lambda *x: state["events"].append(x),
        save=lambda: research_record.checkpoint(state),
        client=SimpleNamespace(bind_tools=lambda *a, **k: None),
        invoke=lambda *a, **kw: SimpleNamespace(tool_calls=[{"args": spec}]),
        resources=lambda: {"timeout": 45},
    )


def test_new_hypothesis_rebuilds_witness_even_for_same_candidate(tmp_path, monkeypatch):
    agent = mock_agent(tmp_path)
    log = agent.s["inquiry_log"]
    log["stress_tests"] = [
        {
            "path": "mod.py",
            "id": "X1",
            "hypothesis": "H1",
            "tested": 6,
            "status": "counterexample",
            "premise": "Deleted block is an identity",
            "scope": "earlier layer",
            "failure": "output changed",
            "program": "old",
        }
    ]
    agent.s["active_hypothesis"] = "H3"
    monkeypatch.setattr(lab, "execute", lambda *args: None)
    lab.schedule(agent, "edit_file", {"path": "mod.py"})
    lab.challenge(agent)
    fresh = log["stress_tests"][-1]
    assert "replay_of" not in fresh and fresh["hypothesis"] == "H3"
    assert fresh["premise"] == "Unit response"


def test_revision_replays_original_reading_on_copy_and_preserves_history(
    tmp_path, monkeypatch
):
    agent = mock_agent(tmp_path)

    def run(root, command, resources, readonly):
        assert root != agent.root and readonly == {"data": tmp_path / "explore"}
        val = (root / "mod.py").read_text()[-1]
        (root / "mod.py").write_text("probe must not modify its source")
        return {
            "returncode": 0,
            "output": "[[" + val + "],[1]]",
            "seconds": 0.1,
            "executed_files": ["mod.py"],
        }

    monkeypatch.setattr(repoexec, "run", run)
    lab.schedule(agent, "shell", {})
    assert research_kernel.next_node(agent) == "counterexample"
    lab.challenge(agent)
    log = agent.s["inquiry_log"]
    before = len(log["timeline"])
    assert (agent.root / "mod.py").read_text().endswith("0")
    lab.schedule(agent, "shell", {})
    assert "stress_pending" not in log
    (agent.root / "mod.py").write_text("def f(): return 1")
    agent.invoke = lambda *_a, **_kw: pytest.fail(
        "a replay must not change its comparator"
    )
    lab.schedule(agent, "edit_file", {"path": "mod.py"})
    lab.challenge(agent)
    old, new = log["stress_tests"]
    assert "error" not in old, old
    assert (
        old["violations"] == 1
        and new["violations"] == 0
        and new["replay_of"] == old["id"]
    )
    assert len(research_record.project(agent.s, before)["stress_tests"]) == 1
    assert "program" not in research_record.project(agent.s)["stress_tests"][0]
    assert not agent.s.get("evidence")
    agent.s["project"]["holdout_used"] = True
    (agent.root / "mod.py").write_text("def f(): return 2")
    lab.schedule(agent, "edit_file", {"path": "mod.py"})
    assert "stress_pending" not in log


def test_fit_draft_reconsideration_cannot_veto_or_consume_a_panel(tmp_path):
    s = mock_agent(tmp_path).s
    s["exploration_only"] = True
    s["inquiry_log"]["stress_tests"] = [{"id": "X1", "status": "unmeasured"}]
    assert research_kernel.check_completion(s)["remaining_seconds"] == 120
    assert research_kernel.check_completion(s) is None
    assert not s.get("evaluations") and not s.get("evidence")
    s["project"]["holdout_used"] = True
    s["inquiry_log"].pop("draft_review")
    assert research_kernel.check_completion(s) is None


def test_prefetch_is_neither_reading_nor_verified_adoption(tmp_path, monkeypatch):
    agent = mock_agent(tmp_path)
    agent.kb = object()
    agent.s["lookup"] = [["u1", "m1"]]

    def read(kb, state, indices):
        state["cards"]["u1/m1"] = {}
        return [
            {
                "method_title": "deviation",
                "operator": "x",
                "premise": "p",
                "counterexample": "z",
                "source_status": "draft",
            }
        ]

    monkeypatch.setattr(lab.transfer, "read", read)
    monkeypatch.setattr(
        lab.inspiration,
        "suggestions",
        lambda *a: {"inspirations": [{"index": 0, "role": "rival"}]},
    )
    lab.preview(agent)
    assert agent.s["cards"] == {}
    assert lab.brief(agent.s)["source_previews_not_citations"][0]["status"] == "draft"
    with pytest.raises(ValueError):
        lab.challenge_tool(agent).invoke(
            {
                "path": "mod.py",
                "unit_indices": [0],
                "prediction": "change",
                "premise": "p",
            }
        )
