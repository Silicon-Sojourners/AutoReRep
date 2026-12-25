"""Original inference, blind comparison and non-voting design feedback."""

from io import BytesIO
from threading import Event
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from autorerep.local import Workspace, read_json, save_json
from autorerep.openlab import (
    pretrained,
    repoagent,
    repoexec,
    repojudge,
    reporoutes,
    reposamples,
    sandbox,
    workbench,
)
from tools.register_pretrained import stage


@pytest.mark.parametrize("metric", ["miou", "accuracy"])
def test_fit_gallery_has_only_original_outputs(tmp_path, monkeypatch, metric):
    images = np.arange(96, dtype="uint8").reshape(2, 3, 4, 4)
    labels = np.array([0, 1]) if metric == "accuracy" else images[:, 0] > 6
    predictions = np.eye(2) if metric == "accuracy" else labels.astype(float)
    (tmp_path / "explore").mkdir()
    np.savez(tmp_path / "explore" / "fit.npz", X=images, y=labels)
    monkeypatch.setattr(
        pretrained,
        "predict",
        lambda *_: (
            predictions,
            {
                "loaded_parameters": 10,
                "device": "cpu",
                "peak_mb": 0,
                "executed_files": [],
            },
        ),
    )
    report = pretrained.fit_reference(tmp_path, {}, metric)
    save_json(tmp_path / "baseline.json", report)
    study = {
        "project": {
            "dataset": "public",
            "metric": metric,
            "pretrained": {"baseline": report},
        }
    }
    row = reposamples.replay(tmp_path, study, "B0", 1)
    assert row["arms"] == {"baseline": predictions[1].ravel().tolist()}
    assert row["input"] == images[1].ravel().tolist()
    assert row["truth"] == labels[1].ravel().tolist()
    assert len(row["thumbnails"]) == 2
    from fastapi import HTTPException

    for key, index in [("B0", 2), ("P1", 0), ("T1", 0)]:
        with pytest.raises(HTTPException):
            reposamples.replay(tmp_path, study, key, index)


def project(tmp_path):
    w = Workspace(tmp_path)
    base = w.home / "pretrained-assets" / "fixture"
    save_json(
        base / "metadata.json",
        {
            "title": "Reference",
            "metric": "mse",
            "dataset": "Fixture",
            "goal": "Reduce MSE",
            "weight_url": "https://example.org/model.npy",
            "exclude_weights": True,
        },
    )
    save_json(base / "provenance.json", {"source": "local fixture"})
    (base / "weights").mkdir()
    np.save(base / "weights" / "model.npy", np.array([[2.0]], dtype=np.float32))
    (base / "source").mkdir()
    repoexec.write(
        base / "source",
        "pretrained.py",
        """
import numpy as np
import torch
from pathlib import Path

def load_model(device):
    assert not Path('/data/fit.npz').exists()
    assert not Path('/data/pilot.npz').exists()
    assert np.load('/data/query.npz').files == ['X']
    model = torch.nn.Linear(1,1,bias=False)
    model.load_state_dict({'weight':torch.from_numpy(np.load('/weights/model.npy'))})
    return model.to(device)

def predict(model, X):
    return model(torch.as_tensor(X)).detach().numpy()
""",
    )
    x = np.arange(64, dtype=np.float32)[:, None]
    np.savez(
        base / "data.npz",
        X=x,
        y=2 * x,
        role=np.repeat(repojudge.ROLES, [10, 4, 40, 10]),
        groups=np.arange(len(x)),
    )
    stage(w, "fixture")
    s = repoagent.create_study(
        w,
        "fixture",
        repoagent.Start(goal="Reduce MSE", gpu=False, rounds=2),
        workbench={"intent": "intervene"},
    )
    return w, s, w.folder(s["id"])


def test_checkpoint_separate_and_export(tmp_path, monkeypatch):
    w, s, base = project(tmp_path)
    assert repoexec.tree(base / "weights") == ["model.npy"]
    assert "model.npy" not in s["files"]
    (w.home / "projects" / "fixture" / "weights" / "model.npy").write_bytes(b"changed")
    assert np.load(base / "weights" / "model.npy")[0, 0] == 2.0
    assert repoexec.study_root(base / "tmp" / "registered" / "tree") == base
    assert repoexec.study_root(base / "P1" / "tree") == base
    assert repoexec.study_root(base / "work") == base
    calls = []

    def reference(folder, resources, metric):
        calls.append(1)
        return {
            "parameters": 1,
            "metric": metric,
            "n": 10,
            "device": "cpu",
            "scores": {"mse": 0.0},
            "value": 0.0,
            "peak_mb": None,
        }

    monkeypatch.setattr(pretrained, "fit_reference", reference)
    pause = Event()
    pause.set()
    agent = repoagent.ProjectAgent(w, None, s, pause, client=object())
    for _ in range(2):
        agent.run()
    assert len(calls) == 1
    assert (
        read_json(base / "brief.json")["source"]["pretrained"]
        == s["project"]["pretrained"]
    )
    with ZipFile(BytesIO(reporoutes.archive(base, s))) as z:
        assert "baseline.json" in z.namelist()
        assert "Original pretrained model" in z.read("conclusion.md").decode()
        assert not any(p.endswith((".npz", ".npy")) for p in z.namelist())
    assert not s["evidence"] and not s["project"]["holdout_used"]
    with pytest.raises(ValueError, match="already exists"):
        stage(w, "fixture")


def test_missing_weights_are_not_a_reference(tmp_path):
    w = Workspace(tmp_path)
    base = w.home / "pretrained-assets" / "fixture"
    (base / "weights").mkdir(parents=True)
    save_json(base / "metadata.json", {"weight_url": "https://example.org/model.pt"})
    with pytest.raises(ValueError, match="published model"):
        stage(w, "fixture")


def test_intake_can_mount_checkpoint_without_modifying_original(tmp_path):
    code = SimpleNamespace(
        filename="pretrained.py", file=BytesIO(b"def load_model(device): pass")
    )
    weight = SimpleNamespace(filename="example.pth", file=BytesIO(b"weights"))
    draft = workbench.inspect(tmp_path, "iris", 17, None, weight, code)
    assert (tmp_path / "weights" / "example.pth").read_bytes() == b"weights"
    assert not (tmp_path / "source" / "uploaded_checkpoint.pth").exists()
    assert "/weights/example.pth" in draft["summary"]


def test_real_blind_original(tmp_path):
    if not sandbox.capabilities(include_gpu=False)["available"]:
        pytest.skip("Local Docker required")
    w, s, base = project(tmp_path)
    agent = repoagent.ProjectAgent(w, None, s, Event(), client=object())
    r = agent.resources()
    score = pretrained.fit_reference(base, r, "mse")
    assert score["parameters"] == 1 and score["value"] == 0 and score["n"] == 10
    save_json(base / "baseline.json", score)
    query = tmp_path / "check"
    query.mkdir()
    np.savez(query / "query.npz", X=np.array([[3.0]], np.float32))
    np.savez(query / "fit.npz", y=np.array([9]))
    ref, error = pretrained.compare_baseline(
        base / "original", query, r, np.array([[6.000001]])
    )
    assert error > 0 and ref.item() == 6.0
    with pytest.raises(ValueError, match="differs from"):
        pretrained.compare_baseline(base / "original", query, r, np.array([[4.0]]))
    with pytest.raises(ValueError, match="full pretrained state"):
        repoexec.run(
            base / "work",
            "python -c 'import numpy as n; n.savez(\"predictions.npz\",baseline=n.ones(3))'",
            r,
            prediction_file=query / "skip.npz",
        )
    assert not (query / "skip.npz").exists()


def test_advisory_review_is_not_evidence(tmp_path, monkeypatch):
    w, s, base = project(tmp_path)
    agent = repoagent.ProjectAgent(w, None, s, Event(), client=object())
    s.update(
        status="running",
        stage="Experiment",
        frames=[repoagent.frame("Experiment", "Test")],
    )
    key = "trial.py"
    repoexec.write(base / "work", key, "# np.savez('predictions.npz',...)")
    agent.active["turns"].append(
        {"calls": [{"name": "write_file", "args": {"path": key}}], "results": ["ok"]}
    )
    assert agent.route(None) == "draft"
    monkeypatch.setattr(
        agent, "invoke", lambda *a, **k: SimpleNamespace(content="Check pairing.")
    )
    agent.draft_review(None)
    assert agent.route(None) == "researcher"
    assert s["events"][-1]["role"] == "Mathematical reviewer"
    assert not s["directions"] and not s["evidence"] and s["hypothesis_panels"] == 1


def test_review_estimands_once_per_route_and_leave_decision_to_experiment(
    tmp_path, monkeypatch
):
    w, s, _ = project(tmp_path)
    assert s["project"]["guards"] == {"mae": 0.0}
    s["project"]["pretrained"]["baseline"] = {"metric": "mse"}
    s.update(
        status="running",
        stage="Experiment",
        frames=[repoagent.frame("Experiment", "Test")],
        routes=[
            {
                "id": "R1",
                "methods": [],
                "controls": ["a vs b"],
                "paired_nulls": [{"arm_a": "a", "arm_b": "b"}],
            }
        ],
    )
    agent = repoagent.ProjectAgent(w, None, s, Event(), client=object())
    monkeypatch.setattr(
        agent, "invoke", lambda *a, **k: SimpleNamespace(content="Check the unit.")
    )
    assert agent.route(None) == "draft"
    agent.draft_review(None)
    assert agent.route(None) == "researcher" and s["stage"] == "Experiment"
    assert not agent.active.get("draft_seen") and not s["evidence"]
    assert s["notes"][-1]["mission"] == "Design of R1"
    s["routes"].append(dict(s["routes"][0], id="R2"))
    assert agent.route(None) == "draft"


@pytest.mark.parametrize("tool", ["test_hypothesis", "evaluate"])
@pytest.mark.parametrize("failed", [False, True])
def test_read_rehearsal_before_committing_a_panel(tmp_path, tool, failed):
    w, s, _ = project(tmp_path)
    agent = repoagent.ProjectAgent(w, None, s, Event(), client=object())
    s.update(
        status="running",
        pending=[{"name": tool, "args": {"rehearsal": x}} for x in (True, False)],
    )

    def rehearse(args):
        assert args["rehearsal"]
        if failed:
            raise ValueError("Bad control.")
        return "Fit rehearsal only."

    agent.tools = {tool: SimpleNamespace(invoke=rehearse)}
    agent.act(None)
    results = agent.active["turns"][-1]["results"]
    assert len(results) == 2 and "Skipped." in results[-1] and not s["evidence"]


def test_repeated_invalid_fit_null_returns_to_route_once_without_changing_evidence(
    tmp_path,
):
    from autorerep.openlab import cycle

    w, s, _ = project(tmp_path)
    agent = repoagent.ProjectAgent(w, None, s, Event(), client=object())
    s.update(
        status="running",
        stage="Experiment",
        frames=[repoagent.frame("Experiment", "Test")],
        routes=[{"id": "R1", "methods": []}],
    )
    failed = {
        "calls": [{"name": "test_hypothesis", "args": {}}],
        "results": ["control_1 is constant."],
    }
    agent.active["turns"] = [failed]
    assert not cycle.revisit_failed_design(agent)
    agent.active["turns"].append(failed)
    assert cycle.revisit_failed_design(agent)
    assert s["stage"] == "Method Router" and s["events"][-1]["node"] == "R1"
    assert not s["evidence"] and not s["validated"] and not s["project"]["holdout_used"]
    cycle.switch(s, "Experiment")
    agent.active["turns"] = [failed, failed]
    assert not cycle.revisit_failed_design(agent)


def test_explicit_negative_control_records_symmetry_and_rejects_an_identity():
    from autorerep.openlab.cycle import PairedNull

    pair = PairedNull(
        arm_a="A(x)",
        arm_b="B(x)",
        mechanism="preserved_in_both",
        zero_under_claim="invariant to tied ordering",
        sensitivity="order-dependent augmentation",
    )
    assert (
        pair.sensitivity in pair.describe() and pair.zero_under_claim in pair.describe()
    )
    with pytest.raises(ValueError, match="distinct"):
        pair.model_copy(update={"arm_b": pair.arm_a}).describe()
    with pytest.raises(ValueError):
        PairedNull.model_validate(
            dict(pair.model_dump(), mechanism="only_break_one_arm")
        )


def test_correct_precondition_feedback_never_overrules_a_failed_probe():
    from autorerep.openlab.cycle import prerequisite_issues

    k = {
        "id": "K1",
        "hypothesis": "H1",
        "method": "M1",
        "status": "unresolved",
        "condition": "rank",
        "minimum": 1,
        "maximum": 3,
    }
    s = {"active_hypothesis": "H1", "prerequisites": [k]}
    assert "retry_of='K1'" in next(prerequisite_issues(s))
    s["prerequisites"].append(dict(k, id="K2", status="confirmed", maximum=4))
    assert "K1" in next(prerequisite_issues(s))
    s["prerequisites"].append(dict(k, id="K3", status="confirmed"))
    assert not list(prerequisite_issues(s))
    s["prerequisites"].extend(
        [dict(k, id="K4", status="falsified"), dict(k, id="K5", status="confirmed")]
    )
    assert "K4 falsified" in next(prerequisite_issues(s))
    assert not list(prerequisite_issues(s, ["M2"]))


def test_old_failure_is_not_an_instruction_for_a_new_route():
    failure = {
        "tool": "test_hypothesis",
        "node": "H1",
        "summary": "Retry · test_hypothesis",
    }
    events = [failure]
    s = {"current": "H1", "events": events}
    assert repoagent.current_protocol_errors(s) == [failure]
    for tool in ("test_hypothesis", "route_methods", "revisit", "direction"):
        events.extend([failure, {"tool": tool, "summary": "Success"}])
        assert repoagent.current_protocol_errors(s) == []
