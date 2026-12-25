"""Source-preserving comparisons, with sandbox results simulated only in these tests."""

from threading import Event

import numpy as np
import pytest
from fastapi import HTTPException

from autorerep.local import Workspace, read_json, save_json
from autorerep.openlab import benchmark_score as score
from autorerep.openlab import (
    cycle,
    repoagent,
    repoexec,
    repojudge,
    reposamples,
    source_protocol,
)


@pytest.fixture
def study(tmp_path):
    ws = Workspace(tmp_path)
    folder = repoagent.source_dir(ws, "native")
    (folder / "source").mkdir(parents=True)
    (folder / "weights").mkdir()
    (folder / "weights" / "original.pt").write_bytes(b"test")
    repoexec.write(folder / "source", "pretrained.py", "pass")
    save_json(
        folder / "meta.json",
        {
            "goal": "Optimize",
            "metric": "accuracy",
            "title": "Original",
            "dataset": "reference",
            "reference_predictor": True,
        },
    )
    rows = np.arange(16)
    np.savez(
        folder / "data.npz",
        X=rows[:, None],
        y=rows % 2,
        role=np.repeat(["train", "val", "test"], [6, 2, 8]),
        groups=rows,
    )
    data = repojudge.validate(folder / "data.npz", "accuracy")
    save_json(
        folder / "manifest.json",
        [
            {"path": str(i), "role": str(role), "label": i % 2}
            for i, role in enumerate(data["role"])
        ],
    )
    (folder/"paper.txt").write_text("This is a 3-shot classification benchmark.",encoding="utf8")
    protocol = source_protocol.discover(
        folder, source_protocol.inputs(folder, data, "accuracy")
    )
    protocol.update(
        status="confirmed",
        constraints={"seed": 1, "shots": 3, "metric": "accuracy", "test_batch_size": 4},
    )
    save_json(folder / "source_protocol.json", protocol)
    return ws, folder


def launch(ws):
    s = repoagent.create_study(
        ws,
        "native",
        repoagent.Start(goal="Optimize", gpu=False),
        workbench={"intent": "intervene"},
    )
    return repoagent.ProjectAgent(ws, None, s, Event())


def test_unregistered_native_split_exposes_fit_exploration_without_phantom_panels(
    study,
):
    ws, folder = study
    path = folder / "source_protocol.json"
    save_json(path, {**read_json(path), "status": "pending"})
    with pytest.raises(ValueError, match="Review the original"):
        launch(ws)
    agent = repoagent.ProjectAgent(ws,None,repoagent.create_study(
        ws, "native", repoagent.Start(goal="Observe",gpu=False),
        workbench={"intent":"analyze","exploration_only":True}),Event())
    assert not agent.s.get("benchmark")
    assert agent.s["source_protocol"]["comparison"]["observed"]["full_test"] is False
    for stage in ("Grounding", "Exploration", "Method Router", "Experiment"):
        agent.s["stage"] = stage
        tools = {t.name for t in cycle.available(agent, [])}
        assert "finish" in tools and not tools.intersection(
            {"verify", "evaluate", "test_hypothesis", "freeze_candidate"}
        )
        assert "No independent panels" in cycle.instruction(agent)
    assert not (folder / "holdout.json").exists()


def test_original_roles_and_blind_preview(study):
    ws, folder = study
    agent = launch(ws)
    s = agent.s
    assert (
        s["benchmark"]["train_count"] == 6 and s["benchmark"]["validation_count"] == 2
    )
    assert not s["panels"] and not s["hypothesis_panels"]
    assert s["seed"] == 1
    assert [p.name for p in (agent.base / "explore").iterdir()] == ["fit.npz"]
    with np.load(agent.base / "explore" / "fit.npz") as fit:
        np.testing.assert_array_equal(fit["X"].ravel(), np.arange(6))
    assert "manifest.json" not in repoexec.tree(agent.root)
    assert "original.pt" not in repoexec.tree(agent.root)
    with pytest.raises(HTTPException):
        reposamples.replay(agent.base, s, "F1", 0)
    assert not (folder / "holdout.json").exists()
    assert len(score.verify_inputs(agent)[2]) == 8
    s["project"]["metric"] = "mae"
    with pytest.raises(ValueError, match="metric"):
        score.verify_inputs(agent)


@pytest.mark.parametrize("name", ["shots", "role", "label", "count", "metric"])
def test_drift_caught_before_launch(study, name):
    ws, folder = study
    path = folder / "source_protocol.json"
    p = read_json(path)
    if name in ("role", "label"):
        rows = read_json(folder / "manifest.json")
        rows[-1][name] = "fit" if name == "role" else 0
        save_json(folder / "manifest.json", rows)
    elif name == "count":
        p["inputs"]["rows"]["target"] -= 1
    else:
        p["constraints"][name] = 4 if name == "shots" else "macro_f1"
    save_json(path, p)
    with pytest.raises(ValueError):
        launch(ws)
    assert not (folder / "holdout.json").exists()


@pytest.mark.parametrize("groups", [True, False])
def test_normalize_preserves_partition_order(tmp_path, groups):
    path = tmp_path / "source.npz"
    contents = {}
    for i, part in enumerate(("train", "val", "test")):
        contents["X_" + part] = np.array([[i + 7], [i + 4]])
        contents["y_" + part] = np.array([0, 1])
        if groups:
            contents["groups_" + part] = np.array([i, i])
    np.savez(path, **contents)
    assert repojudge.normalize_archive(path) is not groups
    data = repojudge.validate(path, "accuracy")
    assert list(data["role"]) == ["fit"] * 2 + ["diagnosis"] * 2 + ["target"] * 2
    assert list(data["X"].ravel()) == [7, 4, 8, 5, 9, 6]
    assert len(np.unique(data["groups"])) == (3 if groups else 6)
    assert (tmp_path / "source-partitions.npz").is_file()


def test_no_cross_split_promotion_of_val_samples(tmp_path):
    p = tmp_path / "data.npz"
    np.savez(
        p,
        X=np.ones((4, 2)),
        y=np.arange(4) % 2,
        role=["train", "train", "val", "test"],
        groups=[0, 1, 0, 2],
    )
    with pytest.raises(ValueError, match="同一组"):
        repojudge.validate(p, "accuracy")


@pytest.mark.parametrize("metric", ["psnr", "mae", "mse", "miou"])
def test_nonclassification_uses_original_measure_and_resampled_groups(metric):
    if metric in ("miou", "psnr"):
        y = np.zeros((6, 12, 12))
        y[:, :5] = 1.0
        original = 1 - y
        candidate = np.abs(y - 0.02)
    else:
        y = np.linspace(0, 1, 6)
        original = y + 3.0
        candidate = y + 0.1
    out = score.numeric_paired(y, original, candidate, np.arange(6) // 2, metric)
    assert out["groups"] == 3 and out["p_value"] is None
    assert out["delta"] > 0 and out["low"] > 0
    assert out["metric"] == metric and out["improved"] == 6


def test_paired_statistics():
    y = np.arange(10) % 2
    truth = np.eye(2)[y] * 0.8 + 0.1
    baseline = truth.copy()
    baseline[:7] = baseline[:7, ::-1]
    result = score.paired(y, baseline, truth, np.arange(10), ["A", "B"])
    assert result["delta"] == 0.7
    assert result["p_value"] == pytest.approx(0.015625)
    assert result["improved"] == 7 and result["harmed"] == 0
    assert result["candidate"]["macro_f1"] == 1 and result["low"] > 0
    grouped = score.paired(y, truth, truth, np.arange(10) // 2, [])
    assert grouped["delta"] == grouped["low"] == grouped["high"] == 0
    assert grouped["p_value"] is None
    with pytest.raises(ValueError):
        score.paired(y, baseline, truth * 2, np.arange(10), [])


def test_unregistered_change_to_test_pixels(study):
    ws, _ = study
    agent = launch(ws)
    path = agent.base / "private" / "data.npz"
    with np.load(path) as x:
        data = dict(x)
    data["X"][-1] += 1
    np.savez(path, **data)
    with pytest.raises(ValueError, match="differ"):
        score.verify_inputs(agent)


def test_freeze_and_blind_original_replay(study, monkeypatch):
    ws, folder = study
    agent = launch(ws)
    s = agent.s
    # Pre-diagnostic studies keep the historical two-tool path when resumed.
    s["benchmark"].pop("inquiry")
    calls = []

    def run(tree, command, resources, readonly, prediction_file):
        with np.load(readonly["data"] / "query.npz") as q:
            assert set(q.files) == {"X"}
            x = q["X"].ravel()
        is_check = "CHECK=True" in command
        arm = "candidate" if "ARM='candidate'" in command else "baseline"
        assert not (tree / "prior.npy").exists()
        assert ("candidate.py" in repoexec.tree(tree)) == (arm == "candidate")
        if arm == "candidate":
            with np.load(readonly["data"] / "fit.npz") as d:
                assert d["X"].max() < 6
                if not is_check:
                    assert len(d["X"]) == 6
        else:
            assert not (readonly["data"] / "fit.npz").exists()
        if is_check:
            assert x.max() < 6
        else:
            assert list(x) == list(range(8, 16))
        pred = np.eye(2)[x % 2] * 0.8 + 0.1
        if arm == "baseline":
            pred[:2] = pred[:2, ::-1]
        arrays = {arm: pred}
        if is_check:
            arrays["reordered"] = pred[::-1][1:]
        np.savez(prediction_file, **arrays)
        calls.append((arm, is_check))
        return {
            "seconds": 0.2,
            "device": "cpu",
            "peak_mb": None,
            "loaded_parameters": 7,
            "executed_files": ["pretrained.py"],
            "checkpoint_loaded": True,
            "returncode": 0,
        }

    monkeypatch.setattr(repoexec, "run", run)
    s["commands"] = [{"returncode": 0}]
    s["stage"] = "Experiment"
    repoexec.write(agent.root, "candidate.py", "pass")
    np.save(agent.root / "prior.npy", np.ones(1))
    tools = {t.name: t for t in cycle.available(agent, [])}
    assert "evaluate" not in tools and "verify" not in tools
    tools["check_candidate"].invoke({})
    assert not (folder / "holdout.json").exists()
    cfg = {
        "title": "local",
        "description": "candidate",
        "commands": [1],
        "limitations": "test",
    }
    repoexec.write(agent.root, "candidate.py", "pass\n")
    with pytest.raises(ValueError, match="final candidate"):
        tools["freeze_candidate"].invoke(cfg)
    repoexec.write(agent.root, "candidate.py", "pass")
    tools["freeze_candidate"].invoke(cfg)
    assert s["benchmark"]["status"] == "frozen"
    result = score.evaluate(agent)
    assert score.evaluate(agent) == result
    assert result["n"] == 8 and result["improved"] == 2
    assert calls == [("candidate", True), ("baseline", False), ("candidate", False)]
    assert not s["validated"]
    with pytest.raises(HTTPException):
        reposamples.replay(agent.base, s, "F1", 0)
    s["benchmark"].update(result=result, status="scored")
    view = reposamples.replay(agent.base, s, "F1", 7)
    assert view["truth"] == [1] and view["input"] == [15]
    assert set(view["arms"]) == {"baseline", "candidate"}
    assert "benchmark" not in launch(ws).s
