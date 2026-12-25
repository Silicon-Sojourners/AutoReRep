"""Offline verification, including unavailable partitions and altered evidence."""

import json
from pathlib import Path

import numpy as np
import pytest

from autorerep.local import read_json, save_json
from autorerep.openlab import repoaudit, taskstudy
from tools import check_repositories as verify

RID = "1" * 32


@pytest.fixture
def study(tmp_path):
    root = tmp_path / "project-runs" / RID
    project = tmp_path / "projects" / "repo"
    save_json(project / "meta.json", {"dataset_owner": "benchmark"})
    save_json(tmp_path / "projects" / "benchmark" / "holdout.json", {"study_id": RID, "source": "E1"})
    (root / "original").mkdir(parents=True)
    (root / "original" / "main.py").write_text("raise ValueError('never run')")
    (root / "original" / "train.py").write_text("pass")
    (root / "private").mkdir()
    (root / "private" / "data.npz").write_bytes(b"unreadable")
    (root / "work").mkdir()
    resources = {"gpu": True, "cpus": 2, "memory_mb": 4096, "image": "local"}
    s = {
        "id": RID,
        "project": {"id": "repo", "dataset": "test", "metric": "mse"},
        "goal": "Improve",
        "status": "completed",
        "model": "offline-test",
        "elapsed": 1.1,
        "panels": 2,
        "usage": {"requests": 1, "tokens": 11},
        "calls": [{"model": "offline-test", "role": "PI", "tools": ["plan"], "tokens": 11}],
        "commands": [{"output": "private output", "returncode": 0, "executed_files": ["train.py"]}],
        "evaluations": [],
        **resources,
    }
    for i, name in enumerate(("E1", "E2", "T1")):
        folder = root / name
        tree = folder / "tree"
        tree.mkdir(parents=True)
        (tree / "main.py").write_text("raise ValueError('never run')")
        (tree / "train.py").write_text("m=1")
        (tree / "extra.py").write_text("m=2")
        target = name == "T1"
        family = 1 if target else 2
        stage = "target" if target else "diagnosis"
        ids = np.arange(22) + i * 22
        groups = ids // 2
        y = np.linspace(0.5, 1, 22)
        outputs = {
            "candidate": y,
            "baseline": y + 1,
            "reference": y + 2,
            "control": y + (0.5 if name == "E2" else 1),
        }
        raw = {**outputs, "candidate_signal": y, "control_signal": 2 * y}
        np.savez_compressed(folder / "raw.npz", **raw)
        np.savez_compressed(folder / "matrix.npz", **raw, truth=y, index=ids, groups=groups)
        proposal = {"id": name, "units": ["unit"], "sign": "lower", "command": "python main.py"}
        if target:
            proposal["from"] = "E1"
        log = [
            {
                "stage": key,
                "returncode": 0,
                "device": "test",
                "seconds": 1.0,
                "peak_mb": 2,
                "executed_files": ["main.py", "train.py", "extra.py"],
            }
            for key in (["target"] if target else ["pilot", "permutation", "diagnosis"])
        ]
        guard = {"mae": 0.0}
        protocol = {
            "study_id": RID,
            "stage": stage,
            "metric": "mse",
            "family": family,
            "seed": 17,
            "guards": guard,
            "resources": resources,
            "proposal": proposal,
            "ids": ids.tolist(),
            "telemetry": log[:-1],
        }
        audit = repoaudit.audit("mse", outputs, y, groups, family, target)
        prediction = taskstudy.score_prediction("lower", raw, groups, 17, family)
        audit.update(
            **proposal,
            stage=stage,
            guard_checks=audit["guards"],
            guards=guard,
            mechanism=prediction["state"],
            prediction_test=prediction,
            telemetry=log,
        )
        save_json(folder / "audit.json", audit)
        save_json(folder / "telemetry.json", log)
        save_json(folder / "protocol.json", protocol)
        s["evaluations"].append({**audit, "analysis": "post-hoc interpretation"})
    save_json(root / "study.json", s)
    return root


def test_complete_cli_reads_only_activated_evidence(study, tmp_path, monkeypatch):
    normal_open, normal_iter = Path.open, Path.iterdir

    def opened(path, *args, **kwargs):
        assert "private" not in path.parts and "work" not in path.parts
        assert not (path.is_relative_to(study) and args and args[0] not in ("r", "rb"))
        return normal_open(path, *args, **kwargs)

    def entries(path):
        assert "private" not in path.parts and path != study
        return normal_iter(path)

    monkeypatch.setattr(Path, "open", opened)
    monkeypatch.setattr(Path, "iterdir", entries)
    monkeypatch.setenv("AUTOREREP_HOME", str(tmp_path))
    out = tmp_path / "summary.json"
    verify.main(["--output", str(out), RID])
    result = read_json(out)
    assert result["summary"]["metrics"] == 36 and result["summary"]["independent_support"] == 1
    assert "private output" not in json.dumps(result)
    trials = result["studies"][0]["trials"]
    assert trials[-1]["pair"]["selected"] == "E1"
    assert trials[-1]["execution"]["author_unchanged"] == ["main.py"]
    assert trials[-1]["execution"]["author_modified"] == ["train.py"]
    assert trials[-1]["execution"]["added"] == ["extra.py"]
    assert trials[0]["descriptive"]["control"]["benefited"] == 11
    assert trials[0]["prediction"]["state"] == "exploratory"


def test_only_listed_results_are_replayed(study, monkeypatch):
    s = read_json(study / "study.json")
    s["evaluations"] = s["evaluations"][:1]
    save_json(study / "study.json", s)
    normal = Path.open

    def guard(path, *args, **kwargs):
        assert not {"E2", "T1", "projects", "private", "work"}.intersection(path.parts)
        return normal(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    assert len(verify.verify(study)["trials"]) == 1


@pytest.mark.parametrize(
    "change",
    ["scores", "direction", "comparisons", "guard_checks", "reviewed", "mechanism", "prediction_test"],
)
def test_changed_record_fails_even_if_journal_matches(study, change):
    s = read_json(study / "study.json")
    a = read_json(study / "E1" / "audit.json")
    if change == "scores":
        a[change]["candidate"] += 0.001
    elif change in ("comparisons", "guard_checks"):
        a[change][0]["low"] += 0.001
    elif change == "prediction_test":
        a[change]["delta"] += 0.001
    else:
        a[change] = None
    s["evaluations"][0] = a
    save_json(study / "study.json", s)
    save_json(study / "E1" / "audit.json", a)
    with pytest.raises(ValueError, match="不一致"):
        verify.verify(study)


@pytest.mark.parametrize("change", ["tree", "resource", "selection", "activation", "raw", "overlap"])
def test_rejects_changed_pair_or_matched_samples(study, change):
    folder = study / "T1"
    if change == "tree":
        (folder / "tree" / "train.py").write_text("m=3")
    elif change == "resource":
        p = read_json(folder / "protocol.json")
        p["resources"]["image"] = "other"
        save_json(folder / "protocol.json", p)
    elif change == "selection":
        p = read_json(folder / "protocol.json")
        p["proposal"]["from"] = "E2"
        a = read_json(folder / "audit.json")
        a["from"] = "E2"
        s = read_json(study / "study.json")
        s["evaluations"][-1] = a
        save_json(folder / "audit.json", a)
        save_json(folder / "protocol.json", p)
        save_json(study / "study.json", s)
    elif change == "activation":
        save_json(
            study.parent.parent / "projects" / "benchmark" / "holdout.json",
            {"study_id": "other", "source": "E1"},
        )
    else:
        path = folder / ("raw.npz" if change == "raw" else "matrix.npz")
        with np.load(path) as raw:
            values = dict(raw)
        if change == "raw":
            values["candidate"] += 1
        else:
            values["groups"][:] = 0
        np.savez(path, **values)
    with pytest.raises(ValueError):
        verify.verify(study)


@pytest.mark.parametrize("metric", ["accuracy", "mae", "miou", "psnr"])
def test_breakdown_has_no_decision_role(metric):
    y = np.array([0, 1, 1, 0])
    candidate = np.array([0, 0, 1, 0])
    other = np.array([1, 1, 0, 0])
    if metric == "accuracy":
        candidate, other = np.eye(2)[candidate], np.eye(2)[other]
    else:
        y, candidate, other = [
            np.broadcast_to(arr[:, None, None], (4, 2, 7)) for arr in (y, candidate, other)
        ]
    result = verify.breakdown(
        metric,
        {"candidate": candidate, "baseline": other, "control": other, "reference": other},
        y,
        np.arange(4),
        "ETTm1",
    )
    for v in result.values():
        assert (v["benefited"], v["worsened"], v["tied"]) == (2, 1, 1)
        assert "eligible" not in v
        if metric == "accuracy":
            assert (v["rescued"], v["lost"], v["prediction_changed"]) == (2, 1, 3)
        if metric == "mae":
            assert list(v["mae_reduction"]) == list(verify.ETT)
            assert v["mae_reduction"]["MULL"] == 0.25
