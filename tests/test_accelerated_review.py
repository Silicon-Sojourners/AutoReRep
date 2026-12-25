"""Read-only CUDA replay of frozen scores, isolated from researcher code."""

import json
import os

import numpy as np
import pytest

from autorerep.local import save_json
from autorerep.openlab import registered, repoexec
from autorerep.openlab.accelerated_review import review


def freeze(base, metric):
    options = {}
    if metric == "top1":
        y = np.array([0, 1, 0, 1])
        p = np.array([[1, 2], [2, 2], [3, 1], [0, 3]])
        q = np.array([[2, 1], [1, 2], [0, 3], [0, 5]])
        options["scales"] = [0.9, 1.5]
    elif metric == "mae":
        y = np.array([[1.0, 1, 0], [4, 0, 3], [0, 2, 4]])
        p, q = y + 1.0, y + [[2, 0, 0], [2, 2, 2], [1, 1, 1]]
    else:
        y = np.array([[[1, 1], [0, 1]], [[0, 0], [0, 0]], [[1, 1], [1, 1]]])
        p, q = y.astype(float), y.astype(float)
        p[0, 0, 0] = 0.49
        q[2, 0, 0] = 0.0
        q[0, 0, 0] = 0.5
    groups = np.arange(len(y))
    f = registered.metric_module(metric).compare(
        metric, groups, y, p, q, groups, final=True, **options
    )
    f.update(n=len(y), n_groups=len(y), scope="target")
    b = {
        "metric": metric,
        "test_count": len(y),
        "final": f,
        "selected": "D1",
        "trials": [{"id": "D1", "result": {"details": options}}],
    }
    s = {
        "id": base.name,
        "project": {"holdout_used": True, "id": "sample"},
        "status": "completed",
        "study_results": b,
        "resources": {
            "gpu": True,
            "gpu_memory_mb": 1024,
            "memory_mb": 3072,
            "timeout": 90,
        },
    }
    folder = base / "private/predictions"
    folder.mkdir(parents=True)
    np.save(folder / "reference-target.npy", p)
    np.save(folder / "I1.npy", q)
    np.savez(folder.parent / "target.npz", y=y, groups=groups)
    save_json(folder.parent / "I1.json", {"selected": "D1", "result": f})
    save_json(base / "run.json", s)
    return s


@pytest.mark.parametrize(
    "issue", ["running", "unopened", "wrong_id", "different_selection", "calibration"]
)
def test_refuse_before_target_access(tmp_path, monkeypatch, issue):
    s = freeze(tmp_path, "top1")
    if issue == "unopened":
        s["project"]["holdout_used"] = False
    elif issue == "wrong_id":
        s["id"] = "another"
    elif issue == "running":
        s["status"] = "running"
    elif issue == "different_selection":
        s["study_results"]["selected"] = "D2"
    else:
        s["study_results"]["trials"][0]["result"]["details"]["scales"] = [1, 1]
    monkeypatch.setattr(
        np, "load", lambda *a, **kw: pytest.fail("unexpected label access")
    )
    with pytest.raises(ValueError):
        review(tmp_path, s)


@pytest.mark.parametrize("issue", ["visible_only", "bad_score", "bad_guard", "wins"])
def test_requires_gpu_telemetry_and_exact_aggregates(tmp_path, monkeypatch, issue):
    s = freeze(tmp_path, "mae")
    f = s["study_results"]["final"]

    def fake(root, command, resources, *, readonly):
        assert set(readonly) == {"truth.npy", "reference.npy", "selected.npy"}
        assert {p.name for p in root.iterdir()} == {"config.json", "verify.py"}
        assert resources["gpu"] and command == "python verify.py"
        body = {
            "n": f["n"],
            "primary": [f["baseline"], f["candidate"]],
            "guard": f["details"]["peak_mae"].copy(),
            "wins": f["wins"],
            "losses": f["losses"],
        }
        if issue == "bad_guard":
            body["guard"][1] += 0.001
        if issue == "wins":
            body["wins"] += 1
        if issue == "bad_score":
            body["primary"] = [f["baseline"]]
        save_json(
            root / "review.json",
            {
                "device": "test gpu",
                "cuda_ms": 0 if issue == "visible_only" else 1,
                "allocated_bytes": 1024,
                "measurements": body,
            },
        )
        return {"seconds": 1, "returncode": 0, "device": "test gpu", "peak_mb": 1}

    monkeypatch.setattr(repoexec, "run", fake)
    result = review(tmp_path, s)
    assert not result["passed"] and sum(not v for v in result["matches"].values()) == 1


@pytest.mark.skipif(
    not os.getenv("AUTOREREP_TEST_GPU"), reason="local CUDA image required"
)
@pytest.mark.parametrize("metric", ["top1", "mae", "miou"])
def test_isolated_cuda_replay_matches_registered_host(tmp_path, metric):
    s = freeze(tmp_path, metric)
    snapshot = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    result = review(tmp_path, s)
    assert result["passed"], result
    assert result["cuda_ms"] > 0 and result["peak_mb"] > 0
    assert snapshot == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    json.dumps(result, allow_nan=False)


def test_no_target_needed_for_abstention(tmp_path, monkeypatch):
    s = freeze(tmp_path, "mae")
    folder = tmp_path / "private"
    fit = tmp_path / "explore"
    fit.mkdir()
    (folder / "target.npz").rename(fit / "fit.npz")
    (folder / "I1.json").unlink()
    s["project"]["holdout_used"] = False
    b = s["study_results"]
    result = b.pop("final")
    result["scope"] = "cross_fit"
    b.update(train_count=result["n"], status="closed")
    t = b["trials"][0]
    t.update(result=result, code="first source")
    save_json(folder / "D1.json", t)

    def check(root, command, resources, *, readonly):
        assert readonly["selected.npy"].name == "D1.npy"
        assert readonly["reference.npy"].name == "reference-fit.npy"
        raise RuntimeError("only fit data")

    monkeypatch.setattr(repoexec, "run", check)
    with pytest.raises(RuntimeError, match="only fit data"):
        review(tmp_path, s, trial_id="D1")
    t["code"] = "other"
    with pytest.raises(ValueError, match="receipt"):
        review(tmp_path, s, trial_id="D1")
    with pytest.raises(ValueError, match="sealed"):
        review(tmp_path, s)
