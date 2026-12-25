"""The shell never gets the formal truth, even when an interrupted study resumes."""

from zipfile import ZipFile

import numpy as np
import pytest

from autorerep.local import read_json, save_json
from autorerep.openlab import repoexec, repojudge, sandbox


def dataset():
    labels = np.arange(60) / 30.0
    return {
        "X": np.column_stack((labels, labels**2)),
        "y": labels,
        "role": np.repeat(repojudge.ROLES, [10, 6, 28, 16]),
        "groups": np.arange(60) // 2,
        "aux_grid": np.array([2, 4, 5]),
    }


def init(source, base):
    work = base / "work"
    work.mkdir(parents=True)
    repoexec.write(work, "run.py", "print(1)")
    count = repojudge.setup(source, base, 3, "mse")
    return {"id": base.name, "project": {"metric": "mse"}, "panels": count, "evaluations": []}


@pytest.fixture
def case(tmp_path):
    source = tmp_path / "project"
    source.mkdir()
    np.savez(source / "data.npz", **dataset())
    base = tmp_path / "study"
    study = init(source, base)
    proposal = {
        "id": "E1",
        "node": "h1",
        "claim": "test",
        "prediction": "positive",
        "alternative": "test",
        "control": "offset",
        "reference": "other offset",
        "command": "python run.py",
        "sign": "higher",
        "units": ["paper"],
        "rationale": "test",
    }
    return source, base, study, proposal


def test_setup_preserves_groups_and_exposes_only_exploratory_data(case):
    source, base, study, _ = case
    assert study["panels"] == 1  # 14 groups cannot supply 3 independently sized panels.
    assert repojudge.setup(base / "missing", base / "empty", 1, "mse") == 0
    assert {p.name for p in (base / "explore").iterdir()} == {"fit.npz", "pilot.npz"}
    data = dataset()
    for key in ("fit", "pilot"):
        with np.load(base / "explore" / (key + ".npz")) as exposed:
            assert set(exposed.files) == {"X", "y", "aux_grid"}
            np.testing.assert_array_equal(exposed["y"], data["y"][data["role"] == key])
            np.testing.assert_array_equal(exposed["aux_grid"], data["aux_grid"])
    for key, role in (("E1", "diagnosis"), ("T1", "target")):
        index = np.load(base / "private" / f"{key}.npy")
        np.testing.assert_array_equal(index, np.flatnonzero(data["role"] == role))
    assert not (source / "holdout.json").exists()


def test_disjoint_stratified_panels(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    x = np.arange(80)
    np.savez(
        source / "data.npz",
        X=x[:, None],
        y=x % 3,
        role=np.repeat(repojudge.ROLES, [10, 10, 42, 18]),
        groups=x,
    )
    assert repojudge.setup(source, tmp_path, 3, "accuracy") == 3
    ids = [np.load(tmp_path / "private" / f"E{i}.npy") for i in range(1, 4)]
    assert all(set(x[p] % 3) == {0, 1, 2} for p in ids)
    np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(20, 62))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("X", np.array([None] * 60)),
        ("X", np.ones(4)),
        ("y", np.ones(60) * np.nan),
        ("groups", np.zeros(60, dtype=int)),
        ("groups", np.arange(60, dtype=float)),
        ("aux_table", np.arange(60)),
        ("role", np.zeros(60, dtype=int)),
        ("role", np.array(["fit"] * 60)),
        ("test_truth", np.zeros(60)),
    ],
)
def test_validate_rejects_unsafe_data(tmp_path, field, value):
    path = tmp_path / "bad.npz"
    np.savez(path, **{**dataset(), field: value})
    with pytest.raises(ValueError):
        repojudge.validate(path, "mse")


def test_rejects_claimed_size_larger_than_archive(tmp_path):
    path = tmp_path / "bad.npz"
    with ZipFile(path, "w") as packet, packet.open("X.npy", "w") as stream:
        np.lib.format.write_array_header_1_0(
            stream, {"shape": (2**50,), "descr": "<f4", "fortran_order": False}
        )
    with pytest.raises(ValueError, match="尺寸"):
        repojudge.validate(path, "mse")


def fake_executor(calls, mode="normal"):
    def fake(root, command, resources, *, readonly, prediction_file):
        assert set(readonly) == {"data"}
        assert {f.name for f in readonly["data"].iterdir()} == {"fit.npz", "query.npz"}
        assert not (root / "predictions.npz").exists()
        assert not (root / "leftover.txt").exists()
        assert not prediction_file.exists() and not prediction_file.is_relative_to(root)
        with np.load(readonly["data"] / "fit.npz") as fit, np.load(readonly["data"] / "query.npz") as query:
            assert set(fit.files) == {"X", "y", "aux_grid"}
            assert set(query.files) == {"X", "aux_grid"}
            np.testing.assert_array_equal(query["aux_grid"], [2, 4, 5])
            x = query["X"][:, 0]
        calls.append((command, resources, repoexec.read(root, "run.py"), x.copy()))
        err = mode == "failure" and len(x) == 28
        if mode != "stale":
            candidate = x + x.mean() if mode == "mean" else x
            values = {
                "candidate": candidate,
                "control": x if mode == "equal" else x + 1,
                "reference": x + 3,
                "baseline": x + 2,
                "candidate_signal": x if mode != "position" else np.arange(len(x)),
                "control_signal": -x,
            }
            if mode == "bad_signal":
                values["control_signal"] = x[:, None]
            np.savez(prediction_file, **values)
        return {
            "returncode": 9 if err else 0,
            "output": "private debug output",
            "device": "cpu",
            "seconds": 0.1,
            "peak_mb": None,
            "executed_files": ["run.py"],
        }

    return fake


def test_independent_execution_and_frozen_target(case, monkeypatch):
    source, base, study, proposal = case
    calls = []
    monkeypatch.setattr(repoexec, "run", fake_executor(calls))
    result = repojudge.judge(*case, {"cpus": 2})
    assert result["verdict"] == "supported" and result["reviewed"] and result["eligible"]
    assert result["level"] == "F" and result["mechanism"] == "exploratory"
    assert result["guards"] == {"mae": 0.0} and result["guard_checks"][0]["passed"]
    assert len(calls) == 3 and len(calls[1][3]) < len(calls[0][3])
    assert result["telemetry"][-1]["executed_files"] == ["run.py"]
    assert "private debug" not in str(result)
    assert repoexec.tree(base / "work") == ["run.py"]
    assert not (source / "holdout.json").exists()
    repoexec.write(base / "work", "run.py", "print(2)")
    trial = {"id": "T1", "from": "E1", "command": "false"}
    with pytest.raises(ValueError, match="resources"):
        repojudge.judge(source, base, study, trial, {"cpus": 4})
    assert not (source / "holdout.json").exists()
    target = repojudge.judge(source, base, study, trial, {"cpus": 2})
    assert target["level"] == "A" and target["reviewed"]
    assert calls[-1][:3] == ("python run.py", {"cpus": 2}, "print(1)")
    assert target["n"] == 16 and len(calls) == 4
    np.testing.assert_array_equal(calls[-1][3], dataset()["X"][-16:, 0])
    assert read_json(source / "holdout.json")["study_id"] == study["id"]
    with np.load(base / "T1" / "matrix.npz") as matrix:
        np.testing.assert_array_equal(matrix["truth"], dataset()["y"][-16:])
    # Reopen the registered result, then test another study against the same source.
    assert repojudge.judge(source, base, study, trial, {}) == target
    other = base.parent / "another"
    new = init(source, other)
    repojudge.judge(source, other, new, proposal, {})
    blocked = repojudge.judge(source, other, new, trial, {})
    assert blocked["verdict"] == "invalid" and "已使用" in blocked["reason"]
    assert len(calls) == 7


@pytest.mark.parametrize(
    ("mode", "detail"),
    [
        ("mean", "换序"),
        ("equal", "agree within numerical tolerance"),
        ("position", "换序"),
        ("stale", "predictions.npz"),
        ("bad_signal", "一维"),
    ],
)
def test_bad_pilot_stays_repairable(case, monkeypatch, mode, detail):
    source, base, *_ = case
    np.savez(base / "work" / "predictions.npz", invalid=np.ones(6))
    monkeypatch.setattr(repoexec, "run", fake_executor([], mode))
    with pytest.raises(ValueError, match=detail):
        repojudge.judge(*case, {})
    assert not (base / "E1").exists() and not (source / "holdout.json").exists()
    monkeypatch.setattr(repoexec, "run", fake_executor([]))
    assert repojudge.judge(*case, {})["reviewed"]
    assert not (base / "E1" / "tree" / "predictions.npz").exists()


def test_invalid_formal_result_consumes_panel(case, monkeypatch):
    source, base, study, _ = case
    calls = []
    monkeypatch.setattr(repoexec, "run", fake_executor(calls, "failure"))
    result = repojudge.judge(*case, {})
    assert result["verdict"] == "invalid" and "退出码 9" in result["reason"]
    assert "private debug" not in str(result)
    assert result == repojudge.judge(*case, {}) and len(calls) == 3
    with pytest.raises(ValueError, match="未满足"):
        repojudge.judge(source, base, study, {"id": "T1", "from": "E1"}, {})
    assert not (source / "holdout.json").exists()


@pytest.mark.parametrize("raw_saved", [True, False])
def test_interrupted_judgment_never_queries_again(case, monkeypatch, raw_saved):
    _, base, _, proposal = case
    calls = []
    monkeypatch.setattr(repoexec, "run", fake_executor(calls))
    original = repojudge.judge(*case, {})
    (base / "E1" / "audit.json").unlink()
    if not raw_saved:
        (base / "E1" / "raw.npz").unlink()
    proposal.update(command="echo tampered", sign="lower")
    repeated = repojudge.judge(*case, {})
    assert len(calls) == 3
    if raw_saved:
        assert original == repeated
    else:
        assert repeated["verdict"] == "invalid" and "中断" in repeated["reason"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 18),
        ("guards", {"mae": 1.0}),
        ("metric", "mae"),
        ("family", 4),
        ("resources", {"gpu": True}),
    ],
)
def test_protocol_drift_never_reopens_query_or_rescores(case, monkeypatch, field, value):
    source, base, study, _ = case
    calls = []
    monkeypatch.setattr(repoexec, "run", fake_executor(calls))
    result = repojudge.judge(*case, {})
    path = base / "E1" / "protocol.json"
    save_json(path, {**read_json(path), field: value})
    # Existing evidence is immutable. A future attempt to pair or replay must fail.
    assert repojudge.judge(*case, {}) == result
    with pytest.raises(ValueError, match=field):
        repojudge.judge(source, base, study, {"id": "T1", "from": "E1"}, {})
    assert not (source / "holdout.json").exists()
    assert not (base / "T1").exists()
    (base / "E1" / "audit.json").unlink()
    monkeypatch.setattr(repojudge.repoaudit, "audit", lambda *a: pytest.fail("must not rescore"))
    replay = repojudge.judge(*case, {})
    assert replay["verdict"] == "invalid" and field in replay["reason"]
    assert len(calls) == 3


def test_updated_guard_policy_cannot_change_previous_trial(case, monkeypatch):
    source, base, study, _ = case
    calls = []
    monkeypatch.setattr(repoexec, "run", fake_executor(calls))
    original = repojudge.judge(*case, {})
    monkeypatch.setitem(repojudge.repoaudit.GUARDS, "mse", {"mae": 0.1})
    with pytest.raises(ValueError, match="guards"):
        repojudge.judge(source, base, study, {"id": "T1", "from": "E1"}, {})
    assert read_json(base / "E1" / "audit.json") == original
    assert not (source / "holdout.json").exists() and len(calls) == 3


@pytest.mark.parametrize("drift", ["none", "parent", "target", "marker"])
def test_replay_of_target_checks_the_original_pair(case, monkeypatch, drift):
    source, base, study, _ = case
    calls = []
    monkeypatch.setattr(repoexec, "run", fake_executor(calls))
    repojudge.judge(*case, {})
    trial = {"id": "T1", "from": "E1"}
    target = repojudge.judge(source, base, study, trial, {})
    (base / "T1" / "audit.json").unlink()
    if drift == "parent":
        path = base / "E1" / "protocol.json"
        save_json(path, {**read_json(path), "resources": {"cpus": 3}})
    if drift == "target":
        path = base / "T1" / "protocol.json"
        save_json(path, {**read_json(path), "family": 5})
    if drift == "marker":
        save_json(source / "holdout.json", {"study_id": "other", "source": "E1"})
    replay = repojudge.judge(source, base, study, trial, {})
    assert len(calls) == 4
    if drift == "none":
        assert replay == target
    else:
        assert replay["verdict"] == "invalid" and "不一致" in replay["reason"]


def test_real_docker_private_across_all_stages(case):
    if not sandbox.capabilities(include_gpu=False).get("torch"):
        pytest.skip("requires local Linux torch image")
    source, base, study, _ = case
    repoexec.write(
        base / "work",
        "run.py",
        """
import numpy as np
from pathlib import Path
assert set(p.name for p in Path('/data').iterdir()) == {'query.npz','fit.npz'}
query=np.load('/data/query.npz')
assert set(query.files)=={'X','aux_grid'}
x=query['X'][:,0]
np.savez('predictions.npz',candidate=x,baseline=x+3,reference=x+2,control=x+1,
         candidate_signal=x,control_signal=-x)
Path('temporary.txt').write_text('query specific')
""",
    )
    assert repojudge.judge(*case, {})["verdict"] == "supported"
    target = repojudge.judge(source, base, study, {"id": "T1", "from": "E1"}, {})
    assert target["level"] == "A" and target["telemetry"][0]["executed_files"] == ["run.py"]
    assert repoexec.tree(base / "work") == ["run.py"]
    assert repoexec.tree(base / "E1" / "tree") == repoexec.tree(base / "T1" / "tree") == ["run.py"]
