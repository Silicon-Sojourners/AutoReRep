"""Offline protocol tests with paired numeric observations and no model or GPU."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from autorerep.local import Workspace, read_json, save_json
from autorerep.openlab import hypothesis as lab
from autorerep.openlab import reposamples
from autorerep.server import create_app
from tools import check_cycle

SPEC = {
    "command": "python tool.py",
    "measurement": "Measured responses",
    "level": "F",
    "manipulation": "Perturb encoder",
    "specialist_min": 1.0,
    "confirmation_min": 1.0,
    "baseline_min": 0.1,
    "increment": 0.3,
    "control_tolerance": 0.04,
}


def readings(x):
    return {
        "specialist": 3 + np.sin(x) * 0.1,
        "confirmation": 1.5 + np.cos(x) * 0.09,
        "baseline": 0.5 + np.cos(x * 0.15) * 0.04,
        "control": 0.005 * np.sin(0.4 * x),
    }


def score(raw, groups):
    return lab.audit(raw, groups, dict(**SPEC, id="P1", family=2))


@pytest.mark.parametrize(
    "kind", ["constant", "copy", "affine", "negative", "duplicate_control"]
)
def test_copied_measurements_cannot_confirm(tmp_path, kind):
    rows = np.arange(12)
    r = readings(rows)
    if kind == "constant":
        r["control"][:] = 0
    if kind == "copy":
        r["confirmation"] = r["baseline"]
    if kind == "affine":
        r["confirmation"] = 5 * r["specialist"] - 10
    if kind == "negative":
        r["confirmation"] = 8 - r["specialist"]
    if kind == "duplicate_control":
        r["control"] = np.column_stack([r["control"], r["control"]])
    out = tmp_path / "out.npz"
    np.savez(out, **r)
    with pytest.raises(ValueError, match="separate observed"):
        lab.measurements(out, 12, 2 if kind == "duplicate_control" else 1)
    result = score(r, rows)
    assert result["validity"] == "X" and result["direction"] is None


def test_group_means_and_registered_limits():
    groups = np.repeat(np.arange(10), np.arange(1, 11))
    raw = readings(np.arange(len(groups)))
    positive = score(raw, groups)
    assert (positive["validity"], positive["direction"], positive["n_groups"]) == (
        "V",
        1,
        10,
    )
    for name, x in raw.items():
        assert positive["means"][name] == pytest.approx(
            np.mean([x[groups == g].mean() for g in range(10)])
        )
    assert score(raw, groups % 9)["validity"] == "U"
    raw["confirmation"] -= 1
    assert score(raw, groups)["direction"] == -1
    raw["control"] += 0.2
    assert score(raw, groups)["validity"] == "X"


def test_group_level_copy_is_not_confirmation():
    groups = np.repeat(np.arange(10), 2)
    raw = readings(np.arange(20))
    raw["confirmation"] = raw["specialist"] + np.tile([0.1, -0.1], 10)
    assert not lab.degeneracy(raw)
    assert score(raw, groups)["validity"] == "X"


@pytest.fixture
def study(tmp_path, monkeypatch):
    rid = "a" * 32
    base = tmp_path / "runs" / rid
    for name in ["work", "original", "private", "source"]:
        (base / name).mkdir(parents=True)
    for name in ["work", "original"]:
        (base / name / "tool.py").write_text("# author code\n", encoding="utf8")
    role = np.repeat(lab.repojudge.ROLES, [10, 6, 20, 4])
    groups = np.r_[np.arange(16), np.repeat(np.arange(16, 26), 2), np.arange(26, 30)]
    np.savez(
        base / "private" / "data.npz",
        X=np.arange(40),
        y=np.arange(40),
        groups=groups,
        role=role,
    )
    np.save(base / "private" / "P1.npy", np.arange(16, 36))
    p = {"id": "demo", "metric": "mse", "dataset": "fixture", "holdout_used": False}
    card = {
        "version": 1,
        "model": {"modifiable": ["encoder"]},
        "task": {"objective": "Improve"},
        "metric": "mse",
        "observations": [],
    }
    h = {"id": "H1", "site": "encoder", "status": "active"}
    methods = [
        {
            "method": f"M{i}",
            "unit": f"U{i}",
            "role": r,
            "level": "F",
            "status": "confirmed",
        }
        for i, r in enumerate(lab.KEYS[:3])
    ]
    route = dict(
        id="R1",
        hypothesis="H1",
        controls=["null"],
        methods=methods,
        **{m["role"]: m["method"] for m in methods},
    )
    resources = {"gpu": False, "cpus": 1, "memory_mb": 512}
    s = dict(
        id=rid,
        goal="Improve",
        project=p,
        usage={"tokens": 0, "requests": 0},
        events=[],
        commands=[],
        calls=[],
        status="paused",
        stage="Experiment",
        cards={m["unit"] + "/" + m["method"]: {} for m in methods},
        panels=1,
        hypothesis_panels=2,
        task_cards=[card],
        grounding=card,
        evidence=[],
        hypotheses=[h],
        evaluations=[],
        routes=[route],
        prerequisites=[],
        **resources,
    )
    save_json(base / "task-v1.json", card)
    save_json(base / "brief.json", {"goal": s["goal"], "source": p})
    agent = SimpleNamespace(
        s=s,
        root=base / "work",
        base=base,
        source=base / "source",
        runs=[],
        fault=None,
        save=lambda: None,
        resources=lambda: resources,
    )

    def guest(tree, command, config, *, readonly, prediction_file):
        assert set(readonly) == {"data"} and command == SPEC["command"]
        mount = readonly["data"]
        assert {p.name for p in mount.iterdir()} == {"fit.npz", "query.npz"}
        with np.load(mount / "fit.npz") as train, np.load(mount / "query.npz") as batch:
            x = batch["X"]
            assert set(batch.files) == {"X"} and np.array_equal(
                train["y"], np.arange(10)
            )
            assert np.all(x < 36)
        agent.runs.append(len(x))
        if len(x) == 20 and agent.fault:
            raise agent.fault
        raw = readings(x)
        if agent.fault == "bad_pilot":
            raw["baseline"][:] = 1
        if agent.fault == "reorder":
            raw["confirmation"] += np.arange(len(x))
        np.savez(prediction_file, **raw)
        return {
            "returncode": 0,
            "device": "cpu",
            "seconds": 0.2,
            "peak_mb": None,
            "output": "private-output",
            "executed_files": ["tool.py", "private-output.py"],
        }

    monkeypatch.setattr(lab.repoexec, "run", guest)
    return agent


def test_registered_cycle_replay_and_tamper_check(study, tmp_path, monkeypatch):
    event = lab.execute(study, SPEC)
    assert (
        event["gate"]
        and study.runs == [6, 5, 20]
        and "private-output" not in str(event)
    )
    assert event["telemetry"][-1]["executed_files"] == ["tool.py"]
    save_json(study.base / "run.json", study.s)
    # Replay after removing access to private inputs, no target or model execution.
    (study.base / "private").rename(study.base / "offline")
    monkeypatch.setattr(
        lab.repoexec, "run", lambda *_a, **_kw: pytest.fail("No execution")
    )
    report = check_cycle.report(tmp_path, [study.s["id"]])
    assert (
        report["summary"]["replayed"] == 1
        and report["studies"][0]["replayed_groups"] == 10
    )
    path = study.base / "P1" / "matrix.npz"
    with np.load(path) as data:
        values = dict(data)
    values["confirmation"] += 10
    np.savez(path, **values)
    with pytest.raises(ValueError, match="recomputed"):
        check_cycle.report(tmp_path, [study.s["id"]])


@pytest.mark.parametrize("fault", ["bad_pilot", "reorder"])
def test_failed_pilot_does_not_claim_or_consume_panel(study, fault):
    study.fault = fault
    with pytest.raises(ValueError):
        lab.execute(study, SPEC)
    assert (
        not (study.base / "P1").exists()
        and not (study.source / "assessment.json").exists()
    )


@pytest.mark.parametrize("interrupt", [True, False])
def test_resume_binds_original_route_without_rescoring(study, interrupt):
    before = deepcopy(study.s)
    if interrupt:
        study.fault = KeyboardInterrupt()
        with pytest.raises(KeyboardInterrupt):
            lab.execute(study, SPEC)
    else:
        lab.execute(study, SPEC)
    study.s = before
    study.s["hypotheses"].append({"id": "H2", "status": "active", "site": "projection"})
    study.s["routes"].append({"id": "R2", "hypothesis": "H2"})
    study.s["grounding"] = {"version": 2, "model": {"modifiable": ["projection"]}}
    study.s["task_cards"].append(study.s["grounding"])
    result = lab.execute(study, {**SPEC, "command": "different command"})
    assert (
        result["route"] == "R1"
        and result["hypothesis"] == "H1"
        and result["site"] == "encoder"
    )
    assert result["gate"] is (not interrupt)
    assert result["validity"] == ("X" if interrupt else "V")
    assert study.runs == [6, 5, 20]


def test_diagnosis_error_sealed_and_group_reuse_rejected(study):
    study.fault = ValueError("private-output")
    verdict = lab.execute(study, SPEC)
    assert (
        verdict["validity"] == "X"
        and not verdict["gate"]
        and "private-output" not in str(verdict)
    )
    np.save(study.base / "private" / "P2.npy", np.arange(16, 36))
    with pytest.raises(ValueError, match="already used"):
        lab.execute(study, SPEC)
    assert study.runs == [6, 5, 20]


def test_wrong_panel_registration_rejected(study):
    s = deepcopy(study.s)
    lab.execute(study, SPEC)
    study.s = s
    path = study.base / "P1" / "protocol.json"
    protocol = read_json(path)
    save_json(path, {**protocol, "study_id": "unrelated"})
    with pytest.raises(ValueError, match="frozen hypothesis"):
        lab.execute(study, SPEC)
    assert study.runs == [6, 5, 20]


def test_recovery_recomputes_the_audit_before_accepting_a_verdict(study):
    state = deepcopy(study.s)
    lab.execute(study, SPEC)
    study.s = state
    path = study.base / "P1" / "audit.json"
    save_json(path, {**read_json(path), "direction": -1})
    with pytest.raises(ValueError, match="frozen audit"):
        lab.execute(study, SPEC)
    assert not study.s["evidence"] and study.runs == [6, 5, 20]


def test_independent_checker_rejects_distinct_rows_from_a_used_group(study):
    event = lab.execute(study, SPEC)
    with pytest.raises(ValueError, match="Reused row or group"):
        check_cycle.mechanism(study.base, study.s, event, 1, {}, set(), {16})


def test_host_score_units_and_empty_foreground():
    y = np.array([[1, 2], [3, 4]])
    p = np.array([[1, 4], [2, 7]])
    np.testing.assert_allclose(lab.row_scores(y, p, "neg_mse"), [-2, -5])
    np.testing.assert_allclose(lab.row_scores(y, p, "neg_mae"), [-1, -2])
    prob = np.array([[0.8, 0.2], [0.0, 1.0]])
    np.testing.assert_allclose(
        lab.row_scores(np.array([1, 0]), prob, "neg_log_loss"), np.log([0.2, 1e-15])
    )
    masks = np.array([[[1, 1], [0, 0]], [[0, 0], [0, 0]]])
    pred = np.array([[[0.5, 0.4], [0.3, 0.1]], [[0.0, 0.0], [0.0, 0.0]]])
    for y, p in [(masks, pred), (masks[:, None], pred[:, None])]:
        np.testing.assert_allclose(lab.row_scores(y, p, "miou"), [7 / 12, 1.0])
    with pytest.raises(ValueError, match="normalized"):
        lab.row_scores(np.array([1, 0]), prob * 0.8, "neg_log_loss")
    with pytest.raises(ValueError, match="foreground probabilities"):
        lab.row_scores(masks, pred - 1, "miou")


@pytest.mark.parametrize(
    "scoring", ["neg_mse", "neg_mae", "neg_log_loss", "miou", "psnr"]
)
@pytest.mark.parametrize("k", [1, 2])
def test_private_prediction_scoring_and_replay(
    study, tmp_path, monkeypatch, scoring, k
):
    rng = np.random.default_rng(815)
    if scoring == "psnr":
        y = rng.uniform(size=(40, 3, 12, 12)).astype(np.float32)
        predictions = rng.uniform(size=(3 + 2 * k, *y.shape)).astype(np.float32)
        metric = "psnr"
    elif scoring == "miou":
        y = rng.integers(2, size=(40, 9, 13))
        predictions = rng.uniform(size=(3 + 2 * k, *y.shape))
        metric = "miou"
    elif scoring == "neg_log_loss":
        y = rng.integers(4, size=40)
        predictions = rng.dirichlet(np.ones(4), size=(3 + 2 * k, 40))
        metric = "accuracy"
    else:
        y = rng.normal(size=40)
        predictions = rng.normal(size=(3 + 2 * k, 40))
        metric = "mse"
    dataset = study.base / "private" / "data.npz"
    with np.load(dataset) as d:
        data = dict(d)
    np.savez(dataset, **{**data, "y": y})
    study.s["project"]["metric"] = metric
    study.s["grounding"]["metric"] = metric
    study.s["routes"][-1]["controls"] = ["a", "b"][:k]
    save_json(study.base / "task-v1.json", study.s["grounding"])
    save_json(
        study.base / "brief.json", {"goal": "Improve", "source": study.s["project"]}
    )

    def guest(tree, command, resources, *, readonly, prediction_file):
        mount = readonly["data"]
        assert {p.name for p in mount.iterdir()} == {"fit.npz", "query.npz"}
        with np.load(mount / "query.npz") as d:
            assert d.files == ["X"]
            idx = d["X"]
        assert np.all(idx < 36)
        study.runs.append(len(idx))
        vals = predictions[:, idx]
        outputs = dict(zip(lab.KEYS[:3], vals[:3], strict=False))
        for name, j in [("control", 3), ("control_reference", 3 + k)]:
            outputs[name] = vals[j] if k == 1 else vals[j : j + k].swapaxes(0, 1)
        np.savez(prediction_file, **outputs)
        return {
            "returncode": 0,
            "device": "cpu",
            "seconds": 0.1,
            "peak_mb": None,
            "executed_files": ["tool.py"],
            "output": "restricted-detail",
        }

    monkeypatch.setattr(lab.repoexec, "run", guest)
    spec = {**SPEC, "scoring": scoring}
    first = deepcopy(study.s)
    result = lab.execute(study, spec)
    assert study.runs == [6, 5, 20] and "restricted-detail" not in str(result)
    assert result["scoring"] == scoring and result["n_groups"] == 10
    assert not {"truth", "index", "groups", "control_reference"} & result.keys()
    raw = study.base / "P1" / "raw.npz"
    with np.load(raw) as saved:
        np.testing.assert_array_equal(saved["truth"], y[16:36])
        recorded = dict(saved)
    with np.load(study.base / "P1" / "matrix.npz") as matrix:
        scores = [lab.row_scores(y[16:36], p[16:36], scoring) for p in predictions]
        for j, arm in enumerate(lab.KEYS[:3]):
            np.testing.assert_allclose(matrix[arm], scores[j])
        expected = np.column_stack(
            [scores[3 + j] - scores[3 + k + j] for j in range(k)]
        )
        np.testing.assert_allclose(matrix["control"].reshape(20, k), expected)
    row = reposamples.replay(study.base, study.s, "P1", 19)
    assert row["input"] == [35] and row["control_count"] == k
    assert row["metric"] == scoring and row["arm_shape"] == predictions.shape[2:]
    assert row["truth"] == y[35].ravel().tolist()
    assert row["arms"] == {k: recorded[k][19].ravel().tolist() for k in lab.PREDICTIONS}
    save_json(study.base / "run.json", study.s)
    study.s = first
    assert lab.execute(study, SPEC)["scoring"] == scoring and study.runs == [6, 5, 20]
    (study.base / "private").rename(study.base / "offline")
    assert check_cycle.report(tmp_path, [study.s["id"]])["summary"]["replayed"] == 1
    recorded["specialist"] = recorded["specialist"][::-1]
    np.savez(raw, **recorded)
    with pytest.raises(ValueError, match="recorded predictions"):
        check_cycle.verify(study.base)


def test_gallery_uses_the_scored_extension_row_and_checks_pairing(study, tmp_path):
    s, root = study.s, study.base
    s["lab"] = {"kind": "autonomous"}
    s["panel_extension"] = {"original": 1}
    s["project"]["dataset"] = "NOAA GHCN-Daily · TMAX 2025"
    extension = root / "private" / "extension"
    extension.mkdir()
    folder = root / "P2"
    folder.mkdir()
    ids = np.arange(40, 50)
    np.save(extension / "P2.npy", ids)
    groups = 300 - np.arange(50)
    roles = np.repeat(
        ["fit", "pilot", "diagnosis", "target", "diagnosis"], [10, 6, 20, 4, 10]
    )
    x = np.asfortranarray(np.arange(50 * 128, dtype=np.float32).reshape(50, 128))
    dataset = extension / "extended.npz"
    # No private y array. Only raw.npz is a source of already scored labels.
    np.savez(dataset, X=x, groups=groups, role=roles)
    p = dict(
        **SPEC,
        study_id=s["id"],
        id="P2",
        family=2,
        seed=17,
        task_version=1,
        bundle=s["routes"][0],
        hypothesis=s["hypotheses"][0],
        scoring="neg_mae",
        ids=ids.tolist(),
    )
    save_json(folder / "protocol.json", p)
    rng = np.random.default_rng(8)
    y = rng.normal(size=(10, 8))
    arms = {k: rng.normal(size=y.shape) for k in lab.PREDICTIONS}
    for key in ("control", "control_reference"):
        arms[key] = arms[key][:, None]
    arms["control"] += 20  # A failed control is still a scored pair.
    raw = lab.score_predictions(arms, y, 1, "neg_mae")
    np.savez_compressed(folder / "raw.npz", truth=y, **arms)
    np.savez_compressed(folder / "matrix.npz", groups=groups[ids], index=ids, **raw)
    audit = lab.audit(raw, groups[ids], p)
    assert audit["validity"] == "X"
    save_json(folder / "audit.json", audit)
    evidence = dict(
        audit,
        id="P2",
        protocol="P2",
        kind="hypothesis",
        route="R1",
        hypothesis="H1",
        scoring="neg_mae",
    )
    s["evidence"] = [
        dict(evidence, id="P1", scoring="measured"),
        evidence,
        {"id": "P3", "kind": "hypothesis", "validity": "X"},
    ]
    ws = Workspace(tmp_path)
    ws.save(s)
    base = f"/api/projects/runs/{s['id']}/samples/"
    with TestClient(create_app(ws)) as client:
        for key in ("P1", "P3", "P4", "P0", "T1", "P2?index=10", "P2?index=-1"):
            assert client.get(base + key).status_code == 404
        path = base + "P2?index=9"
        row = client.get(path).json()
        assert row["input"] == x[49].tolist() and row["input_dtype"] == "float32"
        assert row["truth"] == y[9].tolist() and row["names"] == ["TMAX (°C)"]
        assert row["arm_shape"] == [8] and row["control_count"] == 1
        assert row["arms"] == {k: a[9].ravel().tolist() for k, a in arms.items()}
        assert ws.load(s["id"]) == s
        np.save(extension / "P2.npy", ids[::-1])
        assert client.get(path).status_code == 409
        np.save(extension / "P2.npy", ids)
        roles[49] = "target"
        np.savez(dataset, X=x, groups=groups, role=roles)
        assert client.get(path).status_code == 409
        roles[49] = "diagnosis"
        np.savez(dataset, X=x, groups=groups, role=roles)
        malformed = dict(raw, control=raw["control"][:, None])
        np.savez(folder / "matrix.npz", groups=groups[ids], index=ids, **malformed)
        assert client.get(path).status_code == 409
        np.savez(folder / "matrix.npz", groups=groups[ids], index=ids, **raw)
        assert client.get(path).status_code == 200
        arms["control_reference"][9] += 100
        np.savez_compressed(folder / "raw.npz", truth=y, **arms)
        assert client.get(path).status_code == 409
        ws.save({**s, "retired": True})
        assert client.get(path).status_code == 404


def test_query_order_check_compares_predictions_even_when_losses_are_equal(
    study, monkeypatch
):
    def guest(tree, command, resources, *, readonly, prediction_file):
        with np.load(readonly["data"] / "query.npz") as d:
            x = d["X"]
        v = readings(x)
        outputs = {k: x + a for k, a in v.items()}
        outputs["control_reference"] = x + np.cos(0.6 * x)
        if len(x) == 5:
            outputs["specialist"] = x - v["specialist"]
        np.savez(prediction_file, **outputs)
        return {"returncode": 0}

    monkeypatch.setattr(lab.repoexec, "run", guest)
    with pytest.raises(ValueError, match="specialist failed pilot"):
        lab.execute(study, {**SPEC, "scoring": "neg_mse"})
    assert not (study.base / "P1").exists()


def test_blocked_bootstrap_preserves_joint_resampling_and_tail(monkeypatch):
    matrix = np.random.default_rng(4).normal(size=(13, 11))
    n, width = matrix.shape
    tail = 0.025 / (5 * width)
    expected_draws = max(20000, int(np.ceil(10 / tail)))
    draws = np.empty((expected_draws, width))
    rng = np.random.default_rng(17)
    batch = 250000 // n
    for start in range(0, len(draws), batch):
        part = draws[start : start + batch]
        part[:] = rng.multinomial(n, np.full(n, 1 / n), size=len(part)) @ matrix / n
    expected = np.quantile(draws, [tail, 1 - tail], axis=0)
    chunk_shapes = []
    quantile = np.quantile

    def track(values, *args, **kwargs):
        chunk_shapes.append(values.shape)
        return quantile(values, *args, **kwargs)

    monkeypatch.setattr(np, "quantile", track)
    for limit in (width, 3, 1):
        chunk_shapes.clear()
        monkeypatch.setattr(lab, "BOOTSTRAP_CELLS", expected_draws * limit)
        lo, hi, total = lab.intervals(matrix, tail)
        assert total == expected_draws
        assert len(chunk_shapes) == int(np.ceil(width / limit))
        assert max(c for d, c in chunk_shapes if d == total) <= limit
        np.testing.assert_allclose([lo, hi], expected, atol=1e-14, rtol=1e-14)


def neutral_spec():
    raw = readings(np.arange(16, 36))
    return {
        **SPEC,
        "specialist_min": raw["specialist"].mean().item(),
        "confirmation_min": raw["confirmation"].mean().item(),
        "increment": (raw["specialist"] - raw["baseline"]).mean().item(),
        "neutral_band": 0.3,
    }


def test_neutral_is_optional_requires_all_three_intervals_and_keeps_direction_priority():
    raw = readings(np.arange(16, 36))
    p = neutral_spec()
    groups = np.repeat(np.arange(10), 2)

    def judge(spec):
        result = lab.audit(raw, groups, {**spec, "id": "P1", "family": 2})
        return result["validity"], result["direction"]

    assert judge(p) == ("V", 0)
    assert judge({**p, "neutral_band": 0.0}) == ("U", None)
    assert judge({**p, "neutral_band": 0.001}) == ("U", None)
    for key in ("specialist_min", "confirmation_min", "increment"):
        assert judge({**p, key: p[key] - 0.5}) == ("U", None)
    assert judge({**p, "baseline_min": 2.0}) == ("U", None)
    assert judge({**SPEC, "neutral_band": 10.0}) == ("V", 1)
    assert judge({**p, "confirmation_min": 1.7}) == ("V", -1)
    raw["control"] += 0.4
    assert judge(p) == ("X", None)


@pytest.mark.parametrize("band", [-0.01, np.nan, np.inf])
def test_reject_invalid_neutral_band_before_any_execution(study, band):
    with pytest.raises(ValueError, match="neutral band"):
        lab.execute(study, {**SPEC, "neutral_band": band})
    assert not study.runs


def test_neutral_replay_never_authorizes_intervention(study, tmp_path):
    state = deepcopy(study.s)
    result = lab.execute(study, neutral_spec())
    assert (result["validity"], result["direction"], result["gate"]) == ("V", 0, False)
    study.s = state
    replay = lab.execute(study, SPEC)
    assert replay == result and study.runs == [6, 5, 20]
    save_json(study.base / "run.json", study.s)
    row = check_cycle.report(tmp_path, [study.s["id"]])["studies"][0]["tests"][0]
    assert row["verified"] and row["neutral_band"] == 0.3 and not row["gate"]
    study.s["evidence"][0]["gate"] = True
    save_json(study.base / "run.json", study.s)
    with pytest.raises(ValueError, match="neutral result"):
        check_cycle.verify(study.base)
