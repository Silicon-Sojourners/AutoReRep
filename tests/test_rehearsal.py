"""Fit-only design feedback must not inspect or claim any scientific panel."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from autorerep.openlab import (
    hypothesis,
    rehearsal,
    repoaudit,
    repoexec,
    repojudge,
    taskstudy,
)

PLAN = {
    "command": "python measure.py",
    "level": "D",
    "measurement": "Estimate change per subject on the original response scale.",
    "manipulation": "",
    "specialist_min": -0.2,
    "confirmation_min": -0.25,
    "baseline_min": -1.0,
    "increment": 0.1,
    "control_tolerance": 0.05,
}


@pytest.fixture
def agent(tmp_path):
    source = tmp_path / "source"
    base = tmp_path / "study"
    source.mkdir()
    x = np.arange(82)
    np.savez(
        source / "data.npz",
        X=x,
        y=x,
        groups=x // 2,
        role=np.repeat(repojudge.ROLES, [32, 6, 20, 24]),
        aux_shape=np.array([3, 4]),
    )
    repojudge.setup(source, base, 1, "mse")
    # Every non-fit file is unavailable, including pilot labels and hidden row maps.
    for path in (base / "private").iterdir():
        if path.name != "fit_groups.npy":
            path.unlink()
    (base / "explore" / "pilot.npz").unlink()
    work = base / "work"
    work.mkdir()
    (work / "measure.py").write_text("# experiment")
    (work / "predictions.npz").write_bytes(b"stale")
    return SimpleNamespace(
        base=base,
        root=work,
        resources=lambda: {"gpu": False},
        s={
            "project": {"metric": "mse"},
            "routes": [{"controls": ["scale", "phase"]}],
            "evidence": [],
        },
    )


def readings(x):
    return {
        "specialist": 0.1 + 0.01 * np.sin(x),
        "confirmation": 0.2 + 0.02 * np.cos(x),
        "baseline": 0.5 + 0.02 * np.cos(x / 3),
        "control": np.column_stack([0.2 + 0.04 * np.sin(x / 2), 0.01 * np.sin(x / 5)]),
    }


def guest(calls, *, supervised=False, unstable=False):
    def run(tree, command, resources, *, readonly, prediction_file):
        assert not resources["gpu"] and command == PLAN["command"]
        assert not (tree / "predictions.npz").exists()
        mount = readonly["data"]
        with np.load(mount / "fit.npz") as fit, np.load(mount / "query.npz") as query:
            assert set(query.files) == {"X", "aux_shape"}
            x = query["X"]
            assert x.max() < 32 and fit["X"].max() < 32
            assert not set(fit["X"] // 2) & set(x // 2)
            calls.append((fit["X"], x))
            outputs = readings(x)
            if unstable:
                outputs["confirmation"] += np.arange(len(x))
            if supervised:
                for k in hypothesis.KEYS[:3]:
                    outputs[k] += x
                outputs["control_reference"] = np.repeat(x[:, None], 2, axis=1) + 1
                outputs["control"] += outputs["control_reference"]
            np.savez(prediction_file, **outputs)
        return {"returncode": 0, "executed_files": ["measure.py"]}

    return run


@pytest.mark.parametrize("mode", ["measured", "neg_mae"])
def test_rehearse_runs_the_blind_program_without_spending_a_panel(
    agent, monkeypatch, mode
):
    calls = []
    before = deepcopy(agent.s)
    monkeypatch.setattr(repoexec, "run", guest(calls, supervised=mode == "neg_mae"))
    result = rehearsal.rehearse(agent, dict(PLAN, scoring=mode))
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0][0], calls[1][0])
    np.testing.assert_array_equal(calls[0][1][::-1][:-1], calls[1][1])
    assert result["query_rows"] == 8 and result["query_groups"] == 4
    assert result["train_rows"] == 24
    assert "pairing" in result and not {"gate", "validity", "direction"} & result.keys()
    assert agent.s == before and not (agent.base / "P1").exists()
    assert (agent.root / "predictions.npz").read_bytes() == b"stale"
    assert result["telemetry"][0]["executed_files"] == ["measure.py"]
    assert "control_1" in str(result["concerns"])
    c = result["readings"]["control_1"]
    assert c["comparison"] == "scale"
    assert c["upper_margin" if mode == "measured" else "lower_margin"] < 0
    assert result["readings"]["control_2"]["comparison"] == "phase"


def test_non_exchangeable_code_never_becomes_evidence(agent, monkeypatch):
    monkeypatch.setattr(repoexec, "run", guest([], unstable=True))
    with pytest.raises(
        ValueError, match=r"confirmation failed fit reorder/delete.*rows differ"
    ):
        rehearsal.rehearse(agent, PLAN)
    assert not agent.s["evidence"] and not (agent.base / "P1").exists()


@pytest.mark.parametrize(
    "mode,ceiling",
    [
        ("neg_log_loss", 0),
        ("neg_mse", 0),
        ("neg_mae", 0),
        ("accuracy", 1),
        ("miou", 1),
        ("psnr", 120),
    ],
)
def test_impossible_arm_scores_are_detected_before_any_fit_output(mode, ceiling):
    spec = dict(PLAN, scoring=mode)
    rehearsal.check_scale(spec)
    for name in ("specialist_min", "confirmation_min", "baseline_min"):
        with pytest.raises(ValueError, match="absolute score"):
            rehearsal.check_scale(dict(spec, **{name: ceiling}))


def test_native_endpoints_match_intervention_scores_without_exposing_labels():
    from autorerep.openlab import taskmetrics

    rng = np.random.default_rng(32)
    y = rng.random((5, 3, 12, 12))
    p = y.copy()
    p[1:] *= 0.85
    psnr = hypothesis.row_scores(y, p, "psnr")
    assert psnr[0] == 120 and psnr.mean() == pytest.approx(
        taskmetrics.evaluate("restoration", p, y)["psnr"]
    )
    with pytest.raises(ValueError, match="normalized"):
        hypothesis.row_scores(y, p + 1, "psnr")
    y = np.array([1, 0, 1])
    p = np.array([[0.1, 0.9], [0.5, 0.5], [0.7, 0.3]])
    scores = hypothesis.row_scores(y, p, "accuracy")
    assert scores.tolist() == [1, 1, 0] and scores.mean() == pytest.approx(
        taskmetrics.evaluate("classification", p, y)["accuracy"]
    )


def test_peak_guard_is_not_maximum_across_horizon_maes():
    from autorerep.openlab import cycle, taskmetrics

    y = np.array([[4, 4, 0], [0, 1, 3]])
    p = np.array([[3, 0, 0], [0, 1, 2]])
    assert taskmetrics.evaluate("forecasting", p, y)["peak_mae"] == 1
    assert abs(y - p).mean(0).max() == 2
    for project in (
        {"guards": {"peak_mae": 0}},
        {"pretrained": {"baseline": {"scores": {"peak_mae": 2}}}},
    ):
        notes = cycle.engineering_notes(
            {"project": project, "stage": "Grounding", "files": [], "panels": 1}
        )
        assert "take_along_axis" in notes[0]


def test_margins_match_formal_audit_and_cancellation_is_visible():
    groups = np.repeat(np.arange(10), np.arange(1, 11))
    raw = readings(np.arange(len(groups)))
    raw["control"][:, 1] = np.where(groups < 5, 1, -1)
    p = dict(
        PLAN,
        scoring="neg_mae",
        specialist_min=0,
        id="P1",
        family=2,
        bundle={"controls": ["a", "b"]},
    )
    preview = rehearsal.summary(raw, groups, p)
    assert preview["readings"]["control_2"]["group_sd"] == pytest.approx(
        np.sqrt(10 / 9)
    )
    assert "normal approximation" in str(preview["concerns"])
    assert "metric sign" in str(preview["concerns"]) and "cancellation" in str(
        preview["concerns"]
    )
    checks = {
        c["name"]: c["margin"] for c in hypothesis.audit(raw, groups, p)["checks"]
    }
    for key, row in preview["readings"].items():
        if key.startswith("control_"):
            assert row["upper_margin"] == pytest.approx(checks[key + "_upper"])
            assert row["lower_margin"] == pytest.approx(checks[key + "_lower"])
        else:
            assert row["margin"] == pytest.approx(checks[key])
    assert preview["readings"]["control_2"]["mean"] == pytest.approx(0)
    assert raw["control"][:, 1].mean() != 0


def test_one_fit_group_does_not_fall_back_to_row_splitting(agent):
    np.save(agent.base / "private" / "fit_groups.npy", np.zeros(32))
    with pytest.raises(ValueError, match="multiple fit groups"):
        rehearsal.rehearse(agent, PLAN)


def test_rehearsal_for_many_classes_retains_train_and_query_coverage(agent):
    labels = np.repeat(np.arange(100), 30)
    np.savez(agent.base / "explore" / "fit.npz", X=np.arange(len(labels)), y=labels)
    np.save(agent.base / "private" / "fit_groups.npy", np.arange(len(labels)) // 2)
    data, query, groups = rehearsal._split(agent.base, "accuracy")
    assert (
        len(np.unique(labels[query]))
        == len(np.unique(labels[data["role"] == "fit"]))
        == 100
    )
    assert set(groups).isdisjoint(data["X"][data["role"] == "fit"] // 2)
    np.testing.assert_array_equal(query, rehearsal._split(agent.base, "accuracy")[1])


@pytest.mark.parametrize("sign", ["higher", "lower"])
def test_intervention_runs_no_bootstrap_or_other_partition(agent, monkeypatch, sign):
    def guest(tree, command, resources, *, readonly, prediction_file):
        mount = readonly["data"]
        with np.load(mount / "query.npz") as query, np.load(mount / "fit.npz") as fit:
            assert "y" not in query
            x = query["X"]
            assert x.max() < 32 and not set(fit["X"] // 2) & set(x // 2)
            np.savez(
                prediction_file,
                candidate=x + 1,
                control=x + 1,
                baseline=x + 4,
                reference=x + 2,
                candidate_signal=x,
                control_signal=x + 1,
            )
        return {"returncode": 0}

    agent.s["project"] = {"metric": "mse"}
    monkeypatch.setattr(repoexec, "run", guest)
    monkeypatch.setattr(
        repoaudit, "audit", lambda *args: pytest.fail("Formal bootstrap not allowed")
    )
    before = deepcopy(agent.s)
    result = rehearsal.rehearse_intervention(
        agent, {"command": "python measure.py", "sign": sign}
    )
    assert result["primary_gains"] == {"baseline": 15, "control": 0, "reference": 3}
    assert result["secondary_gains_vs_baseline"] == {"mae": 3}
    assert result["signal"]["mean"] == (1 if sign == "lower" else -1)
    assert "candidate and control agree" in str(result["concerns"])
    assert len(result["telemetry"]) == 2 and agent.s == before
    assert not (agent.base / "E1").exists()


@pytest.mark.parametrize("metric", ["mae", "mse", "peak", "miou", "accuracy", "psnr"])
def test_intervention_metrics_and_signal_match_full_audit(metric):
    rng = np.random.default_rng(21)
    groups = np.repeat(np.arange(10), np.arange(1, 11))
    n = len(groups)
    if metric == "accuracy":
        y = rng.integers(0, 3, n)
        arms = {k: rng.dirichlet(np.ones(3), n) for k in repojudge.ARMS}
    else:
        shape = {"miou": (n, 1, 6, 8), "psnr": (n, 1, 12, 13), "peak": (n, 14, 2)}.get(
            metric, (n,)
        )
        y = rng.integers(0, 2, shape) if metric == "miou" else rng.random(shape)
        arms = {k: rng.random(shape) for k in repojudge.ARMS}
    metric = "mae" if metric == "peak" else metric
    raw = dict(
        **arms, candidate_signal=rng.normal(size=n), control_signal=rng.normal(size=n)
    )
    preview = rehearsal.performance(raw, y, groups, metric, "lower")
    audit = repoaudit.audit(metric, arms, y, groups, 1, False)
    assert audit["reviewed"]
    assert preview["primary_gains"] == pytest.approx(
        {c["against"]: c["delta"] for c in audit["comparisons"]}
    )
    assert preview["secondary_gains_vs_baseline"] == pytest.approx(
        {c["metric"]: c["delta"] for c in audit["guards"]}
    )
    signal = taskstudy.score_prediction("lower", raw, groups, 17, 1)
    assert preview["signal"]["mean"] == pytest.approx(signal["delta"])


@pytest.mark.parametrize("shape", [(24, 8), (24, 1), (24, 3, 12, 12)])
def test_singleton_control_axis_preserves_every_score_and_pair(shape):
    rng = np.random.default_rng(42)
    y = rng.normal(size=shape)
    outputs = {k: rng.normal(size=shape) for k in hypothesis.PREDICTIONS}
    expected = hypothesis.score_predictions(outputs, y, 1, "neg_mae")
    for key in ("control", "control_reference"):
        outputs[key] = outputs[key][:, None]
    actual = hypothesis.score_predictions(outputs, y, 1, "neg_mae")
    for key in actual:
        np.testing.assert_array_equal(actual[key], expected[key])
    with pytest.raises(ValueError, match="expected"):
        hypothesis.score_predictions(outputs, y, 2, "neg_mae")
    outputs["control"] = outputs["control"][:, 0]
    with pytest.raises(ValueError, match="expected"):
        hypothesis.score_predictions(outputs, y, 1, "neg_mae")


def test_replay_detects_one_sided_ablation_without_a_veto():
    rng = np.random.default_rng(17)
    outputs = {k: rng.normal(size=(15, 8)) for k in hypothesis.PREDICTIONS}
    outputs["control"] = outputs["specialist"][:, None, :]
    outputs["control_reference"] = outputs["control_reference"][:, None, :]
    assert "reuses specialist" in rehearsal.shared_arms(outputs, 1)[0]
    assert hypothesis.score_predictions(
        outputs, rng.normal(size=(15, 8)), 1, "neg_mae"
    )["control"].shape == (15,)
    outputs["control"] = np.concatenate(
        (outputs["control_reference"], outputs["control"]), axis=1
    )
    outputs["control_reference"] = rng.normal(size=(15, 2, 8))
    assert "control_2" in rehearsal.shared_arms(outputs, 2)[0]


def test_effectively_identical_control_is_not_empirical_variation():
    rng = np.random.default_rng(17)
    y = rng.normal(size=(30, 8))
    outputs = {k: rng.normal(size=y.shape) for k in hypothesis.PREDICTIONS}
    outputs["control"] = outputs["control_reference"] + 1e-9 * y
    with pytest.raises(ValueError, match="copies its reference"):
        hypothesis.score_predictions(outputs, y, 1, "neg_mae")


def test_no_relaxed_threshold_after_successful_fit_reading():
    import json

    plan = dict(PLAN, scoring="neg_mae", rehearsal=True)
    detail = (
        json.dumps(plan)
        + "\n\n"
        + json.dumps(
            {"scope": "Fit rehearsal only.", "hypothesis": "H1", "route": "R1"}
        )
    )
    s = {
        "active_hypothesis": "H1",
        "events": [
            {"tool": "test_hypothesis", "summary": "Fit rehearsal", "detail": detail}
        ],
    }
    rehearsal.preserve_criteria(s, plan)
    s.update(stage="Experiment", routes=[{"id": "R1"}])
    assert (
        rehearsal.latest_fit(s)["last_completed_rehearsal"]["increment"]
        == plan["increment"]
    )
    assert rehearsal.latest_fit(dict(s, routes=[{"id": "R2"}])) is None
    assert (
        rehearsal.latest_fit(
            dict(
                s,
                events=[
                    *s["events"],
                    {"tool": "test_hypothesis", "summary": "Test hypothesis"},
                ],
            )
        )
        is None
    )
    rehearsal.preserve_criteria(s, dict(plan, increment=0.12))
    for field, number in [
        ("control_tolerance", 0.06),
        ("specialist_min", -0.3),
        ("confirmation_min", -0.3),
        ("baseline_min", -1.1),
        ("increment", 0.08),
        ("neutral_band", 0.01),
    ]:
        with pytest.raises(ValueError, match="weaker limits"):
            rehearsal.preserve_criteria(s, dict(plan, **{field: number}))
    # A new claim can legitimately use another scale.
    rehearsal.preserve_criteria(
        dict(s, active_hypothesis="H2"), dict(plan, increment=0.08)
    )
