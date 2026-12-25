"""Offline checks of the external measurement contract. No model or sandbox needed."""
import json

import numpy as np
import pytest
from sklearn.metrics import log_loss, mean_squared_error

from autorerep.openlab.measure import DATASETS, audit, paired_losses, prepare, validate


def fixture_roles(n):
    return np.repeat(["fit", "pilot", "diagnosis", "target"], [n // 2, n // 10, n // 5, n // 5])


@pytest.mark.parametrize("dataset", sorted(set(DATASETS) - {"npz"}))
def test_fit_statistics_and_split_isolation(dataset):
    card, parts = prepare(dataset, 61)
    json.dumps(card, allow_nan=False)
    ids = np.concatenate([p["index"] for p in parts.values()])
    np.testing.assert_array_equal(np.sort(ids), np.arange(card["n_samples"]))
    assert card["splits"] == {k: len(p["X"]) for k, p in parts.items()}
    assert card["duplicate_rows"] == (1 if dataset == "iris" else 0)
    assert set(parts) == {"fit", "pilot", "diagnosis", "target"}
    train = parts["fit"]
    assert card["fit_stats"]["mean_std"] == pytest.approx(train["X"].std(0).mean())
    if card["task"] == "classification":
        for split in parts.values():
            np.testing.assert_array_equal(np.unique(split["y"]), np.arange(card["n_classes"]))
        np.testing.assert_allclose(card["reference"], np.bincount(train["y"]) / len(train["y"]))
    else:
        assert card["n_classes"] == 0
    _, replay = prepare(dataset, 61)
    for name in parts:
        for key in parts[name]:
            np.testing.assert_array_equal(parts[name][key], replay[name][key])


def test_remote_outcomes_do_not_influence_fit_card(tmp_path):
    source = tmp_path / "signals.npz"
    x = np.arange(300).reshape(100, 3)
    y = np.arange(100, dtype=float)
    np.savez(source, X=x, y=y, task="regression", role=fixture_roles(100))
    card, parts = prepare("npz", 44, source)
    assert card["task"] == "regression"
    y[parts["target"]["index"]] *= 10
    x[parts["diagnosis"]["index"]] += 100000
    np.savez(source, X=x, y=y, task="regression", role=fixture_roles(100))
    assert prepare("npz", 44, source)[0] == card
    np.savez(source, Z=x, y=np.array(["fox", "rabbit"] * 50), task="classification", role=fixture_roles(100))
    card, parts = prepare("npz", 44, source)
    assert card["task"] == "classification" and card["n_classes"] == 2
    assert set(parts["fit"]["y"]) == {0, 1}


def test_duplicate_rows_ignore_targets_signed_zero_and_role_boundaries(tmp_path):
    path = tmp_path / "samples.npz"
    x = np.arange(300, dtype=float).reshape(100, 3)
    x[-2:] = x[0]
    x[-1, 0] = -0.
    x[6] = x[7]
    np.savez(path, X=np.asfortranarray(x), y=np.arange(100), task="regression", role=fixture_roles(100))
    card, _ = prepare("npz", 44, path)
    assert card["duplicate_rows"] == 3
    assert card["n_samples"] == 100
    assert "duplicate_rows" not in card["fit_stats"]


def test_upload_limits_are_checked_before_agent_execution(tmp_path, monkeypatch):
    source = tmp_path / "a.npz"
    np.savez(source, X=np.ones((50, 8)), y=np.arange(50), task="regression", role=fixture_roles(50))
    monkeypatch.setattr("autorerep.openlab.measure.OUTPUT_BYTES", 120)
    with pytest.raises(ValueError, match="容量"):
        prepare("npz", 42, source)
    np.savez(source, X=np.ones((50, 8)), y=np.array([0, 1] * 25 + [1]), task="classification", role=fixture_roles(50))
    with pytest.raises(ValueError, match="目标"):
        prepare("npz", 42, source)
    np.savez(source, X=np.full((50, 8), np.nan), y=np.arange(50), task="regression", role=fixture_roles(50))
    with pytest.raises(ValueError, match="有限"):
        prepare("npz", 42, source)


def test_wide_geometry_cannot_allocate_an_unbounded_host_projection(tmp_path):
    source = tmp_path / "wide.npz"
    np.savez(source, X=np.ones((30, 50_000), dtype=np.float32), task="geometry", role=fixture_roles(30))
    card, parts = prepare("npz", 1, source)
    assert card["fit_stats"]["max_width"] < 400
    y = parts["diagnosis"]["y"]
    with pytest.raises(ValueError, match="维数"):
        validate({"candidate": y[:, :-1]}, y, card)


def probabilities(y, n_classes):
    labels = np.eye(n_classes)[y]
    return dict(candidate=labels, baseline=.7 * labels + .3 / n_classes,
                control=np.roll(labels, 1, axis=1))


def test_classification_reports_predictive_contrasts_and_never_counts_ties_as_success():
    card, parts = prepare("wine", 11)
    y = parts["diagnosis"]["y"]
    outputs = probabilities(y, 3)
    review = audit(outputs, y, card, "log_loss", 0, 11)
    assert review["validity"] == "V" and review["level"] == "F" and review["eligible"]
    assert review["direction"] == 1 and all(c["passed"] for c in review["checks"])
    assert review["scores"]["baseline"] == pytest.approx(log_loss(y, outputs["baseline"]))
    assert review["scores"]["control"] == pytest.approx(-np.log(1e-15))
    assert review["comparisons"][0]["low"] == pytest.approx(-np.log(.8))
    assert review == audit(outputs, y, card, "log_loss", 0, 11)
    tie = audit(outputs, y, card, "error_rate", 0., 11)
    assert tie["validity"] == "U" and tie["direction"] is None and not tie["eligible"]
    below = audit(outputs, y, card, "log_loss", .3, 11)
    assert below["direction"] == -1 and not below["eligible"]
    y = parts["target"]["y"]
    tested = audit(probabilities(y, 3), y, card, "brier", 0., 11, target=True)
    assert tested["level"] == "A" and not tested["eligible"]
    assert tested["scores"]["baseline"] == pytest.approx(.2**2 + 2 * .1**2)
    assert tested["scores"]["candidate"] == 0.
    json.dumps(tested, allow_nan=False)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("target", [False, True])
def test_scaled_duplicates_never_produce_evidence(dtype, target):
    y = np.tile([0, 1], 20)
    p = np.array([[.83, .17], [.33, .67]], dtype=dtype)[y]
    out = dict(candidate=p * (1 + 5e-7), baseline=p, control=p * (1 - 5e-7))
    card = dict(task="classification", n_classes=2, reference=[.5, .5])
    with pytest.raises(ValueError, match="等价"):
        validate(out, y, card)
    result = audit(out, y, card, "log_loss", 0., 17, target=target)
    assert result["validity"] == "X" and not result["eligible"] and result["level"] is None


@pytest.mark.parametrize("metric", ["log_loss", "brier"])
def test_row_mass_cannot_improve_scores_or_change_preview(metric):
    y = np.tile([0, 1], 20)
    card = dict(task="classification", n_classes=2, reference=[.5, .5])
    out = {k: np.array([[p, 1-p], [1-p, p]])[y]
           for k, p in (("candidate", .8), ("baseline", .7), ("control", .65))}
    scales = np.linspace(1., 1. + 9e-7, len(y))[:, None]
    scaled = dict(out, candidate=out["candidate"] * scales)
    original = scaled["candidate"].copy()
    base = audit(out, y, card, metric, 0., 17)
    result = audit(scaled, y, card, metric, 0., 17)
    assert result["scores"] == pytest.approx(base["scores"], abs=1e-12)
    losses, _ = paired_losses(scaled, y, card, metric, None)
    assert losses["candidate"].mean() == pytest.approx(base["scores"]["candidate"], abs=1e-12)
    np.testing.assert_array_equal(scaled["candidate"], original)


@pytest.mark.parametrize("fault", ["copy", "missing", "class_id", "nan", "invalid", "mass"])
def test_invalid_arms_rejected_even_with_perfect_candidate(fault):
    card, parts = prepare("iris", 51)
    y = parts["diagnosis"]["y"]
    outputs = probabilities(y, 3)
    if fault == "copy":
        outputs["control"] = outputs["baseline"].copy()
    elif fault == "missing":
        outputs.pop("control")
    elif fault == "class_id":
        outputs["control"] = y
    elif fault == "nan":
        outputs["baseline"][0, 0] = np.nan
    elif fault == "invalid":
        outputs["baseline"][0] = [-.1, .6, .5]
    elif fault == "mass":
        outputs["baseline"][0] *= .99
    with pytest.raises(ValueError):
        validate(outputs, y, card)
    result = audit(outputs, y, card, "log_loss", 0., 17)
    assert result["validity"] == "X" and result["direction"] is None and not result["eligible"]


def test_nonfinite_computation_and_unsupported_margin_cannot_pass():
    card, parts = prepare("diabetes", 19)
    y = parts["diagnosis"]["y"]
    out = dict(candidate=y, baseline=y + 1, control=y + 2)
    assert audit(out, y, card, "mse", -1., 17)["validity"] == "X"
    assert audit(out, y, card, "brier", 0., 17)["validity"] == "X"
    out["candidate"] = np.full_like(y, 1e200)
    assert audit(out, y, card, "mse", 0., 17)["validity"] == "X"


def test_regression_losses_paired_and_independent_reference_can_reject():
    card, parts = prepare("diabetes", 19)
    y = parts["diagnosis"]["y"]
    noise = np.random.default_rng(41).normal(size=len(y))
    out = dict(candidate=y + noise, baseline=y + noise + 30, control=y - noise + 10)
    review = audit(out, y, card, "mse", 0., 19)
    assert review["scores"]["candidate"] == pytest.approx(mean_squared_error(y, out["candidate"]))
    assert review["comparisons"][0]["delta"] == pytest.approx(np.mean((noise + 30)**2 - noise**2))
    assert review["scores"]["reference"] == pytest.approx(np.mean((parts["fit"]["y"].mean() - y)**2))
    assert review["direction"] == 1
    weak = dict(candidate=y + 1000, baseline=y + 2000, control=y + 3000)
    reject = audit(weak, y, card, "mae", 0., 19)
    assert reject["direction"] == -1 and not reject["eligible"]
    assert not reject["checks"][-1]["passed"]


def test_family_allocation_retains_raw_interval_but_decides_on_adjusted_limit():
    card, parts = prepare("diabetes", 61)
    y = parts["diagnosis"]["y"]
    deltas = np.random.default_rng(8).normal(size=len(y))
    out = dict(candidate=y + 4, baseline=y + 4 + deltas + 1/3, control=y + 14)
    one = audit(out, y, card, "mae", 0., 17)
    many = audit(out, y, card, "mae", 0., 17, family_size=32)
    assert one["direction"] == 1 and one["eligible"] and one["family_size"] == 1
    assert many["scores"] == one["scores"]
    assert many["validity"] == "U" and not many["eligible"]
    assert many["family_size"] == 32 and many["bootstrap"] == 65536
    contrast = many["comparisons"][0]
    assert contrast["low"] < 0 < contrast["raw_low"] < contrast["raw_high"] < contrast["high"]
    assert audit(out, y, card, "mae", 0., 17, family_size=0)["validity"] == "X"


def test_image_error_aggregates_pixels_before_paired_bootstrap():
    card, parts = prepare("digits_noise", 4)
    y, x = parts["diagnosis"]["y"], parts["diagnosis"]["X"]
    assert np.all((0 <= x) & (x <= 1)) and np.any(x != y)
    out = dict(candidate=y.copy(), baseline=y + .1, control=y + .2)
    review = audit(out, y, card, "mse", 0, 17, X_eval=x)
    assert review["n"] == len(y) and review["n"] != y.size
    assert review["scores"]["reference"] == pytest.approx(mean_squared_error(y, x))
    np.testing.assert_allclose([review["scores"][k] for k in out], [0, .01, .04])


@pytest.mark.parametrize("metric", ["neighbor_loss", "distance_stress"])
def test_geometry_is_descriptive_and_rigid_motion_or_scale_invariant(tmp_path, metric):
    path = tmp_path / "plane.npz"
    rng = np.random.default_rng(83)
    basis = rng.normal(size=(600, 2))
    np.savez(path, X=np.column_stack([basis, np.ones(len(basis))]), task="geometry", role=fixture_roles(600))
    card, parts = prepare("npz", 61, path)
    y = parts["diagnosis"]["y"]
    assert np.array_equal(y, parts["diagnosis"]["X"])
    close = y[:, :2]
    out = dict(candidate=close[:, ::-1] * 10 + 37, baseline=rng.normal(size=close.shape),
               control=rng.normal(size=close.shape))
    result = audit(out, y, card, metric, 0., 13)
    assert result["n"] == len(y) - len(y) // 3
    assert result["scores"]["candidate"] == pytest.approx(0, abs=1e-12)
    assert result["direction"] == 1 and result["level"] == "D" and not result["eligible"]
    assert audit(out, y, card, metric, 0., 13, target=True)["validity"] == "X"
    for invalid in [np.ones_like(close), close[:, :1], y]:
        out["control"] = invalid
        assert audit(out, y, card, metric, 0., 13)["validity"] == "X"
