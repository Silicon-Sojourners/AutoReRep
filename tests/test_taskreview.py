"""Cross-implementation tests on native score conventions and boundary cases."""

import json

import numpy as np
import pytest

from autorerep.openlab import taskmetrics, taskreview

ARMS = ("candidate", "baseline", "control", "reference")


def exercise(task, rng):
    if task in ("classification", "graph", "pointcloud"):
        k = {"classification": 10, "graph": 2, "pointcloud": 40}[task]
        y = rng.integers(k, size=92)
        p = rng.dirichlet(np.ones(k), size=len(y)).astype("float32")
        p[:3] = 0
        p[:3, 0:2] = 0.5
    elif task == "forecasting":
        y = rng.integers(0, 12, size=(20, 24))
        p = rng.normal(10, size=y.shape)
    elif task == "retrieval":
        y = rng.permutation(27)
        p = rng.integers(0, 8, size=(len(y), len(y)))
        p[0, :] = 10
        p[:, 3] = 10
    elif task == "segmentation":
        y = rng.integers(0, 2, size=(15, 30, 18), dtype="uint8")
        p = rng.uniform(size=y.shape)
        p[:, 5, 4] = 0.5
    elif task == "restoration":
        y = rng.uniform(size=(12, 3, 17, 31)).astype("float32")
        p = np.clip(y + rng.normal(0, 0.025, size=y.shape), 0, 1).astype("float32")
        p[:3] = y[:3]
        p[0] = y[0] = 0.5
    else:
        y = np.zeros((30, 6, 5), dtype="float32")
        y[:, :3, :2] = rng.uniform(0, 0.4, size=(30, 3, 2))
        y[:, :3, 2:4] = rng.uniform(0.6, 1, size=(30, 3, 2))
        y[:, :3, 4] = 1
        y[0] = 0
        p = np.repeat(y, 2, axis=1)
        p[:, :6, :4] = np.clip(
            p[:, :6, :4] + rng.normal(0, 0.03, size=(30, 6, 4)), 0, 1
        )
        p[:, :6, 4] = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=(30, 6))
        p[0, :, :4] = [0.0, 0.0, 1.0, 1.0]
    return p, y


@pytest.mark.parametrize(
    "task",
    [
        "graph",
        "pointcloud",
        "classification",
        "forecasting",
        "segmentation",
        "retrieval",
        "restoration",
        "detection",
    ],
)
def test_unweighted_score_replay_detects_each_wrong_arm(task, monkeypatch):
    rng = np.random.default_rng(54)
    pred, y = exercise(task, rng)
    outputs = {k: np.roll(pred, i, axis=0) for i, k in enumerate(ARMS)}
    main = {arm: taskmetrics.evaluate(task, p, y) for arm, p in outputs.items()}
    monkeypatch.setattr(
        taskmetrics, "_compile", lambda *args: pytest.fail("primary evaluator used")
    )
    result = taskreview.review(task, outputs, y, main)
    assert result["passed"], result
    assert result["comparisons"] == 4 * len(main["baseline"])
    assert result["max_abs_error"] < 1e-10
    json.dumps(result, allow_nan=False)
    for arm in ARMS:
        key = next(iter(main[arm]))
        bad = {**main, arm: {**main[arm], key: main[arm][key] + 1e-4}}
        tampered = taskreview.review(task, outputs, y, bad)
        assert not tampered["passed"] and tampered["mismatches"] == [arm + "." + key]
    assert not taskreview.review(task, outputs, y, {**main, "candidate": {}})["passed"]
    assert not taskreview.review(task, {}, y, main)["passed"]


def test_location_match_bins_and_empty_predictions():
    # Exactly seven true positives out of a hundred cover 0%, ..., 7%.
    truth = np.tile([[[0.0, 0.0, 1.0, 1.0, 1.0]]], (100, 1, 1))
    predictions = truth.copy()
    predictions[7:] = 0
    expected = {"ap": 8 / 101, "ap50": 8 / 101, "ap75": 8 / 101, "ar100": 0.07}
    assert taskreview._scores("detection", predictions, truth) == pytest.approx(
        expected
    )
    assert taskmetrics.evaluate("detection", predictions, truth) == pytest.approx(
        expected
    )
    assert taskreview._scores("detection", predictions * 0, truth) == dict.fromkeys(
        expected, 0.0
    )
    # A valid but low-confidence 101st prediction is excluded for each image.
    p = np.tile([[[0.0, 0.0, 0.4, 0.5, 0.9]]], (1, 101, 1))
    p[0, -1] = [0.0, 0.0, 1.0, 1.0, 0.1]
    assert taskreview._scores("detection", p, truth[:1])["ap"] == 0


def test_ranking_with_non_identity_mapping_and_asymmetric_ties():
    y = np.array([1, 2, 0])
    p = np.array([[0, 1, 0], [1, 1, 1], [3, 0, 0]])
    # Column 1 has a tie and row 1 has a tie, distinct pairs lose credit.
    result = taskreview._scores("retrieval", p, y)
    assert result["recall1"] == pytest.approx(2 / 3)
    assert result["recall5"] == 1
    assert taskreview._scores("retrieval", np.ones((3, 3)), y)["recall1"] == 0


def test_early_peak_ties_and_segmentation_without_foreground():
    y = np.ones((1, 24), dtype="uint8")
    p = y.astype(float)
    p[0, :3] = 3.0
    assert taskreview._scores("forecasting", p, y)["peak_mae"] == 2.0
    mask = np.zeros((3, 2, 4))
    assert taskreview._scores("segmentation", mask, mask) == {
        "pixel_accuracy": 1.0,
        "miou": 1.0,
        "foreground_iou": 0.0,
    }


def test_nonfinite_input_or_result_must_fail_even_if_other_arms_agree():
    y = np.arange(2)
    raw = np.eye(2)
    outputs = dict.fromkeys(ARMS, raw)
    recorded = {k: taskreview._scores("graph", raw, y) for k in ARMS}
    outputs["baseline"] = raw.copy()
    outputs["baseline"][0, 0] = np.nan
    assert not taskreview.review("graph", outputs, y, recorded)["passed"]
    outputs["baseline"] = raw
    recorded["control"]["brier"] = np.inf
    assert not taskreview.review("graph", outputs, y, recorded)["passed"]
