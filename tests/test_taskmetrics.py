"""Reference calculations for the structured task panel, without model calls."""

import json

import numpy as np
import pytest

from autorerep.openlab import taskmetrics as tm


def test_template_goals_do_not_choose_a_method():
    items = tm.catalog()
    assert len(items) == len({v["id"] for v in items}) == 8
    assert all(v["primary"] in v["metrics"] and len(v["metrics"]) >= 3 for v in items)
    assert all("method" not in v and "unit_id" not in v for v in items)
    items[0]["metrics"].clear()
    assert tm.catalog()[0]["metrics"]


@pytest.mark.parametrize("task", ["classification", "pointcloud", "graph"])
def test_macro_accuracy_and_scoring_rules(task):
    labels = np.array([0, 0, 0, 1])
    predictions = np.repeat([[0.75, 0.25]], 4, axis=0)
    scores = tm.evaluate(task, predictions, labels)
    assert scores["accuracy"] == 0.75
    assert scores["balanced_accuracy"] == 0.5
    assert scores["log_loss"] == pytest.approx(
        -(0.75 * np.log(0.75) + 0.25 * np.log(0.25))
    )
    assert scores["brier"] == 0.375
    with pytest.raises(ValueError):
        tm.evaluate(task, predictions * 2, labels)


def test_retrieval_ranks_both_directions_with_scrambled_gallery_and_ties():
    y = np.array([2, 0, 1])
    p = np.array([[1, 1, 3], [2, 1, 1], [1, 2, 4]])
    result = tm.evaluate("retrieval", p, y)
    assert result["image_to_text_r1"] == pytest.approx(2 / 3)
    assert result["text_to_image_r1"] == pytest.approx(2 / 3)
    assert result["recall5"] == 1.0
    assert tm.evaluate("retrieval", np.ones_like(p), y)["recall1"] == 0.0
    with pytest.raises(ValueError):
        tm.evaluate("retrieval", p, y * 0)


def test_segmentation_iou_aggregates_pixels_not_per_image_iou():
    y = np.array([[[0, 0, 0]], [[0, 1, 1]]])
    p = np.array([[[0, 0, 0]], [[1, 1, 1]]])
    result = tm.evaluate("segmentation", p, y)
    assert result["miou"] == pytest.approx((3 / 4 + 2 / 3) / 2)
    assert result["foreground_iou"] == pytest.approx(2 / 3)
    assert result["pixel_accuracy"] == pytest.approx(5 / 6)


def test_fidelity_metrics_and_peak_error():
    x = np.zeros((2, 3, 11, 11))
    y = x + 0.1
    result = tm.evaluate("restoration", x, y)
    assert result["psnr"] == pytest.approx(20)
    assert result["ssim"] == pytest.approx(0.0001 / 0.0101)
    assert tm.evaluate("restoration", y, y)["ssim"] == pytest.approx(1)
    truth = np.array([[1, 2, 3], [3, 2, 1]])
    result = tm.evaluate("forecasting", np.zeros_like(truth), truth)
    assert result == pytest.approx({"mae": 2, "rmse": np.sqrt(14 / 3), "peak_mae": 3})


def test_detection_global_ap_matching_and_duplicate_penalty():
    gt = [0.0, 0.0, 1.0, 1.0, 1.0]
    y = np.array([[gt], [gt]])
    p = np.array([[gt, gt], [gt, gt]])
    p[:, :, 4] = [[0.9, 0.8], [0.7, 0]]
    # Highest-ranked duplicate must be a false positive for every IoU cutoff.
    s = tm.evaluate("detection", p, y)
    assert s["ap"] == pytest.approx((51 + 50 * 2 / 3) / 101)
    assert s["ar100"] == 1
    assert tm.evaluate("detection", p * 0, y)["ap"] == 0
    assert tm.evaluate("detection", p[:, :1], y)["ap"] == 1.0
    p[:, :1, 2] = 0.51
    s = tm.evaluate("detection", p[:, :1], y)
    assert s["ap50"] == 1.0 and s["ap75"] == 0 and s["ap"] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        tm.evaluate("detection", p * 2, y)


@pytest.mark.parametrize("task", ["detection", "segmentation", "forecasting", "graph"])
def test_resampled_group_metrics_match_explicit_recalculation(task):
    rng = np.random.default_rng(54)
    if task == "detection":
        p = np.tile([[[0.0, 0.0, 1.0, 1.0, 1.0]]], (7, 1, 1))
        y = p.copy()
        p[:, 0, 2:5] = rng.uniform(0.5, 1.0, size=(7, 3))
    elif task == "segmentation":
        p = rng.uniform(size=(7, 8, 8))
        y = rng.integers(0, 2, size=p.shape)
    elif task == "graph":
        y = rng.integers(0, 2, size=7)
        p = rng.dirichlet([1.0, 1.0], size=7)
    else:
        p = rng.normal(size=(7, 24))
        y = rng.normal(size=p.shape)
    weights = np.array(
        [[0, 1, 1, 4, 0, 1, 0], [1, 1, 1, 1, 1, 1, 1], [0, 0, 2, 1, 2, 1, 1]],
        dtype=float,
    )
    result = tm._compile(task, p, y)(weights, tm._TASKS[task][3])
    for i, w in enumerate(weights):
        ids = np.repeat(np.arange(7), w.astype(int))
        assert {k: v[i] for k, v in result.items()} == pytest.approx(
            tm.evaluate(task, p[ids], y[ids])
        )


def test_paired_group_units_directions_and_guard_conclusions():
    y = np.tile([1.0, 1.0, 1.0, 2.0], (60, 1))
    p = {
        "candidate": y + [0.0, 0.0, 0.0, 1.1],
        "control": y + 0.7,
        "baseline": y + 0.5,
        "reference": y + 0.9,
    }
    groups = np.repeat(np.arange(15), 4)
    result = tm.audit("forecasting", p, y, groups=groups, family_size=2)
    assert result["eligible"] and result["direction"] == 1
    assert result["metric"] == "mae" and not result["higher_is_better"]
    assert result["n_groups"] == 15 and result["bootstrap"] == 8192
    guarded = tm.audit(
        "forecasting", p, y, groups=groups, guards={"peak_mae": 0.05}, target=True
    )
    assert (
        guarded["direction"] == -1
        and guarded["level"] == "A"
        and not guarded["eligible"]
    )
    assert not guarded["guards"][0]["passed"]
    json.dumps(guarded, allow_nan=False)
    assert tm.audit("forecasting", p, y, groups=groups * 0)["validity"] == "U"
    assert tm.audit("forecasting", p, y, groups=groups[:5])["validity"] == "X"
    assert tm.audit("forecasting", p, y, guards={"incorrect": 1})["validity"] == "X"
    assert tm.audit("forecasting", {"candidate": y}, y)["validity"] == "X"
    assert tm.audit("forecasting", p, y, margin=0.5)["direction"] == -1


def test_only_all_three_independent_positive_bounds_allow_support():
    y = np.tile([0, 1], 30)
    perfect = np.eye(2)[y]
    p = {
        "candidate": perfect,
        "baseline": 1 - perfect,
        "control": perfect,
        "reference": np.full_like(perfect, 0.5),
    }
    result = tm.audit("classification", p, y)
    assert result["direction"] is None and not result["eligible"]
    p["control"] = np.tile([0.1, 0.9], (len(y), 1))
    confirmed = tm.audit("classification", p, y, target=True)
    assert (
        confirmed["level"] == "A"
        and confirmed["direction"] == 1
        and not confirmed["eligible"]
    )
    assert confirmed["higher_is_better"]
    assert len(confirmed["comparisons"]) == 3
    bad = p.copy()
    bad["control"] = p["control"] * float("nan")
    assert tm.audit("classification", bad, y)["validity"] == "X"


def test_peak_error_ties_prefer_earlier_hour_at_top_decile_boundary():
    y = np.array([[4.0, 4.0, 1.0, 0.0]])
    p = np.array([[2.0, 1.0, 0.0, 0.0]])
    assert tm.evaluate("forecasting", p, y)["peak_mae"] == 2.0


def test_detection_exact_boundary_seven_percent_recall_and_point_nine_iou():
    y = np.tile([[[0.0, 0.0, 1.0, 1.0, 1.0]]], (100, 1, 1))
    p = np.zeros_like(y)
    p[:7] = y[:7]
    assert tm.evaluate("detection", p, y)["ap"] == pytest.approx(8 / 101)
    p[:7, :, 2] = np.nextafter(0.9, 0.0)
    assert tm.evaluate("detection", p, y)["ap"] == pytest.approx(0.8 * 8 / 101)


@pytest.mark.parametrize(
    "task,metric,values,against,estimate,target,met",
    [
        ("classification", "accuracy", [0.83, 0.8, 0.7, 0.78], "baseline", 3, 3, True),
        ("detection", "ap", [0.31, 0.2, 0.27, 0.25], "control", 4, 5, False),
        ("restoration", "psnr", [32, 29, 28, 31], "reference", 1, 1, True),
        ("forecasting", "mae", [8.4, 11, 10, 12], "control", 16.0, 15, True),
        ("forecasting", "mae", [1.0, 0.0, 2.0, 3.0], "baseline", None, 15, None),
    ],
)
def test_template_progress_is_measured_against_best_observed_comparator(
    task, metric, values, against, estimate, target, met
):
    by_arm = {a: {metric: v} for a, v in zip(tm._ARMS, values)}
    result = tm.goal_progress(task, by_arm)
    assert result["metric"] == metric and result["against"] == against
    if estimate is None:
        assert result["estimate"] is None
    else:
        assert result["estimate"] == pytest.approx(estimate)
    assert result["target"] == target and result["met"] is met
    assert tm.goal_progress("readout", by_arm) is None
    assert tm.goal_progress(task, {}) is None
    assert "validity" not in result
