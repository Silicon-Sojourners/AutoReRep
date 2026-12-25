import json

import numpy as np
import pytest

from autorerep.openlab import repoaudit, taskmetrics, taskreview


def audit(metric, outputs, y, target=False, groups=None):
    if groups is None:
        groups = np.arange(len(y))
    result = repoaudit.audit(metric, outputs, y, groups, 1 if target else 2, target)
    json.dumps(result, allow_nan=False)
    return result


def offsets(y):
    return {"candidate": y, "baseline": y + 1, "control": y + 2, "reference": y + 3}


@pytest.mark.parametrize(
    ("metric", "shape", "secondary"),
    [
        ("mae", (20,), "rmse"),
        ("mae", (20, 1), "rmse"),
        ("mae", (20, 48, 7), "peak_mae"),
        ("mse", (20,), "mae"),
        ("mse", (20, 6, 7), "mae"),
    ],
)
def test_regression(metric, shape, secondary):
    y = np.random.default_rng(5).normal(size=shape)
    result = audit(metric, offsets(y), y, groups=np.repeat(np.arange(10), 2))
    assert result["reviewed"] and result["review_detail"]["comparisons"] == 12
    assert "Diagnostic evaluation" in result["summary"]
    assert "12 metric values across four arms" in result["review"]
    assert result["guards"][0]["metric"] == secondary
    assert result["guards"][0]["max_drop"] == 0
    assert result["family_size"] == 2 and result["bootstrap"] == 8192
    assert result["n_groups"] == 10 and result["level"] == "F" and result["eligible"]
    assert result["verdict"] == "supported" and not result["higher_is_better"]
    assert result["comparisons"][1]["delta"] == pytest.approx(
        4 if metric == "mse" else 2
    )


def test_peak_mae_is_per_series_on_time_axis_with_stable_ties():
    y = np.tile([[5, 0], [5, 40], [0, 30]], (12, 1, 1))
    outputs = offsets(y)
    outputs["candidate"] = y.copy()
    outputs["candidate"][:, 0, 0] += 2
    outputs["candidate"][:, 1, 1] += 2
    r = audit("mae", outputs, y)
    assert r["reviewed"] and r["by_arm"]["candidate"]["peak_mae"] == 2
    assert all(v["low"] > 0 for v in r["comparisons"])
    assert not r["guards"][0]["passed"] and r["verdict"] == "limited"


def test_rmse_guard_prevents_mae_claim():
    y = np.zeros(100)
    outputs = offsets(y)
    outputs["candidate"] = np.tile([6, *([0] * 9)], 10)
    r = audit("mae", outputs, y)
    assert r["by_arm"]["candidate"]["mae"] == pytest.approx(0.6)
    assert r["by_arm"]["candidate"]["rmse"] == pytest.approx(np.sqrt(3.6))
    assert r["reviewed"] and not r["guards"][0]["passed"] and not r["eligible"]


def test_classification_directly_matches_existing_paired_rules():
    y = np.arange(30) % 3
    onehot = np.eye(3)[y]
    outputs = {
        "candidate": onehot,
        "baseline": 0.5 * (1 - onehot),
        "control": np.roll(onehot, 1, axis=1),
        "reference": np.full_like(onehot, 1 / 3),
    }
    result = audit("accuracy", outputs, y, target=True)
    canonical = taskmetrics.audit(
        "classification", outputs, y, guards={"log_loss": 0.0}, target=True
    )
    for key in ("scores", "comparisons", "guards", "by_arm", "bootstrap"):
        assert result[key] == canonical[key]
    assert result["level"] == "A" and result["reviewed"] and not result["eligible"]
    outputs["candidate"] = np.full_like(onehot, 0.7)
    assert audit("accuracy", outputs, y)["verdict"] == "invalid"


@pytest.mark.parametrize("shape", [(9, 14, 11), (9, 3, 13, 14)])
def test_image_metrics_use_only_spatial_axes(shape):
    y = np.random.default_rng(9).uniform(size=shape)
    outputs = {k: np.zeros_like(y) for k in offsets(y)}
    outputs["candidate"] = y
    result = audit("psnr", outputs, y)
    assert result["verdict"] == "supported" and result["reviewed"]
    assert result["guards"][0]["metric"] == "ssim"
    assert result["scores"]["candidate"] == 120
    outputs["candidate"] = y + 1
    assert audit("psnr", outputs, y)["verdict"] == "invalid"


@pytest.mark.parametrize("shape", [(24, 5, 5), (24, 1, 5, 5)])
def test_binary_foreground_shape_and_guard(shape):
    y = np.arange(np.prod(shape)).reshape(shape) % 2
    outputs = {k: 1 - y for k in offsets(y)}
    outputs["candidate"] = y
    result = audit("miou", outputs, y)
    assert result["verdict"] == "supported" and result["reviewed"]
    assert result["guards"][0]["metric"] == "foreground_iou"
    outputs["reference"] = y.reshape(len(y), -1)
    assert audit("miou", outputs, y)["verdict"] == "invalid"


def test_failed_independent_review_invalidates_otherwise_qualifying_result(monkeypatch):
    y = np.ones(10)
    monkeypatch.setattr(
        taskreview, "review", lambda *_: {"passed": False, "summary": "Score mismatch"}
    )
    result = audit("mae", offsets(y), y, target=True)
    assert result["verdict"] == "invalid" and result["review"] == "Score mismatch"
    assert result["direction"] is None and result["level"] is None
    assert not result["reviewed"] and not result["eligible"]


def test_invalid_and_insufficient_output():
    y = np.zeros(12)
    result = audit("mae", offsets(y), y, groups=np.zeros(12, dtype=int))
    assert result["verdict"] == "unresolved" and not result["eligible"]
    for outputs in [
        {},
        {**offsets(y), "other": y},
        {**offsets(y), "control": y + 1e-9},
        {**offsets(y), "control": np.full_like(y, np.inf)},
        {**offsets(y), "candidate": y[:, None]},
        {**offsets(y), "baseline": np.ones(11)},
    ]:
        bad = audit("mae", outputs, y)
        assert bad["verdict"] == "invalid" and not bad["eligible"]
        assert bad["reason"] and bad["validity"] == "X"
