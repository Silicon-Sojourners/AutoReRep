"""Development metrics, pooled denominators and sensitivity to rank conventions."""

import json

import numpy as np
import pytest

from autorerep.openlab.paired_metrics import measure


def fit(base, **data):
    (base / "explore").mkdir(exist_ok=True)
    np.savez(base / "explore/fit.npz", **data)


def raw(reference, candidate, row=None):
    idx = np.arange(len(reference)) if row is None else np.asarray(row)
    return {
        "row": idx,
        "reference": np.asarray(reference)[idx],
        "candidate": np.asarray(candidate)[idx],
    }


def test_pool_confusion_counts_before_ratios_even_with_singleton_groups(tmp_path):
    y = np.arange(35) % 4
    y[31:] = 0
    fit(tmp_path, y=y, groups=np.arange(35))
    ref = np.eye(4)[np.zeros(35, dtype=int)]
    r = measure(tmp_path, raw(ref, np.eye(4)[y], np.arange(34, -1, -1)), "macro_f1")
    hits = (y == 0).sum()
    assert r["reference"] == pytest.approx((2 * hits / (35 + hits)) / 4)
    assert r["candidate"] == 1 and r["gain"] == 1 - r["reference"]
    assert r["groups"] == r["singleton_groups"] == 35
    assert "equal_group" not in r
    json.dumps(r, allow_nan=False)


def test_absent_class_is_not_removed_and_distinct_estimands_are_separate(tmp_path):
    fit(tmp_path, y=[0, 0, 0, 1], groups=["A", "A", "A", "B"])
    a = np.eye(3)[[1, 1, 1, 1]]
    b = np.eye(3)[[0, 0, 1, 0]]
    m = measure(tmp_path, raw(a, b), "macro_f1")
    assert (m["classes"], m["represented"]) == (3, 2)
    assert m["reference"] == pytest.approx(2 / 5 / 3)
    assert m["candidate"] == pytest.approx(4 / 6 / 3)
    result = measure(tmp_path, raw(a, b, [2, 1, 3, 0]), "accuracy")
    assert result["gain"] == 0.25 and not result["lower_is_better"]
    assert result["equal_group"]["gain"] == pytest.approx(1 / 3 - 1 / 2)


def test_aurc_ties_are_expected_random_order_and_reverse_is_diagnostic(tmp_path):
    fit(tmp_path, y=[0, 1])
    bad = [[0, 1], [0, 0]]
    good = [[0, 0], [0, 1]]
    r = measure(tmp_path, raw(bad, good, [1, 0]), "AURC")
    assert (r["reference"], r["candidate"], r["gain"]) == (0.75, 0.25, 0.5)
    assert r["reverse"]["gain"] == -0.5 and r["lower_is_better"]
    assert r["changed_predictions"] == 0 and r["groups"] is None
    tied = measure(tmp_path, raw([[0, 1], [0, 1]], good), "aurc")
    assert tied["reference"] == tied["reverse"]["reference"] == 0.5
    assert tied["ties"] == {"reference": True, "candidate": False}
    json.dumps(tied, allow_nan=False)


def test_regression_reduces_over_all_coordinates_and_never_broadcasts(tmp_path):
    y = np.zeros((4, 2), dtype=np.uint8)
    fit(tmp_path, y=y, groups=[0, 0, 0, 1])
    a = y.copy()
    a[-1] = [3, 4]
    rmse = measure(tmp_path, raw(a, y), "rmse")
    assert rmse["gain"] == pytest.approx(5 / np.sqrt(8))
    assert rmse["lower_is_better"] and "equal_group" not in rmse
    mae = measure(tmp_path, raw(a, y), "mae")
    assert mae["gain"] == 0.875 and mae["equal_group"]["gain"] == 1.75
    with pytest.raises(ValueError, match="broadcasting"):
        measure(tmp_path, raw(a[:, 0], y[:, 0]), "mae")


@pytest.mark.parametrize(
    "indices", [[0, 0], [0, 2], [-1, 1], [0.0, 1.0], [True, False], [1]]
)
def test_must_cover_exactly_the_original_fit_rows(tmp_path, indices):
    fit(tmp_path, y=[1, 2])
    d = raw([1, 2], [1, 2])
    d["row"] = np.asarray(indices)
    with pytest.raises(ValueError, match="row"):
        measure(tmp_path, d, "mae")


@pytest.mark.parametrize("labels", [{}, {"y": np.empty((3, 0))}])
def test_never_fall_back_to_other_labels(tmp_path, labels):
    fit(tmp_path, **labels)
    np.savez(tmp_path / "explore/validation.npz", y=[1, 2, 3])
    with pytest.raises(ValueError, match="unavailable"):
        measure(tmp_path, raw([1, 2, 3], [1, 2, 3]), "mae")


def test_invalid_measurements_are_rejected(tmp_path):
    fit(tmp_path, y=[0, 1])
    with pytest.raises(ValueError, match="class predictions"):
        measure(tmp_path, raw([[0.2, 1], [0, 2]], np.eye(2)), "aurc")
    with pytest.raises(ValueError, match="finite"):
        measure(tmp_path, raw([0, np.nan], [0, 1]), "mae")
    with pytest.raises(ValueError, match="Unsupported"):
        measure(tmp_path, raw([0, 1], [0, 1]), "auc")
    with pytest.raises(ValueError, match="Supply only"):
        measure(tmp_path, {**raw([0, 1], [0, 1]), "y": [1, 0]}, "accuracy")
    with pytest.raises(ValueError, match="same shape"):
        measure(
            tmp_path,
            raw(np.eye(2), np.eye(3)[:2]),
            "accuracy",
        )
    fit(tmp_path, y=[0, 1], groups=[0, np.nan])
    with pytest.raises(ValueError, match="groups"):
        measure(tmp_path, raw([0, 1], [0, 1]), "mae")
