"""Small labeled training folds, no stored studies or hosted model requests."""

import json

import numpy as np
import pytest

from autorerep.openlab import error_geometry as eg


def _case(n=4):
    # Every fold contains one stable 0 -> 1 error and one seed-specific error.
    y = np.tile([0, 0, 1, 1, 0, 1], n)
    ids = np.repeat(np.arange(n), 6)
    a = y.copy()
    a[::6] = 1
    b = a.copy()
    b[1::6] = 1
    p = 0.1 + 0.8 * np.eye(2)[np.stack((a, b))]
    return y, p, np.eye(2)[y], ids


def test_recoverable_pairs_are_counted_by_image_and_exposed_on_every_fold():
    y, p, x, f = _case()
    r = eg.analyze(y, p, x, f, seeds=[17, 41])
    assert r["common_errors"] == r["same_rival"] == r["runner_up_all"] == 4
    assert r["stable_correct"] == 16 and r["unstable"] == 4
    assert r["seeds"] == [17, 41]
    (pair,) = r["pairs"]
    assert pair["truth"] == 0 and pair["rival"] == 1
    assert pair["errors"] == 4 and pair["protected"] == 12
    assert pair["aligned_folds"] == pair["comparable_folds"] == 4
    assert pair["median_cosine"] == pytest.approx(1)
    assert pair["median_gap"] == pytest.approx(0.8)
    assert pair["global"] == {"toward_truth": 4, "protected_at_risk": 0}
    assert r["transport"]["both_fix"] == 4
    for key in ("global", "local"):
        exposure = r["transport"][key]
        assert exposure["shared_fixes"] == 4
        assert exposure["fixes"] == [4, 8] and exposure["harms"] == [0, 0]
        assert exposure["worst_delta"] == pytest.approx(4 / 24)
    json.dumps(r, allow_nan=False)


def test_common_error_and_mixed_rivals_are_distinct_from_correctness_disagreement():
    y = np.tile([0, 1, 2], 3)
    a, b = y.copy(), y.copy()
    a[0], b[0] = 1, 2
    p = np.eye(3)[np.stack((a, b))]
    r = eg.analyze(y, p, np.eye(3)[y], np.repeat(np.arange(3), 3))
    assert r["common_errors"] == 1 and r["same_rival"] == 0
    assert r["runner_up_all"] == 0 and not r["pairs"]
    assert r["unstable"] == 0 and r["stable_correct"] == 8
    assert r["transport"]["both_fix"] == 1


def test_outer_axis_can_oppose_the_observed_error_pattern():
    y, p, x, f = _case(2)
    # With reverse geometry in the second fold, the error-vs-protected
    # separation points against support in both folds.
    x[f == 1] = x[f == 1, ::-1]
    r = eg.analyze(y, p, x, f)
    (pair,) = r["pairs"]
    assert pair["opposed_folds"] == 2 and pair["aligned_folds"] == 0
    assert pair["median_cosine"] == pytest.approx(-1)
    assert pair["local"] == {"toward_truth": 0, "protected_at_risk": 6}
    assert r["transport"]["global"]["stable_harms"] == r["stable_correct"]
    assert r["transport"]["global"]["shared_fixes"] == 0


def test_query_labels_never_influence_fitted_directions_or_winner():
    y, _, x, folds = _case()
    for k in np.unique(folds):
        q = folds == k
        altered = y.copy()
        altered[q] = 1 - altered[q]
        base, (_, _, axis) = eg._contrast(x, y, np.arange(len(y)), ~q, q, 2)
        alt, (_, _, changed) = eg._contrast(x, altered, np.arange(len(y)), ~q, q, 2)
        np.testing.assert_array_equal(axis, changed)
        np.testing.assert_array_equal(base, alt)
        assert np.all(base[:, ~q] == -1)
        # Nor do other queries become labeled anchors.
        mixed = x.copy()
        first = np.flatnonzero(q)[0]
        mixed[q] *= -1
        mixed[first] = x[first]
        different, _ = eg._contrast(mixed, y, np.arange(len(y)), ~q, q, 2)
        np.testing.assert_array_equal(base[:, first], different[:, first])


def test_disjoint_groups_and_equal_class_group_weights():
    y, p, x, f = _case()
    group = np.arange(len(y))
    group[-1] = group[0]
    with pytest.raises(ValueError, match="disjoint"):
        eg.analyze(y, p, x, f, group)
    x = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    z = eg._means(x, np.array([0, 0, 0, 1]), np.array([0, 0, 1, 2]), 2)
    np.testing.assert_array_equal(z, [[0.5, 0.5], [-1.0, 0.0]])


def test_geometry_compares_the_same_checkpoint_even_if_coordinates_rotate():
    y, p, x, f = _case()
    rng = np.random.default_rng(10)
    aliases = np.stack(
        [
            [x @ np.linalg.qr(rng.normal(size=(2, 2)))[0] for _ in range(4)]
            for _ in range(2)
        ]
    )
    r = eg.analyze(y, p, aliases, f, representation="fold")
    assert r["transport"] == eg.analyze(y, p, x, f)["transport"]
    assert r["pairs"][0]["aligned_folds"] == 4
    with pytest.raises(ValueError, match="coordinate"):
        eg.analyze(y, p, aliases[:, 0], f, representation="fold")
    observed = eg.analyze(y, p, x, f, representation="descriptive")
    assert observed["common_errors"] == 4 and observed["transport"] is None
    assert "aligned_folds" not in observed["pairs"][0]


def test_protected_harm_is_distinct_across_one_and_both_seeds():
    y, p, x, f = _case(2)
    xs = np.stack((x, x))
    xs[0, 2] = x[0]
    r = eg.analyze(y, p, xs, f)
    g = r["transport"]["global"]
    assert g["stable_at_risk"] == 1 and g["stable_harms"] == 0
    assert g["harms"] == [1, 0]
    assert r["pairs"][0]["global"]["protected_at_risk"] == 1


def test_distinct_local_and_global_opportunities_and_row_order():
    y, p, x, f = _case(2)
    # Fold 1 contains a rival-class outlier which is a strong local match
    # to the fold 0 error, while its group's global center is less similar.
    x[6:][y[6:] == 0] = [1.0, 0.25]
    x[8] = [1.0, 0.0]
    r = eg.analyze(y, p, x, f)
    assert r["transport"]["global_only"] == 1
    assert r["transport"]["opposed"] == 1
    order = np.random.default_rng(97).permutation(len(y))
    shuffled = eg.analyze(y[order], p[:, order], x[order], f[order])
    assert r["transport"] == shuffled["transport"]


@pytest.mark.parametrize("value", [0, 1, 1e308])
def test_ties_or_collapsed_features_abstain(value):
    y, p, x, f = _case()
    p[:, 2, :] = 0.5
    r = eg.analyze(y, p, np.full_like(x, value), f)
    assert r["top_tie_any"] == 1 and r["same_rival"] == 4
    assert r["runner_up_all"] == 4
    assert r["pairs"][0]["median_cosine"] is None
    assert r["transport"]["global"]["resolved_all"] == 0
    assert r["transport"]["global"]["assessed_errors"] == 0
    assert r["transport"]["local"]["assessed_correct"] == 0
    assert r["transport"]["local"]["worst_delta"] == 0
    json.dumps(r, allow_nan=False)


def test_unavailable_second_seed_and_malformed_inputs():
    y, p, x, f = _case()
    with pytest.raises(ValueError, match="multiple"):
        eg.analyze(y, p[:1], x, f)
    with pytest.raises(ValueError, match="distinct"):
        eg.analyze(y, p, x, f, seeds=[17, 17])
    with pytest.raises(ValueError, match="disjoint"):
        eg.analyze(y, p, x, f * 0)
    with pytest.raises(ValueError, match="coordinate"):
        eg.analyze(y, p, x[:2], f)
    with pytest.raises(ValueError, match="finite"):
        eg.analyze(y, p * 0, x, f)
