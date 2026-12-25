"""Independent checks of the CPU fit-only statistics. No model or dataset required."""

import json

import numpy as np
import pytest

from autorerep.openlab.fit_diagnostics import compare, profile, same_class_neighbors


def test_unchanged_top1_does_not_imply_unchanged_operator():
    from autorerep.openlab.fit_diagnostics import impact

    p = np.array([[0.7, 0.3], [0.2, 0.8]])
    q = np.array([[0.9, 0.1], [0.1, 0.9]])
    change = impact(p, q)
    assert change["changed_labels"] == 0 and change["mean_tv"] == pytest.approx(0.15)
    assert not change["near_identity"]
    assert impact(p, p)["near_identity"]
    assert not impact(np.array([[0.5, 0.5]]), np.array([[0.499999, 0.500001]]))[
        "near_identity"
    ]


def test_geometry_error_and_signed_margin():
    x = np.array([[0, 0], [0, 1], [2, 0], [2, 1]])
    y = np.array([0, 0, 1, 1])
    p = np.array([[0.8, 0.2], [0.4, 0.6], [0.1, 0.9], [0.5, 0.5]])
    before = x.copy()
    result = profile(y, p, x, np.arange(4), seed=2)
    np.testing.assert_array_equal(x, before)
    assert result["rank"] == 2
    assert result["between_ratio"] == pytest.approx(0.8)
    assert result["within_ratio"] == pytest.approx(0.2)
    assert result["variance_shares_top8"] == pytest.approx([0.8, 0.2])
    assert result["accuracy"] == 0.5
    assert result["class_error"] == [0.5, 0.5]
    assert result["margin"]["mean"] == pytest.approx((0.6 - 0.2 + 0.8) / 4)
    assert result["margin"]["incorrect"] == pytest.approx(-0.1)
    assert result["confidence_bins"][0]["error"] is None
    assert result["neighbor_accuracy"] == 1
    assert result["neighbor_separation"] == pytest.approx(1 / 3)
    assert 0.2 < result["permutation_p"] < 0.5
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_nearest_search_excludes_same_group_and_keeps_blocks_together():
    y = np.array([0, 0, 1, 1])
    x = np.array([[0.0], [0.1], [2], [2.1]])
    p = np.eye(2)[y]
    result = profile(y, p, x, ["a", "a", "b", "b"], 17)
    assert result["neighbor_accuracy"] == 0
    assert result["separation_rows"] == 0
    # Permuting the two label blocks preserves complete disagreement on every edge.
    assert result["permutation_mean"] == 0
    assert result["permutation_p"] == 1
    unmatched = profile(y, p, x, [1, 2, 2, 2], 17)
    assert unmatched["permutation_p"] is None and unmatched["warnings"]
    all_one = profile(y, p, x, [1, 1, 1, 1], 17)
    assert all_one["neighbor_accuracy"] is None and all_one["warnings"]


def test_profile_degenerate_and_reproducible_geometry():
    y = np.repeat([0, 1], 12)
    p = np.eye(2)[y]
    groups = np.arange(len(y))
    constant = profile(y, p, np.full((len(y), 4), 1e300), groups, 3)
    assert constant["rank"] == 0
    assert constant["between_ratio"] is None
    assert constant["neighbor_accuracy"] is None
    assert constant["permutation_p"] is None and constant["warnings"]
    with pytest.raises(ValueError):
        same_class_neighbors(y, np.ones((len(y), 2)), groups, 3)
    x = np.stack([y * 1e300, -y * 1e300], axis=1)
    first = profile(y, p, x, groups, 13)
    assert first == profile(y, p, x, groups, 13)
    assert first["neighbor_ties"] == len(y)
    assert first["between_ratio"] == pytest.approx(1)
    assert first["neighbor_accuracy"] == 1
    assert 0 < first["permutation_p"] < 0.01
    json.dumps([first, constant], allow_nan=False)


def test_row_agreement_uses_same_edges_under_ties():
    y = np.array([0, 1, 1, 1, 0, 1])
    x = np.array([1, 1, 1, 2, 2, 2])[:, None]
    groups = [0, 0, 1, 2, 3, 4]
    for seed in range(3):
        agreement = same_class_neighbors(y, x, groups, seed)
        assert agreement.dtype == bool and agreement.shape == y.shape
        assert (
            agreement.mean()
            == profile(y, np.eye(2)[y], x, groups, seed)["neighbor_accuracy"]
        )


def test_class_shift_can_reverse_a_pooled_gain():
    y = np.repeat([0, 1], [6, 4])
    base = np.tile([0.1, 0.9], (10, 1))
    trial = np.tile([0.9, 0.1], (10, 1))
    group = np.arange(10)
    folds = [3] * 6 + [7] * 4
    result = compare(y, base, trial, group, folds, 17)
    assert result["improved"] == 6 and result["harmed"] == 4
    assert result["baseline"] == 0.4 and result["candidate"] == 0.6
    assert result["delta"] == 0.2
    assert result["loss_delta"] == pytest.approx(-0.2 * np.log(9))
    assert result["class_delta"] == [1, -1]
    assert result["class_harmed"] == [0, 4]
    assert result["fold_ids"] == [3, 7] and result["fold_delta"] == [1, -1]
    # The second prior can range from 0.2 to 0.6, so change = 1 - 2q_1.
    assert result["stress_low"] == pytest.approx(-0.2)
    assert result["stress_high"] == pytest.approx(0.6)
    assert result["stress_low_prior"] == pytest.approx([0.4, 0.6])
    assert result["stress_reversal"]
    assert result["warnings"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_group_bootstrap_reweights_unequal_groups_and_keeps_pairs():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 1, 1, 0])
    groups = np.repeat(["a", "b", "c"], [5, 1, 4])
    hit = np.eye(2)[y]
    trial = hit.copy()
    trial[[1, 2, 6]] = 1 - trial[[1, 2, 6]]
    base = hit.copy()
    base[[0, 5]] = 1 - base[[0, 5]]
    folds = np.repeat([4, 5], [6, 4])
    result = compare(y, base, trial, groups, folds, 5)
    # Independent reconstruction by concatenating rows of sampled groups.
    rng = np.random.default_rng(5)
    groups_to_rows = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    draws = []
    for batch in rng.integers(3, size=(result["bootstrap_draws"], 3)):
        idx = np.concatenate([groups_to_rows[i] for i in batch])
        draws.append(
            np.mean(y[idx] == trial[idx].argmax(1))
            - np.mean(y[idx] == base[idx].argmax(1))
        )
    assert [result["low"], result["high"]] == pytest.approx(
        np.quantile(draws, [0.025, 0.975])
    )
    assert result["delta"] == -0.1 and result["loss_delta"] > 0
    assert result == compare(y, base, trial, groups, folds, 5)
    equal = compare(y, hit, hit, groups, folds, 3)
    assert equal["low"] == equal["high"] == equal["loss_delta"] == 0
    assert equal["stress_low"] == equal["stress_high"] == 0


def test_reject_leakage_or_misalignment():
    y = np.array([0, 1, 0, 1])
    p = np.eye(2)[y]
    group = [1, 1, 2, 2]
    folds = [0, 0, 1, 1]
    with pytest.raises(ValueError, match="span"):
        compare(y, p, p, group, [0, 1, 0, 1], 17)
    for invalid in ([1] * 4, [1, 2], [0.1, 0.1, 1, 1]):
        with pytest.raises(ValueError):
            compare(y, p, p, group, invalid, 17)
    for invalid in (p * 2, p * np.nan, p[:, :1], p[:2], np.pad(p, ((0, 0), (0, 1)))):
        with pytest.raises(ValueError):
            compare(y, p, invalid, group, folds, 17)
    for invalid in (p * np.nan, p[:2], p[:, :0], p.ravel()):
        with pytest.raises(ValueError):
            profile(y, p, invalid, group, 17)
    with pytest.raises(ValueError):
        profile([3] * 4, p, p, group, 17)
