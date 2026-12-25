"""Synthetic training predictions only. No target distribution or task fixtures."""

import json

import numpy as np
import pytest
from scipy.stats import beta

from autorerep.openlab.fit_forecast import forecast


def paired(change, *, y=None, classes=2):
    change = np.asarray(change)
    y = np.arange(len(change)) % 2 if y is None else np.asarray(y)
    a = np.eye(classes)[(y + (change == 1)) % classes]
    b = np.eye(classes)[(y + (change == -1)) % classes]
    return y, a, b


def test_closed_form_regularization_and_marginal_tails():
    y, a, b = paired([1, 0, -1, 1] * 4)
    result = forecast(y, a, b, np.arange(16), np.repeat(np.arange(4), 4))
    assert result["raw"] == 0.25
    assert result["point"] == pytest.approx(4 / 17.5)
    assert result["direction"] == "positive"
    assert result["effective_groups"] == 16
    assert result["discordant_groups"] == 12
    expected = beta.ppf(0.0125, 8.5, 9) - beta.ppf(0.9875, 4.5, 13)
    assert result["stationary_low"] == pytest.approx(expected)
    assert result["low"] <= result["point"] <= result["high"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_repeated_images_cannot_manufacture_precision():
    args = (*paired([1, 1, 0, -1, 0, 1, 1, 0]), np.arange(8), np.arange(8) // 2)
    base = forecast(*args)
    cloned = forecast(*(np.repeat(v, 10, axis=0) for v in args))
    assert cloned["n"] == 80 and cloned["effective_groups"] == base["effective_groups"]
    for key in ("raw", "point", "low", "high", "stationary_low", "stationary_high"):
        assert cloned[key] == pytest.approx(base[key])
    sizes = [5, 1, 1, 1]
    r = forecast(
        *paired([1] * 5 + [0] * 3), np.repeat(np.arange(4), sizes), [0] * 6 + [1] * 2
    )
    assert r["effective_groups"] == pytest.approx(64 / 28)
    assert r["discordant_groups"] == 1
    assert r["confidence"] == "fragile" and r["advice"] == "challenge"
    assert r["leave_one_group_low"] == r["leave_one_fold_low"] == 0


def test_unknown_class_mix_can_reverse_a_consistent_fold_direction():
    y, a, b = paired([1, 1, 1, -1, -1] * 4, y=[0, 0, 0, 1, 1] * 4)
    result = forecast(y, a, b, np.arange(20), np.repeat(np.arange(4), 5))
    assert result["fold_low"] == result["fold_high"] == 0.2
    assert result["balanced"] == 0.0
    assert result["mix_low"] == pytest.approx(-0.2)
    assert result["mix_high"] == pytest.approx(0.6)
    assert result["unrestricted_low"] == -1 and result["unrestricted_high"] == 1
    assert result["confidence"] == "fragile" and result["advice"] == "challenge"


def test_search_broadens_uncertainty_without_rewriting_the_observed_effect():
    args = (
        *paired([1, 0, 0, 1, 0, 0, 0, 0] * 32),
        np.arange(256),
        np.arange(256) // 64,
    )
    first, last = forecast(*args), forecast(*args, tried=32)
    assert last["low"] < first["low"] < first["high"] < last["high"]
    assert last["point"] == first["point"] and last["tried"] == 32
    assert first["confidence"] == "consistent" and first["advice"] == "compare"
    flipped = forecast(args[0], args[2], args[1], *args[3:])
    assert flipped["point"] == -first["point"]
    assert flipped["low"] == pytest.approx(-first["high"])
    assert flipped["high"] == pytest.approx(-first["low"])
    assert flipped["direction"] == "negative" and flipped["advice"] == "retain"


def test_no_discordant_rows_still_has_nonzero_uncertainty():
    for size in (4, 100):
        args = (*paired([0] * size), np.arange(size), np.arange(size) % 2)
        r = forecast(*args)
        assert r["point"] == r["raw"] == r["discordant_groups"] == 0
        assert r["low"] < 0 < r["high"]
        assert r["confidence"] == "limited" and r["advice"] == "retain"
        if size == 4:
            small = r["high"]
        else:
            assert r["high"] < small


def test_unseen_class_is_not_silently_given_zero_effect():
    args = (*paired([1] * 64, classes=3), np.arange(64), np.arange(64) // 16)
    r = forecast(*args)
    assert r["balanced"] is None and r["confidence"] == "limited"
    assert (r["unrestricted_low"], r["unrestricted_high"]) == (-1, 1)
    assert r["advice"] == "challenge"


def test_rejects_leakage_or_malformed_inputs():
    y, a, b = paired([0, 1, -1, 0])
    with pytest.raises(ValueError, match="group-disjoint"):
        forecast(y, a, b, [10, 11, 10, 12], [0, 0, 1, 1])
    with pytest.raises(ValueError):
        forecast(y, a, b, np.arange(4), [0] * 4)
    with pytest.raises(ValueError):
        forecast(y, a, 2 * b, np.arange(4), np.arange(4))
    for invalid in [0, True, 2.5]:
        with pytest.raises(ValueError, match="tried"):
            forecast(y, a, b, np.arange(4), np.arange(4), tried=invalid)
