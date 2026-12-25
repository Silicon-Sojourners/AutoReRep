"""Known-response tests. No model, task-specific algorithm or data required."""

import json

import numpy as np
import pytest

from autorerep.openlab.operator_effect import analyze


def softmax(z):
    unnorm = np.exp(z - z.max(1, keepdims=True))
    return unnorm / unnorm.sum(1, keepdims=True)


def test_centered_log_recovers_the_affine_readout_and_all_rival_crossings():
    z = np.array([[2, 1.8, 0], [1, 0, -1], [2, 0, 1], [1, 0, 0]])
    # The third-ranked class is the first to overtake the winner on row zero.
    v = np.array([[0, 0.1, 4], [0, 4, 0], [0, 0, 2], [0, 0.3, 0]])
    y = np.array([0, 1, 1, 0])

    def arm(t):
        return softmax(z + t * v + t**2 * np.arange(4)[:, None] * 10)

    x = analyze(y, arm(0), arm(1), arm(0.1), arm(-0.1), arm(-1), arm(0), [[2, 0.3]] * 4)
    assert x["predicted"] == x["observed"] == x["actual"]
    assert x["predicted"] == {"changed": 3, "improved": 1, "harmed": 1, "delta": 0}
    assert x["matched_changes"] == 3 and x["direction_n"] == 4
    assert x["relative_error"] < 1e-12 and x["cosine"] == pytest.approx(1)
    assert x["first_crossing"] == pytest.approx(0.5)
    assert x["displacement_ratio"] == pytest.approx(0.15)
    assert x["harm_gap"] == pytest.approx(2) and x["harm_push"] == pytest.approx(4)
    assert x["null"]["changed"] == x["reverse"]["changed"] == 0
    assert x["examples"][0]["to"] == 2
    assert x["examples"][0]["predicted_push"] == pytest.approx(4)
    assert x["score_ratio"] == pytest.approx(np.median(v.std(1) / z.std(1)))
    assert json.loads(json.dumps(x, allow_nan=False)) == x


def test_nonlinearity_falsifies_predicted_correction_and_matches_a_control():
    # A quadratic term vanishes in the symmetric probe and dominates at t=1.
    def arm(t):
        return softmax(np.array([[1, 2 * t - 4 * t**2]]))

    result = analyze(
        [1], arm(0), arm(1), arm(0.1), arm(-0.1), arm(-1), arm(1), [[1, 0.2]]
    )
    assert result["predicted"]["improved"] == 1
    assert result["observed"]["changed"] == result["matched_changes"] == 0
    assert result["cosine"] == pytest.approx(-1)
    assert result["relative_error"] == pytest.approx(2)
    assert any("scrambled" in w for w in result["warnings"])


def test_dose_path_uses_local_probes_and_counts_changes_by_true_class():
    z = np.tile([1.0, 0.0], (6, 1))
    v = np.array([np.zeros(6), [5, 3, 1.5, 0.8, 0, -1]]).T
    y = [0, 1, 1, 0, 1, 0]
    base = softmax(z)
    # Unit dose deliberately fails to realize even one predicted change.
    x = analyze(
        y,
        base,
        base,
        softmax(z + 0.1 * v),
        softmax(z - 0.1 * v),
        base,
        base,
        [[1, 0.3]] * 6,
    )
    path = x["dose_path"]
    assert [row["dose"] for row in path] == [0.25, 0.5, 1.0, 1.5]
    assert [row["improved"] for row in path] == [0, 1, 2, 2]
    assert [row["harmed"] for row in path] == [1, 1, 1, 2]
    assert [row["changed"] for row in path] == [1, 2, 3, 4]
    assert [row["delta"] for row in path] == [-1 / 6, 0, 1 / 6, 0]
    assert path[2] == {"dose": 1, "ties": 0, **x["predicted"]}
    assert x["observed"]["changed"] == 0
    assert x["predicted_by_class"] == [
        {"label": 0, "n": 3, "improved": 0, "harmed": 1},
        {"label": 1, "n": 3, "improved": 2, "harmed": 0},
    ]


def test_predicting_a_change_to_the_wrong_rival_is_not_a_match():
    base = np.array([[2, 1, 0]])
    local = np.array([[0, 2, 0]])
    original = softmax(base)
    x = analyze(
        [1],
        original,
        softmax(base + [0, 0, 3]),
        softmax(base + 0.1 * local),
        softmax(base - 0.1 * local),
        softmax(base - local),
        original,
        [[1, 0.2]],
    )
    assert x["predicted"]["changed"] == x["observed"]["changed"] == 1
    assert x["predicted"]["improved"] == 1 and x["observed"]["improved"] == 0
    assert x["matched_changes"] == 0
    assert x["examples"][0]["predicted"] == 1
    assert x["examples"][0]["to"] == 2


def test_zero_probabilities_and_ties_preserve_full_control_counts():
    base = np.array([[1, 0], [0.5, 0.5], [0.2, 0.8], [0.1, 0.9]])
    full = 1 - base
    plus = np.array([[1, 0], [0.5, 0.5], [0, 1], [0.1, 0.9]])
    full[-1] = 0.5
    x = analyze([0, 1, 1, 1], base, full, plus, base, base, full, [[0, 0]] * 4)
    assert x["resolved"] == x["direction_n"] == 0
    assert x["predicted"]["delta"] is x["cosine"] is x["score_ratio"] is None
    assert x["relative_error"] is x["displacement_ratio"] is None
    assert x["actual"]["harmed"] == x["null"]["harmed"] == 3
    assert x["reverse"]["delta"] == 0
    assert all(row["delta"] is None for row in x["dose_path"])
    assert x["predicted_by_class"] == []
    assert x["warnings"]
    json.dumps(x, allow_nan=False)


def test_zero_step_is_not_directional_support():
    p = np.array([[0.7, 0.3]])
    x = analyze([1], p, p, p, p, p, p, [[1, 0]])
    assert x["resolved"] == 1 and not x["direction_n"]
    assert x["score_ratio"] == x["displacement_ratio"] == 0
    assert x["cosine"] is x["relative_error"] is x["first_crossing"] is None
    assert not x["examples"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epsilon": 0},
        {"epsilon": 1},
        {"geometry": [[0, -1]]},
        {"geometry": [[0, np.inf]]},
        {"y": [2]},
        {"y": [0, 1]},
        {"plus": [[0.1, 0.8]]},
        {"minus": [[0.1, 0.8, 0.1]]},
        {"reverse": [[np.nan, 0.2]]},
    ],
)
def test_inputs_must_be_finite_and_aligned(kwargs):
    args = {
        key: [[0.7, 0.3]]
        for key in ["baseline", "candidate", "plus", "minus", "reverse", "null"]
    }
    args.update(y=[0], geometry=[[1, 0]])
    with pytest.raises(ValueError):
        analyze(**(args | kwargs))
