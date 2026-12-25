"""Cohort-agnostic transfer diagnostics, adversarial folds and an independent replay."""

import json

import numpy as np
import pytest

from autorerep.openlab import transfer_risk as tr
from autorerep.openlab.inspiration import _signals
from tools import audit_transfer
from tools.audit_prospective import replay
from tools.audit_values import compare


def case():
    y = np.arange(32) % 2
    g = np.arange(32) // 2
    f = g % 4
    x = np.random.default_rng(321).normal(size=(32, 9))
    b = y.copy()
    b[::3] = 1 - b[::3]
    a = y.copy()
    a[1] = 1 - y[1]
    return (
        {
            "baseline": np.eye(2)[b],
            "candidate": np.eye(2)[a],
            "truth": y,
            "groups": g,
            "folds": f,
        },
        x,
        tr.neighborhood(x, y, g, f),
    )


def probes(p):
    return {
        name: p["baseline" if name.endswith("base") else "candidate"]
        for name in tr.RESPONSES
    }


def test_label_blind_anchors_and_disjoint_complement():
    p, x, z = case()
    y, g, f = (p[k] for k in ("truth", "groups", "folds"))
    for k in range(4):
        altered = y.copy()
        altered[f == k] = 1 - altered[f == k]
        changed = tr.neighborhood(x, altered, g, f)
        for key in z:
            np.testing.assert_array_equal(z[key][f == k], changed[key][f == k])
        for i in np.flatnonzero(f == k):
            assert g[f != k][z["anchor"][i]] != g[i]
    g[2] = g[0]
    with pytest.raises(ValueError, match="disjoint"):
        tr.neighborhood(x, y, g, f)


def test_one_vote_per_distinct_group_and_midrank_ties():
    x = np.ones((8, 2))
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    g = np.array([0, 0, 0, 0, 1, 2, 3, 4])
    f = np.array([1, 1, 1, 1, 1, 1, 1, 0])
    z = tr.neighborhood(x, y, g, f)
    assert z["vote"][7] == 0 and z["anchor"][7] == 0
    summary = tr.origin(y, np.eye(2)[y], z)
    assert summary["distant"] == {"n": 0, "errors": 0, "median_margin": None}
    assert summary["neighbor_repairs"] == 0


def test_high_gain_with_reversals_is_not_the_same_experiment():
    p, _, z = case()
    stress = probes(p)
    stable = tr.project(p, stress, z, p["baseline"], 1)
    stress.update(outward_base=p["candidate"], outward_edit=p["baseline"])
    fragile = tr.project(p, stress, z, p["baseline"], 1)
    assert stable["raw"] == fragile["raw"]
    assert stable["point"] > fragile["point"] and stable["point"] > 0
    assert stable["generalization"]["stable_fixes"] == 11
    assert fragile["generalization"]["stable_fixes"] == 0
    assert fragile["confidence"] == "fragile" and fragile["low"] < 0
    assert (
        tr.project(p, stress, z, p["baseline"], 16)["generalization"]["reliability"]
        < fragile["generalization"]["reliability"]
    )
    board = tr.comparison({"D1": stable, "D2": fragile}, "D2")
    assert board["highest"] == ["D1"] and board["gap_to_best"] > 0
    signals = list(_signals({"trials": [{"forecast": fragile}]}))
    assert any("unstable" in note for note, _ in signals)


def test_missing_exposure_flat_and_negative_predictions():
    p, _, z = case()
    p["candidate"] = p["baseline"] = np.eye(2)[p["truth"]]
    z.update(vote=p["truth"], distance=np.ones(len(p["truth"])))
    r = tr.project(p, probes(p), z, p["baseline"], 2)
    risk = r["generalization"]
    assert risk["strata"][0]["repair_rate"] is None
    assert risk["vulnerable_delta"] is risk["tail_delta"] is None
    assert r["point"] == 0 and r["direction"] == "flat" and risk["reliability"] == 0
    p["candidate"] = 1 - p["baseline"]
    r = tr.project(p, probes(p), z, p["baseline"], 3)
    assert r["point"] == pytest.approx(-1) and r["direction"] == "negative"
    json.dumps(r, allow_nan=False)


def test_probe_rows_must_remain_paired():
    p, _, z = case()
    stress = probes(p)
    stress["inward_base"] = stress["inward_base"][:-1]
    with pytest.raises(ValueError, match="share"):
        tr.project(p, stress, z, p["baseline"], 1)


@pytest.mark.parametrize("seed", [0, 2, 23, 81])
def test_replay_from_archived_observations_rejects_wrong_anchor(tmp_path, seed):
    p, x, z = case()
    rng = np.random.default_rng(seed)
    stress = {key: rng.dirichlet([2.0, 1.0], size=len(x)) for key in tr.RESPONSES}
    folder = tmp_path / "D1"
    folder.mkdir()
    np.savez(tmp_path / "layer1.npz", vectors=x)
    np.savez(folder / "operator.npz", null=p["baseline"])
    np.savez(folder / "stress.npz", **z, **stress)
    (folder / "receipts.json").write_text(
        json.dumps(
            [{"training_controls": True, "neighborhood_shifts": [-0.2, 0.2]}] * 4
        )
    )
    observed = audit_transfer.scenarios(folder, {"layer_id": 1}, p)
    for count in (1, 3):
        result = tr.project(p, stress, z, p["baseline"], count)
        compare(result, audit_transfer.update(replay(p, count), observed))
    z["anchor"][0] = -1
    np.savez(folder / "stress.npz", **z, **stress)
    with pytest.raises((ValueError, AssertionError), match="Wrong reference"):
        audit_transfer.scenarios(folder, {"layer_id": 1}, p)
