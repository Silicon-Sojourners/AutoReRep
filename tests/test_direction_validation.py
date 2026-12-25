"""Counterexamples for the signed-operator and held-seed diagnostics."""

import numpy as np
import pytest

from autorerep.openlab import direction_validation as dv
from autorerep.openlab.decision_transfer import attribution, dependence


def test_sign_gate_and_scale_are_distinct():
    m = np.array(
        [
            [10, 2, 2, 4, 0],
            [10, 0, 1, 1, 1],
            [10, 2, 1, 1, 3],
            [10, 2, 2, 0, 4],
            [10, 0, 0, 0, 0],
            [10, 2, 2, 0.0001, 4],
        ]
    )
    result = dv.agreement(m)
    assert (
        result["checked"],
        result["mismatch"],
        result["reversed"],
        result["active_disagreements"],
    ) == (6, 3, 1, 1)
    assert result["examples"][0]["cosine"] == -1
    with pytest.raises(ValueError):
        dv.agreement(-m)


def test_proxy_agreement_without_improvement():
    y = np.array([0, 1, 0, 1])
    before = np.array([0, 0, 1, 1])
    proxy = 1 - before
    evidence = dependence(y, before, proxy, proxy)
    assert evidence["adopted"] == 4 and evidence["protected_lost"] == 2
    assert evidence["agreement"] == 1 and evidence["advantage_beyond_proxy"] == 0
    assert evidence["break_even_original_error"] == 0.5


def test_fold_local_indices_are_mapped_into_the_complement(tmp_path):
    panel(tmp_path)
    panel(tmp_path, 41)
    for root in (tmp_path, tmp_path / "seed-41"):
        np.savez(root / "stress.npz", anchor=np.arange(16) % 2, vote=np.arange(16) % 2)
    result = attribution(tmp_path, [17, 41])
    assert all(row["nearest"]["agreement"] == 1 for row in result["rows"])
    np.savez(tmp_path / "stress.npz", anchor=np.full(16, 12), vote=np.arange(16) % 2)
    with pytest.raises(ValueError, match="complement anchor"):
        attribution(tmp_path, [17, 41])


def test_witness_closed_scope_and_identical_equation():
    first = dv.witness_source(["mu = state", "mu - h"], ["h.mean(0)"])
    assert dv.duplicate(first, first)
    assert first == dv.witness_source(
        ["mu = state", "return mu - h"], ["packed = h.mean(0)"]
    )
    assert first == dv.witness_source(
        ["mu = state", "direction = mu - h"], ["return h.mean(0)"]
    )
    with pytest.raises(ValueError, match="one tensor"):
        dv.witness_source(["d=state-h; return d"])
    assert not dv.duplicate(first, dv.witness_source(["-(h - state)"]))
    with pytest.raises(ValueError, match="Undefined"):
        dv.witness_source(["candidate.displacement(state,h)"])
    with pytest.raises(ValueError, match="Provide witness"):
        dv.witness_source([])
    multi = dv.witness_source(
        ["center, n = state", "return center/n-h"], ["return (h.sum(0), len(h))"]
    )
    assert "(center, n) = state" in multi
    with pytest.raises(ValueError, match="already defined"):
        dv.witness_source(["z,z=state", "return z"])
    with pytest.raises(ValueError, match="Expected named symbols"):
        dv.witness_source(["state[0],z=state", "return z"])


def panel(root, seed=0, reverse=False, drift=False, flip=False):
    path = root / f"seed-{seed}" if seed else root
    path.mkdir(exist_ok=True)
    y = np.arange(16) % 2
    p = np.eye(2)[y]
    q = p[:, ::-1]
    base = p.copy()
    base[::4] = q[::4]
    now = q if reverse else p
    np.savez(
        path / "paired.npz",
        truth=y,
        groups=np.arange(len(y)),
        folds=np.arange(len(y)) // 4,
        baseline=base,
        candidate=now,
    )
    np.savez(
        path / "stress.npz",
        inward_base=base,
        inward_edit=now,
        outward_base=base,
        outward_edit=q if drift else now,
    )
    np.savez(
        path / "operator.npz",
        geometry=np.ones((16, 2)),
        reverse=p if reverse else q,
        plus=now,
        minus=base,
    )
    np.savez(
        path / "counterfactual.npz",
        half=now,
        opposite_half=base,
        witness=np.tile([1, 1, 1, 2, 0] if flip else [1, 1, 1, 0, 2], (16, 1)),
    )


def test_cross_seed_shrinkage_no_pseudoreplication(tmp_path):
    panel(tmp_path)
    panel(tmp_path, 41)
    common = dv.forecast(tmp_path, [17, 41], 1)
    assert common["raw"] == 0.25 and 0 < common["point"] < 0.25
    assert common["group_variance"] == pytest.approx(0.25 * 0.75 / 15)
    assert dv.forecast(tmp_path, [17, 41], 3)["point"] < common["point"]
    panel(tmp_path, 41, drift=True)
    assert dv.forecast(tmp_path, [17, 41], 1)["point"] < common["point"]
    panel(tmp_path, 41, reverse=True)
    conflict = dv.forecast(tmp_path, [17, 41], 1)
    assert conflict["raw"] == -0.25 and conflict["seed_variance"] == 0.5
    assert abs(conflict["point"]) < common["point"]
    with np.load(tmp_path / "seed-41/paired.npz") as src:
        data = dict(src)
    data["folds"] = data["folds"][::-1]
    np.savez(tmp_path / "seed-41/paired.npz", **data)
    with pytest.raises(ValueError, match="Mismatched"):
        dv.forecast(tmp_path, [17, 41], 1)


def test_wrong_sign_and_counterfactual_reversal_are_not_interchangeable(tmp_path):
    root = tmp_path / "D1"
    panel(root, flip=True)
    panel(root, 41, reverse=True)
    witness = dv.witness_source(["state-h"])
    (root / "math_witness.py").write_text(witness)
    (root / "candidate.py").write_text(dv.witness_source(["h-state"]))
    check = dv.diagnose(root, [17, 41])
    assert check["checked"] == 32 and check["mismatch"] == check["reversed"] == 16
    assert check["rows"][0]["curve"]["candidate"]["fixes"] == 4
    assert check["rows"][1]["mismatch"] == 0 and check["reverse_wins"] == 1
    assert not check["identical_expression"]
    row = {
        "direction_check": check,
        "operator": {"prediction": {"witness": witness}},
        "id": "D1",
    }
    dv.validate(tmp_path, row, [17, 41])
    (root / "math_witness.py").write_text(dv.witness_source(["h-state"]))
    with pytest.raises(ValueError, match="witness changed"):
        dv.validate(tmp_path, row, [17, 41])
