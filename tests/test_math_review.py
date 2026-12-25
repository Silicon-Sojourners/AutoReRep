"""Counterexamples are measured, never inferred from a title or a success label."""

from copy import deepcopy

import numpy as np
import pytest

from autorerep.openlab import math_review as mr
from autorerep.openlab.direction_validation import DOSES

SEEDS = [7, 17]


def trial(key, forward=-0.03, reverse=0.01, mismatch=0):
    def panel():
        curve = {
            k: {"delta": reverse if x == -1 else forward} for k, x in DOSES.items()
        }
        return {
            "mismatch": mismatch,
            "rows": [{"seed": s, "curve": deepcopy(curve)} for s in SEEDS],
        }

    return {
        "id": key,
        "site": "feature",
        "full_training": panel(),
        "direction_check": panel(),
    }


def predictions(folder, approach, *, wrong_baseline=False, wrong_truth=False):
    """Two independent full and fold panels with nonconstant class responses."""
    (folder / "full_train").mkdir(parents=True)
    for i, seed in enumerate(SEEDS):
        part = folder / f"seed-{seed}" if i else folder
        part.mkdir(exist_ok=True)
        base = np.full((6, 2), 0.5)
        # One real flip at unit dose. The 0.85 dose falls short.
        base[0] = [0.41, 0.59]
        base[1] = [0.30, 0.70]
        base[3] = [0.75, 0.25]
        base[4] = [0.8, 0.2]
        x = np.array([[0.1, -0.1], [-0.05, 0.05], [0.0, 0.0]] * 2)
        z = x * approach
        y = (np.arange(6) + wrong_truth) % 2
        data = {"truth": y, "baseline": base + wrong_baseline, "candidate": base + z}
        np.savez(part / "paired.npz", **data)
        np.savez(part / "operator.npz", reverse=base + x, plus=base + x)
        np.savez(part / "counterfactual.npz", half=base + x, opposite_half=base + x)
        np.savez(
            folder / "full_train" / f"seed-{seed}.npz",
            reverse=base + x,
            half=base + x,
            plus=base + x,
            opposite_half=base + x,
            **data,
        )


def test_rejected_forward_still_contains_a_reproducible_lead():
    row = trial("D1", mismatch=100)
    lead = mr.opportunity(row)
    assert lead["dose"] == -1 and lead["status"] == "pending"
    assert lead["full"] == lead["folds"] == [0.01, 0.01]
    assert "test" not in lead
    # One contradictory seed prevents a universal conclusion.
    row["full_training"]["rows"][1]["curve"]["reverse"]["delta"] = 0
    assert mr.opportunity(row) is None


def test_prefer_the_largest_worst_case_improvement():
    row = trial("D1")
    for panel in ("full_training", "direction_check"):
        for seed in row[panel]["rows"]:
            seed["curve"]["opposite_half"]["delta"] = 0.02
    assert mr.opportunity(row)["dose"] == -0.5
    row["direction_check"]["rows"][1]["curve"]["opposite_half"]["delta"] = 0.001
    assert mr.opportunity(row)["dose"] == -1
    assert mr.opportunity(trial("D2", forward=0.03)) is None


@pytest.mark.parametrize(
    ("status", "factor", "forward", "expected"),
    [
        ("passed", 1, 1 / 6, "tested"),
        ("passed", 0.85, 0, "refuted"),
        ("passed", 0.001, 0, "pending"),
        ("passed", 3.0, 1 / 6, "pending"),
        ("control", 0, 0, "pending"),
        ("passed", -1, 0, "pending"),
        ("passed", 0, 0, "pending"),
        ("rejected", 1, 0.04, "pending"),
    ],
)
def test_only_an_aligned_measured_law_can_answer_a_lead(
    tmp_path, status, factor, forward, expected
):
    predictions(tmp_path / "D1", -1)
    predictions(tmp_path / "D2", factor)
    q = {
        "development_seeds": SEEDS,
        "math_review": mr.initialize(),
        "trials": [trial("D1", reverse=1 / 6), trial("D2", forward=forward, reverse=0)],
    }
    checks = [{"id": "D1", "status": "rejected"}, {"id": "D2", "status": status}]
    # An unlinked change cannot settle even a geometrically similar lead.
    assert mr.replay(tmp_path, q, checks)[0]["status"] == "pending"
    q["math_review"]["leads"] = mr.replay(tmp_path, q, checks)
    q["trials"][1].update(mr.bind_lead(q, "L1", "feature"))
    leads = mr.replay(tmp_path, q, checks)
    assert len(leads) == 1 and leads[0]["status"] == expected
    if expected != "pending":
        assert leads[0]["trial"] == "D2"
        assert len(leads[0]["cosines"]) == 4


@pytest.mark.parametrize("fault", ["wrong_truth", "wrong_baseline"])
def test_evidence_is_bound_to_the_same_prediction_panel(tmp_path, fault):
    predictions(tmp_path / "prior/D1", -1)
    predictions(tmp_path / "D1", 1, **{fault: True})
    with pytest.raises(ValueError, match="labels or predictions changed"):
        mr.correspondence(
            tmp_path, mr.opportunity(trial("prior/D1")), trial("D1"), SEEDS
        )


def test_duplicate_trial_ids_across_sessions_are_not_a_cycle(tmp_path):
    old = trial("prior/D1", reverse=1 / 6)
    current = trial("D1", forward=1 / 6)
    predictions(tmp_path / old["id"], -1)
    predictions(tmp_path / current["id"], 1)
    state = mr.initialize()
    state["history"] = [
        {
            "id": old["id"],
            "site": old["site"],
            "mismatch": 0,
            "response": {k: mr._gains(old, k) for k in DOSES},
        }
    ]
    q = {"development_seeds": SEEDS, "math_review": state, "trials": [current]}
    state["leads"] = mr.replay(tmp_path, {**q, "trials": []}, [])
    current.update(mr.bind_lead(q, "L1", "feature"))
    [lead] = mr.replay(tmp_path, q, [{"id": "D1", "status": "passed"}])
    assert (lead["source"], lead["trial"]) == ("prior/D1", "D1")
    current["full_training"]["rows"][1]["curve"]["candidate"]["delta"] = -0.4
    with pytest.raises(ValueError, match="disagree with paired"):
        mr.replay(tmp_path, q, [{"id": "D1", "status": "passed"}])


def test_no_op_cannot_erase_unanswered_reverse_and_records_are_replayed(
    tmp_path, monkeypatch
):
    state = mr.initialize()
    q = {
        "development_seeds": SEEDS,
        "math_review": state,
        "trials": [trial("D1"), trial("D2", 0, 0)],
    }
    checks = [
        {"id": "D1", "status": "rejected", "errors": []},
        {"id": "D2", "status": "control", "errors": []},
    ]
    monkeypatch.setattr(
        mr.operator_proof,
        "inspect",
        lambda path, *a: deepcopy(checks[int(path.name[1:]) - 1]),
    )
    state.update(checks=checks, leads=mr.replay(tmp_path, q, checks))
    with pytest.raises(ValueError, match="Unanswered training lead"):
        mr.verify(tmp_path, q, "D2")
    state["leads"][0]["status"] = "tested"
    with pytest.raises(ValueError, match="disagree"):
        mr.verify(tmp_path, q, "D2")


def test_rebinding_references_previous_rhs_and_keeps_raw_contract():
    from autorerep.openlab.operator_proof import compile_reference

    law = {
        "direction": "increase",
        "step_rule": "constant",
        "gate_scope": "none",
        "potential": ["x=h-state", "x=x.square()", "x.sum()"],
        "step": "0.2",
    }
    fit = ["h=h.double()", "M=h.sum(0)", "M=M/h.size(0)", "M"]
    source = compile_reference(law, fit)
    assert "_eq_0_h = h.double()" in source
    assert "_eq_2_M = M / _eq_0_h.size(0)" in source
    assert "return _eq_2_M" in source
    assert "return _eq_1_x.sum()" in source
    assert law["potential"][1] == "x=x.square()" and fit[2] == "M=M/h.size(0)"


def test_reference_fit_must_supply_all_read_keys():
    from autorerep.openlab.operator_proof import compile_reference

    law = {
        "direction": "decrease",
        "step_rule": "constant",
        "gate_scope": "none",
        "potential": "(h-state['v']).square().sum()",
        "step": "0.1",
    }
    with pytest.raises(ValueError, match="witness_fit returned"):
        compile_reference(law, ["()"])
    assert "def energy" in compile_reference(law, ["{'v':h.mean(0)}"])


def test_failed_draft_patch_preserves_raw_equations_and_original_source(tmp_path):
    from types import SimpleNamespace

    (tmp_path / "fit_inquiry").mkdir()
    work = tmp_path / "work"
    work.mkdir()
    agent = SimpleNamespace(base=tmp_path, root=work)
    (work / "candidate.py").write_text("x=1")
    q = {"math_review": mr.initialize()}
    raw = {"law": {"direction": "decrease"}, "witness_fit": ["()"], "title": "toy"}
    key = mr.remember_failure(agent, q, raw, "missing state")
    (work / "candidate.py").write_text("x=2")
    changed = mr.failed_arguments(agent, q, key, {"witness_fit": ["h.mean(0)"]})
    assert changed["law"] == raw["law"] and raw["witness_fit"] == ["()"]
    prior = mr.failed_arguments(agent, q, key, None)
    assert prior["arguments"] == raw and prior["source"] == "x=1"
    with pytest.raises(ValueError, match="registered failed"):
        mr.failed_arguments(agent, q, "../x", {})
