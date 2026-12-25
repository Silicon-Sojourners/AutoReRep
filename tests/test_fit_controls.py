"""Planning feedback must keep performance, control design and final evidence separate."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autorerep.openlab import cycle, hypothesis, rehearsal


def review(y, outputs, scoring="neg_mae", band=0.08):
    spec = {
        "scoring": scoring,
        "control_tolerance": band,
        "bundle": {
            "controls": ["paired perturbation"],
            "paired_nulls": [{"mechanism": "matched_intensity"}],
        },
        "specialist_min": -1.0,
        "baseline_min": -1.0,
        "confirmation_min": -1.0,
        "increment": 0.0,
    }
    raw = hypothesis.score_predictions(outputs, y, 1, scoring)
    rows = rehearsal.summary(raw, np.arange(len(y)), spec)["readings"]
    before = deepcopy(rows)
    result = rehearsal.control_review(rows, outputs, spec)
    assert rows == before and not {"gate", "validity", "direction"} & result.keys()
    return result


def test_single_arm_reuse_is_reviewed_on_the_correct_column():
    rng = np.random.default_rng(841)
    y = rng.normal(size=(80, 8))
    outputs = {
        k: y + rng.normal(scale=0.12, size=y.shape) for k in hypothesis.PREDICTIONS
    }
    outputs["control"] = outputs["specialist"][:, None]
    outputs["control_reference"] = np.broadcast_to(y.mean(0), y.shape)[:, None]
    result = review(y, outputs)
    pair = result["pairs"][0]
    assert result["decision"] == "reroute"
    assert pair["matches"] == {"A": "specialist"}
    assert pair["fit_pattern"] == "offset_beyond_noise"
    assert "one-sided ablation" in pair["repair"]
    # Repeating the directional comparison in reverse is a different defect.
    outputs["control_reference"] = outputs["baseline"][:, None]
    outputs["control"], outputs["control_reference"] = (
        outputs["control_reference"],
        outputs["control"],
    )
    result = review(y, outputs)
    assert result["decision"] == "reroute"
    assert "specialist vs rival" in result["pairs"][0]["repair"]


def test_saturated_control_calls_for_a_sensitivity_probe_without_changing_eligibility():
    rng = np.random.default_rng(20)
    y = rng.normal(size=(72, 8))
    outputs = {key: rng.normal(size=y.shape) for key in hypothesis.PREDICTIONS}
    outputs["control"] = outputs["specialist"]
    outputs["control_reference"] = outputs["control"] + rng.normal(
        scale=0.00005, size=y.shape
    )
    result = review(y, outputs, band=0.03)
    pair = result["pairs"][0]
    assert (
        result["decision"] == "inspect"
        and pair["fit_pattern"] == "negligible_variation"
    )
    assert 0 < pair["absolute_score_to_band"] < 0.01
    assert 0 < pair["mean_absolute_output_change"] < 0.0001
    assert "monotonicity" in result["action"] and "repair" not in pair


def test_fixed_class_permutations_do_not_imply_exchangeability():
    rng = np.random.default_rng(17)
    y = rng.integers(0, 4, size=96)
    outputs = {k: rng.dirichlet(np.ones(4), len(y)) for k in hypothesis.PREDICTIONS}
    probs = outputs["specialist"]
    outputs["control"] = np.roll(probs, 1, axis=1)
    outputs["control_reference"] = np.roll(probs, 2, axis=1)
    result = review(y, outputs, "neg_log_loss", 0.05)
    assert result["decision"] == "reroute"
    pair = result["pairs"][0]
    assert pair["same_sorted_probabilities"] is True
    assert "class difficulty" in pair["repair"]
    assert pair["mechanism"] == "matched_intensity"


@pytest.mark.parametrize(
    "offset,width,pattern,decision",
    [
        (0.01, 0.01, "within_band", "proceed"),
        (0.02, 0.08, "imprecise", "inspect"),
        (0.12, 0.10, "imprecise", "inspect"),
        (0.12, 0.01, "offset_beyond_noise", "reroute"),
        (0.03, None, "too_few_groups", "inspect"),
    ],
)
def test_precision_does_not_infer_a_structural_error(offset, width, pattern, decision):
    readings = {
        "control_1": {
            "mean": offset,
            "normal_noise_scale_at_fit_n": width,
            "tolerance": 0.08,
        }
    }
    p = {"scoring": "measured", "bundle": {"controls": ["nuisance"]}}
    review = rehearsal.control_review(readings, {}, p)
    assert review["decision"] == decision
    assert review["pairs"][0]["fit_pattern"] == pattern
    assert ("repair" in review["pairs"][0]) == (decision == "reroute")


def test_fit_recall_keeps_gain_and_guard_tradeoff_without_resetting_standards():
    y = np.array([[4, 4, 0], [0, 1, 3]])
    outputs = {
        "specialist": np.array([[3, 4, 0], [0, 1, 2]]),
        "baseline": np.array([[4, 1, 2], [2, 2, 3]]),
    }
    preview = rehearsal.task_preview(outputs, y, "mae")
    assert preview["gains"]["mae"] > 0
    assert preview["gains"]["peak_mae"] == -1
    assert preview["guard_declines"] == ["peak_mae"]
    assert "scientific rival" in preview["scope"]
    result = {
        "task_preview": preview,
        "control_review": {"decision": "inspect"},
        "route": "R2",
    }
    spec = {"control_tolerance": 0.08}
    state = {
        "stage": "Experiment",
        "routes": [{"id": "R2"}],
        "events": [
            {
                "tool": "test_hypothesis",
                "summary": "Fit rehearsal",
                "detail": json.dumps(spec) + "\n\n" + json.dumps(result),
            }
        ],
    }
    recalled = rehearsal.latest_fit(state)
    assert recalled["task_preview"] == preview
    assert recalled["control_review"]["decision"] == "inspect"
    assert recalled["last_completed_rehearsal"] == spec


def test_diagnostic_returns_design_to_router_once_without_spending_a_panel():
    spec = {"control_tolerance": 0.08, "rehearsal": True}
    route = {
        "id": "R2",
        "controls": ["paired intervention"],
        "paired_nulls": [{"mechanism": "matched_intensity"}],
        "methods": [],
    }
    findings = rehearsal.control_review(
        {
            "control_1": {
                "mean": 0.5,
                "normal_noise_scale_at_fit_n": 0.03,
                "tolerance": 0.08,
            }
        },
        {},
        {"bundle": route, "scoring": "measured"},
    )
    result = {"control_review": findings, "route": "R2"}
    call = {"name": "test_hypothesis", "args": spec}
    state = {
        "stage": "Experiment",
        "intent": "intervene",
        "routes": [route],
        "frames": [{"turns": [{"calls": [call], "results": ["Fit rehearsal only"]}]}],
        "notes": [],
        "evidence": [],
        "events": [
            {
                "tool": "test_hypothesis",
                "summary": "Fit rehearsal",
                "detail": json.dumps(spec) + "\n\n" + json.dumps(result),
            }
        ],
    }

    class Agent:
        s = state

        @property
        def active(self):
            return self.s["frames"][-1]

        def event(self, tool, summary, detail, role, node):
            self.s["events"].append({"tool": tool, "detail": detail, "node": node})

    agent = Agent()
    assert cycle.revisit_failed_design(agent)
    assert state["stage"] == "Method Router" and not state["evidence"]
    assert "offset_beyond_noise" in agent.active["turns"][0]["note"]
    state["stage"] = "Experiment"
    assert not cycle.revisit_failed_design(agent)
