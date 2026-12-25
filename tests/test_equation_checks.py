"""Executable witnesses and program discrepancies never receive test data."""

import numpy as np
import pytest

from autorerep.local import save_json
from autorerep.openlab import derivation
from autorerep.openlab import equation_checks as eq
from tools.audit_prospective import _implementation


def specification(selector="torch.where(left == right, right, left)"):
    code = derivation.program(
        ["mu=h.mean(0)"],
        "mu",
        ["left=h.argmax(-1)", "right=state.argmax(-1)", "target=" + selector],
        "target[..., None]*h",
    )
    return derivation.record(
        code, site="features", cards=["U/M"], origin=["query.target"]
    )


@pytest.mark.parametrize(
    "expr,variable",
    [
        ("torch.where(left == right, right, left)", "left"),
        ("torch.where(left != right, right, left)", "right"),
        ("np.where(right == left, left, right)", "right"),
        ("torch.where(left > right, left, left)", "left"),
    ],
)
def test_collapse_is_about_selected_values_and_reports_the_actual_source(
    expr, variable
):
    (warning,) = eq.findings(specification(expr))
    assert warning["step"] == "E5"
    assert warning["cards"] == ["U/M"]
    assert warning["kind"] == "selector_identity"
    assert f"values of {variable} in both" in warning["detail"]


@pytest.mark.parametrize(
    "different",
    [
        "torch.where(left < right, right, left)",
        "torch.where(left == 0, left, right)",
        "torch.where(left == right, right + 1, left)",
        "torch.where(left == right, torch.rand(1), torch.rand(1))",
        "state.where(left == right, right, left)",
    ],
)
def test_no_static_conclusion_from_other_operands_or_evaluated_calls(different):
    assert eq.findings(specification(different)) == []


def test_disconnected_sources_and_degenerate_terms_are_distinct_from_limits():
    code = derivation.program([], "0", ["direction=h-state", "v=h-h"], "v")
    labels = derivation.record(
        code, site="x", cards=["c1", "c2"], origin=["direction", "limit"]
    )
    unused, vanished = eq.findings(labels)
    assert unused["cards"] == ["c1"] and unused["kind"] == "unconnected"
    assert vanished["kind"] == "self_difference" and not vanished["cards"]
    # A selector written as a comment or a quoted string is not an expression.
    source = """# torch.where(x == y, y, x)
def fit_operator(h,p,y,buffers):
    raise RuntimeError("must never execute")
def displacement(state,h):
    "torch.where(x == y, y, x)"
    return h
"""
    assert eq.findings(derivation.record(source, site="x", cards=[])) == []


@pytest.mark.parametrize(
    "rule",
    [
        "margin > 1",
        "gap <= -1",
        "confidence == 0.4",
        "gap < __import__('x')",
        "confidence < 1.4",
    ],
)
def test_only_machine_readable_original_probability_rules(rule):
    with pytest.raises(ValueError):
        eq.constraints(rule)
    with pytest.raises(ValueError):
        eq.constraints(None, [0, np.nan])


def test_same_activation_count_can_hide_the_wrong_mask_and_median_can_hide_extremes():
    p = np.array([[0.75, 0.25], [0.5, 0.5], [0.5, 0.5], [0.625, 0.375]])
    geometry = np.array([[1, 0.1], [1, 0.1], [1, 0], [1, 0.8]])
    gate, scale = eq.check_rows(eq.constraints("gap < 5e-1", [0.09, 0.11]), p, geometry)
    assert gate["n"] == 4 and gate["missing"] == gate["extra"] == 1
    assert gate["examples"] == [
        {"row": 0, "value": 0.5, "active": True},
        {"row": 2, "value": 0.0, "active": False},
    ]
    assert scale["violations"] == 1 and scale["examples"][0]["row"] == 3
    assert np.median(geometry[geometry[:, 1] > 0, 1]) == 0.1
    assert gate["verdict"] == scale["verdict"] == "contradicted"
    (gate,) = eq.check_rows(eq.constraints("confidence <= .75"), p, geometry)
    assert not gate["extra"] and gate["missing"] == 1


def test_no_nonzero_base_and_inactive_rows_do_not_verify_scale():
    p = np.array([[0.5, 0.5]])
    for geometry, undefined in [([[1, 0]], 0), ([[0, 2]], 1)]:
        (scale,) = eq.check_rows(eq.constraints(None, [0, 0.2]), p, np.array(geometry))
        assert not scale["n"] and scale["verdict"] == "unobserved"
        assert scale["undefined"] == undefined


def test_revision_preserves_counterexamples_and_offline_replay_catches_changes(
    tmp_path,
):
    p = np.array([[0.75, 0.25], [0.5, 0.5]])
    pairs = {"baseline": p, "candidate": p}
    np.savez(tmp_path / "paired.npz", **pairs)
    original = eq.constraints("gap < 0.5", [0.09, 0.11])
    np.savez(tmp_path / "operator.npz", geometry=np.array([[1, 0.1], [1, 0]]))
    parent = {
        "site": "features",
        "id": "D2",
        "consistency": {
            "implementation": eq.evidence(specification(), original, tmp_path)
        },
    }
    fixed = specification("torch.where(left < right, right, left)")
    np.savez(tmp_path / "operator.npz", geometry=np.array([[1, 0], [1, 0.1]]))
    now = eq.evidence(fixed, original, tmp_path, parent)
    assert now["findings"] == []
    assert now["retest"]["prior_patterns"] == ["selector_identity"]
    assert now["retest"]["remaining_patterns"] == []
    assert now["retest"]["checks"] == [
        {"rule": "activity_rule", "before": 2, "after": 0, "verdict": "observed"}
    ]
    row = {
        "site": "features",
        "consistency": {"implementation": now},
        "formal": fixed,
        "operator": {"prediction": {"constraints": original}},
    }
    assert _implementation(tmp_path, pairs, row, parent) == now
    now["checks"][0]["extra"] += 1
    with pytest.raises(ValueError, match="Per-row"):
        _implementation(tmp_path, pairs, row, parent)
    changed = eq.evidence(fixed, {}, tmp_path, parent)
    check = changed["retest"]["checks"][0]
    assert check["verdict"] == "changed_or_dropped" and check["after"] is None
    assert check["original_replay"]["verdict"] == "observed"
    assert check["original_replay"]["n"] == 2
    row["operator"]["prediction"]["constraints"] = {}
    row["consistency"]["implementation"] = changed
    assert _implementation(tmp_path, pairs, row, parent) == changed
    check["original_replay"]["violations"] = 3
    with pytest.raises(ValueError, match="Retest"):
        _implementation(tmp_path, pairs, row, parent)
    assert (
        eq.evidence(fixed, {}, tmp_path, {**parent, "site": "other"})["retest"] is None
    )


def test_freeze_recomputes_implementation_evidence_instead_of_trusting_agent(tmp_path):
    from autorerep.openlab.fit_inquiry import measurement_audit

    folder = tmp_path / "D1"
    folder.mkdir()
    spec = specification()
    # Use the original line mapping as the program may be reformatted by ast.unparse.
    src = spec["program"]
    spec = derivation.record(
        src, site="features", cards=["U/M"], origin=["query.target"]
    )
    (folder / "candidate.py").write_text(src, encoding="utf8")
    p = np.array([[0.8, 0.2], [0.55, 0.45]])
    np.savez(folder / "paired.npz", baseline=p, candidate=p)
    np.savez(folder / "operator.npz", geometry=np.ones((2, 2)))
    declarations = eq.constraints("gap <= 0.5", [0.95, 1.05])
    row = {
        "id": "D1",
        "site": "features",
        "cards": ["U/M"],
        "parent": "",
        "formal": spec,
        "operator": {"prediction": {"constraints": declarations}},
    }
    save_json(folder / "prediction.json", row)
    row["consistency"] = {
        "observed": measurement_audit(folder),
        "rules": [],
        "implementation": eq.evidence(spec, declarations, folder),
    }
    derivation.verify(tmp_path, row)
    row["consistency"]["implementation"]["findings"].clear()
    with pytest.raises(ValueError, match="behavior"):
        derivation.verify(tmp_path, row)
