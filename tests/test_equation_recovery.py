import json
from types import SimpleNamespace

import pytest

from autorerep.openlab import equation_repair, math_review
from autorerep.openlab.operator_proof import compile_reference


@pytest.fixture
def project(tmp_path):
    source = """import torch
def fit_operator(h, p, y, buffers):
    return h.mean(0)
def displacement(state,h):
    delta = h-state
    return delta
"""
    root = tmp_path / "work"
    root.mkdir()
    (tmp_path / "fit_inquiry").mkdir()
    (root / "candidate.py").write_text(source)
    q = {
        "math_review": math_review.initialize(),
        "profile": {"site": "feature", "n": 80},
    }
    s = {
        "goal": "Improve the original model.",
        "benchmark": {
            "inquiry": q,
            "design": {"cards": []},
            "test_results": "do-not-expose",
        },
        "events": [],
    }

    def bind(**options):
        assert options["extra_body"]["thinking"]["type"] == "enabled"
        return options

    def invoke(model, messages, role):
        assert role == "Equation repair"
        assert all("do-not-expose" not in m.content for m in messages)
        assert "delta = h-state" in messages[-1].content
        result = {"candidate_py": source, "registration": {"title": "Correction"}}
        return SimpleNamespace(content=json.dumps(result))

    a = SimpleNamespace(
        s=s,
        base=tmp_path,
        root=root,
        tools={"diagnose_operator": SimpleNamespace(args={})},
        client=SimpleNamespace(bind=bind),
        invoke=invoke,
    )
    for _ in range(2):
        math_review.remember_failure(
            a, q, {"law": {}, "title": "bad"}, "Unclear direction."
        )
        s["events"].append(
            {"summary": "Retry · diagnose_operator", "tool": "diagnose_operator"}
        )
    return a


def test_repair_uses_same_tools_without_direct_scoring_access(project):
    packet = equation_repair.focus(project)
    assert packet["failed"]["id"] == "R2"
    assert "bindings" in packet
    write, registration = equation_repair.solve(project, packet)
    assert write["name"] == "write_file" and write["args"]["path"] == "candidate.py"
    assert registration["name"] == "diagnose_operator"
    assert not project.s["benchmark"]["inquiry"]["math_review"]["checks"]
    assert equation_repair.focus(project) is None
    project.s["events"].extend(
        [
            {"tool": "shell", "summary": "ok"},
            {"tool": "training_probe", "summary": "T1"},
        ]
    )
    assert equation_repair.focus(project) is None


def test_repair_is_unavailable_after_selection(project):
    project.tools = {"select_candidate": object()}
    assert equation_repair.focus(project) is None


def test_partial_law_fix_does_not_replace_unrelated_fields(project):
    q = project.s["benchmark"]["inquiry"]
    key = math_review.remember_failure(
        project,
        q,
        {
            "law": {"direction": "decrease", "step": "1.0", "step_rule": "constant"},
            "active_band": [1, 8],
        },
        "example",
    )
    corrected = math_review.failed_arguments(project, q, key, {"step": "0.5"})
    assert corrected["law"] == {
        "direction": "decrease",
        "step": "0.5",
        "step_rule": "constant",
    }
    assert corrected["active_band"] == [1, 8]


def test_functional_and_mutating_group_sums_preserve_order():
    fit = [
        "m=torch.zeros(3,h.shape[-1])",
        "m.index_add_(0,y,h)",
        "m=m/h.shape[0]",
        "z=torch.stack([m[j] for j in range(3)])",
        "z",
    ]
    law = {
        "direction": "increase",
        "potential": "h.sum()",
        "step": "0.3",
        "step_rule": "constant",
        "gate_scope": "none",
    }
    rendered = compile_reference(law, fit)
    assert "_update_1 = m.index_add_(0, y, h)" in rendered
    assert "[_eq_2_m[j] for j in range(3)]" in rendered


def test_malformed_model_json_cannot_run_a_program(project):
    project.invoke = lambda *args, **kwargs: SimpleNamespace(
        content="no tool requested"
    )
    assert equation_repair.solve(project, {"current": "example"}) == []


@pytest.mark.parametrize("dose", [-1.0, -0.5, 0.1, 0.5, 1.0, 1.25])
def test_signed_trial_transforms_math_and_program_separately(dose):
    import ast

    from autorerep.openlab.signed_trial import transform

    law = {
        "direction": "increase",
        "step": ["norm=h.norm()", "0.15*norm"],
        "potential": "h.max()",
        "step_rule": "adaptive",
        "gate_scope": "none",
    }
    code = "def displacement(state,h):\n    return h-state\n"
    scaled, declared = transform(code, law, dose)
    node = ast.parse(scaled).body[0].body[-1].value
    if dose != 1:
        assert isinstance(node.op, ast.Mult)
        assert ast.literal_eval(node.right) == dose
    assert declared["direction"] == ("decrease" if dose < 0 else "increase")
    if abs(dose) != 1:
        assert declared["step"][-1].endswith("*" + repr(abs(dose)))
    assert law["direction"] == "increase" and law["step"][-1] == "0.15*norm"


def test_ambiguous_piecewise_rescaling_requires_a_fresh_program():
    from autorerep.openlab.signed_trial import scale_source

    with pytest.raises(ValueError, match="single final"):
        scale_source(
            "def displacement(state,h):\n    if h: return h\n    return h*2", -1.0
        )


def test_step_rule_is_conditional_on_the_fitted_state():
    import numpy as np

    from autorerep.openlab.operator_proof import verify_rows

    w = np.ones((4, 5))
    proof = np.ones_like(w)
    folds = np.array([1, 0, 1, 0])
    proof[:, 1] = [1.0, 2.0, 1.0, 2.0]
    law = {"step_rule": "constant", "gate_scope": "none"}
    assert not verify_rows(w, proof, law, folds)[0]
    assert verify_rows(w, proof, law)[0]
    assert verify_rows(w, proof, {**law, "step_rule": "adaptive"}, folds)[0]
    proof[0, 1] += 1e-6
    assert verify_rows(w, proof, law, folds)[0]
    assert verify_rows(w, proof, {**law, "step_rule": "adaptive"}, folds)[0]
    proof[1, 1] += 1e-6
    assert not verify_rows(w, proof, {**law, "step_rule": "adaptive"}, folds)[0]


def test_scalar_fields_can_reuse_declared_potential_symbols_only():
    law = {
        "direction": "increase",
        "potential": ["x=h-state", "u=(x*x).sum()", "0.5*u"],
        "step": "u*0.001",
        "step_rule": "adaptive",
        "gate_scope": "query",
        "when": "u>0",
    }
    ref = compile_reference(law, ["h.mean(0)"])
    assert ref.count("x = h - state") == 3
    with pytest.raises(ValueError, match="Undefined"):
        compile_reference(
            {**law, "step": "support_stat.mean()"},
            ["support_stat=h.mean(0)", "support_stat"],
        )
    with pytest.raises(ValueError, match="Undefined"):
        compile_reference(
            {**law, "potential": ["u=h.norm()", "u=u.square()", "u"]}, ["()"]
        )


def test_scalar_index_batch_lowering_preserves_advanced_indices():
    law = {
        "direction": "increase",
        "potential": "h.norm()",
        "step": "state.double()[torch.argmax(h)].norm()",
        "step_rule": "adaptive",
        "gate_scope": "none",
    }
    ref = compile_reference(law, ["h.T"])
    assert "index_select(0, torch.argmax(h).reshape(1)).squeeze(0)" in ref
    known = compile_reference(
        {**law, "step": "state.double()[torch.argmax(h,dim=1)].norm()"}, ["h.T"]
    )
    assert "index_select" not in known


def test_reconsider_only_allows_control_for_actual_missed_coefficient(project):
    from autorerep.openlab.signed_trial import contrasts

    q = project.s["benchmark"]["inquiry"]

    def row(i, step):
        law = {
            "direction": "increase",
            "step": step,
            "step_rule": "constant",
            "potential": "h.sum()",
        }
        return {
            "id": f"D{i}",
            "cards": [],
            "site": "feature",
            "interpretation": "zero mismatches",
            "operator": {"prediction": {"law": law}},
        }

    q["trials"] = [row(1, "0.01"), row(2, "0.02")]
    q["math_review"]["checks"] = [
        {"id": "D1", "status": "passed"},
        {"id": "D2", "status": "rejected", "checked": 80, "mismatches": 77},
    ]
    assert contrasts(q)[0]["dose"] == 2
    assert equation_repair.reconsider(project) is None
    project.tools["test_signed_revision"] = SimpleNamespace(args={})
    project.client.bind = lambda **kw: kw

    def correct(model, messages, role):
        assert "do-not-expose" not in str(messages) and "77" in str(messages)
        return SimpleNamespace(
            content=json.dumps(
                {"correction": "77 rows", "trial": {"source": "D1", "dose": 2}}
            )
        )

    project.invoke = correct
    project.event = lambda *xs: None
    [call] = equation_repair.reconsider(project)
    assert call["name"] == "test_signed_revision"
    assert equation_repair.reconsider(project) is None
    assert q["math_review"]["corrections"]["D2"]["mismatches"] == 77
    for key in ("site", "cards"):
        old = q["trials"][0][key]
        q["trials"][0][key] = "different"
        assert not contrasts(q)
        q["trials"][0][key] = old
    q["trials"][1]["operator"]["prediction"]["law"]["potential"] = "h.exp().sum()"
    assert not contrasts(q)


def test_signed_step_preserves_constant_and_normalizes_activity(project):
    from autorerep.openlab.equation_checks import constraints
    from autorerep.openlab.signed_trial import arguments

    folder = project.base / "fit_inquiry" / "D1"
    folder.mkdir()
    (folder / "candidate.py").write_text((project.root / "candidate.py").read_text())
    law = {"direction": "increase", "step": "0.3", "step_rule": "constant"}
    pred = {
        "constraints": constraints("gap > 0.6", [0.04, 0.08]),
        "law": law,
        "reference_fit": ["()"],
    }
    row = {
        "site": "feature",
        "cards": [],
        "title": "A",
        "operator": {"equation": "d", "assumptions": "ok", "prediction": pred},
        "formal": {"bindings": [], "proposed_contributions": []},
    }
    (folder / "prediction.json").write_text(json.dumps(row))
    q = project.s["benchmark"]["inquiry"]
    q["trials"] = [{"id": "D1", "full_training": {"mismatch": 0}}]
    q["math_review"]["checks"] = [{"id": "D1", "status": "passed"}]
    q["math_review"]["leads"] = [
        {"id": "L1", "source": "D1", "status": "pending", "dose": -0.5}
    ]
    _, spec = arguments(project, "D1", -0.5, "reason", "effect", "rival", 2, 5, 0.2)
    assert spec["law"] == dict(law, direction="decrease", step="0.15")
    assert spec["activity_rule"] == "gap > 0.6"
    assert spec["active_scale"] == [0.02, 0.04]
    assert spec["answers_lead"] == "L1"


def test_preparation_failure_cannot_publish_an_incomplete_check(project, monkeypatch):
    q = project.s["benchmark"]["inquiry"]
    q.update(development_seeds=[1], trials=[])
    monkeypatch.setattr(
        math_review.operator_proof,
        "inspect",
        lambda *a: {"status": "passed", "id": "D1"},
    )

    def fail(*a, **kw):
        raise ValueError("unmatched training rows")

    monkeypatch.setattr(math_review, "replay", fail)
    with pytest.raises(ValueError, match="unmatched training"):
        math_review.prepare_review(project.base, q, {"id": "D1"}, project.root)
    assert not q["trials"] and not q["math_review"]["checks"]
