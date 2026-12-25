"""Tensor properties are inferred without executing or importing submitted code."""

import json
from textwrap import indent

import pytest

from autorerep.openlab.math_invariants import review


def program(fit, query="return state * h"):
    return (
        "def fit_operator(h,p,y,buffers):\n"
        + indent(fit.strip(), "    ")
        + "\ndef displacement(state,h):\n"
        + indent(query.strip(), "    ")
    )


# Reduced algebra of the Role-SynthCLIP D1 fit, independent of any local corpus.
FIT = """
v = p.float().topk(2, dim=1)
m = (v.values[:, 0] - v.values[:, 1] < 0.3)
g = h.norm(dim=1)
keep = m & (g > 1e-6)
r = torch.log((v.values[keep, 1] / v.values[keep, 0]).clamp_min(1e-6))
d = (r / g[keep] / h.norm(dim=1)[keep]).median().clamp(0.005, 0.25)
w = r / r.sum().clamp_min(1e-6)
return {'scale': d.item(), 'vector': (h[keep] * w[:,None]).sum(0)}
"""
QUERY = "return (state['scale'] * h.norm() * state['vector']).reshape(h.shape)"


def joined(result, key):
    return " ".join(result[key]).lower()


def check_role_case(code):
    findings = review(code)
    assert len(findings["errors"]) == 1
    assert "sign reversal" in joined(findings, "errors")
    assert "empty selection" in joined(findings, "warnings")
    assert "norm may be zero" in joined(findings, "warnings")
    assert "locked fitted coefficient" in joined(findings, "facts")
    assert "no query gate" in joined(findings, "facts")
    # Explicit hypothetical claims must not be silently attributed to the original.
    asserted = review(code, claim={"step_rule": "adaptive", "gate_scope": "both"})
    assert "claimed adaptive step" in joined(asserted, "errors")
    assert "claimed query gating" in joined(asserted, "errors")


def test_role_d1_reduced_proof():
    check_role_case(program(FIT, QUERY))


def test_role_d1_loaded_candidate_with_renamed_variables(tmp_path):
    # Exercise the same invariants on a standalone file without a local study.
    code = tmp_path / "candidate.py"
    fit = FIT.replace("keep", "selected").replace("r =", "ratio =").replace(
        "r /", "ratio /"
    ).replace("r.sum()", "ratio.sum()")
    code.write_text("import torch\n" + program(fit, QUERY), encoding="utf-8")
    check_role_case(code.read_text(encoding="utf-8"))


def test_corrected_log_direction_and_guard_do_not_raise_false_errors():
    fixed = FIT.replace("r = torch.log", "if not keep.any():\n    return {}\nr = -torch.log")
    fixed = fixed.replace("h.norm(dim=1)[keep]", "h.norm(dim=1)[keep].clamp_min(1e-7)")
    gate = "mask = h.norm() < 1\nreturn mask * state['scale'] * h.norm() * state['vector']"
    report = review(program(fixed, gate), claim={"gate_scope": "both", "step_rule": "adaptive"})
    assert not report["errors"]
    assert "empty selection" not in joined(report, "warnings")
    assert "may be zero" not in joined(report, "warnings")
    assert "locked" not in joined(report, "facts")


@pytest.mark.parametrize("definition", [
    "t = torch.topk(p, k=2, dim=-1).values",
    "t, indices = p.topk(2)",
    "t = torch.topk(p,2)[0]",
    "t = torch.softmax(h, dim=-1).topk(2, dim=-1).values",
])
def test_topk_variants_and_positive_counterexample(definition):
    code = program(definition + """
r = (t[..., 1] / t[..., 0]).clamp(min=1e-4).log()
w = r / torch.clamp(torch.sum(r), min=1e-8)
return w
""")
    assert "sign reversal" in joined(review(code), "errors")
    repaired = code.replace("r = (t", "r = -(t")
    assert not review(repaired)["errors"]


@pytest.mark.parametrize("change", [
    ("p.float().topk(2, dim=1)", "p.topk(2, dim=1, sorted=False)"),
    ("p.float().topk(2, dim=1)", "p.topk(2, dim=1, largest=False)"),
    ("p.float().topk(2, dim=1)", "p.topk(2, dim=0)"),
    ("p.float().topk(2, dim=1)", "h.topk(2, dim=1)"),
    ("v.values[keep, 1]", "v.values[m, 1]"),
    ("v.values[keep, 1]", "p.topk(2, dim=1).values[keep, 1]"),
    ("1] / v.values[keep, 0]", "0] / v.values[keep, 1]"),
    ("r / r.sum()", "g[keep] / r.sum()"),
    ("r / r.sum().clamp_min(1e-6)", "r / r.sum().clamp_max(-1e-6)"),
])
def test_no_order_deduced_across_unrelated_rows_axes_or_unknown_values(change):
    report = review(program(FIT.replace(*change), QUERY))
    assert not report["errors"]


def test_unrelated_locked_clamp_does_not_prove_an_adaptive_step_false():
    code = program(FIT.replace("return {", "d2=h.norm()\nreturn {")
                   .replace("d.item()", "d2.item()").replace("w = r /", "w = -r /"), QUERY)
    assert not review(code, claim={"step_rule": "adaptive"})["errors"]


def test_log_difference_uses_the_same_order_only_for_an_identical_transform():
    code = program("""
t, _ = p.topk(2)
a = t[:,1].clamp_min(1e-6).log()
b = t[:,0].clamp_min(1e-6).log()
r = a-b
return r / r.sum().clamp_min(1e-9)
""")
    assert "sign reversal" in joined(review(code), "errors")
    assert not review(code.replace("1e-6", "0.7", 1))["errors"]


def test_rebound_selectors_and_higher_rank_axes_never_imply_order():
    code = program("""
t, _ = p.topk(2)
mask = y == 1
a = t[mask,1]
mask = y == 2
b = t[mask,0]
r = a - b
return r / r.sum().clamp_min(1e-5)
""")
    assert not review(code)["errors"]
    code = program("""
t, _ = h.softmax(-1).topk(2)
r = t[:,1] - t[:,0]
return r / r.sum().clamp_min(1e-5)
""")
    assert not review(code)["errors"]


def test_overridden_function_names_are_not_interpreted_as_torch_calls():
    code = "def log(x):\n    return -x.log()\n" + program(FIT.replace("torch.log", "log"), QUERY)
    assert not review(code)["errors"]


def test_zero_division_and_unknown_denominator_are_distinct():
    bad = review(program("n = h.norm()\nreturn h / (n - n)"))
    assert "identically zero" in joined(bad, "errors")
    maybe = review(program("return h / h.norm()"))
    assert not maybe["errors"] and "norm may be zero" in joined(maybe, "warnings")
    fixed = review(program("return h / h.norm().clamp_min(1e-5)"))
    assert not fixed["errors"] and "may be zero" not in joined(fixed, "warnings")


def test_fit_filter_is_not_a_query_gate_and_an_unused_comparison_does_not_help():
    code = program("return h[p[:,0] > 0.7].mean(0)", "unused = h.norm() < 3\nreturn state * h.norm()")
    assert not review(code, claim={"gate_scope": "fit"})["errors"]
    assert "query gating" in joined(review(code, claim={"gate_scope": "query"}), "errors")
    gated = code.replace("return state *", "return unused * state *")
    assert not review(gated, claim={"gate_scope": "both"})["errors"]


def test_unsupported_helpers_or_invalid_source_never_execute_or_echo_input(tmp_path):
    marker = tmp_path / "this-must-not-be-created"
    code = f"open({str(marker)!r}, 'w').write('private-sentinel')\n" + program(
        "return private_sentinel(p)", "return arbitrary_helper(state, h)"
    )
    for text in (code, "def private_sentinel(:", "", "x = 12345"):
        report = review(text, claim={"gate_scope": "query", "step_rule": "adaptive"})
        assert set(report) == {"warnings", "errors", "facts"}
        assert report["warnings"] and not report["errors"]
        assert "private" not in json.dumps(report) and str(marker) not in json.dumps(report)
    assert not marker.exists()
