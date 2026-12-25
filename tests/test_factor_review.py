"""Synthetic counterexamples for factor and covariance claims, independent of any task."""

import numpy as np
import pytest

from autorerep.openlab.factor_review import review
from autorerep.openlab.operator_proof import compile_reference


def chol_code(first="up", second="down", *, upper=False):
    low, high = (
        ("factor.T", "factor")
        if upper
        else ("factor", "factor.transpose(0,1).contiguous()")
    )
    return f"""
def fit_operator(features, output, target, aux):
    factor = torch.linalg.cholesky(features.T @ features, upper={upper})
    return {{'up': {high}, 'down': {low}}}

def displacement(params, row):
    x = row.double()
    a = torch.linalg.solve_triangular(params['{first}'], x.t(), upper={first == "up"}).t()
    b = torch.linalg.solve_triangular(params['{second}'], a.t(), upper={second == "up"}).t()
    return b
"""


@pytest.mark.parametrize("upper", [True, False])
def test_two_solves_in_order_and_reversed(upper):
    L = np.array([[1.0, 0.0], [1.0, 1.0]])
    b = np.array([1.0, 0.0])
    expected = np.linalg.solve(L @ L.T, b)
    reversed_order = np.linalg.solve(L, np.linalg.solve(L.T, b))
    np.testing.assert_allclose(expected, [2.0, -1.0])
    np.testing.assert_allclose(reversed_order, [1.0, -1.0])
    np.testing.assert_allclose(reversed_order, np.linalg.solve(L.T @ L, b))
    correct = review(chol_code("down", "up", upper=upper))
    assert not correct["errors"] and not correct["warnings"]
    assert any("(L L.T)^-1" in f for f in correct["facts"])
    bad = review(chol_code(upper=upper))
    assert not bad["errors"]
    assert any("(L.T L)^-1" in f for f in bad["facts"])
    assert any("(1,-1)" in w and "(2,-1)" in w for w in bad["warnings"])


def test_mismatched_triangle_has_a_distinct_explanation():
    code = chol_code("down", "up").replace("upper=False).t()", "upper=True).t()")
    report = review(code)
    assert any("Triangle flag" in w for w in report["warnings"])
    assert not any("reversed order" in w for w in report["warnings"])


@pytest.mark.parametrize(
    "edit",
    [
        ("a.t()", "a"),
        ("upper=True).t()", "upper=True, left=False).t()"),
        ("upper=True).t()", "upper=True, unitriangular=True).t()"),
        ("upper=True).t()", "upper=dynamic).t()"),
        ("'down': factor", "'down': torch.linalg.cholesky(features.T @ features)"),
        ("torch.linalg.cholesky", "mystery_function"),
    ],
)
def test_other_or_unresolved_solve_paths_are_not_called_reversed(edit):
    report = review(chol_code().replace(*edit))
    assert not report["errors"] and not report["warnings"]


def spectrum_source(normalize=False, triangular=True):
    fit = [
        "rows = h.double()",
        "A = rows.T @ rows",
        "sums = torch.zeros(3, rows.shape[1], device=h.device, dtype=h.dtype)",
        "sums = sums.scatter_add(0, y[:,None].expand_as(rows), rows)",
        "counts = torch.bincount(y, minlength=3).clamp_min(1)",
        "C = A - sums.T @ (sums / counts[:, None])"
        if normalize
        else "C = A - sums.T @ sums",
        "values, axes = torch.linalg.eigh(C)",
        "factor = axes @ torch.diag(values.sqrt())",
        "(factor, factor.transpose(0,1).contiguous())",
    ]
    law = {
        "direction": "decrease",
        "step": "0.01",
        "step_rule": "constant",
        "gate_scope": "none",
        "potential": [
            "z = torch.linalg.solve_triangular(state[1], h.T, upper=True).T"
            if triangular
            else "z = torch.linalg.solve(state[0], h.T).T",
            "z.square().sum()",
        ],
    }
    return compile_reference(law, fit)


def test_compiled_reference_reports_two_independent_counterexamples():
    report = review(spectrum_source())
    assert not report["errors"] and len(report["warnings"]) == 2
    assert any("diag(1/n_g)" in w and "14-20=-6" in w for w in report["warnings"])
    assert any("singular" in w and "dense solve" in w for w in report["warnings"])
    rows = np.array([[1.0], [3.0], [2.0]])
    groups = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    S = groups.T @ rows
    np.testing.assert_allclose(rows.T @ rows - S.T @ S, [[-6.0]])
    np.testing.assert_allclose(
        rows.T @ rows - S.T @ (S / groups.sum(0)[:, None]), [[2.0]]
    )
    root = np.array([[0.0, 2.0], [1.0, 0.0]])
    np.testing.assert_allclose(root @ root.T, np.diag([4.0, 1.0]))
    assert np.linalg.det(root) != 0
    assert np.linalg.det(np.tril(root)) == np.linalg.det(np.triu(root)) == 0


@pytest.mark.parametrize(
    "normalized,triangular", [(False, False), (True, True), (True, False)]
)
def test_repairs_are_evaluated_separately(normalized, triangular):
    report = review(spectrum_source(normalized, triangular))
    assert not report["errors"]
    assert any("diag(1/n_g)" in w for w in report["warnings"]) == (not normalized)
    assert any("singular" in w for w in report["warnings"]) == triangular


def test_unrelated_groups_or_covariance_estimates_do_not_imply_a_missing_factor():
    code = spectrum_source(triangular=False).replace("A = rows.T @ rows", "A = p.T @ p")
    assert not review(code)["warnings"]


def test_same_source_with_different_group_assignments_is_not_one_gram():
    code = """
def fit_operator(x,p,y,b):
    a = torch.zeros(2,3)
    b = torch.zeros(2,3)
    a.index_add_(0,y,x)
    b.index_add_(0,p,x)
    return x.T @ x - a.T @ b
"""
    assert not review(code)["warnings"]
    assert len(review(code.replace("a.T @ b", "a.T @ a"))["warnings"]) == 1


def test_clipping_eigenvalues_does_not_make_the_basis_triangular():
    code = spectrum_source(normalize=True).replace(
        "values.sqrt()", "values.clamp_min(1e-8).sqrt()"
    )
    assert any("singular" in w for w in review(code)["warnings"])


def test_no_execution_or_echo(tmp_path):
    marker = tmp_path / "hidden"
    source = f"open({str(marker)!r},'w').write('secret')\n"
    assert "secret" not in str(review(source))
    assert not marker.exists() and not review("syntax error!")["errors"]
