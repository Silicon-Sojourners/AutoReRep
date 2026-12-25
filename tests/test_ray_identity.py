"""Synthetic ray identities only. No study data or program execution."""

import json

import numpy as np
import pytest

from autorerep.openlab.ray_identity import audit


def evidence(a, b=0):
    """Emit signed changes for an arbitrary q(t) = a*t + b*t²."""
    a, b = np.broadcast_arrays(np.atleast_1d(a).astype(float), b)
    w = np.tile([1.0, 0.25, 0.25, 0.0, 0.5], (a.size, 1))
    return w, np.column_stack(
        [np.ones_like(a), np.full_like(a, 0.25), a, a / 2 + b / 4, a + b]
    )


@pytest.mark.parametrize(
    "formula",
    [
        "0.5 * (h @ state['Q'] @ h.T).sum()",
        [
            "x = h.reshape(h.shape[0], -1)",
            "c = x - state['mu']",
            "return (c * c).mean()",
        ],
        [
            "z = F.linear(h, state['w'], state['b'])",
            "energy = z.square().sum() / h.numel()",
        ],
        "torch.einsum('nd,df,nf->', h, state[0], h)",
        "torch.sum(torch.square(h[:, 0] - state[1]))",
        "torch.linalg.vector_norm(h - state['v'], ord=2).pow(2)",
        "torch.norm(h, p=2, dim=1).square().mean()",
        "((h - state['v']).norm() ** 2) / 2",
        "torch.dot(h.flatten(), h.flatten())",
        "(torch.matmul(h, state['a']) ** 2).mean(dim=(0, 1))",
    ],
)
def test_quadratic_degree_and_interior_stationary_points(formula):
    # A peak at 2/3, a trough at 1/2, one outside the step and two endpoints.
    w, proof = evidence([4, -1, 2, 2, 0], [-3, 1, -0.5, -1, -1])
    result = audit({"direction": "decrease", "potential": formula}, w, proof)
    assert result["kind"] == "quadratic" and result["checked"] == 5
    assert not result["failures"] and result["max_abs_residual"] == 0
    assert result["stationary_before_unit"] == 2 and result["turn_before_unit"] == 1
    assert result["median_stationary_dose"] == pytest.approx((2 / 3 + 0.5) / 2)
    json.dumps(result, allow_nan=False)


def test_independent_spd_ray_formula_and_one_corrupted_derivative():
    # Signed descent on a real symmetric form with a nonzero offset and cross term.
    rng = np.random.default_rng(8)
    x = rng.normal(size=(17, 3))
    d = rng.normal(size=x.shape)
    q = np.array([[4, 1, 0], [1, 3, -1], [0, -1, 2]])
    bias = np.array([-0.5, 0.4, 0.25])

    def energy(h):
        return 0.5 * np.sum((h @ q) * h, axis=1) + h @ bias + 10

    w, proof = evidence(-np.sum((x @ q + bias) * d, axis=1))
    w[:, 0] = np.linalg.norm(x, axis=1)
    w[:, 1] = np.linalg.norm(d, axis=1)
    proof[:, 3] = energy(x) - energy(x + d / 2)
    proof[:, 4] = energy(x) - energy(x + d)
    law = {"potential": "(0.5 * ((h @ state[0]) * h).sum() + h @ state[1] + 10).sum()"}
    good = audit(law, w, proof)
    assert good["checked"] == 17 and not good["failures"]
    proof[4, 2] += 0.01
    result = audit(law, w, proof)
    assert result["failures"] == 1 and result["warnings"]
    assert result["max_abs_residual"] == pytest.approx(0.01)


def test_affine_and_constant_constraints_are_stronger_than_degree_two():
    w, proof = evidence([1, 0, 2], [0, 0, 1])
    affine = audit({"potential": "state[0] + (h @ state[1]).sum()"}, w, proof)
    assert affine["kind"] == "affine" and affine["failures"] == 1
    constant = audit({"potential": "state[0].mean()"}, w, proof)
    assert constant["kind"] == "constant" and constant["failures"] == 2


def test_activity_threshold_uses_actual_norm_and_preserves_signs():
    w, proof = evidence([1, 1, 1, -2], [-1, -1, -1, 0])
    w[:, 1] = [0, 1e-7, 1.01e-7, 1]
    proof[:2, 3] = 99
    result = audit({"potential": "h.square().mean()"}, w, proof)
    assert result["checked"] == 2 and result["failures"] == 0
    assert result["turn_before_unit"] == 1
    w[:, 1] = 0
    inactive = audit({"potential": "h.mean()"}, w, proof)
    assert not inactive["checked"] and inactive["warnings"]


def test_maximum_of_affine_scores_only_checks_supporting_plane():
    # max(t, 3*t-1.5) switches at t=.75. A polynomial identity would fail.
    w, proof = evidence([1, 1])
    proof[:, 4] = 1.5
    law = {
        "potential": ["z = h @ state[0] + state[1]", "z.max()"],
        "direction": "increase",
    }
    result = audit(law, w, proof)
    assert result["kind"] == "max_affine" and not result["failures"]
    proof[0, 2] = 2
    proof[1, 3] = 1
    assert audit(law, w, proof)["failures"] == 2
    assert audit(dict(law, direction="decrease"), w, proof)["kind"] == "unknown"


@pytest.mark.parametrize(
    "potential",
    [
        "torch.linalg.norm(h, ord=2).square()",
        "h.norm(p=1).square()",
        "h.norm()",
        "h[h>0].sum()",
        "state[h.argmax()]",
        "h.sum() ** 3",
        "h.square().mean() / h.sum()",
        "torch.where(h.sum()>0, h.sum(), -h.sum())",
        "h.sum() if h.sum()>0 else h.mean()",
        "torch.relu(h).mean()",
        "h.detach().mean()",
        "h.float().sum()",
        "h.square().max()",
        "h @ h.T @ h",
        ["p = h.softmax(-1)", "p.mean()"],
        "helper(h)",
        "return h:::",
        [],
        None,
    ],
)
def test_unsupported_data_dependent_or_nonsmooth_paths_stay_unknown(potential):
    result = audit({"direction": "increase", "potential": potential}, *evidence([1, 2]))
    assert result["kind"] == "unknown"
    assert not result["failures"] and not result["checked"] and result["warnings"]


def test_no_evaluation_and_no_source_echo(tmp_path):
    path = tmp_path / "sentinel"
    law = {"potential": f"open({str(path)!r}, 'w').write('sentinel')"}
    report = audit(law, *evidence(1))
    assert report["kind"] == "unknown" and not path.exists()
    assert "sentinel" not in json.dumps(report)


def test_tolerance_is_per_row_and_does_not_hide_smaller_bad_rows():
    w, proof = evidence([1e6, 0.2, 0.1], [-2e6, 0.15, 0])
    proof[0, 3] += 1e-4
    proof[1, 3] += 1e-10
    proof[2, 3] -= 1e-4
    report = audit({"potential": "h.square().mean()"}, w, proof)
    assert report["failures"] == 1
    proof[2, 3] += 1e-4
    report = audit({"potential": "h.square().mean()"}, w, proof.astype(np.float32))
    assert not report["failures"]


def test_bad_shapes_or_nonfinite_records_are_not_silently_dropped():
    w, proof = evidence([1, 2])
    with pytest.raises(ValueError):
        audit({"potential": "h.mean()"}, w[:1], proof)
    proof[0, 2] = np.nan
    with pytest.raises(ValueError):
        audit({"potential": "h.mean()"}, w, proof)
