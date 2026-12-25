"""Independent directional checks. Only the isolated CPU guest executes tensor code."""

import ast
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from autorerep.openlab.direction_validation import agreement
from autorerep.openlab.operator_proof import compile_reference, inspect, verify_rows

LAW = {
    "direction": "decrease",
    "potential": "0.5 * h.square().sum()",
    "step": "0.25",
    "step_rule": "constant",
    "gate_scope": "none",
}
CONTROL = {"direction": "control"}


def quadratic(x, actual, expected, *, eta=0.25, gate=1, orientation=-1):
    """Exact E(x)=x²/2. Norms lose orientation; signed differences recover it."""
    x, d, ref, eta, gate = np.broadcast_arrays(
        np.atleast_1d(np.asarray(x, dtype=float)), actual, expected, eta, gate
    )
    lengths = np.abs(np.column_stack([x, d, ref, d - ref, d + ref]))

    def energy_change(t):
        return orientation * ((x + t * d) ** 2 - x**2) / 2

    proof = np.column_stack(
        [gate, eta, orientation * x * d, energy_change(0.5), energy_change(1)]
    )
    return lengths, proof


@pytest.mark.parametrize("direction, sign", [("decrease", -1), ("increase", 1)])
def test_oriented_quadratic_and_wrong_energy_sign(direction, sign):
    h = np.array([1.0, -2.0, 0.0])
    d = sign * 0.25 * h
    law = dict(LAW, direction=direction)
    w, proof = quadratic(h, d, d, orientation=sign)
    assert verify_rows(w, proof, law) == ([], 2)
    reversed_sign = quadratic(h, -d, d, orientation=sign)
    errors, count = verify_rows(*reversed_sign, law)
    assert count == 2 and any("local sign" in s.lower() for s in errors)
    assert agreement(reversed_sign[0])["reversed"] == 2
    compiled = ast.parse(compile_reference(law, ["()"]))
    orientation = next(
        n
        for n in compiled.body
        if isinstance(n, ast.Assign) and n.targets[0].id == "orientation"
    )
    assert ast.literal_eval(orientation.value) == sign


def test_correct_gradient_can_still_overshoot_at_full_dose():
    # At x=1, -3*x decreases E locally and at halfway, but ends at -2.
    w, proof = quadratic(1, -3, -3, eta=3)
    np.testing.assert_allclose(proof[0, 2:], [3, 0.375, -1.5])
    errors, count = verify_rows(w, proof, dict(LAW, step="3.0"))
    assert count == 1 and len(errors) == 1 and "full step" in errors[0].lower()
    assert agreement(w)["mismatch"] == 0


def test_positive_slope_and_endpoint_can_hide_a_bad_half_step():
    # E(x)=x(x-.3)(x-.7), E'(0)=.21, E(.5)=-.02, E(1)=.21.
    law = dict(LAW, direction="increase", potential="(h*(h-.3)*(h-.7)).sum()")
    w = np.array([[0, 1, 1, 0, 2]], dtype=float)
    proof = np.array([[1, 1, 0.21, -0.02, 0.21]])
    errors, changed = verify_rows(w, proof, law)
    assert changed == 1 and len(errors) == 1 and "half step" in errors[0].lower()


@pytest.mark.parametrize("scope", ["query", "both"])
def test_query_gate_must_both_close_and_prevent_even_tiny_edits(scope):
    law = dict(LAW, gate_scope=scope, when="h.sum() > 0")
    valid = quadratic([1, -1], [-0.25, 0], [-0.25, 0], gate=[1, 0])
    assert verify_rows(*valid, law) == ([], 1)
    leak = quadratic([1, -1], [-0.25, 1e-11], [-0.25, 0], gate=[1, 0])
    assert agreement(leak[0])["mismatch"] == 0
    assert any("outside" in s.lower() for s in verify_rows(*leak, law)[0])
    open_all = quadratic(1, -0.25, -0.25)
    assert any("never closes" in s.lower() for s in verify_rows(*open_all, law)[0])
    closed_all = quadratic(-1, 0, 0, gate=0)
    assert any("no active" in s.lower() for s in verify_rows(*closed_all, law)[0])


def test_coefficient_not_raw_displacement_determines_adaptivity():
    w, proof = quadratic([1, 2], [-0.25, -0.5], [-0.25, -0.5])
    assert not verify_rows(w, proof, LAW)[0]
    adaptive = dict(LAW, step_rule="adaptive", step="0.25 / h.norm()")
    assert any("step_rule" in e for e in verify_rows(w, proof, adaptive)[0])
    w, proof = quadratic([1, 2], -0.25, -0.25, eta=[0.25, 0.125])
    assert not verify_rows(w, proof, adaptive)[0]
    assert verify_rows(w, proof, LAW)[0]
    proof[0, 1] = 0
    assert any("nonpositive" in e.lower() for e in verify_rows(w, proof, adaptive)[0])


@pytest.mark.parametrize(
    "field,bad", [(0, 0.5), (1, np.inf), (2, np.nan), (4, -np.inf)]
)
def test_malformed_evidence_cannot_pass(field, bad):
    w, proof = quadratic(1, -0.25, -0.25)
    proof[0, field] = bad
    with pytest.raises(ValueError):
        verify_rows(w, proof, LAW)
    with pytest.raises(ValueError):
        verify_rows(w, proof[:, :-1], LAW)


@pytest.mark.parametrize(
    "changes",
    [
        {"direction": "sideways"},
        {"when": "True"},
        {"gate_scope": "both"},
        {"step_rule": "guess"},
        {"unknown": True},
        {"potential": []},
        {"potential": ["x = h.sum()", "undefined * x"]},
    ],
)
def test_invalid_laws_never_reach_the_worker(changes):
    with pytest.raises(ValueError):
        compile_reference({**LAW, **changes}, ["()"])


def archive(folder, law=LAW, seeds=(17, 41)):
    control = law == CONTROL
    step = "torch.zeros_like(h)" if control else "-0.25*h"
    candidate = f"def fit_operator(h,p,y,buffers): return ()\ndef displacement(state,h): return {step}\n"
    (folder / "candidate.py").write_text(candidate, encoding="utf8")
    fit = [] if control else ["()"]
    source = compile_reference(law, fit)
    (folder / "math_witness.py").write_text(source, encoding="utf8")
    pred = {"law": law, "witness": source, "reference_fit": fit}
    for i, seed in enumerate(seeds):
        for file in (
            folder / "full_train" / f"seed-{seed}.npz",
            (folder / f"seed-{seed}" if i else folder) / "counterfactual.npz",
        ):
            file.parent.mkdir(exist_ok=True)
            if control:
                w, _ = quadratic([1, -2], 0, 0)
                np.savez(file, witness=w)
            else:
                w, proof = quadratic([1, -2], [-0.25, 0.5], [-0.25, 0.5])
                np.savez(file, witness=w, certificate=proof)
    return {"id": "D1", "operator": {"prediction": pred}}


@pytest.mark.parametrize("regime", ["full", "folds"])
def test_every_seed_and_regime_is_checked_even_when_the_first_passes(tmp_path, regime):
    row = archive(tmp_path)
    result = inspect(tmp_path, row, [17, 41])
    assert result["status"] == "passed" and result["checked"] == result["active"] == 8
    file = tmp_path / (
        "full_train/seed-41.npz" if regime == "full" else "seed-41/counterfactual.npz"
    )
    w, proof = quadratic([1, -2], [-0.25, -0.5], [-0.25, 0.5])
    np.savez(file, witness=w, certificate=proof)
    rejected = inspect(tmp_path, row, [17, 41])
    assert rejected["status"] == "rejected"
    assert rejected["reversed"] == rejected["mismatches"] == 1
    assert any(f"{regime}/41" in e for e in rejected["errors"])


def test_control_is_exact_zero_even_below_agreement_tolerance(tmp_path):
    row = archive(tmp_path, CONTROL)
    clean = inspect(tmp_path, row, [17, 41])
    assert (
        clean["status"] == "control" and clean["active"] == 0 and clean["checked"] == 8
    )
    w, _ = quadratic([1, -2], [1e-12, 0], 0)
    assert not agreement(w)["mismatch"]
    np.savez(tmp_path / "counterfactual.npz", witness=w)
    dirty = inspect(tmp_path, row, [17, 41])
    assert dirty["status"] == "rejected"
    assert any("control" in e.lower() for e in dirty["errors"])


def test_reference_must_still_match_the_registered_law(tmp_path):
    row = archive(tmp_path)
    (tmp_path / "math_witness.py").write_text("pass\n", encoding="utf8")
    with pytest.raises(ValueError, match="changed"):
        inspect(tmp_path, row, [17, 41])


def test_unknown_or_empty_regimes_cannot_certify_controls(tmp_path):
    row = archive(tmp_path, CONTROL)
    with pytest.raises(ValueError):
        inspect(tmp_path, row, [])
    for path in tmp_path.rglob("*.npz"):
        np.savez(path, witness=np.empty((0, 5)))
    with pytest.raises(ValueError):
        inspect(tmp_path, row, [17, 41])


def test_reference_cannot_bypass_direction_coefficient_or_gate():
    with pytest.raises(ValueError):
        compile_reference(LAW, ["()"], ["h * 7"])
    lengths, proof = quadratic([1, -1], [-0.25, 0], [-0.25, 0], gate=[1, 0])
    for scope in ("none", "fit"):
        errors, _ = verify_rows(lengths, proof, dict(LAW, gate_scope=scope))
        assert any("undeclared" in e.lower() for e in errors)


# One offline invocation exercises both the singleton and vectorized execution paths.
# All tensor functions run inside the guest. Only aggregate synthetic row evidence leaves it.
_GUEST = """
import json
from types import SimpleNamespace
assert not torch.cuda.is_available()
torch.manual_seed(55)
torch.set_num_threads(1)
net = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(2,2)).eval()
def predict(model, data):
    return model(torch.as_tensor(data)).softmax(1).detach().numpy()
def fitted(h,p,y,buffers):
    return torch.eye(h.shape[1], dtype=h.dtype, device=h.device)
query = np.array([[.5,.75],[-.25,.5],[1.,-1.],[2.,.25]], dtype=np.float32)
results = {}
with torch.no_grad():
    for key, src in sources.items():
        namespace = {}
        exec(compile(src, 'math_witness.py', 'exec'), namespace)
        law = SimpleNamespace(**namespace)
        def edit(state,h):
            assert state.dtype == h.dtype == torch.float32
            if key == 'control':
                return torch.zeros_like(h)
            if key == 'gate':
                return torch.where(h[:,0] > 0, -.25*h, torch.zeros_like(h))
            if key == 'adaptive':
                return -(.02 + .01*h.square().sum()) * h
            factor = {'reverse':.25, 'increase':.25, 'overshoot':-3., 'wrong-dose':-.1}.get(key,-.25)
            return factor * (h @ state)
        op = SimpleNamespace(fit_operator=fitted, displacement=edit)
        support = np.tile(query, (1024 if key == 'field' else 1, 1))
        evaluator = intervention(net, predict, op, '0', support, np.arange(len(support))%2,
                                 128, 1, witness=law)
        rows = []
        _, geometry = evaluator(query, compare=rows)
        measures = np.concatenate(rows)
        np.testing.assert_allclose(geometry,measures[:,:2],rtol=1e-6)
        assert np.isfinite(measures).all() and not net[0]._forward_hooks
        results[key] = measures.tolist()
print(json.dumps(results, allow_nan=False))
"""


def test_offline_cpu_pytorch_uses_real_deltas_and_independent_fitted_state():
    image = "autorerep-project:local"
    if (
        not shutil.which("docker")
        or subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            timeout=15,
            check=False,
        ).returncode
    ):
        pytest.skip("Requires the local CPU PyTorch project image")
    law = dict(LAW, potential=["r = h @ state['map']", "0.5 * r.square().sum()"])
    fit = ["M = torch.eye(h.shape[1], dtype=h.dtype, device=h.device)", "{'map': M}"]
    laws = {
        "gradient": law,
        "field": dict(law, field=["h @ state['map']"]),
        "increase": dict(law, direction="increase"),
        "reverse": law,
        "wrong-dose": dict(law, field="h @ state['map']"),
        "overshoot": dict(law, step="3."),
        "gate": dict(law, gate_scope="query", when="h[:,0] > 0"),
        "adaptive": dict(
            law, step_rule="adaptive", step="0.02 + 0.01*h.square().sum()"
        ),
        "control": CONTROL,
    }
    sources = {
        key: compile_reference(value, fit if key != "control" else None)
        for key, value in laws.items()
    }
    runtime = (
        Path(__file__).resolve().parents[1] / "autorerep/openlab/operator_runtime.py"
    )
    script = (
        runtime.read_text(encoding="utf8")
        + "\nsources = "
        + repr(sources)
        + "\n"
        + _GUEST
    )
    result = subprocess.run(
        [
            "docker",
            "run",
            "--pull=never",
            "--rm",
            "-i",
            "--network=none",
            "--read-only",
            "--tmpfs=/tmp:rw,nosuid,nodev,size=128m",
            "--cap-drop=ALL",
            "--cpus=1",
            "--entrypoint=python",
            image,
            "-B",
            "-",
        ],
        input=script.encode(),
        capture_output=True,
        check=False,
        timeout=100,
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")[-2000:]
    actual = json.loads(result.stdout)
    assert actual.keys() == laws.keys()
    for key, rows in actual.items():
        values = np.asarray(rows)
        w, proof = values[:, :5], values[:, 5:]
        lengths = agreement(w)
        if key == "control":
            assert proof.shape == (4, 0)
            assert not np.any(w[:, 1:])
            continue
        errors, active = verify_rows(w, proof, laws[key])
        assert active == (3 if key == "gate" else 4)
        if key == "reverse":
            assert lengths["reversed"] == 4 and any(
                "local sign" in e.lower() for e in errors
            )
        elif key == "overshoot":
            assert not lengths["mismatch"] and any(
                "full step" in e.lower() for e in errors
            )
        elif key == "wrong-dose":
            # A shorter step still decreases the energy but violates the exact law.
            assert not errors and lengths["mismatch"] == 4
        else:
            assert not errors and not lengths["mismatch"]
    # Compare double-precision autograd to an analytic expression for the actual sign.
    radii = np.sqrt([0.5**2 + 0.75**2, 0.25**2 + 0.5**2, 2.0, 2.0**2 + 0.25**2])
    for key, dose in [
        ("gradient", -0.25),
        ("field", -0.25),
        ("reverse", 0.25),
        ("overshoot", -3),
    ]:
        _, expected = quadratic(radii, dose * radii, dose * radii, eta=abs(dose))
        np.testing.assert_allclose(
            np.asarray(actual[key])[:, 5:], expected, rtol=1e-12, atol=1e-12
        )
