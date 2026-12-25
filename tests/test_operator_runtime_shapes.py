"""CPU evidence checks. Run this file directly for the offline PyTorch smoke test."""

import runpy
import subprocess
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

RUNTIME = Path(__file__).resolve().parents[1] / "autorerep/openlab/operator_runtime.py"


@pytest.fixture
def runtime(monkeypatch):
    # PyTorch is intentionally only installed in the worker container.
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(is_tensor=lambda _: False)
    )
    return runpy.run_path(str(RUNTIME))


@pytest.mark.parametrize(
    "message",
    [
        "mat1 and mat2 shapes cannot be multiplied (2x7 and 3x9)",
        "size mismatch, got input (2), mat (2x7), vec (3)",
        "Expected size for first two dimensions of batch2 tensor to be: [2, 7] but got: [2, 3].",
        "inconsistent tensor size, expected tensor [7] and src [3] to have the same number of elements",
    ],
)
def test_contraction_dimensions(runtime, message):
    assert "7 != 3" in runtime["matmul_conflict"](message)
    assert runtime["matmul_conflict"]("another exception") == ""


def test_numpy_shape_error_identifies_inner_frame_and_hides_values(runtime, tmp_path):
    source = """def project(h, state):
    return h @ state['basis']
def displacement(state, h):
    return project(h, state)
"""
    path = tmp_path / "candidate.py"
    path.write_text(source)
    scope = runpy.run_path(str(path))
    state = {
        "basis": np.ones((3, 8)),
        "private_row_id": np.zeros((9,)),
        "info": "private",
    }
    h = np.full((2, 7), 493.125)
    with pytest.raises(RuntimeError) as err:
        runtime["_invoke"](scope["displacement"], state, h)
    detail = "".join(traceback.format_exception(err.value))
    assert "candidate.py:2" in detail and "candidate.py:4" in detail
    assert "h=[2, 7] float64" in detail and "state[basis]=[3, 8] float64" in detail
    assert "3 != 7" in detail and "[N,D] @ [D,K]" in detail
    assert "private" not in detail and "493.125" not in detail


def test_no_value_or_diagnostic_on_success_or_data_bearing_error(
    runtime, capsys, tmp_path
):
    source = """def fit_operator(h):
    raise ValueError('hidden payload ' + str(h))
"""
    path = tmp_path / "candidate.py"
    path.write_text(source)
    scope = runpy.run_path(str(path))
    h = np.array([182.75])
    with pytest.raises(RuntimeError) as err:
        runtime["_invoke"](scope["fit_operator"], h)
    detail = "".join(traceback.format_exception(err.value))
    assert "ValueError" in detail and "candidate.py:2" in detail
    assert "hidden payload" not in detail and "182.75" not in detail
    assert "Matmul" not in detail and runtime["_invoke"](lambda: 3) == 3
    assert capsys.readouterr() == ("", "")


def smoke():
    script = (
        RUNTIME.read_text(encoding="utf8")
        + """
from types import SimpleNamespace
assert not torch.cuda.is_available()
net=torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(7, 2))
def predict(model, x):
    return model(torch.as_tensor(x)).softmax(1).detach().numpy()
X = np.full((4, 7), 721.1875, np.float32)
def start(source):
    scope = {"torch": torch}
    exec(compile(source, "/work/candidate.py", "exec"), scope)
    return intervention(net, predict, SimpleNamespace(**scope), "0", X, np.arange(4)%2, 2, 1)
def fail(source, checks):
    try:
        start(source)(X[:2])
    except (RuntimeError,ValueError) as exc:
        text = str(exc)
        assert all(part in text for part in checks), text
        assert "721.1875" not in text and not net[0]._forward_hooks
    else:
        raise AssertionError("Failed edit must not be accepted")
fail('''def fit_operator(h,p,y,buffers):
    q = torch.ones(3, 6)
    return h @ q
''', ["fit_operator", "candidate.py:3", "q=[3, 6] torch.float32", "7 != 3", "[N,D] @ [D,K]"])
fit = '''def fit_operator(h,p,y,buffers):
    return {'map': torch.ones(3,6)}
'''
fail(fit + '''def displacement(state,h):
    return h @ state["map"]
''', ["displacement", "candidate.py:4", "h=[1, 7] torch.float32", "state[map]=[3, 6] torch.float32", "7 != 3"])
fail(fit + '''def displacement(state,h):
    return h[:, :2]
''', ["h shape [1, 7] torch.float32", "Received [1, 2] torch.float32"])
probe = start(fit + '''def displacement(state,h):
    assert h.shape == (1, 7) and h.untyped_storage().nbytes() == h.numel()*h.element_size()
    return h.median(dim=0,keepdim=True).values.expand_as(h)
''')
varied = np.arange(28,dtype=np.float32).reshape(4,7)/20
np.testing.assert_allclose(probe(varied)[0],predict(net,2*varied))
np.testing.assert_allclose(probe(varied)[1][:,1],np.linalg.norm(varied,axis=1),rtol=1e-6)
op = start(fit + '''def displacement(state,h):
    return torch.zeros_like(h)
''')
np.testing.assert_allclose(op(X)[0],predict(net,X))
# Nonlinear downstream map, batched, under the same no-grad context as the worker.
torch.manual_seed(43)
torch.set_num_threads(1)
net = torch.nn.Sequential(torch.nn.Identity(),torch.nn.Linear(7,9),torch.nn.Tanh(),torch.nn.Linear(9,3)).eval().requires_grad_(False)
X = torch.randn(37,7).numpy()
P = predict(net, X)
with torch.no_grad():
    def fit_operator(h,p,y,buffers):
        J = buffers['logit_jacobian']
        assert J.shape == (37,3,7) and not J.requires_grad
        assert torch.allclose(J.sum(1), torch.zeros_like(h),atol=1e-6)
        assert torch.allclose(buffers['support_logits'].softmax(1),p, atol=1e-6)
        buffers['param:1.weight'].zero_()
        u = torch.randn_like(h)
        fd = (net(h+0.002*u)-net(h-0.002*u))/0.004
        torch.testing.assert_close((J*u[:,None,:]).sum(2),fd-fd.mean(1,keepdim=True),atol=6e-5,rtol=1e-3)
        return 0
    program=SimpleNamespace(fit_operator=fit_operator,displacement=lambda s,h: h*0)
    for site in ('0','1 (input)'):
        run = intervention(net,predict,program,site,X,np.arange(37)%3,16,17,pullback=True)
        np.testing.assert_allclose(run(X)[0],P,atol=1e-6)
        assert not net[0]._forward_hooks and not net[1]._forward_pre_hooks
    try:
        _differential(net,net[0],False,X,P[:,::-1].copy(),'cpu')
        raise AssertionError("Mismatch must not return a derivative")
    except ValueError as exc:
        assert 'logits' in str(exc) and not net[0]._forward_hooks
print("CPU PyTorch operator checks passed")
"""
    )
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network=none",
            "--read-only",
            "--entrypoint=python",
            "autorerep-project:local",
            "-B",
            "-",
        ],
        input=script.encode(),
        check=True,
        timeout=90,
    )


if __name__ == "__main__":
    smoke()
