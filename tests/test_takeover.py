"""Algorithm and numerical checks use an unseen Conv1d sequence network in the real guest."""

import json
from types import SimpleNamespace
import numpy as np
import pytest
from autorerep.openlab import sandbox, training, takeover
from autorerep.openlab.project import Resources

MODULE = """
import torch
class Echo(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=torch.nn.Conv1d(1,4,3,padding=1)
        self.score=torch.nn.Sequential(torch.nn.Linear(4,4),torch.nn.Linear(4,2))
    def forward(self,x):
        return self.score(self.stem(x[:,None,:]).mean(-1)),None
raise RuntimeError("training entry should not be executed")
"""

BINDING = """
import torch
def build_model(project):
    return project("project").Echo()
def predict(model,x):
    return model(x)[0]
def make_optimizer(params):
    return torch.optim.SGD(params,lr=.01)
def make_scheduler(optimizer,epochs):
    return torch.optim.lr_scheduler.StepLR(optimizer,1,.8)
def base_loss(z,y):
    return torch.nn.functional.cross_entropy(z,y)
"""

BODY = """
import torch
# A local helper with the name of a binding cannot overwrite the baseline.
def predict(*args):raise RuntimeError("binding overwritten")
class Branch(torch.nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.c=0.1 if arm=='candidate' else -0.1
        if MODE=='activation':self.b=torch.nn.Parameter(torch.tensor(.02))
    def calibrate(self,h,z,y,x,g0,w0):
        if MODE=='gradient':
            assert g0.shape==w0.shape==(4,4)
            self.register_buffer('norm',1+g0.square().sum())
    def forward(self,h,*args):
        if MODE=="activation":return h+self.c*torch.tanh(h)+self.b
        if MODE=="objective":return self.c*h.square().mean()
        return h+self.c*torch.tanh(h)/self.norm
def make_component(arm,shape):return Branch(arm)
def counterexample(h,z,y,x,g0,w0):
    return torch.zeros_like(h),z,y,x,torch.zeros_like(g0) if g0 is not None else None,w0
def prerequisite(h,z,y,x,g0,w0):
    if MODE=="gradient":return g0.square().sum()
    assert g0 is None and w0 is None
    return h.square().mean()
"""


def settings(tmp_path):
    private = tmp_path / "private"
    private.mkdir()
    (private / "code.py").write_text(MODULE, encoding="utf8")
    r = dict(
        seed=122,
        model_shape=[],
        torch_project={"checkpoint": None},
        lab={},
        card=dict(
            task="classification",
            epochs=2,
            device="cpu",
            n_classes=2,
            n_features=10,
            splits={"fit": 24, "pilot": 8},
        ),
        resources=Resources(torch=True, epochs=2, memory_mb=2400).model_dump(),
    )
    return r, dict(source=BINDING, objective="CE", batch_size=8, shuffle=True)


def data():
    x = np.random.default_rng(243).normal(size=(32, 10))
    return {"X_train": x[:24], "y_train": (x[:24, 1] > 0).astype("int64"), "X_eval": x[24:]}


def test_no_invented_package_or_inference_mode():
    def check(src):
        return takeover._bindings_valid(SimpleNamespace(source=src), {"project": ["Echo"]})

    assert not check(BINDING)
    assert "import" in check("from not_in_manifest import bad\n" + BINDING)
    assert "module" in check(BINDING.replace('"project"', '"invented.project"'))
    assert "float64" in check(BINDING.replace("model(x)", "model(x.float())"))
    assert "mode" in check(BINDING.replace("model(x)", "model.eval()(x)"))
    assert check(BINDING.replace('project("project")', "torch.nn"))


def test_no_fallback_and_no_missing_checkpoint(tmp_path):
    r, bridge = settings(tmp_path)
    r["torch_project"]["checkpoint"] = "checkpoint.pth"
    with pytest.raises(ValueError, match="权重"):
        takeover._snapshot(tmp_path, r)
    r["torch_project"]["checkpoint"] = None
    _, p = takeover._snapshot(tmp_path, r)
    (tmp_path / "private/code.py").write_text("raise AssertionError")
    _, q = takeover._snapshot(tmp_path, r)
    np.testing.assert_array_equal(q["project_files"], p["project_files"])
    r["lab"]["takeover"] = bridge
    (tmp_path / "private/project-inputs.npz").unlink()
    with pytest.raises(ValueError, match="快照"):
        takeover._snapshot(tmp_path, r)


@pytest.mark.parametrize(
    "field", [{"key": ["|O", []]}, {"file": ["<f8", [1]]}, {"x": ["<f8", [-1]]}, {"x": ["<f8", [2]]}]
)
def test_reject_untrusted_checkpoint(field):
    with pytest.raises(ValueError):
        takeover.unpack(
            dict(
                state_fields=np.frombuffer(json.dumps(field).encode(), dtype="uint8"),
                state_bytes=np.zeros(8, dtype="uint8"),
            )
        )


def test_real_intervention_modes_and_holdout(tmp_path):
    r, bridge = settings(tmp_path)
    if not sandbox.status({"torch": True})["available"]:
        pytest.skip("local torch guest required")
    cfg = dict(**takeover._cfg(r, bridge), inspect=True)
    inspect = takeover._program(bridge, cfg)
    with pytest.raises(sandbox.SandboxError, match="imported project"):
        takeover.execute(
            tmp_path,
            r,
            inspect.replace(
                'return project("project").Echo()', 'project("project");return torch.nn.Linear(10,2)'
            ),
            data(),
        )
    trace = takeover._read_json(takeover.execute(tmp_path, r, inspect, data())["trace"])
    assert trace["model"] == "Echo" and trace["scheduler"] == "StepLR"
    layers = {x["name"]: x for x in trace["layers"]}
    assert layers["stem"]["shape"] == [4, 10] and layers["score"]["weights"] == {
        "0.weight": [4, 4],
        "1.weight": [2, 4],
    }
    r["lab"]["takeover"] = {**bridge, **trace}
    for mode in ("activation", "gradient", "objective"):
        plan = dict(
            site="score" if mode == "gradient" else "stem",
            mode=mode,
            calibration="probe" if mode != "objective" else "fit",
            calibration_rows=8 if mode != "objective" else 24,
            operator=">=",
            threshold=1e-15,
            schedule={"optimizer": "SGD", "lr": 0.01},
        )
        trial = dict(id="E1", plan=plan, files=[])
        body = BODY.replace("MODE", repr(mode))
        if mode == "objective":
            body = body.replace(
                "def calibrate(self,h,z,y,x,g0,w0):",
                "def fit_inputs(self,x,y):\n        assert len(x)==len(y)==24",
            )
        code = takeover.assemble(r, plan, body)
        raw = takeover.execute(tmp_path, r, code, data(), save_state=True)
        stored = dict(raw)
        training.receive(tmp_path, r, raw, trial)
        assert r["lab"]["training"]["E1"]["counterexample_value"] == 0
        assert raw["calibration_rows"] == plan["calibration_rows"]
        assert raw["update_norm"] > 0 and raw["component_parameters"] == (mode == "activation")
        assert raw["min_gradient"] > 1e-12 and raw["gradient_error"] <= 1e-5
        assert not np.allclose(raw["control"], raw["candidate"])
        assert not np.allclose(raw["baseline"], raw["candidate"])
        r["lab"]["selected"] = "E1"
        confirm = dict(id="T1", files=[], plan=plan)
        training.receive(tmp_path, r, dict(stored), confirm)
        damaged = stored["state_bytes"].copy()
        damaged[0] ^= 1
        with pytest.raises(ValueError, match="诊断模型"):
            training.receive(tmp_path, r, {**stored, "state_bytes": damaged}, confirm)
    with pytest.raises(ValueError, match="校准范围"):
        training.receive(tmp_path, r, {**stored, "calibration_rows": np.array(8)}, trial)
    with pytest.raises(sandbox.SandboxError, match="calibration"):
        takeover.execute(
            tmp_path, r, takeover.assemble(r, plan, BODY.replace("MODE", "'objective'")), data()
        )
    with pytest.raises(sandbox.SandboxError, match="falsify"):
        tautology = body.replace("return h.square().mean()", "return h.square().mean()+1")
        takeover.execute(tmp_path, r, takeover.assemble(r, plan, tautology), data())
    rejected = takeover.assemble(r, {**plan, "threshold": 1e9}, BODY.replace("MODE", "'objective'"))
    assert set(takeover.execute(tmp_path, r, rejected, data())) == {"probe"}
    with pytest.raises(ValueError, match="中心差分"):
        training.receive(tmp_path, r, {**stored, "gradient_error": np.array(2e-5)}, trial)
