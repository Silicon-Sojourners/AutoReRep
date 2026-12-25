"""Small CPU native fits with analytic gradients and observed measurement signs."""

import json
import numpy as np
import pytest

from autorerep.openlab import sandbox, takeover
from autorerep.openlab.project import Resources
from test_native57 import inspect_project, samples, setup


PROJECT = """
import torch
class Mapper(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.layer = torch.nn.Linear(n, n, bias=False)
        with torch.no_grad():
            self.layer.weight.copy_(torch.eye(n) * 0.25)
    def forward(self, x):
        return self.layer(x)

def train(x, y):
    assert len(x) == 11 and x.abs().max() == 1
    net = Mapper(x.shape[1])
    opt = torch.optim.SGD(net.parameters(), lr=0.25)
    torch.nn.functional.mse_loss(net(x), y).backward()
    opt.step()
    return net
"""

BINDING = """
def run_project(project, d):
    return project('project').train(torch.from_numpy(d.x), torch.from_numpy(d.y).reshape(len(d.y),-1))
def predict(model, x):
    return model(x)
def base_loss(z, y):
    return (z-y).square().mean()
"""

SHIFTS = dict(candidate=0.125, control=-0.125, a_only=0.0625, b_only=0.0)
SKETCH = f"def transform(arm,h,x): return h+{SHIFTS!r}[arm]*x"


@pytest.mark.parametrize("task", ["restoration", "regression"])
def test_reference_fit_and_frozen_prediction_are_numerically_correct(tmp_path, task):
    if not sandbox.status({"torch": True})["available"]:
        pytest.skip("requires local torch guest")
    private = tmp_path / "private"
    private.mkdir()
    (private / "code.py").write_text(PROJECT, encoding="utf8")
    self_target = task == "restoration"
    width = 2 if self_target else 1
    bridge = dict(
        source=BINDING,
        model_class="Mapper",
        entry="project.train",
        batch_size=11,
        shuffle=False,
        objective="mse",
        native=True,
        inner=2,
        reconstruct_input=self_target,
    )
    run = dict(
        seed=18,
        torch_project={},
        lab={},
        resources=Resources(torch=True, gpu=False, memory_mb=2048, epochs=1).model_dump(),
        card=dict(task=task, device="cpu", n_features=width, n_classes=0, epochs=1),
    )
    # The two internal validation rows have extreme values. They must not
    # enter a single measurement or the original trainer's training set.
    x = np.repeat(np.r_[80.0, 30.0, np.arange(11) % 2 * 2 - 1][:, None], width, axis=1)
    y = x if self_target else (x * 0.5).flatten()
    source = takeover._program(bridge, dict(**takeover._cfg(run, bridge), inspect=True))
    raw = takeover.execute(tmp_path, run, source, dict(X_train=x, y_train=y))
    observed = takeover._read_json(raw["trace"])
    run["lab"]["takeover"] = {**bridge, **observed}
    signals = observed["fit_signals"]
    t = 1.0 if self_target else 0.5
    # At 1/4 learning rate the first full-batch MSE step moves yhat halfway
    # towards y for both the one-dimensional and two-dimensional fixtures.
    w = 0.25 + 0.5 * (t - 0.25)
    assert signals["rows"] == 11 and signals["target"] == ("input" if self_target else "project")
    assert signals["loss"] == pytest.approx((w - t) ** 2)
    assert signals["gradient_norm"] == pytest.approx(2 * abs(w - t))
    assert signals["dynamics"]["first"] == pytest.approx((0.25 - t) ** 2)
    assert signals["dynamics"]["tail_slope"] is None
    assert signals["errors"]["mean"] == pytest.approx((w - t) ** 2)
    assert signals["errors"]["tail_share"] == pytest.approx(2 / 11)
    if self_target:
        assert signals["errors"]["input_mse"] == 0
        assert signals["errors"]["correction_derivative"] == pytest.approx(2 * (w - t) * (w - 1))
    (layer,) = signals["layers"]
    assert layer["effective_rank"] == pytest.approx(1)
    assert layer["top_share"] == pytest.approx(1)
    assert layer["gradient_rms"] == pytest.approx(2 * abs(w - t) / (11 * width))
    assert layer["scale_derivative"] == pytest.approx(2 * w * (w - t))
    # Private target is unusable during self-reconstruction. Probe must
    # substitute x again and ignore every other field from the data split.
    fit = dict(X=x, y=y - 120 if self_target else y, X_eval=np.array([np.inf]))
    result = takeover.probe_mechanism(tmp_path, run, fit, "layer", SKETCH)
    assert result["rows"] == 11 and result["baseline_loss"] == signals["loss"]
    assert result["replay_steps"] == 1 and result["peak_mb"] == 0
    assert set(result["arms"]) == set(SHIFTS)
    for arm, d in SHIFTS.items():
        actual = result["arms"][arm]
        linear = 2 * (t - w) * d
        assert actual["first_order_benefit"] == pytest.approx(linear)
        assert actual["benefit"] == pytest.approx(linear - d * d)
        assert actual["half_benefits"] == pytest.approx([linear - d * d] * 2)
        assert actual["relative_shift"] == pytest.approx(abs(d / w))
        assert actual["output_rms"] == pytest.approx(abs(d))
        if arm != "candidate":
            assert result["separation"][arm] == pytest.approx(abs(d - SHIFTS["candidate"]))


def test_traces_after_original_checkpoint_restore_and_detects_batch_dependence(tmp_path):
    run, bridge = setup(tmp_path)
    trace = takeover._read_json(inspect_project(tmp_path, run, bridge)["trace"])
    run["lab"]["takeover"] = {**bridge, **trace}
    signals = trace["fit_signals"]
    assert trace["native_trace"]["checkpoint_restores"] == 1
    assert signals["dynamics"]["steps"] == 4 and signals["dynamics"]["epochs"] == 2
    assert signals["errors"]["metric"] == "log_loss"
    assert signals["errors"]["mean"] == pytest.approx(signals["loss"])
    assert all(field not in json.dumps(signals) for field in ("labels", "points", "weights"))
    assert [layer["name"] for layer in signals["layers"]] == ["encode", "out"]
    data = samples()
    fit = dict(X=data["X_train"], y=data["y_train"])
    with pytest.raises(sandbox.SandboxError, match="depends on other samples"):
        takeover.probe_mechanism(tmp_path, run, fit, "out", "def transform(arm,h,x): return h+h.mean(0)")


@pytest.mark.parametrize(
    "code",
    [
        "def transform(arm,h,x): return y",
        "def transform(arm,h,x): return h + torch.randn_like(h)",
        "def transform(arm,h,x): return eval('h')",
        "def transform(arm,h,x,y): return h",
        "def transform(arm,h,x): return torch.load('weights')",
        "import os\ndef transform(arm,h,x): return h",
        "def transform(arm,h,x): return h + CONFIG['threshold']",
    ],
)
def test_probe_shape_and_inputs_are_constrained(code):
    assert takeover.mechanism_issue(code)


def test_host_rejects_a_different_training_replay(monkeypatch, tmp_path):
    bridge = dict(
        source=BINDING,
        model_class="Mapper",
        entry="project.train",
        batch_size=11,
        shuffle=False,
        objective="mse",
        native=True,
        inner=2,
        layers=[dict(name="layer")],
        native_trace=dict(steps=3),
        fit_signals=dict(rows=11, target="project", loss=2),
    )
    run = dict(
        lab=dict(takeover=bridge), card=dict(task="regression", device="cpu", n_classes=0, epochs=3)
    )
    replay = dict(rows=11, target="project", baseline_loss=2.1, replay_steps=3)
    raw = dict(mechanism=np.frombuffer(json.dumps(replay).encode(), dtype=np.uint8))
    monkeypatch.setattr(takeover, "execute", lambda *args: raw)
    with pytest.raises(ValueError, match="重演"):
        takeover.probe_mechanism(tmp_path, run, dict(X=[], y=[]), "layer", SKETCH)
