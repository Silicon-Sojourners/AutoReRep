"""Scientific regression checks. CPU replay and patch signatures."""

import json

import numpy as np
import pytest
from test_dynamics59 import study
from test_signals58 import BINDING, PROJECT

from autorerep.openlab import sandbox, takeover
from autorerep.openlab.project import Resources


@pytest.mark.parametrize(
    "code",
    [
        "def contrast(x): return x+y",
        "def contrast(x): return x+torch.randn_like(x)",
        "def contrast(x): return x\ndef project(name,h): return h",
        "def contrast(x): return x\ndef project(name,h,other): return h+CONFIG['label']",
        "def contrast(x): return x\ndef contrast(x): return x",
    ],
)
def test_patch_signatures_have_no_access_to_labels_or_guest_context(code):
    assert takeover.mechanism_issue(code, patch=True)


def test_live_multisite_replay_and_no_private_arrays(tmp_path):
    run, fit = study(tmp_path)
    fit["y_eval"] = np.array([np.nan])
    code = """def contrast(x):
    return -x
def project(name,h,other):
    return (other-h) * (0.5 if name=='encode' else 1)
"""
    probe = takeover.probe_patch(tmp_path, run, fit, ["encode", "out"], code)
    assert probe["rows"] == probe["changed_rows"] == 10 and probe["replay_steps"] == 4
    assert probe["scope"] == "fit_train_prefix"
    assert "labels" not in json.dumps(probe)
    layer, head, joint = probe["tests"]
    assert layer["sites"] == ["encode"] and joint["sites"] == ["encode", "out"]
    assert layer["forward"]["shift_rms"] > 0
    assert head["forward"]["loss"] == pytest.approx(probe["baseline_loss"])
    assert head["reverse"]["loss"] == pytest.approx(probe["contrast_loss"])
    assert joint["forward"]["metrics"] == pytest.approx(probe["baseline"])
    assert joint["reverse"]["metrics"] == pytest.approx(probe["contrast"])
    assert joint["forward"]["by_site_rms"]["out"] != head["forward"]["shift_rms"]
    assert len(joint["forward"]["half_benefits"]) == 2
    assert "margin" in layer["forward"]["metrics"]
    assert "accuracy" in joint["reverse"]["control_metrics"]
    assert takeover.probe_patch(tmp_path, run, fit, ["encode", "out"], code) == probe
    for sites in ([], ["unknown"], ["out", "out"]):
        with pytest.raises(takeover.SketchError):
            takeover.probe_patch(tmp_path, run, fit, sites, code)
    with pytest.raises(sandbox.SandboxError, match="depends on other samples"):
        takeover.probe_patch(
            tmp_path, run, fit, ["out"], "def contrast(x): return x-x.mean(0)"
        )


def test_closed_form_patch_controls_jacobian_and_training_interaction(tmp_path):
    if not sandbox.status({"torch": True})["available"]:
        pytest.skip("local PyTorch guest required")
    private = tmp_path / "private"
    private.mkdir()
    (private / "code.py").write_text(PROJECT, encoding="utf8")
    bridge = {
        "native": True,
        "entry": "project.train",
        "source": BINDING,
        "objective": "mse",
        "model_class": "Mapper",
        "batch_size": 11,
        "inner": 2,
        "shuffle": False,
    }
    run = {
        "seed": 81,
        "torch_project": {},
        "lab": {},
        "resources": Resources(torch=True, epochs=1).model_dump(),
        "card": {
            "task": "regression",
            "device": "cpu",
            "n_features": 1,
            "n_classes": 0,
            "epochs": 1,
        },
    }
    # Private validation sentinels and a known MSE solution after one SGD step.
    x = np.r_[100.0, 200.0, np.arange(11) % 2 * 2 - 1][:, None]
    fit = {"X": x, "y": x.flatten() * 0.5}
    source = takeover._program(bridge, dict(**takeover._cfg(run, bridge), inspect=True))
    raw = takeover.execute(tmp_path, run, source, {"X_train": x, "y_train": fit["y"]})
    run["lab"]["takeover"] = {**bridge, **takeover._read_json(raw["trace"])}
    args = (tmp_path, run, fit)
    # A scalar direction has exactly two unit directions. The +/- matched
    # control therefore has a known expectation, independent of random seed.
    out = takeover.probe_patch(*args, ["layer"], "def contrast(x): return -x")
    forward, reverse = [out["tests"][0][k] for k in ("forward", "reverse")]
    assert out["baseline_loss"] == pytest.approx(0.125**2)
    assert out["contrast_loss"] == pytest.approx(0.875**2)
    assert forward["benefit"] == pytest.approx(0.75)
    assert reverse["benefit"] == pytest.approx(-0.75)
    assert forward["control_benefit"] == pytest.approx(-(0.75**2))
    assert reverse["control_benefit"] == pytest.approx(-(0.75**2))
    assert forward["half_benefits"] == pytest.approx([0.75, 0.75])
    assert forward["advantage"] == pytest.approx(0.75 + 0.75**2)
    code = "def transform(arm,h,x): return h*2"
    static = takeover.probe_mechanism(*args, "layer", code, arms=("candidate",))
    # dL/dh was -.25*x/11. At 2h it is .5*x/11, with pullback x/11.
    a = static["arms"]["candidate"]
    assert a["downstream_gradient_change_rms"] == pytest.approx(0.75 / 11)
    assert a["jacobian_gradient_change_rms"] == pytest.approx(0.5 / 11)
    assert a["gradient_change_rms"] == pytest.approx(1.25 / 11)
    assert a["first_order_residual"] == pytest.approx(-(0.375**2))
    # The doubled training output is already perfect at the initial weight
    # .25, so a matched update leaves that arm unchanged.
    full = takeover.probe_dynamics(*args, "layer", code, steps=1, arms=("candidate",))
    arm = full["arms"]["candidate"]
    assert arm["without_operator_loss"] == pytest.approx(0.25**2)
    assert arm["inference_only_loss"] == pytest.approx(0.25**2)
    assert arm["loss"] == pytest.approx(0)
    assert arm["benefit"] > 0 > arm["learned_benefit"]
    assert arm["interaction_benefit"] == pytest.approx(0.25**2 * 2 - 0.125**2)
