"""CPU tests using actual PyTorch/Docker and the project's own training loop."""

import numpy as np
import pytest

from autorerep.openlab import sandbox, takeover
from autorerep.openlab.project import Resources
from test_native57 import PROJECT, inspect_project, samples, setup
from test_signals58 import PROJECT as LINEAR, BINDING as LINEAR_BINDING

SHIFT = """def transform(arm,h,x):
    return h*(2 if arm=='candidate' else 1)
"""


def study(root, source=PROJECT):
    run, bridge = setup(root, source)
    trace = takeover._read_json(inspect_project(root, run, bridge)["trace"])
    run["lab"]["takeover"] = {**bridge, **trace}
    d = samples()
    return run, dict(X=d["X_train"], y=d["y_train"], X_eval=np.array([np.inf]))


def test_prefix_observation_and_paired_static(tmp_path):
    r, data = study(tmp_path)
    body = """def observe(model,x,y,h,z,g):
        base = predict(model,x)
        test_loss = torch.nn.functional.cross_entropy(z,y)
        ref = torch.autograd.grad(test_loss,h)[0]
        eye = torch.eye(len(h),dtype=h.dtype)
        return dict(n=len(y),height=h.shape[1],weight_count=sum(p.numel() for p in model.parameters()),
                    identity_error=(eye @ h.flatten(1)-h.flatten(1)).abs().max(),
                    discrepancy=(ref-g).abs().max(),repeat=(base-z).abs().max(),ce=test_loss)
    """
    result = takeover.observe_fit(tmp_path, r, data, "encode", body)
    assert result["scope"] == "fit_train_prefix" and result["rows"] == 10
    assert result["replay_steps"] == 4 and result["peak_mb"] == 0
    assert result["values"] == pytest.approx(
        dict(
            n=10,
            height=2,
            weight_count=r["lab"]["takeover"]["parameters"],
            identity_error=0,
            discrepancy=0,
            repeat=0,
            ce=result["baseline_loss"],
        )
    )
    arms = ("control", "candidate")
    static = takeover.probe_mechanism(tmp_path, r, data, "encode", SHIFT, arms)
    assert set(static["arms"]) == set(arms)
    assert static["arms"]["control"]["benefit"] == 0
    assert static["separation"]["control"] > 0
    with pytest.raises(sandbox.SandboxError, match="finite scalar"):
        takeover.observe_fit(
            tmp_path, r, data, "encode", "def observe(model,x,y,h,z,g): return dict(v=x)"
        )


def test_signed_gradient_against_closed_form_true_parameter_delta(tmp_path):
    if not sandbox.status({"torch": True})["available"]:
        pytest.skip("requires local torch guest")
    private = tmp_path / "private"
    private.mkdir()
    (private / "code.py").write_text(LINEAR, encoding="utf8")
    bridge = dict(
        source=LINEAR_BINDING,
        model_class="Mapper",
        entry="project.train",
        batch_size=11,
        shuffle=False,
        objective="mse",
        native=True,
        inner=2,
    )
    r = dict(
        seed=18,
        torch_project={},
        lab={},
        resources=Resources(torch=True, gpu=False, memory_mb=2048, epochs=1).model_dump(),
        card=dict(task="regression", device="cpu", n_features=1, n_classes=0, epochs=1),
    )
    # The two private validation sentinels may not enter the probe or the fit loss.
    x = np.r_[80.0, 30.0, np.arange(11) % 2 * 2 - 1][:, None]
    fit = dict(X=x, y=x.flatten() * 0.5, X_eval=np.array([np.inf]))
    program = takeover._program(bridge, dict(**takeover._cfg(r, bridge), inspect=True))
    trace = takeover.execute(tmp_path, r, program, dict(X_train=x, y_train=fit["y"]))
    r["lab"]["takeover"] = {**bridge, **takeover._read_json(trace["trace"])}
    obs = takeover.observe_fit(
        tmp_path,
        r,
        fit,
        "layer",
        "def observe(model,x,y,h,z,g): return dict(max_x=x.abs().max(),max_y=y.abs().max(),ce=(g*h).sum())",
    )
    assert obs["values"] == pytest.approx(dict(max_x=1, max_y=0.5, ce=-0.09375))
    # y=.5x, w0=.25, MSE slope=-.5. SGD(.25) yields w=.375, .5 and .125.
    outcome = takeover.probe_dynamics(
        tmp_path,
        r,
        fit,
        "layer",
        "def transform(arm,g,w): return 2*g if arm=='candidate' else -g",
        mode="gradient",
    )
    base, plus, minus = (outcome["arms"][k] for k in ("baseline", "candidate", "control"))
    assert outcome["steps"] == 1
    assert [a["loss"] for a in (base, plus, minus)] == pytest.approx([0.125**2, 0, 0.375**2])
    assert plus["trajectory"][0]["gradient_norm"] == pytest.approx(1)
    assert plus["update_norm"] == pytest.approx(0.25)
    assert plus["update_relative"] == pytest.approx(1)
    assert minus["update_relative"] == pytest.approx(2)
    assert plus["update_cosine"] == pytest.approx(1)
    assert minus["update_cosine"] == pytest.approx(-1)
    assert minus["trajectory"][0]["gradient_cosine"] == pytest.approx(-1)
    assert minus["activation_rms"] == pytest.approx(0.25)


def test_replay_stops_on_optimizer_updates_not_batches(tmp_path):
    run, data = study(tmp_path)
    outcome = takeover.probe_dynamics(tmp_path, run, data, "encode", SHIFT, steps=3)
    assert outcome["rows"] == 10 and outcome["steps"] == 3
    assert outcome["batches"] == outcome["target_batches"] == 6
    assert outcome["optimizer"] == "SGD" and outcome["peak_mb"] == 0
    arms = outcome["arms"]
    base, trial, control = (arms[k] for k in ("baseline", "candidate", "control"))
    # Custom collate, shuffle, two-batch accumulation, clipping, momentum and scheduler.
    assert [t["lr"] for t in base["trajectory"]] == pytest.approx([0.08, 0.08, 0.04])
    assert control == base and control["update_relative"] == 0
    assert trial["update_relative"] > 0 and trial["activation_rms"] > 0
    assert trial["benefit"] == pytest.approx(base["loss"] - trial["loss"])
    assert trial["learned_benefit"] == pytest.approx(base["loss"] - trial["without_operator_loss"])
    assert trial["learned_benefit"] > 0 > trial["benefit"]
    assert trial["trajectory"][0]["gradient_relative"] > 0
    assert trial["trajectory"][0]["update_norm"] == pytest.approx(
        trial["trajectory"][0]["gradient_norm"] * 0.08, rel=1e-5
    )


def test_unpaired_inputs_reject_entire_comparison(tmp_path):
    # The imported project intentionally changes its batches on reload in this guest only.
    source = PROJECT.replace(
        "logits=model(sequence=x)",
        """
        x = x + getattr(torch, "_test_reloaded", 0)
        logits=model(sequence=x)""",
    ).replace(
        "def main():", "def main():\n    torch._test_reloaded=getattr(torch,'_test_reloaded',-1)+1"
    )
    run, data = study(tmp_path, source)
    with pytest.raises(ValueError, match="批次顺序"):
        takeover.probe_dynamics(tmp_path, run, data, "encode", SHIFT, steps=1)


def test_pairing_and_device_hints_never_copy_guest_output():
    problem = "训练分叉无法配对，随机状态不同。"
    assert takeover.safe_error(takeover.SketchError(problem)) == problem
    device = "RuntimeError: Expected all tensors to be on the same device"
    assert "device" in takeover.safe_error(sandbox.SandboxError(device))
    for text in (problem, device):
        assert "private" not in takeover.safe_error(sandbox.SandboxError(text + "private"))


def test_observation_draws_are_reproducible_without_authorizing_random_interventions(tmp_path):
    r, data = study(tmp_path)
    code = """def observe(model,x,y,h,z,g):
        noise=torch.randn_like(x)
        mix=torch.randperm(len(x))
        score=torch.nn.functional.cross_entropy(predict(model,x[mix]+noise*0.01),y[mix])
        score.backward()
        return dict(loss=score,gnorm=sum(p.grad.square().sum() for p in model.parameters()).sqrt())
    """
    out = takeover.observe_fit(tmp_path, r, data, "encode", code)
    assert out == takeover.observe_fit(tmp_path, r, data, "encode", code)
    assert out["values"]["gnorm"] > 0
    with pytest.raises(takeover.SketchError) as problem:
        takeover.probe_dynamics(
            tmp_path, r, data, "encode", "def transform(arm,h,x):\n    return h+torch.randn_like(h)"
        )
    assert "line 2" in takeover.safe_error(problem.value)
    assert "randn_like" in takeover.safe_error(problem.value)
    with pytest.raises(takeover.SketchError) as problem:
        takeover.observe_fit(
            tmp_path, r, data, "encode", "def observe(model,x,y,h,z,g):\n    import numpy"
        )
    assert "numpy" in takeover.safe_error(problem.value)


def test_fork_after_scheduler_momentum_and_validation(tmp_path):
    run, data = study(tmp_path)
    args = (tmp_path, run, data, "encode", SHIFT)
    early = takeover.probe_dynamics(*args, steps=3)
    late = takeover.probe_dynamics(*args, steps=1, warmup=2)
    assert late["mode"] == "activation" and late["warmup"] == 2
    assert late["steps"] == 1 and late["batches"] == 6
    base = late["arms"]["baseline"]
    assert base == late["arms"]["control"]
    assert base["loss"] == early["arms"]["baseline"]["loss"]
    assert base["trajectory"] == [dict(early["arms"]["baseline"]["trajectory"][2], step=1)]
    assert late["arms"]["candidate"]["loss"] != early["arms"]["candidate"]["loss"]
    with pytest.raises(ValueError, match="warmup"):
        takeover.probe_dynamics(*args, steps=1, warmup=4)


@pytest.mark.parametrize(
    "mode,body",
    [
        (
            "objective",
            """def transform(arm,h,z,y,x):
        return (0.4 if arm=='candidate' else 0.0) * h.square().mean()
    """,
        ),
        (
            "gradient",
            """def transform(arm,g,w):
        return g+(0.2 if arm=='candidate' else 0.0)*w
    """,
        ),
    ],
)
def test_training_only_changes_use_native_hooks(tmp_path, mode, body):
    run, data = study(tmp_path)
    result = takeover.probe_dynamics(
        tmp_path, run, data, "encode", body, mode=mode, warmup=1, steps=9
    )
    assert result["mode"] == mode and result["steps"] == 3
    base, trial, control = (result["arms"][key] for key in ("baseline", "candidate", "control"))
    assert control == base
    assert trial["trajectory"][0]["gradient_relative"] > 0
    assert trial["trajectory"][0]["loss"] == base["trajectory"][0]["loss"]
    assert trial["learned_benefit"] == trial["benefit"] != 0
    assert trial["output_rms"] > 0 and trial["activation_rms"] > 0


def test_rng_drift_detected_even_at_cutoff(tmp_path):
    source = PROJECT.replace(
        "opt.step()",
        """if getattr(torch,"_run",0):
                torch.rand(1)
            opt.step()""",
    ).replace("def main():", "def main():\n    torch._run=getattr(torch,'_run',-1)+1")
    run, data = study(tmp_path, source)
    with pytest.raises(ValueError, match="随机状态"):
        takeover.probe_dynamics(tmp_path, run, data, "encode", SHIFT, steps=1)


@pytest.mark.parametrize(
    "replace,replacement,reason,warmup",
    [
        (
            "logits=model(sequence=x)",
            "y=(y+torch._run)%2\n        logits=model(sequence=x)",
            "训练目标",
            0,
        ),
        ("momentum=.5", "momentum=.5+torch._run*.1", "优化器", 0),
        (
            "model.checkpoint_epoch.fill_(epoch+1)",
            "model.checkpoint_epoch.fill_(epoch+1+torch._run)",
            "预热",
            2,
        ),
    ],
)
def test_mismatch_has_actionable_reason(tmp_path, replace, replacement, reason, warmup):
    source = PROJECT.replace(replace, replacement).replace(
        "def main():", "def main():\n    torch._run=getattr(torch,'_run',-1)+1"
    )
    run, data = study(tmp_path, source)
    with pytest.raises(ValueError, match=reason):
        takeover.probe_dynamics(tmp_path, run, data, "encode", SHIFT, steps=1, warmup=warmup)


@pytest.mark.parametrize(
    "source",
    [
        "def observe(model,x,y,h,z,g): return dict(v=CONFIG)",
        "def observe(model,x,y,h,z,g): return dict(v=open('data'))",
        "def observe(model,x,y,h,z,g): return dict(v=torch.load('data'))",
        "def observe(model,x,y,h,z,g): return dict(v=model.__class__)",
        "def observe(model,x,y,h,z,g): return dict(v=run.d.valid_x)",
        "import os\ndef observe(model,x,y,h,z,g): return dict(v=1)",
    ],
)
def test_rejects_external_observation_context(source):
    assert takeover.mechanism_issue(source, observe=True)
