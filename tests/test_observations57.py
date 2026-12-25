"""Forensic checks and native-binding regressions, without a model or GPU."""

from types import SimpleNamespace
import numpy as np
import pytest
from autorerep.openlab import native, takeover
from tools.check_open_study import verify_native_training


def test_class_training_entry_and_dataset_are_visible(tmp_path):
    p = tmp_path / "code.py"
    p.write_text(
        """class Rows:
    def __getitem__(self, index):
        return self.x[index]
class Trainer:
    def fit(self, data):
        for x in data:
            self.optim.step()
""",
        "utf8",
    )
    entries, calls = native.flow(tmp_path, "")
    assert "Trainer.fit" in entries["project"] and "Rows.__getitem__" in calls
    bridge = SimpleNamespace(
        entry="project.Trainer.fit",
        source="""def run_project(project,d):
    return project('project').Trainer().fit(d.x)
def predict(model,x): return model(x)
def base_loss(z,y): return (z-y).square().mean()
""",
    )
    assert not native.check(bridge, entries)
    bridge.entry = "project.fit"
    assert native.check(bridge, entries)


def test_clean_target_excluded_from_self_reconstruction(monkeypatch, tmp_path):
    monkeypatch.setattr(takeover.project, "runtime_options", lambda cfg: dict(location="local", torch=True))
    monkeypatch.setattr(takeover, "_snapshot", lambda *args: ("", {}))
    monkeypatch.setattr(takeover.sandbox, "execute", lambda code, arrays, seed, **kw: arrays)
    task = dict(resources={}, seed=31, lab=dict(takeover={"reconstruct_input": True}))
    sample = dict(X_train=np.array([[0.7]]), y_train=np.array([[0.5]]))
    seen = takeover.execute(tmp_path, task, "", sample)
    assert seen["y_train"].item() == 0.7 and sample["y_train"].item() == 0.5
    task["lab"]["takeover"]["reconstruct_input"] = False
    assert takeover.execute(tmp_path, task, "", sample)["y_train"].item() == 0.5


def test_native_early_stop_requires_real_steps_and_entry():
    base = dict(fit_rows=32, validation_rows=8)
    bridge = dict(native=True, entry="train.fit", native_trace=base)
    training = dict(epochs_budget=4, epochs=2, component_parameters=0, native={}, curves={})
    for i, arm in enumerate(("candidate", "baseline", "control"), 2):
        training["curves"][arm] = [0.5] * (i + 1)
        training["native"][arm] = dict(
            **base,
            epochs=i,
            calls=["train.fit"],
            steps=i,
            backward=i,
            batches=i,
            learning_rates=[0.2] * i,
            interventions=0 if arm == "baseline" else i,
        )
    verify_native_training(bridge, training, 4, 40)
    for key, bad in (
        ("steps", 0),
        ("calls", []),
        ("epochs", 1),
        ("interventions", 0),
        ("validation_rows", 0),
    ):
        arm = training["native"]["control"]
        old = arm[key]
        arm[key] = bad
        with pytest.raises(ValueError):
            verify_native_training(bridge, training, 4, 40)
        arm[key] = old


def test_training_target_matches_scope_and_actual_inputs():
    paired = SimpleNamespace(reconstruct_input=False, source="def run_project(project,d): return d.x, d.y")
    unsupervised = SimpleNamespace(reconstruct_input=True, source="def run_project(project,d): return d.x")
    assert native.target_check(unsupervised, "classification", False)
    assert native.target_check(unsupervised, "restoration", False)
    assert not native.target_check(unsupervised, "restoration", True)
    assert native.target_check(paired, "restoration", True)
    assert not native.target_check(paired, "restoration", False)
    paired.source = unsupervised.source
    assert native.target_check(paired, "restoration", False)


@pytest.mark.parametrize(
    "op,value,bad", [(">=", 1, True), (">=", 0, False), ("<=", 1, True), ("<=", 2, False)]
)
def test_analytic_counterexample_must_strictly_miss_threshold(op, value, bad):
    from autorerep.openlab.scientist import NativeDesign, counterexample_issue

    draft = NativeDesign.model_construct(operator=op, threshold=1, counterexample_expected=value)
    assert bool(counterexample_issue(draft)) == bad


def test_dimension_error_reports_shapes_without_local_paths():
    error = ValueError(
        "secret_path: The size of tensor a (64) must match the size of tensor b (8) at non-singleton dimension 3"
    )
    message = native.explain(error, "")
    assert "64" in message and "8" in message and "secret" not in message


def test_generated_wrapper_must_expose_the_registered_calibration():
    from autorerep.openlab.scientist import _component_issue

    source = """class Gate(nn.Module):
    def calibrate(self,h,z,y,x,g,w): pass
class Wrapper(nn.Module):
    def forward(self,h,x): return h
def make_component(arm,shape): return Wrapper()
def prerequisite(h,z,y,x,g,w): return h.mean()
def counterexample(h,z,y,x,g,w): return h,z,y,x,g,w
"""
    assert "Wrapper" in _component_issue(source, "probe", 2)
    simple = source[source.index("class Wrapper") :]
    assert "forward" in _component_issue(simple, "none", 1)
    assert not _component_issue(simple, "none", 2)
