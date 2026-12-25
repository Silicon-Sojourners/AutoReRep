"""Check real paired optimizations, gradients, reuse of weights and scientific invariants."""

from copy import deepcopy
import numpy as np
import pytest

from autorerep.materials.imports import read_weights
from autorerep.openlab import training, sandbox, workflow

FUNCTIONS = """
import torch

def penalty(arm,h,z,y,x):
    centered=h-h.mean(0)
    target=0.85*h
    return 0.4*(centered-target).square().mean() if arm=="candidate" else 0.2*h.square().mean()

def prerequisite(h,z,y,x):
    return h.var(dim=0,correction=0).sum()
"""


def spec(task="regression"):
    return dict(
        card=dict(
            device="cpu", task=task, n_classes=3 if task == "classification" else 0, n_features=4, epochs=6
        ),
        model_shape=[],
        resources=dict(torch=True, gpu=False, memory_mb=3072, timeout=100),
        lab=dict(selected="E1"),
    ), dict(id="E1", files=[], plan=dict(schedule=dict(optimizer="Adam", lr=0.02)))


def run_guest(r, t, source=FUNCTIONS):
    if not sandbox.status(r["resources"])["available"]:
        pytest.skip("requires local sandbox PyTorch image")
    rng = np.random.default_rng(8)
    x = rng.normal(size=(64, 4))
    which = r["card"]["task"]
    y = {"classification": np.arange(64) % 3, "restoration": 0.8 * x, "regression": x[:, 0] - 2 * x[:, 1]}[
        which
    ]
    data = dict(X_train=x, y_train=y, X_eval=rng.normal(size=(9, 4)))
    if r["model_shape"] and not r.get("use_code"):
        for i, (a, b) in enumerate(r["model_shape"]):
            data[f"W{i}"] = rng.normal(scale=0.2, size=(a, b))
            data[f"b{i}"] = np.zeros(b)
    code = training.assemble(r["card"], t["plan"], source)
    return sandbox.execute(code, data, 57, resources=r["resources"])


@pytest.mark.parametrize(
    "task,shape,output",
    [
        ("regression", [], (9,)),
        ("classification", [[4, 12], [12, 3]], (9, 3)),
        ("restoration", [[4, 4]], (9, 4)),
    ],
)
def test_matched_training(tmp_path, task, shape, output):
    r, t = spec(task)
    r["model_shape"] = shape
    raw = run_guest(r, t)
    same = deepcopy(raw)
    training.receive(tmp_path, r, raw, t)
    assert raw["candidate"].shape == output and not np.allclose(raw["candidate"], raw["baseline"])
    if task == "classification":
        np.testing.assert_allclose(raw["candidate"].sum(1), 1.0)
    assert workflow.opening(dict(threshold=0, operator=">="), raw)[1]
    record = r["lab"]["training"]["E1"]
    assert record["parameters"] > 0 and len(record["losses"]) == 7
    assert record["gradient_error"] < 1e-7 and record["min_gradient"] > 0
    assert len({v[0] for v in record["curves"].values()}) == 1
    assert record["loss_end"] < record["loss_start"]
    assert read_weights(tmp_path / "training" / "E1.npz")[0][0].shape[0] == 4
    bad = deepcopy(same)
    bad["learned_W0"] = bad["learned_W0"] + 0.1
    t.update(id="T1", files=[])
    with pytest.raises(ValueError, match="留出"):
        training.receive(tmp_path, r, bad, t)
    training.receive(tmp_path, r, same, t)
    assert r["lab"]["training"]["T1"] == record


def test_misleading_partial_gradient(tmp_path):
    r, t = spec()
    raw = run_guest(r, t, FUNCTIONS.replace("0.85*h", "0.85*h.detach()"))
    with pytest.raises(ValueError, match="中心差分"):
        training.receive(tmp_path, r, raw, None)


def test_geometry_registered_width():
    raw = {name: np.zeros((5, 3)) for name in ("candidate", "baseline", "control")}
    raw["probe"] = np.array(0.5)
    with pytest.raises(ValueError, match="维度"):
        workflow.opening(dict(width=2), raw)


def test_train_declared_network(tmp_path):
    r, t = spec("classification")
    r["use_code"] = True
    r["model_shape"] = r["card"]["model_shape"] = [[4, 11], [11, 3]]
    raw = run_guest(r, t)
    training.receive(tmp_path, r, raw, t)
    assert r["lab"]["training"]["E1"]["parameters"] == 91


def test_destination_width():
    from autorerep.openlab.scientist import requested_width

    assert requested_width("第一层 48 维激活，压缩到 12 维") == 12
    assert requested_width("keep the neighbors of 48 dimensions") is None
    assert requested_width("reduce to 8 dimensions") == 8


def test_initial_scale_and_precondition_before_updates():
    r, t = spec()
    if not sandbox.status(r["resources"])["available"]:
        pytest.skip("needs local PyTorch image")
    data = dict(X_train=np.eye(4), y_train=np.arange(4.0), X_eval=np.empty((0, 4)))
    code = training.assemble(r["card"])
    stats = sandbox.execute(code, data, 31, resources=r["resources"])
    assert stats["hidden_std"] > 0 and stats["output_std"] > 0
    t["plan"].update(operator="<=", threshold=-1.0)
    code = training.assemble(
        r["card"], t["plan"], FUNCTIONS.replace("centered=h-h.mean(0)", "raise AssertionError()")
    )
    raw = sandbox.execute(code, data, 31, resources=r["resources"])
    assert raw.keys() == {"probe"} and raw["probe"] >= 0.0
