"""CPU-only native PyTorch integration. The project owns its entire training loop."""

from types import SimpleNamespace
import json

import numpy as np
import pytest

from autorerep.openlab import native, sandbox, takeover, training
from autorerep.openlab.project import Resources, runtime_options


# A main() with no returned model, custom dict batches and an internal checkpoint.
# Every pair of validation items has identical features and opposite targets,
# so validation accuracy plateaus at 50% and early stopping is deterministic.
PROJECT = """
import copy
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset

class PairedWindows(Dataset):
    def __init__(self, x, y):
        self.x, self.y = x, y
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return dict(window=self.x[i], label=self.y[i])

def collate_windows(items):
    return dict(
        sequence=torch.from_numpy(np.stack([r['window'] for r in items])).reshape(-1,2,3),
        target=torch.tensor([r['label'] for r in items], dtype=torch.long),
    )

class Reader(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=torch.nn.Linear(3,5)
        self.out=torch.nn.Linear(5,2)
        self.register_buffer('checkpoint_epoch', torch.zeros(1, dtype=torch.long))
    def forward(self, sequence):
        assert sequence.shape[1:]==(2,3)
        return self.out(torch.tanh(self.encode(sequence)).mean(1))

def train_epoch(model, train, opt):
    model.train()
    opt.zero_grad()
    for i, row in enumerate(train):
        x, y = row['sequence'], row['target']
        assert x.dtype == torch.float32 and x.device.type=='cpu' and len(x)==10
        logits=model(sequence=x)
        (torch.nn.functional.cross_entropy(logits,y)/2).backward()
        if i%2==1:
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
            opt.zero_grad()

def main():
    with np.load(sys.argv[1]) as arrays:
        assert set(arrays.files)=={'x','y','vx','vy'}
        assert len(arrays['x'])==40 and len(arrays['vx'])==8
        assert arrays['x'].max()<10 and arrays['vx'].max()<10
        train=DataLoader(PairedWindows(arrays['x'],arrays['y']),batch_size=10,
                         shuffle=True, collate_fn=collate_windows)
        vx=torch.from_numpy(arrays['vx']).reshape(-1,2,3)
        vy=torch.from_numpy(arrays['vy'])
    model=Reader()
    opt=torch.optim.SGD(model.parameters(), lr=.08, momentum=.5)
    scheduler=torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=.5)
    best=-1
    for epoch in range(int(sys.argv[2])):
        train_epoch(model,train,opt)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            score=(model(vx).argmax(1)==vy).float().mean().item()
        if score <= best:
            break
        best=score
        model.checkpoint_epoch.fill_(epoch+1)
        saved=copy.deepcopy(model.state_dict())
    model.load_state_dict(saved)
    global restored
    restored=model
"""

BINDING = """
import torch
def run_project(project,d):
    module=project("project")
    path=d.npz("windows.npz",x=d.x,y=d.y,vx=d.valid_x,vy=d.valid_y)
    d.argv(path,d.epochs)
    module.main()
def predict(model,x):
    return model(x.reshape(-1,2,3))
def base_loss(z,y):
    return torch.nn.functional.cross_entropy(z,y)
"""

COMPONENT = """
import torch
class Transform(torch.nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.c = 0.3 if arm=='candidate' else 0.08
    def fit_inputs(self,x,y):
        assert len(x)==len(y)==40
        self.register_buffer("scale", x.square().mean())
    def forward(self,h,*args):
        if MODE=="objective":
            z,y,x=args
            assert x.shape==(len(h),6) and z.shape==(len(h),2)
            return self.c*self.scale*h.square().mean()
        return h+self.c*self.scale*torch.tanh(h)
def make_component(arm,shape):
    assert shape==(2,5)
    return Transform(arm)
def prerequisite(h,z,y,x,g0,w0):
    assert h.shape==(10,2,5)
    if MODE=='gradient':
        assert g0.shape==w0.shape==(5,3)
    return h.square().mean()
def counterexample(h,z,y,x,g0,w0):
    return torch.zeros_like(h),z,y,x,g0,w0
"""

# This execution has no hooks or AutoReRep training driver. Compare it directly
# against the native baseline, including the choice of the best checkpoint.
REFERENCE = """
def experiment(data,seed):
    import tempfile
    with tempfile.TemporaryDirectory() as root:
        path=root+'/windows.npz'
        x=data['X_train'].astype(np.float32)
        y=data['y_train']
        np.savez(path,x=x[8:],y=y[8:],vx=x[:8],vy=y[:8])
        sys.argv=['project',path,'5']
        main()
        with torch.no_grad():
            scores=restored.double().eval()(torch.from_numpy(data['X_eval']).reshape(-1,2,3))
            return dict(probabilities=scores.softmax(1).numpy())
"""


def samples():
    rng = np.random.default_rng(403)
    x = rng.normal(size=(48, 6))
    x[1:8:2] = x[:8:2]
    evaluation = rng.normal(size=(7, 6))
    evaluation[0, 0] = 11  # Sentinel never available to the project's training or validation loader.
    return dict(X_train=x, y_train=np.arange(48) % 2, X_eval=evaluation)


def setup(root, source=PROJECT):
    if not sandbox.status({"torch": True})["available"]:
        pytest.skip("local PyTorch guest required")
    private = root / "private"
    private.mkdir()
    (private / "code.py").write_text(source, encoding="utf8")
    bridge = dict(
        native=True,
        source=BINDING,
        inner=8,
        entry="project.main",
        model_class="Reader",
        batch_size=10,
        shuffle=True,
        objective="cross_entropy",
    )
    run = dict(
        seed=37,
        torch_project={"checkpoint": None},
        use_native=True,
        lab={},
        resources=Resources(torch=True, gpu=False, memory_mb=2400, epochs=5).model_dump(),
        card=dict(
            task="classification",
            device="cpu",
            n_classes=2,
            n_features=6,
            epochs=5,
            splits={"fit": 48, "pilot": 7},
        ),
    )
    return run, bridge


def inspect_project(root, run, bridge):
    source = takeover._program(bridge, dict(**takeover._cfg(run, bridge), inspect=True))
    return takeover.execute(root, run, source, {k: v for k, v in samples().items() if k != "X_eval"})


def test_original_entry_owns_batches_updates_and_selection(tmp_path):
    run, bridge = setup(tmp_path)
    entries, summary = native.flow(tmp_path / "private", "project.main")
    assert "train_epoch" in summary and not native.check(SimpleNamespace(**bridge), entries)
    raw = inspect_project(tmp_path, run, bridge)
    trace = takeover._read_json(raw["trace"])
    assert trace["model"] == "Reader" and trace["scheduler"] == "StepLR"
    assert trace["native_trace"]["scheduler_steps"] == 2
    assert trace["optimizer"] == "SGD" and trace["probe_rows"] == 10
    assert takeover._read_json(raw["projection"])["layer"] == "encode"
    run["lab"]["takeover"] = {**bridge, **trace}
    data = samples()
    reference = sandbox.execute(
        PROJECT + REFERENCE, data, run["seed"], resources=runtime_options(run["resources"])
    )["probabilities"]
    for index, mode in enumerate(("activation", "objective", "gradient"), 1):
        plan = dict(
            mode=mode,
            site="encode",
            calibration="fit",
            calibration_rows=40,
            operator=">=",
            threshold=1e-5,
            schedule={"optimizer": "SGD", "lr": 0.08},
        )
        name = f"E{index}"
        trial = dict(id=name, files=[], plan=plan)
        code = takeover.assemble(run, plan, COMPONENT.replace("MODE", repr(mode)))
        raw = takeover.execute(tmp_path, run, code, data, save_state=True)
        np.testing.assert_allclose(raw["baseline"], reference, atol=1e-12, rtol=1e-12)
        assert raw["candidate"].shape == (7, 2) and raw["min_update"] > 0
        assert not np.allclose(raw["candidate"], raw["baseline"])
        assert not np.allclose(raw["candidate"], raw["control"])
        training.receive(tmp_path, run, dict(raw), trial)
        with np.load(tmp_path / "training" / f"{name}.npz") as state:
            assert state["checkpoint_epoch"].item() == 1
        details = run["lab"]["training"][name]
        assert details["epochs"] == 2 and details["epochs_budget"] == 5
        assert details["gradient_error"] <= 1e-5 and details["min_gradient"] > 1e-12
        for arm, record in details["native"].items():
            assert {"project.main", "project.train_epoch"} <= set(record["calls"])
            assert any("PairedWindows" in item and "collate_windows" in item for item in record["loaders"])
            assert record["fit_input_rows"] == 40 and record["validation_input_rows"] == 8
            assert record["fit_coverage"] == "complete" and record["fit_rows"] == 40
            assert record["forward_rows"] == 80
            assert record["backward"] == record["batches"] == 8 and record["steps"] == 4
            assert record["loss_calls"] == 8 and record["loss_target"] == "project target"
            assert record["scheduler_steps"] == 2
            assert record["learning_rates"] == pytest.approx([0.08, 0.08, 0.04, 0.04])
            assert record["interventions"] == (0 if arm == "baseline" else 4 if mode == "gradient" else 8)
        if mode == "activation":
            # A different external panel cannot change the selected model.
            run["lab"]["selected"] = name
            subset = {**data, "X_eval": data["X_eval"][::-2].copy()}
            other = takeover.execute(tmp_path, run, code, subset, save_state=True)
            training.receive(tmp_path, run, other, dict(id="T1", files=[], plan=plan))
            np.testing.assert_allclose(raw["candidate"][::-2], other["candidate"], atol=1e-12)
            details["native"]["control"]["interventions"] = 0
            forged = np.frombuffer(json.dumps(details["native"]).encode(), dtype=np.uint8)
            with pytest.raises(ValueError, match="原生训练轨迹"):
                training.receive(tmp_path, run, {**raw, "native_records": forged}, trial)


@pytest.mark.parametrize(
    "entry,program,match",
    [
        ("project.collate_windows", PROJECT, "outside registered entry"),
        (
            "project.main",
            PROJECT.replace("opt.step()", "pass"),
            "missing native model or optimizer updates",
        ),
    ],
)
def test_no_fallback_on_wrong_entry_or_missing_updates(tmp_path, entry, program, match):
    run, bridge = setup(tmp_path, program)
    with pytest.raises(sandbox.SandboxError, match=match):
        inspect_project(tmp_path, run, {**bridge, "entry": entry})


@pytest.mark.parametrize("drift", ["features", "labels"])
def test_unpaired_native_batches_are_rejected(tmp_path, drift):
    if drift == "features":
        # Changing the second minibatch as a function of model output breaks pairing.
        source = PROJECT.replace(
            "logits=model(sequence=x)", "logits=model(x + offset)\n        offset = logits.detach().mean()"
        )
        source = source.replace("model.train()", "model.train()\n    offset=0")
        error = "different training minibatches"
    else:
        # Identical features can still hide different supervision across arms.
        source = PROJECT.replace(
            "logits=model(sequence=x)",
            "logits=model(sequence=x)\n        y=.95*torch.nn.functional.one_hot(y,2)+.05*logits.detach().softmax(1)",
        )
        error = "different minibatch targets"
    run, bridge = setup(tmp_path, source)
    plan = dict(mode="activation", site="encode", calibration="fit", operator=">=", threshold=1e-5)
    takeover._snapshot(tmp_path, run)
    run["lab"]["takeover"] = bridge
    code = takeover.assemble(run, plan, COMPONENT.replace("MODE", "'activation'"))
    with pytest.raises(sandbox.SandboxError, match=error):
        takeover.execute(tmp_path, run, code, samples())


def test_binding_must_return_the_model_trained_by_the_entry(tmp_path):
    run, bridge = setup(tmp_path)
    bridge["source"] = BINDING.replace("module.main()", "module.main()\n    return module.Reader()")
    with pytest.raises(sandbox.SandboxError, match="return the same trained model"):
        inspect_project(tmp_path, run, bridge)


def test_generated_binding_cannot_replace_the_original_loop():
    entries = {"project": ["main"]}
    for invalid in (
        "for _ in range(d.epochs): module.main()",
        "model = module.Reader(); model.zero_grad()",
        "optimizer.step()",
        "loss.backward()",
    ):
        binding = SimpleNamespace(entry="project.main", source=BINDING.replace("module.main()", invalid))
        assert native.check(binding, entries)


def test_original_batch_is_available_in_conditioned_activations(tmp_path):
    run, bridge = setup(tmp_path)
    trace = takeover._read_json(inspect_project(tmp_path, run, bridge)["trace"])
    run["lab"]["takeover"] = {**bridge, **trace}
    data = samples()
    plan = dict(
        mode="activation",
        site="encode",
        operator=">=",
        threshold=1e-5,
        condition_on_input=True,
        calibration="fit",
        calibration_rows=40,
        schedule={"optimizer": "SGD", "lr": 0.08},
        counterexample_expected=0.0,
    )
    body = COMPONENT.replace("MODE", "'activation'").replace(
        "return h+self.c*self.scale*torch.tanh(h)",
        """x,=args
        assert x.shape == (len(h),6)
        return h+self.c*self.scale*torch.tanh(h)*x.mean(1).reshape(-1,1,1)""",
    )
    code = takeover.assemble(run, plan, body)
    raw = takeover.execute(tmp_path, run, code, data, save_state=True)
    selected = takeover.execute(tmp_path, run, code, dict(data, X_eval=data["X_eval"][::-2].copy()))
    for k in ("candidate", "control", "baseline"):
        np.testing.assert_allclose(raw[k][::-2], selected[k], atol=1e-12)
    assert not np.allclose(raw["candidate"], raw["control"])
    trial = dict(id="E1", files=[], plan=plan)
    training.receive(tmp_path, run, dict(raw), trial)
    with pytest.raises(ValueError, match="实测值与登记值不一致"):
        training.receive(
            tmp_path, run, dict(raw), dict(trial, plan=dict(plan, counterexample_expected=-1.0))
        )
