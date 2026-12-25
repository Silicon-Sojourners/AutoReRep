"""Hidden layer recovery. Run directly for the optional CPU PyTorch smoke check."""

import json
import subprocess

import numpy as np
from test_operator_path import launch, tools
from test_original_benchmark import study  # noqa: F401

from autorerep.openlab import fit_inquiry, repoexec


def test_auto_output_fallback_remains_blind_and_can_reselect(study, monkeypatch):  # noqa: F811
    agent = launch(study[0])
    q = agent.s["benchmark"]["inquiry"]
    agent.s["project"]["pretrained"] = {
        "baseline": {"scores": {"accuracy": "withheld-value"}}
    }
    calls = []

    def measure(tree, command, resources, readonly, prediction_file):
        with np.load(readonly["data"] / "query.npz") as d:
            assert d.files == ["X"]
            ids = d["X"].ravel()
        explicit = "site='tokens'" in command
        calls.append(explicit)
        name = b"tokens" if explicit else b"output probabilities"
        p = np.eye(2)[ids % 2] * 0.8 + 0.1
        np.savez(
            prediction_file,
            vectors=ids[:, None] + np.arange(5) if explicit else p,
            original=p,
            site=np.frombuffer(name, dtype=np.uint8),
        )
        return {
            "returncode": 0,
            "checkpoint_loaded": True,
            "output": "SHAPE 7 5" if explicit else "SHAPE",
        }

    monkeypatch.setattr(repoexec, "run", measure)
    first = tools(agent)["inspect_representation"].invoke({"site": "auto"})
    assert first["site"] == "output probabilities"
    assert any("explicit hidden site" in s for s in first["warnings"])
    assert q["operator_mode"] and "diagnose_operator" in tools(agent)
    assert "diagnose_candidate" not in tools(agent)
    # Older in-progress studies could have lost operator_mode on a failed probe.
    q.pop("operator_mode")
    state = json.loads(agent.context())
    assert "pretrained" not in state["project"] and "withheld-value" not in str(state)
    assert set(state["source_protocol"]["inputs"]) == {"train"}
    assert "test_count" not in state["benchmark"]
    layer = tools(agent)["inspect_representation"].invoke({"site": "tokens"})
    assert q["operator_mode"] and q["executable_math"] and layer == q["profile"]
    assert (
        layer["site"] == "tokens"
        and layer["width"] == 5
        and layer["activation_shape"] == [7, 5]
    )
    assert "diagnose_candidate" not in tools(agent)
    assert fit_inquiry.profile_site(agent, "tokens") == layer
    assert calls == [False, True]


def torch_smoke():
    """Exercise the exact capture snippet in the project's CPU-only container."""
    script = r"""
import numpy as np, torch, sys, types
torch.set_num_threads(1)
class Model(torch.nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.flat=torch.nn.Identity()
        self.tokens=torch.nn.Identity()
        self.spatial=torch.nn.Identity()
        self.shared=torch.nn.Identity()
        self.indices=torch.nn.Identity()
    def forward(self,x):
        if self.mode=='both': self.flat(x)
        if self.mode!='none': self.tokens(x[:,None,:].expand(-1,3,-1))
        if self.mode=='map': self.spatial(x[:,:,None,None].expand(-1,-1,2,2))
        self.indices(x.long())
        self.shared(x)
        self.shared(x)
        return x[:,:2].softmax(1)
X=np.arange(20,dtype=np.float32).reshape(5,4)
np.savez('query.npz',X=X)
classes=2
batch_size=3
seed=1
for mode,site,expected in [('both','auto','flat'),('token','auto','tokens'),
                           ('map','auto','spatial'),('none','auto','output probabilities'),
                           ('both','tokens','tokens')]:
    sys.modules['pretrained']=types.SimpleNamespace(
        load_model=lambda device:Model(mode),predict=lambda model,x:model(torch.from_numpy(x)).numpy())
    exec(CAPTURE)
    with np.load('predictions.npz') as d:
        assert d['site'].tobytes().decode()==expected
        if mode!='none': np.testing.assert_array_equal(d['vectors'],X)
print('2D priority, 3D/4D fallback, invalid and shared layers, explicit retry passed.')
"""
    code = fit_inquiry._CAPTURE.replace("/data/query.npz", "query.npz")
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--pull=never",
            "--network=none",
            "--read-only",
            "--cpus=1",
            "--memory=1g",
            "--tmpfs=/tmp:rw,size=64m",
            "--workdir=/tmp",
            "--entrypoint=python",
            repoexec.PROJECT_IMAGE,
            "-B",
            "-",
        ],
        input=("CAPTURE=" + repr(code) + "\n" + script).encode(),
        check=True,
        timeout=100,
    )


if __name__ == "__main__":
    torch_smoke()
