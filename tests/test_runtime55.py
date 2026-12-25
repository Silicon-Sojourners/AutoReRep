"""Transport, resource limits and real numerical execution. No remote or model calls."""

import json
from pathlib import Path

import numpy as np
import pytest

from autorerep.openlab import sandbox as sb


@pytest.mark.parametrize(
    "wrong",
    [
        dict(location="internet"),
        dict(cpus=0),
        dict(cpus=65),
        dict(cpus=2.7),
        dict(timeout=0),
        dict(timeout=1801),
        dict(memory_mb=511),
        dict(memory_mb=262145),
        dict(torch=True, memory_mb=1024),
        dict(gpu=True, gpu_memory_mb=128),
        dict(host="someone@server", location="ssh"),
        dict(host="--foo", location="ssh"),
        dict(host="x;echo", location="ssh"),
        dict(host="context\nname", location="ssh"),
        dict(gpu="yes"),
        dict(torch=1),
        dict(password="private"),
    ],
)
def test_invalid_limits_rejected_before_dispatch(wrong, monkeypatch):
    monkeypatch.setattr(sb, "_endpoint", lambda *_: pytest.fail("endpoint resolved"))
    with pytest.raises(sb.SandboxError):
        sb.execute("pass", {}, 0, resources=wrong)


def test_ssh_uses_explicit_alias_and_no_credentials(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    ssh = tmp_path / ".ssh"
    ssh.mkdir()
    (ssh / "config").write_text(
        "Host *\n    AddKeysToAgent yes\nHost=lab-node lab-node2\n   IdentityFile private_secret\n   HostName private.example\n"
    )
    r = sb.limits(dict(location="ssh", host="lab-node", gpu=True))
    assert sb._endpoint(r) == "ssh://lab-node"
    with pytest.raises(sb.SandboxError):
        sb._endpoint({**r, "host": "unknown"})
    out = tmp_path / "env"
    names = sb.write_scripts(out, r)
    assert set(names) == {"check.sh", "check.ps1", "resources.json"}
    saved = json.loads((out / "resources.json").read_text())
    assert saved["torch"] and saved["image"] == sb.TORCH_IMAGE
    scripts = "".join((out / name).read_text() for name in names)
    assert "--host ssh://lab-node" in scripts and "StrictHostKeyChecking=yes" in scripts
    assert "private" not in scripts

    def invoke(cmd, payload, timeout, resources):
        assert cmd[1:3] == ["--host", "ssh://lab-node"]
        assert "--config" in cmd and not list(Path(cmd[-1]).iterdir())
        assert b"private" not in payload and b"lab-node" not in payload
        assert timeout == 45 and resources == r
        return {"ok": True}

    monkeypatch.setattr(sb, "_invoke", invoke)
    assert sb.execute("pass", {}, 1, resources=r, timeout=100)["ok"]


def test_remote_capacities_without_network(monkeypatch):
    monkeypatch.setattr(sb, "_endpoint", lambda _: "ssh://fixture")

    def fake(cmd, *args, **kwargs):
        assert "ssh://fixture" in cmd
        if args[0] == "image":
            return "linux"
        if args[0] == "info":
            return "linux 4 4294967296"
        assert "--network=none" in args and "--pull=never" in args
        return "GPU-0, 4096\nGPU-1, 8192"

    monkeypatch.setattr(sb, "_docker", fake)
    r = dict(location="ssh", host="fixture", gpu=True)
    assert sb.capabilities(r)["gpus"][0] == dict(name="GPU-0", memory_mb=4096)
    assert sb.status(r)["available"]
    for too_large in (dict(memory_mb=4097), dict(cpus=5), dict(gpu_memory_mb=4097)):
        assert not sb.status({**r, **too_large})["available"]


def test_same_cpu_limits_as_project():
    if not sb.status()["available"]:
        pytest.skip("No local CPU image")
    result = sb.execute(
        """
from pathlib import Path
def experiment(data,seed):
    base=Path('/sys/fs/cgroup')
    n,p=map(int,(base/'cpu.max').read_text().split())
    return {'cpu':n/p,'memory':int((base/'memory.max').read_text())/1024**2}
""",
        {},
        3,
        resources={"cpus": 1, "memory_mb": 768},
    )
    assert result["cpu"] == 1 and result["memory"] == 768


@pytest.fixture(scope="module")
def torch_runtime():
    caps = sb.capabilities()
    if not caps.get("torch"):
        pytest.skip("Local torch runtime was not built")
    return caps


def test_cpu_torch_not_given_cuda(torch_runtime):
    result = sb.execute(
        """
import torch
def experiment(data,seed):
    return {'cuda':torch.cuda.is_available(), 'norm':torch.tensor([3.,4.]).norm().item()}
""",
        {},
        1,
        resources=dict(torch=True, memory_mb=2048),
    )
    assert not result["cuda"] and result["norm"] == 5
    assert "gpu_peak_mb" not in result


def test_gpu_without_compute_and_spoofed_peak_rejected(torch_runtime):
    if not torch_runtime["gpus"]:
        pytest.skip("No GPU exposed to Docker")
    with pytest.raises(sb.SandboxError, match="no CUDA tensor"):
        sb.execute("def experiment(data,seed):return {'fake':1}", {}, 1, resources=dict(gpu=True))
    with pytest.raises(sb.SandboxError, match="reserved"):
        sb.execute("def experiment(data,seed):return {'gpu_peak_mb':1}", {}, 1, resources=dict(gpu=True))


def test_gpu_torch_optimizes_fixed_seed(torch_runtime):
    if not torch_runtime["gpus"]:
        pytest.skip("No GPU exposed to Docker")
    code = """
import torch
def experiment(data,seed):
    x=torch.tensor(data["x"],device="cuda",dtype=torch.float32)
    y=torch.tensor(data["y"],device="cuda",dtype=torch.float32)
    model=torch.nn.Sequential(torch.nn.Linear(8,16),torch.nn.ReLU(),torch.nn.Linear(16,1)).cuda()
    opt=torch.optim.Adam(model.parameters(),lr=0.04)
    losses=[]
    for _ in range(15):
        opt.zero_grad()
        loss=(model(x)-y).square().mean()
        losses.append(loss.item())
        loss.backward()
        opt.step()
    return {"initial":losses[0],"after":losses[-1],"weight":model[0].weight.detach().cpu().numpy().mean()}
"""
    x = np.random.default_rng(37).normal(size=(256, 8))
    result = sb.execute(
        code,
        dict(x=x, y=x[:, 0:1] + x[:, 1:2]),
        17,
        resources=dict(memory_mb=4096, gpu=True, gpu_memory_mb=1024, timeout=120),
    )
    assert result["after"] < result["initial"]
    assert 0 < result["gpu_peak_mb"] <= 1024
