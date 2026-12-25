"""Project inspection is host-only AST. All module imports run in an isolated CPU guest."""

import json
from io import BytesIO
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi import UploadFile
from safetensors.numpy import save

from autorerep import intake
from autorerep.local import Workspace
from autorerep.materials import torch_project
from autorerep.openlab import project, sandbox

NETWORK = """
from .ops import Filter
from torch import nn
# hidden source comment
class Recognizer(nn.Module):
    def __init__(self, width=2):
        super().__init__()
        self.core = Filter(1,width,3)
    def forward(self, x):
        y = self.core(x.reshape(-1,1,4))
        return (y + 1).flatten(1)
"""
TRAIN = """
import torch
from pkg.net import Recognizer
from missing_training_dependency import prepare_data
def main():
    prepare_data()
def train(model,x,y,steps=16):
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss = torch.nn.functional.cross_entropy(model(x),y)
    loss.backward()
    opt.step()
    print('private text')
raise RuntimeError("Never execute a training script on import.")
"""
PARAMS = {"core.weight": np.ones((2, 1, 3), dtype=np.float32), "core.bias": np.zeros(2, dtype=np.float32)}


def archive(extra=None):
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr("repo-main/pkg/__init__.py", "from .net import Recognizer")
        z.writestr("repo-main/pkg/ops.py", "from torch.nn import Conv1d as Filter")
        z.writestr("repo-main/pkg/net.py", NETWORK)
        z.writestr("repo-main/train.py", TRAIN)
        if extra:
            z.writestr(extra, "")
    return buf.getvalue()


def test_names_opt_in_and_structural_hints(tmp_path):
    path = tmp_path / "code.zip"
    path.write_bytes(archive())
    summary = torch_project.describe(path)
    assert summary["files"] == 4 and summary["models"] == 1
    assert "Recognizer" not in str(summary) and "pkg" not in str(summary)
    assert "AdamW" in summary["training"]
    detail = torch_project.describe(path, details=True)
    modules = {m["module"]: m for m in detail["modules"]}
    assert set(modules) == {"pkg", "pkg.ops", "pkg.net", "train"}
    assert modules["pkg.net"]["classes"][0]["methods"] == ["__init__(width=2)", "forward(x)"]
    model = " ".join(modules["pkg.net"]["calls"])
    assert "reshape(-1, 1, 4)" in model and "(y+1)" in model
    train = " ".join(modules["train"]["calls"])
    assert (
        train.index("lr=0.002")
        < train.index("cross_entropy")
        < train.index("backward")
        < train.index("step")
    )
    assert all(x not in str(detail) for x in ["hidden source comment", "private text", "Never execute"])


@pytest.mark.parametrize(
    "extra",
    [
        "../other.py",
        "/etc.py",
        "repo-main/net\\.py",
        "repo-main/.env",
        "repo-main/cert.key",
        "repo-main/.git/config",
        "repo-main/pkg.py",
    ],
)
def test_reject_ambiguous_or_private_projects(tmp_path, extra):
    path = tmp_path / "code.zip"
    path.write_bytes(archive(extra))
    with pytest.raises(ValueError):
        torch_project.describe(path)


def test_single_module_and_opaque_torch_weights(tmp_path):
    path = tmp_path / "code.py"
    path.write_text(
        "from torch import nn\nmodel=nn.Sequential(nn.Flatten(),nn.Linear(4,2))\n", encoding="utf8"
    )
    assert torch_project.describe(path, details=True)["modules"][0]["module"] == "project"
    (tmp_path / "model.pth").write_bytes(b"do-not-deserialize")
    packet = torch_project.payload(tmp_path)
    assert (
        packet["project_weights"].tobytes() == b"do-not-deserialize" and int(packet["project_format"]) == 1
    )
    assert list(json.loads(packet["project_files"].tobytes())) == ["project.py"]
    with pytest.raises(ValueError):
        intake.stage(tmp_path, UploadFile(BytesIO(b""), filename="w.pt"), "model")
    path.write_text("from torch import nn\nAPI_KEY='private'\n", encoding="utf8")
    with pytest.raises(ValueError):
        torch_project.describe(path)


@pytest.mark.parametrize(
    ("folder", "entry", "module"),
    [
        ("src/lib/", "from lib.net import Recognizer", "lib.net"),
        ("src/lib/", "from src.lib.net import Recognizer", "src.lib.net"),
        ("", "from .net import Recognizer", "project.net"),
    ],
)
def test_preserve_import_paths_for_src_and_package_roots(tmp_path, folder, entry, module):
    path = tmp_path / "code.zip"
    with ZipFile(path, "w") as z:
        z.writestr(folder + "__init__.py", "from .net import Recognizer")
        z.writestr(folder + "net.py", NETWORK)
        z.writestr(folder + "ops.py", "from torch.nn import Conv1d as Filter")
        z.writestr("train.py", entry)
    manifest = torch_project.describe(path, details=True)
    assert module in [item["module"] for item in manifest["modules"]]
    assert module.replace(".", "/") + ".py" in json.loads(
        torch_project.payload(tmp_path)["project_files"].tobytes()
    )


def test_launch_requires_explicit_local_selection(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    ws.update({"api_key": "fixture", "kb_path": ""})
    folder = ws.home / "intake" / uuid4().hex
    folder.mkdir(parents=True)
    monkeypatch.setattr(project, "inspect_runtime", lambda _: {"available": True, "detail": "offline"})
    monkeypatch.setattr(sandbox, "local_endpoint", lambda: "unix:///var/run/docker.sock")
    jobs = SimpleNamespace(kb=None, lock=Lock(), submit=ws.save)
    draft = intake.inspect_materials(
        folder,
        "digits",
        17,
        None,
        UploadFile(BytesIO(b"opaque"), filename="weights.pt"),
        UploadFile(BytesIO(archive()), filename="source.zip"),
    )
    assert "Recognizer" not in str(draft["facts"]) and draft["facts"]["project"]["checkpoint"] == "pt"
    draft["directions"] = [
        {
            "id": "d",
            "kind": "optimize",
            "title": "Use the project",
            "objective": "Optimize model",
            "success": "Improve accuracy",
            "scope": "Keep existing splits",
        }
    ]
    request = {"direction": "d", "use_project": True, "resources": {"torch": True}}
    for override in (
        {"use_model": True},
        {"use_code": True},
        {"resources": {}},
        {"resources": {"torch": True, "location": "ssh", "host": "lab"}, "cloud_confirmed": True},
    ):
        with pytest.raises(ValueError, match="工程接管"):
            intake.launch(ws, jobs, draft, intake.Launch(**(request | override)))
    normal = intake.launch(ws, jobs, draft.copy(), intake.Launch(**(request | {"use_project": False})))
    assert not normal["use_project"] and "torch_project" not in normal
    run = intake.launch(ws, jobs, draft, intake.Launch(**request))
    assert run["use_project"] and "Recognizer" in str(run["torch_project"])
    assert "private text" not in str(run)
    assert (ws.folder(run["id"]) / "private" / "model.pt").read_bytes() == b"opaque"


def test_guest_relative_import_and_strict_state(tmp_path):
    opts = {"torch": True, "memory_mb": 3072, "timeout": 90}
    if not sandbox.status(opts)["available"]:
        pytest.skip("requires local sandbox PyTorch image")
    (tmp_path / "code.zip").write_bytes(archive())
    (tmp_path / "model.safetensors").write_bytes(save(PARAMS))
    driver = Path(torch_project.__file__).parents[1] / "openlab" / "_modules.py"
    source = (
        driver.read_text("utf8")
        + """
def experiment(data, seed):
    from io import BytesIO
    import torch
    project_import, weights = load_project(data)
    cls = project_import('train').Recognizer
    assert cls is project_import('pkg').Recognizer
    model = cls()
    model.load_state_dict(weights,strict=True)
    stream=BytesIO()
    torch.save({'state_dict':{'module.'+k:v for k,v in weights.items()}},stream)
    again, other=load_project({**data,'project_format':1,'project_weights':np.frombuffer(stream.getvalue(),dtype=np.uint8)})
    same=again('pkg.net').Recognizer()
    same.load_state_dict(other,strict=True)
    x=torch.ones((4,4))
    assert torch.equal(model(x),same(x))
    return {'scores':model(x).detach().numpy()}
"""
    )
    out = sandbox.execute(source, torch_project.payload(tmp_path), 17, resources=opts)
    np.testing.assert_array_equal(out["scores"], np.full((4, 4), 4.0))
