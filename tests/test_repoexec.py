"""Project inputs, host isolation and cross-command training artifacts."""

import os
import stat
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
import pytest

from autorerep.openlab import repoexec as repo
from autorerep.openlab import sandbox


def test_transient_directory_handle_does_not_repeat_file_copy(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    repo.write(source, "model.py", "pass")
    normal = Path.rename
    tries, sleeps = [], []

    def locked(path, dest):
        tries.append(path)
        if len(tries) < 3:
            raise PermissionError("transient Windows lock")
        return normal(path, dest)

    monkeypatch.setattr(Path, "rename", locked)
    monkeypatch.setattr(repo.time, "sleep", sleeps.append)
    repo.prepare(source, tmp_path / "copy")
    assert len(tries) == 3 and len(set(tries)) == 1
    assert sleeps == [0.02, 0.04]
    assert repo.read(tmp_path / "copy", "model.py") == "pass"


def test_snapshot_and_review_leave_original_intact(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    repo.write(source, "src/模型.py", "parameter = 1\n")
    repo.write(source, "README.md", "Usage\n")
    for name in (
        ".git/config",
        ".env",
        "src/.env.dev",
        "private/labels.npz",
        "lib.dll",
        ".ssh/id_rsa",
        "credentials.json",
        "bin/tool.exe",
        "server.pem",
        ".apikey",
    ):
        file = source / name
        file.parent.mkdir(exist_ok=True)
        file.write_text("excluded")
    work = tmp_path / "work"
    repo.prepare(source, work)
    assert repo.tree(work) == ["README.md", "src/模型.py"]
    repo.write(work, "src/模型.py", "parameter = 3\n")
    repo.write(work, "configs/exp.yaml", "lr: 0.05")
    repo.write(work, "outputs/metrics.json", "{}")
    repo.remove(work, "README.md")
    difference = repo.diff(source, work)
    assert "-parameter = 1" in difference and "+parameter = 3" in difference
    assert "-Usage" in difference and "+lr: 0.05" in difference
    assert "metrics" not in difference and "excluded" not in difference
    assert repo.read(source, "src/模型.py") == "parameter = 1\n"
    assert (source / "README.md").is_file()
    with pytest.raises(ValueError):
        repo.prepare(source, source / "work")
    with pytest.raises(ValueError):
        repo.prepare(source, work)


@pytest.mark.parametrize(
    "bad",
    [
        "../outside.py",
        r"..\outside.py",
        "/abs",
        "C:/outside.py",
        "file:extra.txt",
        r"\\host\share\file",
        "sub/../outside",
        "sub./a",
        "nul.txt",
        "CON",
        ".git/file",
        ".env.local",
        "id_ed25519",
        ".ssh/config",
        "private/test.json",
        "nul",
        "a/b. ",
    ],
)
def test_paths_are_always_relative_regular_files(tmp_path, bad):
    for operation in (repo.read, repo.remove):
        with pytest.raises(ValueError):
            operation(tmp_path, bad)
    with pytest.raises(ValueError):
        repo.write(tmp_path, bad, "not stored")


def test_links_never_cross_project_boundary(tmp_path):
    outside = tmp_path / "outside"
    outside.write_text("untouched")
    source = tmp_path / "source"
    source.mkdir()
    (source / "link.txt").hardlink_to(outside)
    try:
        (source / "escape").symlink_to(tmp_path, target_is_directory=True)
    except OSError:  # Windows without symlink privileges still checks hard links.
        pass
    dst = tmp_path / "copy"
    repo.prepare(source, dst)
    assert repo.tree(source) == repo.tree(dst) == []
    with pytest.raises(ValueError):
        repo.write(source, "link.txt", "bad")
    if (source / "escape").is_symlink():
        with pytest.raises(ValueError):
            repo.write(source, "escape/outside", "bad")
    assert outside.read_text() == "untouched"


def test_zip_import_clean_top_level_and_limits(tmp_path, monkeypatch):
    bundle = tmp_path / "project.zip"
    with ZipFile(bundle, "w") as archive:
        archive.writestr("project-main/", "")
        archive.writestr("project-main/outputs/", "")
        archive.writestr("project-main/pkg/model.py", "model")
        archive.writestr("project-main/README.md", "read")
        archive.writestr("project-main/.env", "private")
        link = ZipInfo("project-main/pkg/alias.py")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(link, "../../file")
    root = tmp_path / "workspace"
    repo.prepare(bundle, root)
    assert repo.tree(root) == ["README.md", "pkg/model.py"]
    assert (root / "outputs").is_dir()
    monkeypatch.setattr(repo, "MAX_BYTES", 5)
    with pytest.raises(ValueError, match="过大"):
        repo.prepare(bundle, tmp_path / "big")
    assert not (tmp_path / "big").exists()


def test_malformed_zip_cannot_publish_partial_copy(tmp_path):
    bundle = tmp_path / "project.zip"
    with ZipFile(bundle, "w") as archive:
        archive.writestr("project-main/model.py", "model")
        archive.writestr("../dangerous.py", "noop")
    with pytest.raises(ValueError):
        repo.prepare(bundle, tmp_path / "workspace")
    assert not (tmp_path / "workspace").exists()
    assert not (tmp_path / "dangerous.py").exists()


def test_local_execution_only_and_explicit_inputs(tmp_path):
    workspace = tmp_path / "work"
    workspace.mkdir()
    with pytest.raises(sandbox.SandboxError, match="本机"):
        repo.run(workspace, "true", {"location": "ssh", "host": "test"})
    with pytest.raises(ValueError):
        repo.run(workspace, "true", {"image": "other-image"})
    for mount in ("../a", "proc", "work", "arr-source", "name,x"):
        with pytest.raises(ValueError):
            repo.run(workspace, "true", {}, readonly={mount: workspace})
    (workspace / ".env").write_text("excluded")
    with pytest.raises(ValueError, match="私有"):
        repo.run(workspace, "true", {})


@pytest.fixture(scope="module")
def docker():
    info = sandbox.capabilities(include_gpu=False)
    if not info["available"] or not info["torch"]:
        pytest.skip("requires local Linux torch image")


def test_command_persistence_without_writable_host_mounts(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("ARR_PRIVATE_MARKER", "local")
    project = tmp_path / "示例 工程"
    project.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    np.save(data / "values.npy", np.array([2, 3]))
    meta = tmp_path / "meta.txt"
    meta.write_text("OK")
    repo.write(
        project,
        "src/train.py",
        """
import numpy as np, os, socket
from pathlib import Path
assert Path.cwd() == Path('/work')
assert os.getuid() != 0 and 'ARR_PRIVATE_MARKER' not in os.environ
assert [n for _,n in socket.if_nameindex()] == ['lo']
for name in ('/', '/arr-source', '/data', '/meta.txt'):
    assert os.statvfs(name).f_flag & os.ST_RDONLY
assert Path('/meta.txt').read_text() == 'OK'
assert not Path('/var/run/docker.sock').exists()
np.savez('pred.npz', predicted=np.load('/data/values.npy') ** 2)
Path('leak').symlink_to('/data/values.npy')
Path('.env').write_text('not exported')
Path('/tmp/state').write_text('ephemeral')
Path('saved/empty').mkdir(parents=True)
print("trained")
""",
    )
    run = repo.run(project, "python src/train.py", {}, readonly={"data": data, "meta.txt": meta})
    assert run["returncode"] == 0 and run["output"].strip() == "trained", run
    assert run["device"] == "cpu" and run["peak_mb"] is None
    assert run["executed_files"] == ["src/train.py"]
    assert repo.tree(project) == ["pred.npz", "src/train.py"]
    assert (project / "saved/empty").is_dir()
    with np.load(project / "pred.npz", allow_pickle=False) as pred:
        np.testing.assert_array_equal(pred["predicted"], [4, 9])
    again = repo.run(
        project,
        """test ! -e /data && test ! -e /tmp/state &&
python -c "import numpy as np; np.save('output.npy', np.load('pred.npz')['predicted']+2)" """,
        {},
    )
    assert again["returncode"] == 0, again
    np.testing.assert_array_equal(np.load(project / "output.npy"), [6, 11])


def test_failed_and_invalid_snapshots_leave_worktree_untouched(tmp_path, docker):
    root = tmp_path / "work"
    root.mkdir()
    repo.write(root, "keep.py", "pass")
    result = repo.run(root, "echo changed > keep.py; echo failure >&2; exit 7", {})
    assert result["returncode"] == 7 and "failure" in result["output"]
    assert repo.read(root, "keep.py") == "pass"
    result = repo.run(root, "echo changed > keep.py; touch 'bad:path'", {})
    assert result["returncode"] != 0
    assert repo.tree(root) == ["keep.py"] and repo.read(root, "keep.py") == "pass"


@pytest.mark.skipif(not os.getenv("AUTOREREP_TEST_GPU"), reason="real GPU test")
def test_real_gpu_checkpoint_and_telemetry(tmp_path, docker):
    root = tmp_path / "work"
    root.mkdir()
    resources = {"gpu": True, "gpu_memory_mb": 1536, "memory_mb": 3072}
    if os.getenv("AUTOREREP_TEST_IMAGE"):
        resources["image"] = os.environ["AUTOREREP_TEST_IMAGE"]
    repo.write(
        root,
        "learn.py",
        """
import torch
net=torch.nn.Linear(4,2).cuda()
opt=torch.optim.SGD(net.parameters(),lr=0.01)
x=torch.ones((262144,4), device='cuda')
net(x).square().mean().backward()
opt.step()
torch.save(net.state_dict(),'model.pt')
""",
    )
    result = repo.run(root, "python learn.py > train.log 2>&1", resources)
    assert result["returncode"] == 0 and result["peak_mb"] >= 4, result
    assert result["device"] and result["device"] != "cpu"
    assert result["executed_files"] == ["learn.py"]
    recover = repo.run(
        root,
        """python -c "import torch; print(torch.load('model.pt',weights_only=True)['weight'].device)" """,
        resources,
    )
    assert recover["returncode"] == 0 and "cuda" in recover["output"], recover


@pytest.mark.skipif(not os.getenv("AUTOREREP_TEST_SLOW"), reason="wall-clock kill test")
def test_timeout_keeps_original_snapshot(tmp_path, docker):
    root = tmp_path / "work"
    root.mkdir()
    repo.write(root, "keep.py", "pass")
    result = repo.run(root, "echo changed > keep.py; sleep 30", {"timeout": 15})
    assert result["returncode"] == 124 and result["seconds"] < 28
    assert repo.read(root, "keep.py") == "pass"
