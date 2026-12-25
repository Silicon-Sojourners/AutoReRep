"""Project worktrees. Run a private copy in Linux, never a command on the host.

The only mounts are read-only inputs. The command runs in a disposable tmpfs.
An ordinary-file snapshot is validated before replacing the previous worktree.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import stat
import subprocess as sp
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from . import sandbox

MAX_BYTES = 2 * 1024**3
MAX_FILES = 50_000
MAX_TEXT = 4 * 1024**2
PROJECT_IMAGE = "autorerep-project:local"


def engine_failure(receipt):
    """Separate a missing local execution engine from a program's exit status."""
    if receipt.get("returncode") != 125 or receipt.get("executed_files"):
        return False
    output = receipt.get("output", "").casefold()
    return any(fragment in output for fragment in (
        "dockerdesktoplinuxengine", "cannot connect to the docker daemon",
        "error waiting for container: unexpected eof", "error during connect:",
    ))


def pause_for_engine(study, receipt):
    if engine_failure(receipt) and study.get("kernel_version") == 2:
        study.update(status="paused", pause_reason="executor_unavailable")
        return True
    return False

_HIDDEN = {
    ".git",
    ".svn",
    ".hg",
    ".idea",
    ".vscode",
    ".venv",
    "venv",
    ".cache",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "__pycache__",
    "node_modules",
    "__macosx",
    ".ds_store",
    "private",
    ".ssh",
    ".aws",
    ".azure",
    ".config",
    ".gnupg",
    ".docker",
    ".kube",
    ".netrc",
    "_netrc",
    ".pypirc",
    ".npmrc",
    ".git-credentials",
    ".gitconfig",
    ".bash_history",
    ".python_history",
    ".apikey",
    "id_rsa",
    "id_dsa",
    "id_ed25519",
    "id_ecdsa",
    "credentials",
    "secrets",
}
_SKIP_SUFFIXES = {
    ".pem",
    ".key",
    ".pfx",
    ".p12",
    ".kdbx",
    ".exe",
    ".com",
    ".dll",
    ".dylib",
    ".so",
    ".msi",
    ".pyd",
    ".pyc",
    ".pyo",
    ".lnk",
    ".url",
    ".sys",
    ".scr",
}
_SOURCE = {
    ".py",
    ".pyi",
    ".sh",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".ini",
    ".cfg",
    ".h",
    ".c",
    ".cc",
    ".cu",
    ".cpp",
    ".md",
    ".rst",
    ".txt",
    ".ipynb",
}


def relative_parts(name: str) -> list[str]:
    parts = name.replace("\\", "/").split("/")
    if any(
        not part
        or part in (".", "..")
        or part.endswith((" ", "."))
        or re.search(r'[<>:"|?*\x00-\x1f]', part)
        or PureWindowsPath(part).is_reserved()
        for part in parts
    ):
        raise ValueError("工程路径必须是工作目录下的普通相对路径。")
    return parts


def _hidden(part: str) -> bool:
    name = part.casefold()
    return (
        name in _HIDDEN
        or name.startswith((".env", ".apikey"))
        or Path(name).suffix in _SKIP_SUFFIXES
        or re.fullmatch(
            r"\.?(?:secrets?|credentials?|api[_-]?key|tokens?|passwords?)(?:[._-].*)?",
            name,
        )
        is not None
        and not name.endswith((".py", ".pyi", ".md"))
    )


def _is_link(p: Path) -> bool:
    mode = p.lstat()
    return (
        stat.S_ISLNK(mode.st_mode)
        or bool(getattr(mode, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
        or (stat.S_ISREG(mode.st_mode) and mode.st_nlink > 1)
    )


def _root(root: Path) -> Path:
    root = Path(root)
    if _is_link(root) or not root.is_dir():
        raise ValueError("工程目录不能是链接或重解析点。")
    return root.resolve(strict=True)


def _path(root: Path, name: str) -> Path:
    root = _root(root)
    p = root
    for part in relative_parts(name):
        p /= part
        if _hidden(part) or (os.path.lexists(p) and _is_link(p)):
            raise ValueError("请使用工程内非私有的常规文件。")
    if not p.resolve().is_relative_to(root) or (p.exists() and not p.is_file()):
        raise ValueError("请指定工作区内的常规文件。")
    return p


def _files(root: Path, *, strict=False, directories=False):
    root = _root(root)
    stack = [root]
    while stack:
        for p in stack.pop().iterdir():
            if _hidden(p.name) or _is_link(p) or not (p.is_dir() or p.is_file()):
                if strict:
                    raise ValueError(f"请移除私有文件、链接或特殊文件：{p.name}")
                continue
            relative_parts(p.name)
            if p.is_dir():
                stack.append(p)
                if not directories:
                    continue
            yield p.relative_to(root).as_posix(), p


def tree(root: Path) -> list[str]:
    return sorted(name for name, _ in _files(root))


def read(root: Path, path: str) -> str:
    file = _path(root, path)
    if file.stat().st_size > MAX_TEXT:
        raise ValueError("请在容器内分段查看大文件。")
    text = file.read_text(encoding="utf-8-sig")
    if "\0" in text:
        raise ValueError("二进制文件请在容器内分析。")
    return text


def write(root: Path, path: str, text: str) -> None:
    file = _path(root, path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8", newline="\n")


def remove(root: Path, path: str) -> None:
    _path(root, path).unlink()


def rename(source: Path, dest: Path) -> None:
    """Wait out transient Windows file handles without copying or rerunning a trial."""
    delays = iter((0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 0.8))
    while True:
        try:
            source.rename(dest)
            return
        except OSError as exc:
            delay = next(delays, None)
            if delay is None or (
                not isinstance(exc, PermissionError) and getattr(exc, "winerror", None) not in (5, 32, 33)
            ):
                raise
            time.sleep(delay)


def _unpack(source: Path, dest: Path, *, strip: bool):
    total = 0

    def place(name, size, index):
        nonlocal total
        total += size
        if total > MAX_BYTES or index > MAX_FILES:
            raise ValueError("工程过大，请将大型数据通过只读数据目录提供。")
        file = dest / name
        file.parent.mkdir(parents=True, exist_ok=True)
        return file

    if source.is_dir():
        for i, (name, src) in enumerate(_files(source, directories=True), 1):
            if src.is_dir():
                place(name, 0, i).mkdir(exist_ok=True)
            else:
                file = place(name, src.stat().st_size, i)
                shutil.copy(src, file)
        return
    with ZipFile(source) as archive:
        entries = []
        for item in archive.infolist():
            mode = item.external_attr >> 16
            if stat.S_IFMT(mode) not in (0, stat.S_IFDIR, stat.S_IFREG):
                continue
            parts = relative_parts(item.filename.rstrip("/"))
            if not any(map(_hidden, parts)):
                entries.append((parts, item))
        skip = int(
            strip
            and len({parts[0] for parts, _ in entries}) == 1
            and all(len(parts) > 1 or item.is_dir() for parts, item in entries)
        )
        for i, (parts, item) in enumerate(entries, 1):
            file = place("/".join(parts[skip:]), item.file_size, i)
            if item.is_dir():
                file.mkdir(exist_ok=True)
                continue
            with archive.open(item) as src, file.open("xb") as out:
                shutil.copyfileobj(src, out, 256 * 1024)
            if os.name != "nt" and (item.external_attr >> 16) & 0o111:
                file.chmod(0o755)


def prepare(source: Path, dest: Path) -> None:
    source, dest = Path(source), Path(dest)
    if _is_link(source) or not (source.is_dir() or source.is_file()):
        raise ValueError("请选择工程目录或 ZIP 文件。")
    if os.path.lexists(dest) or dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("请为工作副本选择原工程外的新目录。")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        fresh = Path(tmp) / "work"
        fresh.mkdir()
        try:
            _unpack(source, fresh, strip=True)
        except (BadZipFile, FileExistsError) as exc:
            raise ValueError("工程 ZIP 损坏或包含重名文件。") from exc
        rename(fresh, dest)


def diff(base: Path, root: Path) -> str:
    """Text review, distinct from the full snapshot which also holds binary artifacts."""
    before, after = set(tree(base)), set(tree(root))
    result = []
    for name in sorted(before | after):
        file = Path(name)
        if file.suffix.lower() not in _SOURCE and file.name not in (
            "Dockerfile",
            "Makefile",
        ):
            continue
        if set(file.parts[:-1]) & {
            "logs",
            "outputs",
            "checkpoints",
            "artifacts",
            "wandb",
            "runs",
        }:
            continue
        try:
            a = read(base, name) if name in before else ""
            b = read(root, name) if name in after else ""
        except ValueError:
            continue
        if a != b:
            result.extend(
                difflib.unified_diff(
                    a.splitlines(),
                    b.splitlines(),
                    "a/" + name if name in before else "/dev/null",
                    "b/" + name if name in after else "/dev/null",
                    lineterm="",
                )
            )
    return "\n".join(result) + ("\n" if result else "")


# The shell cannot write to a host mount. Keep its output separate from the
# snapshot and treat even the resulting ZIP as untrusted input on the host.
_GUEST = r"""
import json, os, shutil, stat, subprocess, sys, zipfile
from pathlib import Path
work = Path('/work')
predictions_only = os.environ.get("ARR_PREDICTIONS_ONLY") == "1"
def fail(exc):
    raise exc
for folder, _, files in os.walk('/arr-source', onerror=fail):
    dest = work / Path(folder).relative_to('/arr-source')
    dest.mkdir(exist_ok=True)
    for name in files:
        src = Path(folder) / name
        if predictions_only and dest == work and name == 'predictions.npz':
            continue
        shutil.copyfile(src, dest / name)
        (dest / name).chmod(0o755 if src.stat().st_mode & 0o111 else 0o644)
device = "cpu"
if 'ARR_GPU_MB' in os.environ:
    device = subprocess.check_output(
        ['nvidia-smi','--query-gpu=name','--format=csv,noheader'], text=True, timeout=12,
    ).splitlines()[0]
Path('/tmp/arrsite').mkdir()
Path('/tmp/arrsite/sitecustomize.py').write_text('''
import os, atexit, sys, json
from pathlib import Path
_files = {}
_loaded = []
def _arr_exec(event, args):
    if event == "exec" and args and len(_files) < 1024:
        filename = getattr(args[0], "co_filename", "")
        if filename.endswith(".py"):
            filename = os.path.abspath(filename)
            if filename.startswith("/work/"):
                _files[filename[6:]] = None
sys.addaudithook(_arr_exec)
@atexit.register
def _arr_collect():
    peak = None
    if "ARR_GPU_MB" in os.environ and "torch" in sys.modules and torch.cuda.is_initialized():
        peak = torch.cuda.max_memory_allocated()
    Path(f"/tmp/arrsite/{os.getpid()}.json").write_text(json.dumps([peak, list(_files), max(_loaded, default=0)]))
if Path('/weights').is_dir():
    import torch
    _load = torch.nn.Module.load_state_dict
    def _track(model, state_dict, *args, **kwargs):
        result = _load(model, state_dict, *args, **kwargs)
        if len(state_dict) and not result.missing_keys and not result.unexpected_keys:
            _loaded.append(sum(p.numel() for p in model.parameters()))
        return result
    torch.nn.Module.load_state_dict = _track
if "ARR_GPU_MB" in os.environ:
    import torch
    if torch.cuda.is_available():
        mb = int(os.environ['ARR_GPU_MB'])
        torch.cuda.set_per_process_memory_fraction(min(1., mb * 2**20 / torch.cuda.get_device_properties(0).total_memory))
''')
os.environ['PYTHONPATH'] = '/tmp/arrsite:/work'
print("ARR_DEVICE", json.dumps(device), file=sys.stderr, flush=True)
status = subprocess.run(['/bin/bash','-c', sys.stdin.buffer.read().decode('utf8')],
                        stdin=subprocess.DEVNULL, stdout=sys.stderr).returncode
for path in Path('/tmp/arrsite').glob("*.json"):
    try:
        st = path.lstat()
        if stat.S_ISREG(st.st_mode) and st.st_size < 262144:
            peak, files, loaded = json.loads(path.read_text())
            if loaded:
                print("ARR_LOAD", loaded, file=sys.stderr)
            if isinstance(peak,int):
                print("ARR_CUDA_BYTES", peak, file=sys.stderr)
            for name in files:
                print("ARR_EXEC", json.dumps(name), file=sys.stderr)
    except (ValueError, OSError, TypeError):
        pass
if status:
    sys.exit(status if status >= 0 else 128 - status)
with zipfile.ZipFile(sys.stdout.buffer, 'w', strict_timestamps=False) as archive:
    if predictions_only:
        path = work / "predictions.npz"
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise ValueError("predictions.npz must be a regular file.")
        archive.write(path, path.name)
        sys.exit(0)
    for folder, dirs, files in os.walk(work, onerror=fail):
        if not dirs and not files and Path(folder) != work:
            archive.write(folder, Path(folder).relative_to(work))
        for name in files:
            path = Path(folder) / name
            st = path.lstat()
            if stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
                archive.write(path, path.relative_to(work))
"""


def _mount(name: str, path: Path) -> str:
    if not re.fullmatch(r"[A-Za-z][\w.-]*", name) or name in {
        "dev",
        "proc",
        "sys",
        "etc",
        "usr",
        "root",
        "bin",
        "tmp",
        "lib",
        "lib64",
        "work",
    }:
        raise ValueError("只读挂载需指定独立目录名。")
    path = Path(path)
    if _is_link(path) or _hidden(path.name) or not (path.is_dir() or path.is_file()):
        raise ValueError("只读输入不能是链接、私有文件或特殊文件。")
    path = path.resolve(strict=True)
    if "," in str(path) or path == path.parent:
        raise ValueError("无法挂载该输入路径。")
    if path.is_dir():
        for _ in _files(path, strict=True):
            pass
    return f"type=bind,source={path},target=/{name},readonly,bind-recursive=disabled"


def _copy_stream(stream, archive, proc):
    with archive.open("wb") as out:
        while block := stream.read(256 * 1024):
            out.write(block)
            if out.tell() > MAX_BYTES + 32 * 1024**2:
                proc.kill()
                raise ValueError("工作副本超过容量，需减小本次实验的输出。")


def _tail(stream):
    tail = bytearray()
    loaded = 0
    device, peaks, files = None, [], {}
    while line := stream.readline(32768):
        if line.startswith(b"ARR_DEVICE ") and device is None:
            device = json.loads(line[11:])
            continue
        emitted = re.search(rb'ARR_EXEC ("[^"]{1,2048}\.py")\s*$', line)
        if emitted and len(files) < 1024:
            try:
                name = json.loads(emitted[1])
                if not any(map(_hidden, relative_parts(name))):
                    files[name] = None
                line = line[: emitted.start()]
            except ValueError:
                pass
        state = re.search(rb"ARR_LOAD (\d{1,14})\s*$", line)
        if state:
            loaded = max(loaded, int(state[1]))
            line = line[:state.start()]
        size = re.search(rb"ARR_CUDA_BYTES (\d{1,14})\s*$", line)
        if size:
            peaks.append(round(int(size[1]) / 1024**2, 4))
            line = line[: size.start()]
        tail.extend(line)
        del tail[: -128 * 1024]
    return {
        "output": tail.decode("utf-8", errors="replace"),
        "device": device,
        "executed_files": list(files),
        "peak_mb": max(peaks, default=None),
        "cuda_peaks_mb": peaks,
        "checkpoint_loaded": loaded > 0,
        "loaded_parameters": loaded,
    }


def study_root(root):
    """Locate the owner of work/, a frozen tree, or a temporary pilot tree."""
    for parent in root.parents[:3]:
        if (parent / "original").is_dir() and (parent / "private").is_dir():
            return parent
    return None


def run(
    root: Path,
    command: str,
    resources: dict,
    *,
    readonly: dict[str, Path] | None = None,
    prediction_file: Path | None = None,
) -> dict:
    root = _root(root)
    start = time.monotonic()
    if not command.strip() or "\0" in command:
        raise ValueError("请输入有效的容器命令。")
    if hasattr(resources, "model_dump"):
        resources = resources.model_dump()
    image = resources.get("image", sandbox.TORCH_IMAGE)
    if image not in (sandbox.TORCH_IMAGE, PROJECT_IMAGE):
        raise ValueError("请选择已安装的本机 PyTorch 工程镜像。")
    r = sandbox.limits(
        {
            **{k: v for k, v in resources.items() if k not in ("epochs", "image","registered")},
            "torch": True,
        }
    )
    if r["location"] != "local":
        raise sandbox.SandboxError("工程执行仅支持本机 Docker。")
    inputs = dict(readonly or {})
    # Work, registered trees and temporary pilots are at different depths. Only
    # mount the study's own immutable model snapshot, never its private splits.
    parent = study_root(root)
    if parent and (parent / "weights").is_dir():
        # A registered fold checkpoint replaces, never augments, the full-fit model.
        inputs.setdefault("weights", parent / "weights")
    if "arr-source" in inputs:
        raise ValueError("工程挂载名称冲突。")
    mounts = [_mount(k, v) for k, v in {"arr-source": root, **inputs}.items()]
    name = "autorerep-work-" + uuid4().hex
    with TemporaryDirectory(dir=root.parent) as folder:
        tmp = Path(folder)
        archive = tmp / "result.zip"
        docker = ["docker", "--host", sandbox.local_endpoint(), "--config", str(tmp)]
        args = [
            *docker,
            "run",
            "--rm",
            "--name",
            name,
            "-i",
            "--pull=never",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=65534:65534",
            "--pids-limit=128",
            "--log-driver=none",
            f"--cpus={r['cpus']}",
            f"--memory={r['memory_mb']}m",
            f"--memory-swap={r['memory_mb']}m",
            "--tmpfs=/tmp:rw,nosuid,nodev,size=512m",
            "--shm-size=256m",
            "--workdir=/work",
            f"--tmpfs=/work:rw,nosuid,nodev,mode=1777,size={min(2048, r['memory_mb'])}m",
            "--env=PYTHONDONTWRITEBYTECODE=1",
            "--env=PYTHONUNBUFFERED=1",
            "--env=PYTHONPATH=/work",
            *(["--env=OPENBLAS_NUM_THREADS=1", "--env=MKL_NUM_THREADS=1",
               f"--env=OMP_NUM_THREADS={r['cpus']}"] if resources.get("registered") else []),
            *(["--env=ARR_PREDICTIONS_ONLY=1"] if prediction_file is not None else []),
            *(
                [
                    "--gpus=device=0",
                    "--env=CUDA_VISIBLE_DEVICES=0",
                    f"--env=ARR_GPU_MB={r['gpu_memory_mb']}",
                ]
                if r["gpu"]
                else []
            ),
            *("--mount=" + m for m in mounts),
            "--entrypoint=python",
            image,
            "-IB",
            "-c",
            _GUEST,
        ]
        with (
            sp.Popen(
                args,
                stdin=sp.PIPE,
                stdout=sp.PIPE,
                stderr=sp.PIPE,
                creationflags=sandbox.HIDDEN,
            ) as proc,
            ThreadPoolExecutor(2) as pool,
        ):
            capture = pool.submit(_copy_stream, proc.stdout, archive, proc)
            logs = pool.submit(_tail, proc.stderr)
            try:
                with proc.stdin:
                    proc.stdin.write(command.encode("utf-8"))
                code = proc.wait(timeout=r["timeout"])
                capture.result()
            except (sp.TimeoutExpired, ValueError, OSError) as exc:
                proc.kill()
                sp.run(
                    [*docker, "rm", "-f", name],
                    check=False,
                    capture_output=True,
                    timeout=10,
                    creationflags=sandbox.HIDDEN,
                )
                if not isinstance(exc, sp.TimeoutExpired):
                    raise
                result = logs.result()
                result["output"] += "\n实验超时，保留执行前工作副本。"
                return dict(returncode=124, **result, seconds=time.monotonic() - start)
            result = logs.result()
        if code:
            return dict(returncode=code, **result, seconds=time.monotonic() - start)
        if prediction_file is not None:
            if parent and (parent / "baseline.json").is_file():
                reference = json.loads((parent / "baseline.json").read_text(encoding="utf8"))
                if result["loaded_parameters"] < reference["parameters"]:
                    raise ValueError("No full pretrained state load was observed. Load the original model inside this command and run it on the query.")
            # Formal scoring never syncs edits, training caches or logs back into the frozen tree.
            with ZipFile(archive) as packet:
                if packet.namelist() != ["predictions.npz"] or packet.infolist()[0].file_size > MAX_BYTES:
                    raise ValueError("请仅提交 2 GiB 内的 predictions.npz。")
                with packet.open("predictions.npz") as src, prediction_file.open("xb") as dest:
                    shutil.copyfileobj(src, dest, 256 * 1024)
            return dict(returncode=0, **result, seconds=time.monotonic() - start)
        updated = tmp / "next"
        updated.mkdir()
        try:
            _unpack(archive, updated, strip=False)
        except (BadZipFile, FileExistsError, ValueError, RuntimeError) as exc:
            result["output"] += f"\n未同步工作副本：{exc}"
            return dict(returncode=code or 1, **result, seconds=time.monotonic() - start)
        rename(root, tmp / "prev")
        try:
            rename(updated, root)
        except OSError:
            rename(tmp / "prev", root)
            raise
    return dict(returncode=code, **result, seconds=time.monotonic() - start)
