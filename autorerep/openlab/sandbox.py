"""One isolated Linux container per experiment. Only explicit numeric I/O crosses the boundary."""

import json
import re
import subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

IMAGE = "autorerep-openlab:5.4"
GUEST = Path(__file__).with_name("_guest.py")
MAX_INPUT = 128 * 1024**2
MAX_OUTPUT = 32 * 1024**2
MAX_PROJECT_OUTPUT = 256 * 1024**2
MAX_HEADER = 128 * 1024
HIDDEN = getattr(sp, "CREATE_NO_WINDOW", 0)
SETUP = "请启动本机 Docker Linux 引擎，并在项目目录运行 python -m tools.setup_openlab。"


class SandboxError(RuntimeError):
    """Reason to revise the experiment or restore the isolated runtime."""


def local_endpoint():
    try:
        endpoint = sp.check_output(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
            text=True,
            stderr=sp.DEVNULL,
            creationflags=HIDDEN,
            timeout=5,
        ).strip()
    except (OSError, sp.SubprocessError):
        raise SandboxError(SETUP) from None
    if not endpoint.startswith(("npipe:////./pipe/", "unix:///")):
        raise SandboxError("只支持本机 Docker Unix 套接字或 Windows 命名管道。")
    return endpoint


TORCH_IMAGE = "autorerep-openlab:5.5-torch"
DEFAULTS = dict(
    location="local",
    host="",
    cpus=2,
    memory_mb=1536,
    gpu=False,
    gpu_memory_mb=2048,
    timeout=45,
    torch=False,
)
TORCH_SETUP = "请在数值镜像安装后运行 python -m tools.setup_torch。"
REMOTE_SETUP = "请检查 SSH 别名、已信任的主机密钥和远端 Docker 权限，并在远端准备同版本镜像。"


def limits(resources=None):
    if hasattr(resources, "model_dump"):
        resources = resources.model_dump()
    r = {**DEFAULTS, **(resources or {})}
    if set(r) != set(DEFAULTS) or r["location"] not in ("local", "ssh"):
        raise SandboxError("实验环境参数无效。")
    if type(r["gpu"]) is not bool or type(r["torch"]) is not bool:
        raise SandboxError("GPU 与 PyTorch 设置必须为布尔值。")
    r["torch"] = r["torch"] or r["gpu"]
    for key, low, high in [
        ("cpus", 1, 64),
        ("memory_mb", 1536 if r["torch"] else 512, 262144),
        ("timeout", 15, 1800),
    ]:
        if type(r[key]) is not int or not low <= r[key] <= high:
            raise SandboxError(f"{key} 应在 {low} 到 {high} 之间。")
    if r["gpu"] and (type(r["gpu_memory_mb"]) is not int or r["gpu_memory_mb"] < 512):
        raise SandboxError("显存分配上限至少为 512 MiB。")
    if r["location"] == "ssh":
        if not isinstance(r["host"], str) or not re.fullmatch(
            "[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", r["host"]
        ):
            raise SandboxError("请输入已在 SSH config 中设置的主机别名，不要填写地址、账号或密码。")
    else:
        r["host"] = ""
    return r


def _endpoint(r):
    if r["location"] == "local":
        return local_endpoint()
    alias = r["host"]
    try:
        lines = (Path.home() / ".ssh" / "config").read_text(encoding="utf-8-sig").splitlines()
    except (UnicodeError, OSError):
        raise SandboxError(REMOTE_SETUP) from None
    for line in lines:
        tokens = line.partition("#")[0].replace("=", " ", 1).split()
        if (
            tokens
            and tokens[0].lower() == "host"
            and alias.lower() in [t.strip('"').lower() for t in tokens[1:]]
        ):
            return "ssh://" + alias
    raise SandboxError("远程运行只允许 ~/.ssh/config 中明确列出的 Host 别名。")


def _docker(docker, *args, timeout=10):
    probe = sp.run(
        [*docker, *args], stdin=sp.DEVNULL, capture_output=True, timeout=timeout, creationflags=HIDDEN
    )
    return probe.stdout.decode("utf8", "replace").strip() if not probe.returncode else ""


def _has(docker, name):
    return _docker(docker, "image", "inspect", name, "--format", "{{.Os}}") == "linux"


def _gpus(docker, image):
    # Query devices visible to this engine, which can be on a different host.
    out = _docker(
        docker,
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--gpus=all",
        "--entrypoint=nvidia-smi",
        image,
        "--query-gpu=name,memory.total",
        "--format=csv,noheader,nounits",
        timeout=18,
    )
    devices = []
    for row in out.splitlines():
        name, sep, mb = row.rpartition(",")
        if sep and mb.strip().isdigit():
            devices.append(dict(name=name.strip(), memory_mb=int(mb)))
    return devices


def capabilities(resources=None, *, include_gpu=True):
    """Inspect Docker limits without exposing ssh configuration, logs, or data."""
    info = dict(available=False, cpus=0, memory_mb=0, gpus=[], torch=False, detail=SETUP)
    try:
        r = limits(resources)
        if r["location"] == "ssh":
            info.update(detail=REMOTE_SETUP)
        endpoint = _endpoint(r)
        with TemporaryDirectory() as empty:
            docker = ["docker", "--host", endpoint, "--config", empty]
            capacity = _docker(docker, "info", "--format", "{{.OSType}} {{.NCPU}} {{.MemTotal}}").split()
            if len(capacity) != 3 or capacity[0] != "linux":
                return info
            info.update(cpus=int(capacity[1]), memory_mb=int(capacity[2]) // 1024**2)
            numeric = _has(docker, IMAGE)
            neural = _has(docker, TORCH_IMAGE)
            if not (numeric or neural):
                return info
            info.update(
                available=True,
                torch=neural,
                numeric=numeric,
                detail="Docker Linux · " + ("SSH" if r["location"] == "ssh" else "本机"),
            )
            try:
                if include_gpu:
                    info["gpus"] = _gpus(docker, IMAGE if numeric else TORCH_IMAGE)
            except sp.TimeoutExpired:
                info["detail"] += " · GPU 检查超时"
    except SandboxError as exc:
        info.update(detail=str(exc))
    except (OSError, sp.SubprocessError, ValueError):
        pass
    return info


def status(resources=None):
    try:
        r = limits(resources)
        image = TORCH_IMAGE if r["torch"] else IMAGE
        label = "SSH" if r["location"] == "ssh" else "本机"
        fix = REMOTE_SETUP if label == "SSH" else TORCH_SETUP if r["torch"] else SETUP
        if resources is None:
            # Preserve the low-latency check for existing numerical sessions.
            if not _has(["docker", "--host", local_endpoint()], IMAGE):
                raise SandboxError(SETUP)
        else:
            caps = capabilities(r, include_gpu=r["gpu"])
            if not caps["available"]:
                raise SandboxError(caps["detail"])
            if not caps["torch" if r["torch"] else "numeric"]:
                raise SandboxError(fix)
            if r["cpus"] > caps["cpus"] or r["memory_mb"] > caps["memory_mb"]:
                raise SandboxError(
                    f"超出 Docker 资源。可用 {caps['cpus']} CPU、{caps['memory_mb']} MiB 内存。"
                )
            if r["gpu"]:
                if not caps["gpus"]:
                    raise SandboxError("Docker 没有可访问的 NVIDIA GPU。")
                if r["gpu_memory_mb"] > caps["gpus"][0]["memory_mb"]:
                    raise SandboxError("申请的显存超过首张 GPU 容量。")
        detail = f"{label} Docker Linux · Python 3.12 · {r['cpus']} CPU · {r['memory_mb'] / 1024:g} GiB"
        if r["torch"]:
            detail += " · PyTorch"
        if r["gpu"]:
            detail += f" · {caps['gpus'][0]['name']} · 分配器上限 {r['gpu_memory_mb']} MiB"
        return dict(available=True, image=image, detail=detail + " · 容器断网")
    except (SandboxError, OSError, sp.SubprocessError) as exc:
        return dict(available=False, detail=str(exc) if isinstance(exc, SandboxError) else SETUP)


def write_scripts(root, resources):
    """Local helpers only. No credentials, data, host mounts, or untrusted code."""
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    r = limits(resources)
    image = TORCH_IMAGE if r["torch"] else IMAGE
    host = r["host"]
    # Avoid accidental remote access if a user's active Docker context changes later.
    if host:
        docker = f"docker --host ssh://{host}"
    else:
        endpoint = local_endpoint()
        if not re.fullmatch(r"[a-z]+:[/A-Za-z0-9._ -]+", endpoint):
            raise SandboxError("本机 Docker 路径无法写入检查脚本。")
        docker = f"docker --host '{endpoint}'"
    checks = [
        docker + " info --format '{{.OSType}} {{.NCPU}} {{.MemTotal}}'",
        docker + " image inspect " + image + " --format '{{.Os}} {{.Architecture}}'",
    ]
    if r["gpu"]:
        checks.append(
            f"{docker} run --rm --pull=never --network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges --gpus=device=0 --entrypoint=nvidia-smi {image} --query-gpu=name,memory.total --format=csv"
        )
    if host:
        checks.insert(0, f"ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -T {host} docker version")
    scripts = {
        "check.ps1": "$ErrorActionPreference='Stop'\n"
        + "".join(cmd + "\nif ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n" for cmd in checks),
        "check.sh": "#!/bin/sh\nset -eu\n" + "\n".join(checks) + "\n",
        "resources.json": json.dumps(dict(**r, image=image), indent=2) + "\n",
    }
    for name, body in scripts.items():
        path = root / name
        if path.is_symlink() or path.resolve().parent != root.resolve():
            raise SandboxError("环境脚本不能指向目录外。")
        path.write_text(body, encoding="utf8", newline="\n")
    return list(scripts)


def _request(source, arrays, seed):
    if not isinstance(source, str) or not source.strip() or len(source.encode()) > 512 * 1024:
        raise SandboxError("请提供有效的 Python 源码，最大 512 KiB。")
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    if len(arrays) > 64 or sum(a.nbytes for a in arrays.values()) > MAX_INPUT:
        raise SandboxError("实验输入最多 64 个数组，总计 128 MiB。")
    for key, a in arrays.items():
        if not isinstance(key, str) or not key.isidentifier() or len(key) > 80:
            raise SandboxError("数组名需为长度不超过 80 的标识符。")
        if a.dtype.kind not in "buif" or a.itemsize > 8 or not np.isfinite(a).all():
            raise SandboxError(f"{key} 只接受有限实数、整数或布尔值。")
    packet = BytesIO()
    packet.write(json.dumps({"code": source, "seed": int(seed)}).encode() + b"\n")
    np.savez(packet, **arrays)
    return packet.getvalue()


def _response(packet, *, project_state=False):
    # Never deserialize an experiment-supplied Python object, archive or user-defined dtype.
    limit = MAX_PROJECT_OUTPUT if project_state else MAX_OUTPUT
    end = packet.find(b"\n", 0, MAX_HEADER + 1)
    if end < 0 or len(packet) - end - 1 > limit:
        raise SandboxError(f"缺少有效输出，或结果超过 {limit // 1024**2} MiB。")
    body = memoryview(packet)[end + 1 :]
    result, offset, regular = {}, 0, 0
    try:
        message = json.loads(packet[:end])
        if isinstance(message, dict) and isinstance(message.get("error"), str):
            raise SandboxError(" ".join(message["error"].split())[:500])
        fields = message["fields"]
        if not isinstance(fields, dict) or not 1 <= len(fields) <= 64:
            raise ValueError
        for key, (dtype, shape) in fields.items():
            if (
                not key.isidentifier()
                or len(key) > 80
                or not re.fullmatch(r"\|[biu]1|[<>][fiu][248]", dtype)
            ):
                raise ValueError
            if (
                not isinstance(shape, list)
                or len(shape) > 64
                or any(type(s) is not int or not 0 <= s <= limit for s in shape)
            ):
                raise ValueError
            size = prod(shape)
            if size * np.dtype(dtype).itemsize > len(body) - offset:
                raise ValueError
            a = np.frombuffer(body, dtype=dtype, count=size, offset=offset).reshape(shape)
            state = project_state and key == "state_bytes" and dtype == "|u1" and len(shape) == 1
            if not state:
                regular += a.nbytes
                if regular > MAX_OUTPUT:
                    raise SandboxError("除训练状态外的数值结果超过 32 MiB。")
            if a.dtype.kind == "f" and not np.isfinite(a).all():
                raise ValueError
            result[key] = a if state else a.copy()
            offset += a.nbytes
        if offset != len(body):
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        raise SandboxError("返回值格式错误。请返回仅含有限实数数组的字典。") from None
    return result


def _read_packet(stream, limit):
    # A tiny survey should not allocate the entire checkpoint allowance.
    buf = BytesIO()
    available = limit + MAX_HEADER + 1
    while available >= 0:
        chunk = stream.read(min(256 * 1024, available + 1))
        if not chunk:
            return buf.getvalue()
        available -= len(chunk)
        buf.write(chunk)
    raise SandboxError(f"实验输出超过 {limit // 1024**2} MiB。")


def _invoke(docker, payload, timeout, r):
    name = "autorerep-trial-" + uuid4().hex
    project_state = r.get("project_state", False)
    args = [
        *docker,
        "run",
        "--name",
        name,
        "--pull=never",
        "--rm",
        "-i",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        f"--cpus={r['cpus']}",
        f"--memory={r['memory_mb']}m",
        f"--memory-swap={r['memory_mb']}m",
        *(
            ["--gpus=device=0", "--env=CUDA_VISIBLE_DEVICES=0", f"--env=ARR_GPU_MB={r['gpu_memory_mb']}"]
            if r["gpu"]
            else []
        ),
        *(["--env=ARR_TORCH=1"] if r["torch"] else []),
        *(["--env=ARR_PROJECT_STATE=1"] if project_state else []),
        "--pids-limit=64",
        "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=128m",
        "--shm-size=32m",
        "--log-driver=none",
        "--entrypoint=python",
        TORCH_IMAGE if r["torch"] else IMAGE,
        "-IB",
        "-c",
        GUEST.read_text("utf8"),
    ]
    with sp.Popen(args, stdin=sp.PIPE, stdout=sp.PIPE, stderr=sp.DEVNULL, creationflags=HIDDEN) as proc:

        def send():
            try:
                with proc.stdin:
                    proc.stdin.write(payload)
            except BrokenPipeError:
                pass

        def receive():
            try:
                return _read_packet(proc.stdout, MAX_PROJECT_OUTPUT if project_state else MAX_OUTPUT)
            except SandboxError:
                proc.kill()
                raise

        with ThreadPoolExecutor(2) as pool:
            writer, reader = pool.submit(send), pool.submit(receive)
            try:
                code = proc.wait(timeout=timeout)
                packet = reader.result()
                if code == 137:
                    raise SandboxError(f"实验进程被终止，请检查是否超过 {r['memory_mb']} MiB 内存。")
                if code:
                    raise SandboxError(
                        (REMOTE_SETUP if r["location"] == "ssh" else TORCH_SETUP if r["torch"] else SETUP)
                        if code == 125
                        else f"实验进程退出码 {code}。"
                    )
                writer.result()
            except (sp.TimeoutExpired, SandboxError):
                if proc.poll() is None:
                    proc.kill()
                sp.run([*docker, "rm", "-f", name], capture_output=True, timeout=8, creationflags=HIDDEN)
                raise
    return _response(packet, project_state=project_state)


def execute(
    source: str,
    arrays: dict[str, np.ndarray],
    seed: int,
    *,
    resources=None,
    timeout=None,
    project_state=False,
) -> dict[str, np.ndarray]:
    """Transfer only this invocation's numeric inputs and source, never a workspace directory."""
    r = limits(resources)
    if project_state:
        if project_state is not True or r["location"] != "local" or not r["torch"]:
            raise SandboxError("仅本机 PyTorch 工程可返回扩展训练状态。")
        r["project_state"] = True
    timeout = min(timeout, r["timeout"]) if timeout is not None else r["timeout"]
    try:
        payload = _request(source, arrays, seed)
        # Empty client config prevents automatic forwarding of per-user Docker proxy variables.
        with TemporaryDirectory() as empty:
            return _invoke(["docker", "--host", _endpoint(r), "--config", empty], payload, timeout, r)
    except sp.TimeoutExpired:
        raise SandboxError(f"隔离实验执行超时（{timeout} 秒），请减少单次计算量。") from None
    except (OSError, sp.SubprocessError, ValueError, TypeError):
        raise SandboxError(
            "无法运行隔离实验。" + (REMOTE_SETUP if r["location"] == "ssh" else SETUP)
        ) from None
