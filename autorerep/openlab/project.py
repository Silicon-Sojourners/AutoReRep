"""Resource requests and inspectable per-study project trees. Never mount a project in a guest."""

from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..local import save_json
from ..report import artifacts
from . import sandbox


class Resources(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    location: Literal["local", "ssh"] = "local"
    host: str = Field(default="", max_length=120)
    cpus: int = Field(default=2, ge=1, le=64)
    memory_mb: int = Field(default=2048, ge=512, le=262144)
    gpu: bool = False
    gpu_memory_mb: int = Field(default=2048, ge=512, le=262144)
    timeout: int = Field(default=90, ge=15, le=1800)
    torch: bool = False
    epochs: int | None = Field(default=None, ge=1, le=500)

    @model_validator(mode="after")
    def consistent(self):
        if self.location == "local":
            self.host = ""
        elif not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}", self.host):
            raise ValueError("请填写本机 SSH 配置中的主机别名，不要填写密码、路径或命令。")
        if self.gpu:
            self.torch = True
        if self.torch and self.memory_mb < 1536:
            raise ValueError("神经训练至少分配 1536 MiB 主机内存。")
        return self


def runtime_options(resources):
    return {k: v for k, v in resources.items() if k != "epochs"}


def inspect_runtime(resources):
    return sandbox.status(runtime_options(resources))


def prepare(root, r):
    for d in ("projects", "environment", "training", "private"):
        (root / d).mkdir(parents=True, exist_ok=True)
    save_json(
        root / "brief.json",
        dict(brief=r["brief"], materials=r["materials"], resources=r["resources"], question=r["question"]),
    )
    sandbox.write_scripts(root / "environment", runtime_options(r["resources"]))


def archive_source(root, t, name, code):
    (root / name).write_text(code, encoding="utf8")
    if (root / "projects").is_dir():
        folder = root / "projects" / t["id"]
        folder.mkdir(exist_ok=True)
        save_json(folder / "design.json", t["plan"])
        (folder / name).write_text(code, encoding="utf8")


def inside(path, root):
    try:
        return (
            path.resolve().is_relative_to(root.resolve())
            and not path.is_symlink()
            and not getattr(path, "is_junction", lambda: False)()
        )
    except (OSError, RuntimeError):
        return False


def listing(root, r):
    files = []
    folders = []
    allowed = artifacts(r) | {"brief.json", "roles.json", "task-v1.json", "target.started.json"}

    def record(path):
        stat = path.stat()
        files.append(
            dict(
                path=path.relative_to(root).as_posix(),
                size=stat.st_size,
                modified=datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            )
        )

    for key in sorted(allowed):
        file = root / key
        if file.is_file() and inside(file, root):
            record(file)
    stack = [root / x for x in ("projects", "environment", "training")]
    while stack:
        folder = stack.pop()
        if not folder.is_dir() or not inside(folder, root):
            continue
        folders.append(folder.relative_to(root).as_posix())
        for file in sorted(folder.iterdir()):
            if not inside(file, folder) or file.name.startswith("."):
                continue
            if file.is_dir():
                stack.append(file)
            elif file.is_file() and file.suffix.lower() in {
                ".py",
                ".txt",
                ".md",
                ".sh",
                ".ps1",
                ".json",
                ".npz",
                ".csv",
                ".yml",
                ".yaml",
                ".toml",
            }:
                record(file)
    return dict(
        root=str(root),
        resources=r.get("resources")
        or dict(cpus=2, memory_mb=1536, timeout=45, gpu=False, torch=False, location="local"),
        detail=r["lab"]["runtime"],
        folders=sorted(folders),
        files=files,
        training=r["lab"].get("training", {}),
    )


class Folder(BaseModel):
    path: str = Field(min_length=1, max_length=180)


def routes(ws):
    api = APIRouter(prefix="/api")

    def study(rid):
        try:
            r = ws.load(rid)
        except FileNotFoundError:
            raise HTTPException(404, "未找到研究。") from None
        if r.get("engine") != "openlab":
            raise HTTPException(404, "该任务使用表征压缩工作台。")
        return ws.folder(rid), r

    @api.get("/resources")
    def resources():
        return sandbox.capabilities()

    @api.post("/resources/check")
    def test(spec: Resources):
        try:
            return inspect_runtime(spec.model_dump())
        except (ValueError, sandbox.SandboxError) as e:
            return dict(available=False, detail=str(e))

    @api.get("/runs/{rid}/sandbox")
    def tree(rid: str):
        return listing(*study(rid))

    @api.get("/runs/{rid}/sandbox/files/{path:path}")
    def download(rid: str, path: str):
        root, r = study(rid)
        if not any(x["path"] == path for x in listing(root, r)["files"]):
            raise HTTPException(404, "文件未在沙箱清单中。")
        return FileResponse(root / path, filename=Path(path).name, media_type="application/octet-stream")

    @api.post("/runs/{rid}/sandbox/folders")
    def create(rid: str, spec: Folder):
        root, r = study(rid)
        parts = spec.path.strip("/").split("/")
        if (
            parts[0] != "projects"
            or len(parts) < 2
            or len(parts) > 10
            or re.fullmatch(r"(?:E[0-9]+|T1)", parts[1], re.I)
        ):
            raise HTTPException(422, "请在 projects 下创建个人目录，实验编号供系统使用。")
        path = root
        for name in parts:
            if (
                not re.fullmatch(r"[\w-][\w .-]{0,55}", name)
                or name.endswith((" ", "."))
                or Path(name).is_reserved()
            ):
                raise HTTPException(422, "请使用普通目录名。")
            parent, path = path, path / name
            if not inside(path, parent) or (path.exists() and not path.is_dir()):
                raise HTTPException(422, "目录不可用。")
            path.mkdir(exist_ok=True)
        return listing(root, r)

    return api
