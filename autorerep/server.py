"""Compose local workbench routes, settings and knowledge services."""

import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__, run_api
from .advisor import check_model, list_models
from .companions import catalog
from .experiments import kmnist_available
from .llm import ProtocolName, ProviderName
from .local import ROOT, Workspace
from .run_api import Title
from .run_views import autonomous, display, load_run, summary
from .studio import studio_router
from .supervisor import Supervisor, library

__all__ = [
    "Settings",
    "Supervisor",
    "Title",
    "autonomous",
    "create_app",
    "display",
    "library",
    "load_run",
    "summary",
]


class SavedModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    provider: ProviderName
    protocol: ProtocolName
    base_url: str = Field(default="", max_length=300)
    no_auth: bool = False
    model: str = Field(pattern=r"^[a-zA-Z0-9._:/@+-]{1,140}$")
    label: str | None = Field(default=None, max_length=80)

    @field_validator("base_url")
    @classmethod
    def valid_saved_base_url(cls, value: str) -> str:
        if not value:
            return ""
        parts = urlsplit(value)
        if (
            parts.scheme not in ("http", "https")
            or not parts.netloc
            or parts.username
            or parts.password
        ):
            raise ValueError("base_url must be a valid http(s) URL without embedded credentials")
        return value.rstrip("/")


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    kb_path: str | None = None
    mode: Literal["auto", "offline", "model"] | None = None
    provider: ProviderName | None = None
    protocol: ProtocolName | None = None
    base_url: str | None = Field(default=None, max_length=300)
    no_auth: bool | None = None
    api_key: str | None = Field(default=None, repr=False)
    model: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9._:/@+-]{1,140}$")
    saved_models: list[SavedModel] | None = Field(default=None, max_length=30)

    @field_validator("base_url")
    @classmethod
    def valid_base_url(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return value
        parts = urlsplit(value)
        if (
            parts.scheme not in ("http", "https")
            or not parts.netloc
            or parts.username
            or parts.password
        ):
            raise ValueError("base_url must be a valid http(s) URL without embedded credentials")
        return value.rstrip("/")


def create_app(workspace=None):
    ws = workspace or Workspace()
    jobs = Supervisor(ws)

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            jobs.shutdown()

    app = FastAPI(title="AutoReRep", version=__version__, lifespan=lifespan)
    from . import intake
    from .openlab import gallery, project

    app.include_router(gallery.router(ws, load_run))
    app.include_router(studio_router(ws, jobs.lock))
    app.include_router(intake.router(ws, jobs))
    app.include_router(project.routes(ws))
    from .openlab.reporoutes import router as repository_router

    app.include_router(repository_router(ws, jobs))
    from .openlab.continuity import router as research_router

    app.include_router(research_router(ws, jobs, load_run))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.middleware("http")
    async def same_origin(request, call_next):
        origin = request.headers.get("origin")
        if (
            origin
            and request.method not in ("GET", "HEAD")
            and urlsplit(origin).netloc != request.headers.get("host")
        ):
            return JSONResponse({"detail": "仅接受本地工作台的请求。"}, 403)
        return await call_next(request)

    @app.get("/api/runs/{rid}/research-samples/{index}.png")
    def research_sample(rid: str, index: int):
        from fastapi.responses import Response

        from .openlab.registered import render_sample

        try:
            image = render_sample(ws.folder(rid), ws.load(rid), index)
        except (FileNotFoundError, IndexError):
            raise HTTPException(404, "Sample unavailable") from None
        return Response(
            image,
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=600"},
        )

    # A recording session may opt in to a curated, read-only local collection.
    # Never mount the workspace, model responses or raw experiment directories.
    exhibition = os.environ.get("AUTOREREP_EXHIBITION")
    collection = Path(exhibition).resolve() if exhibition else None
    if collection and (collection / "index.json").is_file():

        @app.get("/api/exhibition/{asset}")
        def exhibit(asset: str):
            if asset != "index.json" and not re.fullmatch(r"[a-z0-9_-]+\.png", asset):
                raise HTTPException(404)
            path = (collection / asset).resolve()
            if path.parent != collection or not path.is_file():
                raise HTTPException(404)
            manifest = (collection / "index.json").resolve()
            if manifest.parent != collection:
                raise HTTPException(404)
            try:
                entries = json.loads(manifest.read_text(encoding="utf8"))
                images = {s["file"] for item in entries for s in item["samples"]}
            except (OSError, ValueError, TypeError, KeyError) as exc:
                raise HTTPException(422, "Invalid local exhibition") from exc
            if asset == "index.json":
                return JSONResponse(entries, headers={"Cache-Control": "no-store"})
            if asset not in images:
                raise HTTPException(404)
            return FileResponse(path, headers={"Cache-Control": "no-store"})

        app.state.exhibition = True
    _register_settings(app, ws, jobs)
    _register_knowledge(app, ws, jobs)
    app.include_router(run_api.router(ws, jobs))

    dist = Path(__file__).with_name("_web")
    if not (dist / "index.html").is_file():
        dist = ROOT / "web" / "dist"
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True))
    else:

        @app.get("/")
        def build_notice():
            return {"message": "请在 web 目录执行 npm ci 和 npm run build，然后重启 AutoReRep。"}

    return app


def _register_settings(app, ws, jobs):
    @app.get("/api/status")
    def status():
        return dict(
            model=ws.config["model"],
            provider=ws.config.get("provider"),
            protocol=ws.config.get("protocol"),
            connected=bool(ws.key),
            kb=jobs.kb.stats(),
            version=__version__,
            exhibition=getattr(app.state, "exhibition", False),
            notice=jobs.notice,
            datasets=[
                dict(id="digits", title="手写数字", available=True, description="1,797 张 8×8 图像 · 10 类"),
                dict(
                    id="kmnist",
                    title="KMNIST",
                    available=kmnist_available(),
                    description="训练集抽取 8,192 张 28×28 假名图像 · 10 类",
                ),
                dict(
                    id="npz",
                    title="导入 NPZ",
                    available=True,
                    description="输入 X 或表征 Z，标签 y，可附 W 和 b",
                ),
            ],
        )

    @app.get("/api/openlab")
    def openlab():
        from .openlab.measure import DATASETS
        from .openlab.sandbox import status

        return {
            **status(),
            "connected": bool(ws.key),
            "datasets": DATASETS,
            "units": jobs.kb.stats()["units"],
        }

    @app.get("/api/settings")
    def settings():
        return ws.describe()

    @app.post("/api/settings/models")
    def models(data: Settings):
        same_provider = data.provider is None or data.provider == ws.config.get("provider")
        model = (
            data.model
            if data.model is not None
            else (ws.config["model"] if same_provider else "")
        )
        ep = ws.endpoint(
            model,
            provider=data.provider,
            protocol=data.protocol,
            base_url=data.base_url,
            no_auth=data.no_auth,
        )
        key = data.api_key or ws.key_for_endpoint(ep)
        return list_models(
            key,
            provider=ep.provider,
            protocol=ep.protocol,
            base_url=ep.base_url,
            model=ep.model,
            no_auth=ep.no_auth,
        )

    @app.post("/api/settings/check")
    def check(data: Settings):
        same_provider = data.provider is None or data.provider == ws.config.get("provider")
        model = (
            data.model
            if data.model is not None
            else (ws.config["model"] if same_provider else "")
        )
        ep = ws.endpoint(
            model,
            provider=data.provider,
            protocol=data.protocol,
            base_url=data.base_url,
            no_auth=data.no_auth,
        )
        key = data.api_key or ws.key_for_endpoint(ep)
        return check_model(
            key,
            ep.model,
            provider=ep.provider,
            protocol=ep.protocol,
            base_url=ep.base_url,
            no_auth=ep.no_auth,
        )

    @app.put("/api/settings")
    def update(data: Settings):
        changes = data.model_dump(exclude_none=True)
        with jobs.lock:
            kb = None
            if "kb_path" in changes:
                try:
                    kb = library(changes["kb_path"])
                except (OSError, ValueError, KeyError, TypeError):
                    raise HTTPException(422, "无法读取该目录下的 catalog 和研究卡片。") from None
            try:
                ws.update(changes)
            except OSError:
                raise HTTPException(503, "无法保存工作台设置，已保留原配置。") from None
            if kb is not None:
                jobs.kb, jobs.notice = kb, None
                jobs._alternate = None
        return ws.describe()


def _register_knowledge(app, ws, jobs):
    @app.get("/api/knowledge")
    def knowledge():
        return catalog(jobs.kb)

    @app.post("/api/knowledge/reindex")
    def reindex():
        # Swap only after successfully reading the whole catalog. Active jobs keep their own index.
        path = ws.config["kb_path"]
        try:
            updated = library(path)
            network = catalog(updated)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(422, "目录或卡片无法解析，仍保留当前知识索引。") from exc
        with jobs.lock:
            if path != ws.config["kb_path"]:
                raise HTTPException(409, "知识库目录已更换，请刷新。")
            jobs.kb, jobs.notice = updated, None
            jobs._alternate = None
        return network

    @app.get("/api/knowledge/match")
    def match(q: str):
        return jobs.kb.recommend(q, 5)

    @app.get("/api/knowledge/search")
    def search(
        q: str = "",
        kind: Literal["paper", "unit", "method"] | None = None,
        limit: int = Query(2500, ge=1, le=5000),
    ):
        return jobs.kb.search(q, kind, limit)

    @app.get("/api/knowledge/{key}")
    def detail(key: str, historical: bool = False):
        item = jobs.kb.detail(key)
        if (
            item is None and historical and ws.library_profile() == "paper"
            and key.startswith(("U-", "P-"))
        ):
            try:
                archived = jobs.reference_index("extended").detail(key)
            except (OSError, ValueError, KeyError, TypeError):
                archived = None
            if archived and archived["metadata"].get("collection") == "frontiers26":
                return {**archived, "historical": True}
        if item is None:
            raise HTTPException(404, "未找到该知识条目。")
        return item
