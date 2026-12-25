"""Project workspace endpoints. The research queue is shared with the existing studio."""

import logging
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
from fastapi import APIRouter, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from ..advisor import ModelUnavailable
from ..local import read_json, read_project_journal, save_json, timestamp
from ..supervisor import alive
from . import repoaudit, repojudge, reposamples, source_protocol
from . import repoexec as fs
from .project_export import archive
from .project_inputs import copy_upload, existing_dataset
from .project_result import project_result
from .repo_views import benchmark_summary, public_text, scrub, visible
from .repoagent import (
    ProjectAgent,
    Start,
    create_study,
    run_dir,
    source_dir,
    source_info,
)


class Update(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=160)
    archived: bool | None = None


class Continue(BaseModel):
    message: str = Field(default="", max_length=8000)
    minutes: int = Field(default=15, ge=1, le=1440)


def diagnostic_record(base, study, did):
    """Report a measured program and aggregate effects, never the current working copy."""
    from .fit_diagnostics import impact

    q = (study.get("benchmark") or {}).get("inquiry") or {}
    if (
        study.get("retired")
        or not re.fullmatch(r"D[1-9][0-9]*", did)
        or not any(t["id"] == did for t in q.get("trials", []))
    ):
        raise HTTPException(404, "未找到实测候选。")
    folder = base / "fit_inquiry" / did
    try:
        source = scrub(fs.read(folder, "candidate.py"))
        with np.load(folder / "paired.npz", allow_pickle=False) as d:
            movement = impact(d["baseline"], d["candidate"])
    except (OSError, ValueError, KeyError, BadZipFile):
        raise HTTPException(404, "该候选的运行记录不完整。") from None
    item = {"id": did, "source": source, "impact": movement}
    if q.get("executable_math") and (folder / "operator.npz").is_file():
        from .derivation import gate_contrasts

        if masks := gate_contrasts(folder):
            item["conditional_masks"] = masks
    return item


def _legacy_journals(runs):
    for file in runs.glob("*/study.json"):
        try:
            state = read_project_journal(file)
        except (ValueError, OSError):
            logging.getLogger(__name__).warning(
                "Unreadable legacy project %s", file.parent.name
            )
            continue
        yield file, state


def router(ws, jobs):
    api = APIRouter(prefix="/api/projects")
    projects = ws.home / "projects"
    runs = ws.home / "project-runs"
    projects.mkdir(exist_ok=True)
    runs.mkdir(exist_ok=True)
    for file, state in _legacy_journals(runs):
        if (
            state["status"] in ("running", "queued")
            and "pid" in state
            and not alive(state["pid"])
        ):
            state.update(
                status="paused",
                summary="检测到执行中断。保留原工作树与最近工具记录，可继续。",
            )
            save_json(file, state)

    def read(rid):
        try:
            root = run_dir(ws, rid)
            current = root / "run.json"
            return read_project_journal(
                current if current.exists() else root / "study.json"
            )
        except (ValueError, FileNotFoundError):
            raise HTTPException(404, "未找到工程研究。") from None

    def queue(study):
        rid = study["id"]
        if rid in jobs.active:
            raise HTTPException(409, "研究仍在运行。")
        if not ws.key_for(study["model"]):
            raise HTTPException(422, "请先在设置中配置所选模型。")
        if study.get("lab", {}).get("kind") == "autonomous":
            study["max_minutes"] = study["minutes"]
            return visible(jobs.submit(study))
        return visible(jobs.submit(study, legacy_path=run_dir(ws, rid) / "study.json"))

    def describe(slug, meta=None):
        info = source_info(ws, slug, meta=meta)
        file = source_dir(ws, slug) / "source_protocol.json"
        if file.is_file():
            info["source_protocol"] = public_text(read_json(file))
        return info

    @api.get("")
    def catalog():
        sources = []
        for p in sorted(projects.glob("*/meta.json")):
            try:
                meta = read_json(p)
                if (
                    not isinstance(meta, dict)
                    or meta.get("retired")
                    or (p.parent / "cleared.json").exists()
                ):
                    continue
                sources.append(describe(p.parent.name, meta))
            except (ValueError, OSError, KeyError):
                continue
        keys = [
            "id",
            "project",
            "goal",
            "model",
            "status",
            "created_at",
            "updated_at",
            "summary",
        ]
        entries = []
        for _, study in _legacy_journals(runs):
            entries.append(
                {
                    **{
                        k: study.get(k)
                        for k in keys + ["archived", "title", "executive_summary"]
                    },
                    "retired": study.get("retired", False),
                    "project_result": project_result(study),
                }
            )
            if study.get("benchmark"):
                entries[-1]["benchmark"] = benchmark_summary(study)
        return {
            "projects": sources,
            "runs": public_text(
                sorted(entries, key=lambda s: s["updated_at"] or "", reverse=True)
            ),
        }

    @api.post("/import")
    def upload(
        source: UploadFile,
        title: str = Form(..., min_length=1, max_length=180),
        goal: str = Form("", max_length=6000),
        metric: str | None = Form(None),
        data_note: str = Form("", max_length=8000),
        data: UploadFile | None = None,
        paper: UploadFile | None = None,
        manifest: UploadFile | None = None,
        population: UploadFile | None = None,
    ):
        slug = uuid4().hex
        dest = source_dir(ws, slug)
        try:
            with TemporaryDirectory(dir=projects) as temp:
                root = Path(temp)
                copy_upload(source, root / "repo.zip")
                project = root / "project"
                fs.prepare(root / "repo.zip", project / "source")
                source_protocol.isolate_samples(project)
                if not fs.tree(project / "source"):
                    raise ValueError("没有可导入的工程文件。")
                info = {
                    "title": title.strip(),
                    "goal": goal.strip(),
                    "metric": (metric or "") if data else "",
                    "data_note": data_note,
                    "dataset": Path(data.filename or "data.npz").name if data else "",
                }
                inferred = False
                metadata = {}
                if data:
                    copy_upload(data, project / "data.npz")
                    inferred = repojudge.normalize_archive(
                        project / "data.npz", metadata=metadata
                    )
                from . import source_coverage

                source_coverage.attach(project, population)
                arrays = (
                    repojudge.validate(project / "data.npz", metric or "mse")
                    if data
                    else None
                )
                source_protocol.manifest(project, manifest, arrays)
                source_protocol.attach(project, paper)
                registration = source_protocol.discover(
                    project,
                    source_protocol.inputs(
                        project,
                        arrays,
                        info["metric"],
                        groups_inferred=inferred,
                        **metadata,
                    ),
                )
                registration["inputs"]["metric_explicit"] = bool(metric)
                if data and not metric:
                    info["metric"] = registration["constraints"].get("metric", "")
                save_json(project / "source_protocol.json", registration)
                with jobs.lock:
                    if data:
                        owner = existing_dataset(ws, arrays)
                        if owner:
                            info["dataset_owner"] = owner
                    save_json(project / "meta.json", public_text(info))
                    fs.rename(project, dest)
        except (ValueError, OSError, BadZipFile) as exc:
            raise HTTPException(422, scrub(str(exc))[:400]) from None
        return describe(slug)

    @api.post("/{slug}/protocol")
    def confirm(slug: str, item: source_protocol.Confirmation):
        with jobs.lock:
            try:
                path = source_dir(ws, slug) / "source_protocol.json"
                registration = source_protocol.confirm(read_json(path), item)
                from . import source_coverage

                if (path.parent / "data.npz").is_file():
                    info = read_json(path.parent / "meta.json")
                    metric = registration["constraints"].get("metric") or info["metric"]
                    if not metric:
                        raise ValueError("Supply the original metric.")
                    arrays = repojudge.validate(path.parent / "data.npz", metric)
                    source_coverage.check(path.parent, registration, arrays)
                    save_json(path.parent / "meta.json", {**info, "metric": metric})
                save_json(path, registration)
                return describe(slug)
            except FileNotFoundError:
                raise HTTPException(404, "Source protocol not found.") from None
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None

    @api.post("/{slug}/protocol/assist")
    def assist(slug: str):
        try:
            path = source_dir(ws, slug) / "source_protocol.json"
            protocol = read_json(path)
            revision = protocol["revision"]
            source_protocol.assist(ws, protocol)
            with jobs.lock:
                if read_json(path)["revision"] != revision:
                    raise HTTPException(
                        409, "The source protocol changed during review."
                    )
                save_json(path, protocol)
                return describe(slug)
        except FileNotFoundError:
            raise HTTPException(404, "Source protocol not found.") from None
        except ModelUnavailable as exc:
            raise HTTPException(503, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.post("/{slug}/start")
    def start(slug: str, req: Start):
        with jobs.lock:
            if not ws.key:
                raise HTTPException(422, "请先选择有可用密钥的模型。")
            if not req.goal.strip():
                raise HTTPException(422, "请输入研究目标。")
            try:
                project = source_dir(ws, slug)
                if read_json(project / "meta.json").get("registered"):
                    previous = [
                        r
                        for r in ws.journals()
                        if (
                            r.get("study_results")
                            or r.get("project", {}).get("panel_contract")
                        )
                        and r["project"]["id"] == slug
                    ]
                    if any(
                        r["status"] in ("running", "queued", "paused") for r in previous
                    ):
                        raise HTTPException(
                            409,
                            "This project already has an active study. Resume the existing study.",
                        )
                    options = {
                        "intent": "intervene",
                        "locale": req.locale,
                        "resources": {
                            "gpu_memory_mb": 3072,
                            "timeout": 300,
                            "cpus": req.cpus,
                            "memory_mb": req.memory_mb,
                            "gpu": req.gpu,
                        },
                    }
                    study = create_study(ws, slug, req, workbench=options)
                    if study["project"].get("panel_contract"):
                        return queue(study)
                    study["study_results"]["prior_evaluations"] = sum(
                        bool(
                            (r.get("study_results") or {}).get("final")
                            or r["project"].get("holdout_used")
                        )
                        for r in previous
                    )
                    if study["study_results"]["prior_evaluations"]:
                        study["study_results"]["reused_benchmark"] = True
                    return queue(study)
                if (project / "data.npz").exists():
                    if not (project / "source_protocol.json").is_file():
                        raise ValueError(
                            "Import the original source protocol before starting."
                        )
                    protocol = read_json(project / "source_protocol.json")
                    if protocol.get("inputs", {}).get(
                        "reference_interface"
                    ) and source_protocol.original_partitions(protocol):
                        raise ValueError(
                            "Start this pretrained evaluation through the research workbench."
                        )
                return queue(create_study(ws, slug, req))
            except FileNotFoundError:
                raise HTTPException(404, "项目文件不可用。") from None
            except (ValueError, OSError) as exc:
                raise HTTPException(422, scrub(str(exc))[:400]) from None

    @api.patch("/runs/{rid}")
    def patch(rid: str, change: Update):
        with jobs.lock:
            s = read(rid)
            if rid in jobs.active or s["status"] in ("running", "queued"):
                raise HTTPException(409, "Pause this study before editing.")
            if change.title is not None:
                if not change.title.strip():
                    raise HTTPException(422, "Title cannot be blank.")
                s["title"] = s["project"]["title"] = scrub(change.title.strip())
            if change.archived is not None:
                s["archived"] = change.archived
            if change.title is None and change.archived is None:
                raise HTTPException(422, "Supply title or archived.")
            if s.get("lab", {}).get("kind") == "autonomous":
                ws.save(s)
            else:
                save_json(run_dir(ws, rid) / "study.json", s)
            return visible(s)

    @api.get("/runs/{rid}")
    def get(rid: str):
        study = read(rid)
        repoaudit.describe(run_dir(ws, rid), study)
        return visible(study)

    @api.post("/runs/{rid}/verify-implementation")
    def verify(rid: str):
        """Add the same source check to an already scored study, without executing it."""
        from ..advisor import model_client
        from .implementation_review import review

        with jobs.lock:
            s = read(rid)
            result = s.get("study_results") or {}
            if s["status"] != "completed" or not result.get("review"):
                raise HTTPException(409, "A completed registered study is required.")
            if result.get("implementation_review"):
                return visible(s)
            if rid in jobs.active:
                raise HTTPException(409, "A review is already in progress.")
            key = ws.key_for(s["model"])
            if not key:
                raise HTTPException(422, "Model credentials are unavailable.")
            pause = Event()
            jobs.active[rid] = pause
        try:
            agent = ProjectAgent(
                ws, jobs.kb, s, pause, client=model_client(key, s["model"])
            )
            review(agent)
            ws.save(s)
            return visible(s)
        except (ModelUnavailable, ValueError) as exc:
            raise HTTPException(
                502, "No complete implementation review was returned."
            ) from exc
        finally:
            with jobs.lock:
                jobs.active.pop(rid, None)

    @api.post("/runs/{rid}/pause")
    def pause(rid: str):
        with jobs.lock:
            s = read(rid)
            if rid in jobs.active:
                jobs.active[rid].set()
            elif s["status"] in ("queued", "running"):
                (run_dir(ws, rid) / "pause").touch()
            return visible(s)

    @api.post("/runs/{rid}/resume")
    def resume(rid: str, req: Continue):
        with jobs.lock:
            s = read(rid)
            if s.get("retired"):
                raise HTTPException(409, "该划分已撤回，保留记录供核查。")
            if rid in jobs.active or s["status"] in ("running", "queued"):
                raise HTTPException(409, "请等待当前操作结束。")
            if registered := s.get("study_results"):
                from .research_kernel import reopen_selection

                if registered.get("review") or (
                    s["status"] == "completed"
                    and not reopen_selection(s, scrub(req.message))
                ):
                    raise HTTPException(409, "Completed studies are read-only.")
                if registered["status"] in ("frozen", "scored") and req.message.strip():
                    raise HTTPException(409, "Frozen comparisons cannot be redirected.")
            if benchmark := s.get("benchmark"):
                if s["status"] == "completed" or benchmark.get("review"):
                    raise HTTPException(
                        409,
                        "The original test is complete. This comparison is read-only.",
                    )
                if benchmark["status"] in ("frozen", "scored") and req.message.strip():
                    raise HTTPException(
                        409,
                        "Resume the frozen comparison without changing its objective.",
                    )
            if s["status"] == "completed" and not req.message.strip():
                raise HTTPException(422, "已结束的课题需要新的研究问题。")
            if req.message.strip() and s.get("lab", {}).get("kind") == "autonomous":
                from .cycle import continue_study

                continue_study(s, req.message)
            elif req.message.strip():
                entry = {
                    "role": "用户",
                    "at": timestamp(),
                    "tool": "resume",
                    "node": s["current"],
                    "summary": "补充研究问题",
                    "detail": scrub(req.message),
                }
                s["events"].append(entry)
                for f in s["frames"]:
                    f["turns"].append(
                        {"note": "Additional user goal: " + entry["detail"]}
                    )
                if s["conclusion"]:
                    s["notes"].append(
                        {
                            "role": "负责人",
                            "mission": "上阶段结论",
                            "report": s["conclusion"],
                        }
                    )
                    s["conclusion"] = ""
            s["minutes"] += req.minutes
            s["summary"] = "Resuming the original study."
            (run_dir(ws, rid) / "pause").unlink(missing_ok=True)
            return queue(s)

    @api.get("/runs/{rid}/diagnostics/{did}")
    def diagnostic(rid: str, did: str):
        study = read(rid)
        return diagnostic_record(run_dir(ws, rid), study, did)

    @api.get("/runs/{rid}/geometry/{index}")
    def geometry(rid: str, index: int):
        study = read(rid)
        scenes = study["project"].get("geometry", [])
        if study.get("retired") or not 0 <= index < len(scenes):
            raise HTTPException(404, "未找到点云记录。")
        path = run_dir(ws, rid) / "original" / f"scene{index}" / "points.bin"
        if (
            not path.is_file()
            or path.is_symlink()
            or path.stat().st_size != 28 * scenes[index]["n"]
        ):
            raise HTTPException(404, "点云记录不完整。")
        return Response(path.read_bytes(), media_type="application/octet-stream")

    @api.get("/runs/{rid}/samples/{eid}")
    def sample(rid: str, eid: str, index: int = 0):
        """Only replay one already scored row. Never look up labels in the private dataset."""
        study = read(rid)
        try:
            return JSONResponse(reposamples.replay(run_dir(ws, rid), study, eid, index))
        except (
            OSError,
            KeyError,
            ValueError,
            IndexError,
            TypeError,
            BadZipFile,
            EOFError,
        ) as exc:
            raise HTTPException(409, "评分矩阵或分区与登记信息不符。") from exc

    @api.get("/runs/{rid}/file")
    def file(rid: str, path: str):
        read(rid)
        try:
            return {"text": scrub(fs.read(run_dir(ws, rid) / "work", path))}
        except (OSError, ValueError):
            raise HTTPException(422, "请选择工程内可阅读的文本。") from None

    @api.get("/runs/{rid}/diff")
    def diff(rid: str):
        read(rid)
        root = run_dir(ws, rid)
        try:
            return {"text": scrub(fs.diff(root / "original", root / "work"))}
        except OSError:
            raise HTTPException(409, "正在更新工作树，请稍后查看。") from None

    @api.get("/runs/{rid}/bundle.zip")
    def download(rid: str):
        s = read(rid)
        return Response(
            archive(run_dir(ws, rid), s),
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="AutoReRep-project-{rid[:8]}.zip"'
            },
        )

    return api
