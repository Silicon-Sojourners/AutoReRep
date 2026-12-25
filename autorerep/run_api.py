"""Run lifecycle, audited observations and downloads."""

import re
from shutil import rmtree
from zipfile import BadZipFile

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from .experiments import kmnist_available
from .experiments.partitions import declared_indices, source_seed
from .planning import ResearchInput, new_run
from .report import artifacts, bundle, report
from .run_views import (
    RunIndex,
    autonomous,
    display,
    load_run,
    project_view,
    stored_run,
    summary,
)
from .studio import bind_initialization


class EditorialRequest(BaseModel):
    focus: str = Field(default="", max_length=800)


class Title(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    title: str | None = Field(default=None, min_length=1, max_length=160)
    archived: bool | None = None


def _editable(rid, ws, jobs, action):
    record = stored_run(rid, ws)
    if rid in jobs.active:
        raise HTTPException(409, f"请先暂停研究再{action}。")
    if record["status"] in ("running", "queued"):
        raise HTTPException(409, "Pause first.")
    return record


def _compression_run(ws, spec):
    if spec.dataset not in {"digits", "kmnist", "npz"} or spec.unit_id:
        raise HTTPException(422, "此数据或单元需要选择代码实验。")
    if "mode" not in spec.model_fields_set:
        spec.mode = ws.config["mode"]
    if spec.initialization:
        return bind_initialization(ws, spec, new_run(spec, ws.config["model"]))
    if spec.dataset == "npz":
        if not spec.upload or not (ws.uploads / (spec.upload + ".npz")).is_file():
            raise HTTPException(422, "请先导入 NPZ 文件。")
    else:
        spec.upload = None
    if spec.dataset == "kmnist" and not kmnist_available():
        raise HTTPException(422, "请配置本机 KMNIST 训练数据目录。")
    return new_run(spec, ws.config["model"])


def _bind_upload(ws, spec):
    """Check the real input contract before queuing any model or training work."""
    path = ws.uploads / (spec.upload + ".npz")
    if not path.is_file():
        raise ValueError("请先导入 NPZ 文件。")
    spec.seed = source_seed(path, spec.seed)
    with np.load(path, allow_pickle=False) as data:
        if spec.engine == "compression":
            if (
                "task" in data
                and str(data["task"].item()).strip().lower() != "classification"
            ):
                raise ValueError("压缩诊断仅支持分类，不会改写原任务类型。")
            if not {"Z", "y", "W", "b"}.issubset(data.files):
                raise ValueError(
                    "请提供 Z、y 和已训练的 W、b，或在初始化时导入原模型权重。"
                )
            required = ("fit", "diagnosis", "target")
        else:
            from .openlab.measure import METRICS, ROLES

            if (
                "task" not in data
                or str(data["task"].item()).strip().lower() not in METRICS
            ):
                raise ValueError("请在 NPZ 的 task 中明确指定原始任务类型。")
            required = ROLES
        n = len(data["y"]) if "y" in data else len(data["X" if "X" in data else "Z"])
    if declared_indices(path, n, required) is None:
        raise ValueError(
            "请提供独立原始分区 " + "、".join(required) + "。不会自动重新划分。"
        )


def router(ws, jobs):
    api = APIRouter(prefix="/api/runs")
    index = RunIndex(ws)

    @api.get("")
    def runs():
        return index.list()

    @api.post("", status_code=201)
    def create(spec: ResearchInput):
        if spec.upload and not spec.initialization:
            try:
                _bind_upload(ws, spec)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
            except (BadZipFile, OSError, KeyError, EOFError, TypeError):
                raise HTTPException(422, "无法读取 NPZ 原始配置。") from None
        if spec.engine == "openlab":
            from .openlab.workflow import begin

            try:
                run = begin(ws, jobs.kb, spec)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
            return jobs.submit(run)
        with jobs.lock:
            return jobs.submit(_compression_run(ws, spec))

    @api.get("/{rid}")
    def read(rid: str):
        r = load_run(rid, ws)
        if autonomous(r):
            from .openlab.repoaudit import describe_probes

            describe_probes(ws.folder(rid), r)
        return display(r)

    @api.get("/{rid}/research")
    def research_step(rid: str, step: int | None = None):
        from .openlab.repo_views import public_text
        from .openlab.research_record import project

        state = stored_run(rid, ws, read_only=True)
        if not autonomous(state):
            raise HTTPException(404, "No workbench research journal.")
        try:
            return public_text(project(state, step))
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @api.get("/{rid}/research-story")
    def read_story(rid: str):
        from .openlab import research_story as editor

        state = stored_run(rid, ws, read_only=True)
        if not editor.eligible(state):
            return {"status": "unavailable"}
        folder = ws.folder(rid)
        story = editor.read_story(folder, state)
        busy = editor.writing(folder) or rid in jobs.active
        return {
            "status": "writing" if busy else "ready" if story else "missing",
            "story": story,
        }

    @api.post("/{rid}/research-story")
    def write_story(
        rid: str,
        rewrite: bool = False,
        request: EditorialRequest | None = None,
        recheck: bool = False,
    ):
        from .advisor import ModelUnavailable
        from .openlab import research_story as editor

        state = stored_run(rid, ws, read_only=True)
        if not editor.eligible(state):
            raise HTTPException(409, "Insufficient evidence for a research brief.")
        if rid in jobs.active:
            return {"status": "writing"}
        try:
            story = editor.generate(
                ws,
                state,
                recheck=recheck,
                rewrite=rewrite,
                focus=request.focus if request else "",
            )
        except ModelUnavailable:
            raise HTTPException(409, "Configure a model to write the brief.") from None
        except Exception:  # noqa: BLE001 - provider errors may contain private data
            # Never expose a provider response, prompt or partial draft.
            raise HTTPException(
                502, "Could not produce a cited research brief."
            ) from None
        return {"status": "ready" if story else "writing", "story": story}

    @api.post("/{rid}/stop")
    def pause(rid: str):
        with jobs.lock:
            if rid in jobs.active:
                jobs.active[rid].set()
            else:
                run = stored_run(rid, ws)
                if autonomous(run) and run["status"] in ("running", "queued"):
                    (ws.folder(rid) / "pause").touch()
            return read(rid)

    @api.post("/{rid}/resume")
    def resume(rid: str):
        with jobs.lock:
            r = stored_run(rid, ws)
            if r["status"] not in ("paused", "failed"):
                raise HTTPException(409, "该任务不需要恢复。")
            if autonomous(r):
                (ws.folder(rid) / "pause").unlink(missing_ok=True)
            elif r.get("engine") == "openlab" and "research" not in r:
                # Legacy journals predate continuity tracking.
                from .openlab.continuity import describe

                describe(ws, r)
            return display(jobs.submit(r))

    @api.patch("/{rid}")
    def rename(rid: str, item: Title):
        with jobs.lock:
            r = _editable(rid, ws, jobs, "重命名")
            if item.title is None and item.archived is None:
                raise HTTPException(422, "Supply title or archived.")
            if item.title is not None:
                r["title"] = item.title
                if autonomous(r):
                    r["project"]["title"] = item.title
            if item.archived is not None:
                r["archived"] = item.archived
            ws.save(r)
            return summary(project_view(r, ws, rid))

    @api.delete("/{rid}", status_code=204)
    def delete(rid: str):
        with jobs.lock:
            r = _editable(rid, ws, jobs, "删除")
            upload = r.get("upload")
            # A branch can still own this input. Reading raw references does not
            # trigger a full workspace summary or parse unrelated presentation files.
            remove_upload = (
                upload
                and re.fullmatch("[0-9a-f]{32}", upload)
                and not any(
                    other["id"] != rid and other.get("upload") == upload
                    for other in ws.journals()
                )
            )
            rmtree(ws.folder(rid))
            if remove_upload:
                (ws.uploads / (upload + ".npz")).unlink(missing_ok=True)
        return Response(status_code=204)

    _results(api, ws, read)
    return api


def _results(api, ws, read):
    @api.get("/{rid}/observations/{trial_id}")
    def observations(rid: str, trial_id: str):
        import numpy as np

        from .openlab.measure import paired_losses
        from .openlab.report import trials

        r = load_run(rid, ws)
        if r.get("engine") != "openlab" or trial_id not in {
            "T1",
            *(f"E{i + 1}" for i in range(r["rounds"])),
        }:
            raise HTTPException(404, "未找到实验。")
        t = next((t for t in trials(r) if t["id"] == trial_id), None)
        if not t or not t["audit"] or not t["audit"]["scores"]:
            raise HTTPException(404, "尚无可观察的评分。")
        folder = ws.folder(rid)
        role = "target" if trial_id == "T1" else "diagnosis-" + trial_id[1:]
        metric = t["audit"]["metric"]
        try:
            with (
                np.load(
                    folder / (trial_id + ".outputs.npz"), allow_pickle=False
                ) as outputs,
                np.load(
                    folder / "private" / (role + ".npz"), allow_pickle=False
                ) as part,
            ):
                losses, _ = paired_losses(
                    outputs, part["y"], r["card"], metric, part["X"]
                )
            if any(
                len(a) != t["audit"]["n"]
                or not np.isclose(
                    a.mean(), t["audit"]["scores"][k], rtol=1e-10, atol=1e-12
                )
                for k, a in losses.items()
            ):
                raise ValueError
        except (OSError, KeyError, ValueError, IndexError, FloatingPointError):
            raise HTTPException(409, "原始批次不可用或与审计不一致。") from None
        return dict(
            task=r["card"]["task"],
            metric=metric,
            arms={k: v.tolist() for k, v in losses.items()},
        )

    @api.get("/{rid}/files/{name}")
    def artifact(rid: str, name: str):
        if name not in artifacts(read(rid)):
            raise HTTPException(404, "未找到该实验产物。")
        return FileResponse(ws.folder(rid) / name, filename=name)

    @api.get("/{rid}/report.md")
    def markdown(rid: str):
        r = read(rid)
        from .openlab import project_export

        return Response(
            project_export.report(r) if autonomous(r) else report(r),
            media_type="text/markdown",
            headers={
                "Content-Disposition": 'attachment; filename="AutoReRep-report.md"'
            },
        )

    @api.get("/{rid}/bundle.zip")
    def download(rid: str):
        r = load_run(rid, ws)
        from .openlab.project_export import archive

        export = archive if autonomous(r) else bundle
        return Response(
            export(ws.folder(rid), r),
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="AutoReRep-{rid[:8]}.zip"'
            },
        )
