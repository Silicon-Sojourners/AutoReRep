"""Initialize and inspect the same diagnostic checkpoint through the local API."""

from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4
from zipfile import BadZipFile

from fastapi import APIRouter, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .advisor import model_client, model_error
from .local import read_json, save_json, timestamp
from .materials import initialize, visual_data
from .uploads import stage, store_npz
from .visual_guide import VisualBrief, destinations, summaries, visual_facts, visualize

# Historical imports used by notebooks and local visual tests.
__all__ = [
    "VisualBrief",
    "VisualQuestion",
    "bind_initialization",
    "destinations",
    "stage",
    "studio_router",
    "summaries",
    "visual_facts",
    "visualize",
]


class VisualQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=800)
    experiment: str = ""


def bind_initialization(ws, spec, run):
    root = ws.folder(spec.initialization)
    if not (root / "initialized.json").is_file() or (root / "run.json").exists():
        raise HTTPException(409, "初始化已用过或不存在，请重新初始化。")
    card = read_json(root / "card.json")
    if card["dataset"] != spec.dataset or (spec.seed is not None and card["seed"] != spec.seed) or spec.upload:
        raise HTTPException(409, "材料或种子已改变，请重新初始化。")
    if spec.dataset == "npz" and (
        card.get("split_source") != "supplied" or card.get("model_source") not in {"imported", "embedded"}
    ):
        raise HTTPException(409, "请用已训练模型和明确的原始分区重新初始化。")
    run["seed"] = card["seed"]
    run["id"] = spec.initialization
    return run


def _locate(ws, rid):
    try:
        root = ws.folder(rid)
    except FileNotFoundError:
        raise HTTPException(404, "记录不存在。") from None
    if not (root / "card.json").exists() or not any(
        (root / n).is_file() for n in ["initialized.json", "run.json"]
    ):
        raise HTTPException(404, "模型初始化尚未完成。")
    return root


def _projection(ws, rid, experiment):
    root = _locate(ws, rid)
    selected = None
    if experiment:
        if not (root / "run.json").exists():
            raise HTTPException(404, "尚无实验。")
        selected = next(
            (
                e
                for e in ws.load(rid)["experiments"]
                if e["kind"] == "hypothesis"
                and e["id"] == experiment
                and e["audit"]
                and e["audit"]["validity"] != "X"
            ),
            None,
        )
        if not selected:
            raise HTTPException(404, "请选择已审计的诊断实验。")
    try:
        data = visual_data(root, selected)
    except (ValueError, OSError, BadZipFile, KeyError, EOFError) as exc:
        raise HTTPException(409, "无法还原该次投影，请检查所选实验的检查点和协议文件。") from exc
    return data, root / ("guide-" + (selected["id"] if selected else "initial") + ".json")


def studio_router(ws, lock):
    api = APIRouter(prefix="/api")

    @api.post("/uploads")
    def upload(file: UploadFile):
        try:
            return store_npz(ws.uploads, file)
        except OverflowError as exc:
            raise HTTPException(413, str(exc)) from None
        except (BadZipFile, ValueError):
            raise HTTPException(422, "需要包含 X、y 或 Z、y 的 NPZ 文件。") from None

    @api.post("/initialize")
    def prepare(
        dataset: Literal["digits", "kmnist", "npz"] = Form(),
        seed: int | None = Form(None, ge=0, le=2**32 - 4),
        data: UploadFile | None = None,
        model: UploadFile | None = None,
        code: UploadFile | None = None,
    ):
        if (data is not None) != (dataset == "npz"):
            raise HTTPException(422, "请为自有数据选择一个 NPZ 文件。")
        key = uuid4().hex
        root = ws.folder(key)
        with TemporaryDirectory(dir=ws.uploads) as tmp:
            path = Path(tmp)
            try:
                checkpoint = path / "checkpoint"
                initialize(
                    checkpoint,
                    dataset,
                    seed,
                    npz_path=stage(path, data, "data"),
                    model_path=stage(path, model, "model"),
                    code_path=stage(path, code, "code"),
                )
                view = visual_data(checkpoint)
                save_json(checkpoint / "initialized.json", {"time": timestamp()})
                checkpoint.rename(root)
            except (BadZipFile, OSError, KeyError, EOFError, TypeError) as exc:
                raise HTTPException(422, "无法读取材料，请检查文件格式、内容或路径。") from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)[:260]) from None
        return dict(id=key, data=view)

    @api.delete("/initialize/{rid}", status_code=204)
    def discard(rid: str):
        with lock:
            root = _locate(ws, rid)
            if (root / "run.json").exists():
                raise HTTPException(409, "已启动正式研究。")
            rmtree(root)

    @api.get("/visual/{rid}")
    def visual(rid: str, experiment: str = ""):
        data, saved = _projection(ws, rid, experiment)
        return dict(data=data, brief=read_json(saved) if saved.is_file() else None)

    @api.post("/visual/{rid}/guide")
    def guide(rid: str, request: VisualQuestion):
        if not ws.key:
            raise HTTPException(422, "请在本地设置中添加 模型服务 密钥。")
        data, saved = _projection(ws, rid, request.experiment)
        try:
            brief = visualize(model_client(ws.key, ws.config["model"]), data, request.question)
        except Exception as exc:
            raise HTTPException(502, model_error(exc) + "，请稍后重试。") from None
        with lock:
            _locate(ws, rid)  # The user may have discarded the view during the call.
            save_json(saved, brief)
        return brief

    return api
