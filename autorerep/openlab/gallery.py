"""A read-only projection of already scored samples, plus an optional presentation agent."""

import re
from typing import Literal
from zipfile import BadZipFile

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from ..advisor import ModelUnavailable, compact
from ..local import read_json, save_json, timestamp
from . import measure
from .scientist import Scientist

Kind = Literal[
    "image", "heatmap", "boxes", "cloud", "gaussian", "series", "bars", "text"
]
MEDIA = re.compile(r"[\w-]+\.(?:png|jpe?g|webp)", re.IGNORECASE)
INLINE = re.compile(
    r"data:image/(?:png|jpe?g|webp);base64,[a-zA-Z0-9+/]+=*", re.IGNORECASE
)
NAMES = {
    "baseline": "基线",
    "candidate": "干预",
    "control": "机制对照",
    "reference": "平台参照",
}


class Panel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    id: str
    title: str
    kind: Kind
    description: str | None = None
    domain: tuple[float, float] | None = None


class Box(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    x: float
    y: float
    w: float
    h: float
    label: str | None = None


class Asset(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    url: str | None = None
    values: list[float] | list[list[float]] | None = None
    labels: list[str] | None = None
    points: list[list[float]] | None = None
    boxes: list[Box] | None = None
    caption: str | None = None


class Sample(BaseModel):
    id: str
    row: int = Field(ge=0)
    truth: str | float | None = None
    baseline: str | float | None = None
    candidate: str | float | None = None
    truth_index: int | None = None
    baseline_index: int | None = None
    candidate_index: int | None = None
    before: float | None = None
    after: float | None = None
    views: dict[str, Asset]


class Exhibit(BaseModel):
    title: str
    summary: str = ""
    source: str
    split: str
    n: int
    selection: str
    components: list[Panel]
    samples: list[Sample]
    sample_metric: str | None = None
    trial: str | None = None
    trials: list[str] | None = None


def _scored(run):
    """Never open the target partition on the strength of a display manifest."""
    lab = run.get("lab") or {}
    if run.get("engine") != "openlab":
        return
    target = lab.get("target")
    if (
        target
        and run.get("budget", {}).get("holdout_used")
        and target["id"] == "T1"
        and (target.get("audit") or {}).get("scores")
    ):
        yield target, "holdout", "target"
    for t in reversed(lab.get("trials", [])):
        if re.fullmatch(r"E[1-9]\d*", t["id"]) and (t.get("audit") or {}).get("scores"):
            yield t, "diagnostic", "diagnosis-" + t["id"][1:]


def _trial(run):
    return next(_scored(run), None)


def _observations(folder, trial, role, card):
    audit = trial["audit"]
    with np.load(folder / (trial["id"] + ".outputs.npz"), allow_pickle=False) as source:
        predictions = {k: source[k] for k in measure.ARMS}
    with np.load(folder / "private" / (role + ".npz"), allow_pickle=False) as data:
        y = data["y"]
        x = data["X"] if card["task"] == "restoration" else None
    measure.validate(predictions, y, card)
    losses, _ = measure.paired_losses(predictions, y, card, audit["metric"], x)
    for k, values in losses.items():
        if len(values) != audit["n"] or not np.isclose(
            values.mean(), audit["scores"][k], rtol=1e-10, atol=1e-12
        ):
            raise ValueError("分区与评分不一致。")
    return predictions, y, losses


def _legacy(trial, split, task, predictions, y, losses):
    """Include both tails and the middle; geometry losses index queries, not anchors."""
    delta = losses["candidate"] - losses["baseline"]
    order = np.argsort(delta, kind="stable")
    indices = order[
        np.linspace(0, len(order) - 1, min(12, len(order))).round().astype(int)
    ]
    roles = ["baseline", "candidate", "control"]
    if task == "classification":
        panels = [
            {
                "id": k,
                "kind": "bars",
                "title": NAMES[k],
                "domain": [0, 1],
                "description": "保留原概率的前 3 类，标签为类别编号。",
            }
            for k in roles
        ]
    elif task == "restoration":
        panels = [
            {
                "id": k,
                "kind": "series",
                "title": NAMES[k] + "与真值",
                "description": "按原坐标顺序叠加，所有列共享纵轴。",
            }
            for k in roles
        ]
        vals = np.stack([y[indices], *(predictions[k][indices] for k in roles)])
        for panel in panels:
            panel["domain"] = [float(vals.min()), float(vals.max())]
    elif task == "regression":
        panels = [{"id": "estimate", "kind": "bars", "title": "真值与估计值"}]
    else:
        panels = [{"id": "loss", "kind": "bars", "title": "查询样本的几何损失"}]
    samples = []
    for i in indices:
        views = {}
        row = {
            "id": f"{trial['id']} · {i + 1}",
            "row": int(i),
            "before": float(losses["baseline"][i]),
            "after": float(losses["candidate"][i]),
            "views": views,
        }
        if task == "classification":
            row["truth"] = int(y[i])
            for k in roles:
                prob = predictions[k][i].astype(float)
                prob /= prob.sum()
                top = np.argsort(-prob, kind="stable")[:3]
                views[k] = {
                    "values": prob[top].tolist(),
                    "labels": [str(c) for c in top],
                }
                if k != "control":
                    row[k] = int(top[0])
        elif task == "restoration":
            for k in roles:
                views[k] = {
                    "values": [y[i].tolist(), predictions[k][i].tolist()],
                    "labels": ["真值", NAMES[k]],
                }
        elif task == "regression":
            row.update(
                truth=float(y[i]),
                baseline=float(predictions["baseline"][i]),
                candidate=float(predictions["candidate"][i]),
            )
            views["estimate"] = {
                "values": [float(y[i]), *(float(predictions[k][i]) for k in roles)],
                "labels": ["真值", *(NAMES[k] for k in roles)],
            }
        else:
            views["loss"] = {
                "values": [float(losses[k][i]) for k in NAMES],
                "labels": list(NAMES.values()),
            }
        samples.append(row)
    return {
        "title": "逐例预测对照",
        "split": split,
        "n": len(delta),
        "source": f"{trial['id']} · {trial['audit']['metric']} · 原始预测复算",
        "summary": trial["audit"]["summary"],
        "selection": "按干预损失减基线损失排序，等距取样并保留两端。编号为当前评分分区内的次序，展示比例不代表总体。",
        "components": panels,
        "samples": samples,
    }


def _exhibit(folder, split, task, predictions, y, losses):
    g = Exhibit.model_validate(read_json(folder / "gallery.source.json"))
    allowed = {
        "holdout": ("target", "holdout", "test"),
        "diagnostic": ("diagnostic", "diagnosis"),
    }
    panels = {p.id: p for p in g.components}
    if g.split not in allowed[split] or g.n != len(losses["baseline"]):
        raise ValueError("素材所属分区与当前评分不匹配。")
    if not panels or len(panels) != len(g.components) or not g.samples:
        raise ValueError("缺少展厅面板或记录。")
    if any(
        len({getattr(s, key) for s in g.samples}) != len(g.samples)
        for key in ("row", "id")
    ):
        raise ValueError("重复样本。")
    for s in g.samples:
        i = s.row
        for role, attr in (("baseline", "before"), ("candidate", "after")):
            value = getattr(s, attr)
            if value is not None and not np.isclose(
                value, losses[role][i], rtol=1e-6, atol=1e-10
            ):
                raise ValueError("逐例损失与评分行不匹配。")
            setattr(s, attr, float(losses[role][i]))
        if task == "classification":
            if s.truth_index is not None and s.truth_index != int(y[i]):
                raise ValueError("真值编号不匹配。")
            for role in ("baseline", "candidate"):
                prob = predictions[role][i].astype(float)
                prob /= prob.sum()
                pred = getattr(s, role + "_index")
                if pred is not None and pred != int(np.argmax(prob)):
                    raise ValueError("预测编号不匹配。")
                if role in s.views and panels[role].kind == "bars":
                    v = s.views[role].values
                    if (
                        not v
                        or isinstance(v[0], list)
                        or len(v) > len(prob)
                        or not np.allclose(
                            v, np.sort(prob)[::-1][: len(v)], rtol=1e-6, atol=1e-10
                        )
                    ):
                        raise ValueError("类别概率与评分行不匹配。")
                    panels[role].domain = (0.0, 1.0)
        for key, view in s.views.items():
            if key not in panels:
                raise ValueError("组件未登记。")
            if view.url and not INLINE.fullmatch(view.url):
                prefix = f"/api/runs/{folder.name}/gallery/media/"
                if not view.url.startswith(prefix) or not MEDIA.fullmatch(
                    view.url[len(prefix) :]
                ):
                    raise ValueError("仅可引用同研究下的展厅图片。")
    g.split = split
    return g.model_dump(mode="json", exclude_none=True)


class Layout(BaseModel):
    order: list[int] = Field(
        description="Order the panels with one-based integer IDs. Include every panel exactly once."
    )
    interpretation: str = Field(
        min_length=8, max_length=500, description="A concise English reading guide grounded in the measurements."
    )
    focus: Literal["none", "true_probability", "loss", "residual"] = Field(
        default="none", description="Optionally choose one view from available_focus."
    )


def _counts(change):
    return {
        "lower": int((change < 0).sum()),
        "higher": int((change > 0).sum()),
        "equal": int((change == 0).sum()),
    }


def _add_focus(g, focus, observations):
    """Materialize a requested comparison locally. No plotted values come from the model."""
    if focus == "none":
        return
    predictions, y, losses = observations
    roles = ("baseline", "control", "candidate")
    title, description = {
        "true_probability": (
            "真值类别概率",
            "在完整类别分布中取真值对应概率，包括未进入前三名的类别。",
        ),
        "loss": ("逐例损失", "按登记指标比较同一样本的三组损失，越低越好。"),
        "residual": ("预测残差", "预测减去真值，各列按原坐标顺序对齐。"),
    }[focus]
    kind = "series" if focus == "residual" and y.ndim == 2 else "bars"
    panel = {"id": "focus", "title": title, "kind": kind, "description": description}
    if focus == "true_probability":
        panel["domain"] = [0, 1]
    g["components"].append(panel)
    for s in g["samples"]:
        i = s["row"]
        if focus == "true_probability":
            values = [
                float(predictions[k][i, int(y[i])])
                / float(predictions[k][i].sum(dtype=float))
                for k in roles
            ]
        elif focus == "residual":
            values = [(predictions[k][i].astype(float) - y[i]).tolist() for k in roles]
        else:
            values = [float(losses[k][i]) for k in roles]
        s["views"]["focus"] = {"values": values, "labels": [NAMES[k] for k in roles]}


def _context(g, audit, observations, task, review):
    # This is the complete external payload. Arbitrary titles, IDs, labels and captions stay local.
    roles = {"input", "response", "estimate", "loss", *NAMES}
    panels = [
        {
            "column": i,
            "kind": p["kind"],
            "role": p["id"] if p["id"] in roles else "other",
        }
        for i, p in enumerate(g["components"], 1)
    ]
    predictions, y, losses = observations
    change = losses["candidate"] - losses["baseline"]
    shown = np.array([change[s["row"]] for s in g["samples"]])
    metric = audit["metric"]
    if not any(metric in choices for choices in measure.METRICS.values()):
        raise ValueError("指标未知。")
    options = ["none"]
    if len(panels) < 5 and not any(p["id"] == "focus" for p in g["components"]):
        if task == "classification":
            options.append("true_probability")
        if task in ("restoration", "regression"):
            options.append("residual")
        if not any(p["role"] == "loss" for p in panels):
            options.append("loss")
    return {
        "metric": metric,
        "split": g["split"],
        "n": g["n"],
        "panels": panels,
        "available_focus": options,
        "mean_losses": {k: float(v.mean()) for k, v in losses.items()},
        "top1_accuracy": {
            k: float((v.argmax(1) == y).mean()) for k, v in predictions.items()
        }
        if task == "classification"
        else None,
        "all_vs_baseline": _counts(change),
        "displayed_vs_baseline": _counts(shown),
        "status": "review"
        if review
        else {1: "supported", -1: "limited"}.get(audit.get("direction"), "undecided"),
    }


def _curate(ws, context, model=None):
    model = model or ws.config["model"]
    key = ws.key_for(model) if hasattr(ws, "key_for") else ws.key
    if not key:
        raise ModelUnavailable("尚未配置 模型服务，已保留原始样本。")
    scientist = Scientist(key, model, None)
    record = {"usage": {"requests": 0, "tokens": 0}, "model": model}
    messages = [
        SystemMessage(
            content="""Curate the AutoReRep results gallery using only the independent scoring summary. Write two or three short sentences in English. Arrange the panels in a useful viewing order from input through available intermediate response, original prediction, candidate and control. Explain how to compare examples that improved and deteriorated.
Optionally choose one available_focus. true_probability compares confidence in the true class, residual compares prediction errors, loss compares individual losses. Choose none if no extra view helps. The selected view is appended automatically, outside order.
Distinguish full evaluation results from the displayed subset. Lower loss does not necessarily mean higher accuracy. If present, sample_metric describes per-example errors. Only metric and scores define the registered primary outcome. signal is an observed preregistered quantity. Distinguish diagnostic from holdout, respect status and leave undecided outcomes unresolved. review only notes that a separate review exists.
Do not claim to have seen images, infer causes, add links or code, invent metrics, change scores or alter the example set."""
        ),
        HumanMessage(content=compact(context)),
    ]
    count = len(context["panels"])
    layout = scientist.respond(
        record,
        messages,
        Layout,
        lambda x: (
            ""
            if sorted(x.order) == list(range(1, count + 1))
            and x.focus in context["available_focus"]
            else "Include each panel ID exactly once and choose an available focus."
        ),
    )
    return dict(
        context=context, created_at=timestamp(), **record, **layout.model_dump()
    )


def prepare(ws, run, *, regenerate=False, trial_id=None):
    """Read verified measurements. Only explicit regeneration may contact a model."""
    structured = (run.get("lab") or {}).get("kind") == "taskbench"
    available = list(_scored(run))
    current = next(
        (e for e in available if not trial_id or e[0]["id"] == trial_id), None
    )
    if not current:
        return {
            "samples": [],
            "summary": "尚无可复算的逐例输出。展厅只使用已评分的诊断或留出样本。",
        }
    trial, split, role = current
    folder = ws.folder(run["id"])
    try:
        task = run["card"]["task"]
        if structured:
            from .taskgallery import exhibit

            g, context, observations = exhibit(folder, trial, split, role, task)
            g.update(trial=trial["id"], trials=[t["id"] for t, _, _ in available])
            g = Exhibit.model_validate(g).model_dump(mode="json", exclude_none=True)
        else:
            observations = _observations(folder, trial, role, run["card"])
            if (folder / "gallery.source.json").exists():
                g = _exhibit(folder, split, task, *observations)
            else:
                g = _legacy(trial, split, task, *observations)
            review = run["lab"].get("review_note")
            if review:
                g["summary"] = "事后复核记录　" + review
            context = _context(g, trial["audit"], observations, task, review)
    except (
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        OSError,
        BadZipFile,
        EOFError,
        FloatingPointError,
    ):
        return {
            "samples": [],
            "summary": "原始分区、逐例输出或展厅素材缺失，或与登记评分不一致。请查看研究结果。",
        }
    path = folder / ((trial["id"] + "." if structured else "") + "gallery.layout.json")
    if regenerate:
        layout = (
            _curate(ws, context, run.get("model"))
            if structured
            else _curate(ws, context)
        )
        save_json(path, layout)
    elif path.is_file():
        try:
            layout = read_json(path)
        except (OSError, ValueError):
            return g
    else:
        return g
    if (
        isinstance(layout, dict)
        and layout.get("context") == context
        and isinstance(layout.get("interpretation"), str)
        and isinstance(layout.get("order"), list)
        and all(isinstance(i, int) for i in layout["order"])
        and sorted(layout["order"]) == list(range(1, len(g["components"]) + 1))
    ):
        g["agent"] = layout["interpretation"]
        g["components"] = [g["components"][n - 1] for n in layout["order"]]
        if layout.get("focus") in context["available_focus"]:
            _add_focus(g, layout["focus"], observations)
    return g


def router(ws, load_run):
    routes = APIRouter(prefix="/api/runs/{rid}/gallery")

    @routes.get("")
    def read(rid: str, trial: str | None = None):
        return prepare(ws, load_run(rid, ws), trial_id=trial)

    @routes.post("")
    def regenerate(rid: str, trial: str | None = None):
        try:
            return prepare(ws, load_run(rid, ws), regenerate=True, trial_id=trial)
        except ModelUnavailable as exc:
            raise HTTPException(503, str(exc)) from None

    @routes.get("/media/{name}")
    def media(rid: str, name: str):
        run = load_run(rid, ws)
        root = ws.folder(rid).resolve() / "gallery-media"
        path = (root / name).resolve()
        if MEDIA.fullmatch(name) and path.parent == root and path.is_file():
            url = f"/api/runs/{rid}/gallery/media/{name}"
            if any(
                view.get("url") == url
                for sample in prepare(ws, run)["samples"]
                for view in sample["views"].values()
            ):
                return FileResponse(path)
        raise HTTPException(404, "该图片未在当前评分分区的展厅中登记。")

    return routes
