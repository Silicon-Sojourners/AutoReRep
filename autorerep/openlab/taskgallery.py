"""Build local, trial-specific views from TaskResearch's scored arrays.

The display error controls sorting only. Dataset-level AP, IoU, recall and
other audited scores remain unmodified. No generated program is executed.
"""

import base64
import math
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from ..local import read_json
from .taskreview import review

_ARMS = ("baseline", "candidate", "control", "reference")
_CLASS = {"classification", "graph", "pointcloud", "readout"}
_TITLES = {
    "classification": "服饰识别",
    "graph": "分子图分类",
    "pointcloud": "三维点云分类",
    "readout": "历史预测再探查",
    "forecasting": "未来 24 小时预测",
    "detection": "目标定位",
    "segmentation": "前景分割",
    "retrieval": "图文检索",
    "restoration": "图像重建",
}
_FASHION = [
    "T 恤",
    "长裤",
    "套头衫",
    "连衣裙",
    "外套",
    "凉鞋",
    "衬衫",
    "运动鞋",
    "包",
    "短靴",
]
_DISPLAY = {
    "detection": (
        "匹配误差",
        "逐图按 IoU 最大和一对一匹配，未配对计零，除以框数较多的一方，再用 1 减去该值。全局 AP 另见研究结果。",
    ),
    "segmentation": (
        "前景 IoU 误差",
        "逐图取 1 − 前景 IoU，双方均空时为零。整体 mIoU 汇总全分区像素计算。",
    ),
    "retrieval": (
        "倒数排名误差",
        "展示图搜文，误差为 1 − 正确描述名次的倒数，并列取最差名次。正式结果汇总双向召回。",
    ),
    "forecasting": ("24 h MAE", "以未来 24 小时的平均绝对误差排序。"),
    "restoration": ("像素 MAE", "逐图取归一化 RGB 平均绝对误差。主指标为 PSNR。"),
}


def _load(folder, trial, role, task):
    identity = trial["id"]
    audit = trial["audit"]
    protocol = read_json(folder / (identity + ".protocol.json"))
    if (
        protocol["role"] != role
        or audit.get("validity") == "X"
        or protocol["plan"] != trial["plan"]
    ):
        raise ValueError("未评分分区")
    with np.load(folder / "private" / (role + ".npz"), allow_pickle=False) as data:
        x, y, index = data["X"], data["y"], data["index"]
        groups = data["groups"]
        captions = (
            data["captions"] if task == "retrieval" and "captions" in data else None
        )
    if (
        index.tolist() != protocol["ids"]
        or len(y) != len(index)
        or len(x) != len(index)
        or len(y) != audit["n"]
        or groups.shape != (len(y),)
        or captions is not None
        and captions.shape != (len(y),)
        or not np.isfinite(x).all()
    ):
        raise ValueError("原始样本或次序不一致")
    with np.load(folder / (identity + ".outputs.npz"), allow_pickle=False) as raw:
        pred = {arm: raw[arm] for arm in _ARMS}
        signals = np.column_stack(
            [raw[k + "_signal"] for k in ("control", "candidate")]
        )
    if signals.shape != (len(y), 2) or not np.isfinite(signals).all():
        raise ValueError("读数未对齐")
    if signal := trial.get("task_study", {}).get("prediction_test"):
        delta = (signals[:, 1] - signals[:, 0]).astype(float)
        signed = -delta if trial["plan"]["sign"] == "lower" else delta
        observed = [signed[groups == g].mean() for g in np.unique(groups)]
        if len(observed) != signal["n"] or not math.isclose(
            np.mean(observed), signal["delta"], rel_tol=1e-10, abs_tol=1e-10
        ):
            raise ValueError("过程读数与记录不一致")
    checked = review(
        "classification" if task == "readout" else task, pred, y, audit["by_arm"]
    )
    if not checked["passed"] or any(
        not math.isclose(
            audit["scores"][k],
            checked["by_arm"][k][audit["metric"]],
            rel_tol=1e-10,
            abs_tol=1e-10,
        )
        for k in _ARMS
    ):
        raise ValueError("原始输出与评分不一致")
    return x, y, index, captions, pred, signals


def _valid(boxes):
    selected = boxes[boxes[:, 4] > 0]
    return selected[np.argsort(-selected[:, 4], kind="stable")[:100]]


def _box_error(pred, truth):
    a = _valid(pred).astype(float)
    b = truth[truth[:, 4] > 0].astype(float)
    if not len(a) or not len(b):
        return float(len(a) != len(b))
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.maximum(hi - lo, 0).prod(-1)
    area = (a[:, 2:4] - a[:, :2]).prod(1)[:, None] + (b[:, 2:4] - b[:, :2]).prod(1)
    iou = inter / (area - inter)
    matches = linear_sum_assignment(iou, maximize=True)
    return 1 - iou[matches].sum() / max(len(a), len(b))


def _errors(task, p, y):
    if task in _CLASS:
        return 1 - p[np.arange(len(y)), y] / p.sum(1, dtype=float)
    if task == "detection":
        return np.asarray([_box_error(a, b) for a, b in zip(p, y, strict=True)])
    if task == "segmentation":
        hit, truth = p >= 0.5, y.astype(bool)
        union = (hit | truth).sum((1, 2))
        return (hit ^ truth).sum((1, 2)) / np.maximum(1, union)
    if task == "retrieval":
        ranks = (p >= p[np.arange(len(y)), y, None]).sum(1)
        return 1 - 1 / ranks
    return abs(p.astype(float) - y).reshape(len(y), -1).mean(1)


def _image(values):
    if isinstance(values, Image.Image):
        im = values
    else:
        pixels = values[0] if len(values) == 1 else values.transpose(1, 2, 0)
        im = Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8))
    data = BytesIO()
    im.save(data, format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def _graph(x):
    # Positions are a drawing of the observed edges, not physical coordinates.
    size = len(x)
    mask = x[:, size:].sum(1) > 0
    a = x[mask, :size][:, mask].astype(float)
    kinds = x[mask, size:].argmax(1)
    n = len(a)
    phase = np.arange(n) * 2 * np.pi / n
    pos = np.column_stack([np.cos(phase), np.sin(phase)])
    # A short deterministic force layout avoids relying on molecular packages.
    for t in range(90):
        gaps = pos[:, None] - pos[None, :]
        dist = np.linalg.norm(gaps, axis=2).clip(min=0.01)
        force = (gaps * (0.14 / dist**2 - a * dist / 0.4)[..., None]).sum(1)
        pos += (
            force
            / np.maximum(np.linalg.norm(force, axis=1, keepdims=True), 1)
            * (0.1 - 0.001 * t)
        )
    pos = (pos - (pos.max(0) + pos.min(0)) / 2) / max(
        np.ptp(pos, axis=0).max(), 1e-9
    ) * 350 + 200
    im = Image.new("RGB", (400, 400), "#f5f8fc")
    draw = ImageDraw.Draw(im)
    for i, j in zip(*np.nonzero(np.triu(a, 1)), strict=True):
        draw.line([tuple(pos[i]), tuple(pos[j])], fill="#8796b6", width=6)
    colors = (
        "#274880",
        "#217ccd",
        "#d85462",
        "#079688",
        "#805bb1",
        "#e69d32",
        "#348956",
    )
    for (u, v), k in zip(pos, kinds, strict=True):
        draw.ellipse(
            (u - 11, v - 11, u + 11, v + 11), fill=colors[k], outline="white", width=2
        )
    return {
        "url": _image(im),
        "caption": f"{n} 个节点 · {np.triu(a, 1).sum():.0f} 条边。颜色表示输入中的节点类型，位置为布局坐标。",
    }


def _boxes(image, rows, truth=False):
    boxes = []
    for x, y, right, bottom, score in rows:
        if score > 0:
            box = {
                "x": float(x),
                "y": float(y),
                "w": float(right) - float(x),
                "h": float(bottom) - float(y),
            }
            if not truth:
                box["label"] = f"{score:.2f}"
            boxes.append(box)
    return {
        "url": image,
        "boxes": boxes,
        "caption": f"{len(boxes)} 个框"
        + (" · 人工标注" if truth else " · 标记为置信度"),
    }


def _overlay(x, truth, p):
    # Correct foreground, missed and extra pixels are deliberately distinct.
    frame = x.astype(float) * 0.56
    actual = truth.astype(bool)
    hit = p >= 0.5
    for mask, color in (
        (actual & hit, [30, 202, 168]),
        (actual & ~hit, [156, 107, 254]),
        (~actual & hit, [255, 152, 60]),
    ):
        frame[:, mask] += np.array(color)[:, None] * 0.44 / 255
    return {
        "url": _image(frame),
        "caption": "阈值 0.5 · 青绿为正确前景，橙为误检，紫为漏检。",
    }


def _name(task, k):
    if task == "classification" and k < len(_FASHION):
        return _FASHION[k]
    return f"类别 {k}"


def _panels(task):
    def panel(key, title, kind, description="", domain=None):
        return {
            "id": key,
            "title": title,
            "kind": kind,
            "description": description,
            "domain": domain,
        }

    if task in _CLASS:
        first = {
            "graph": ("输入图", "image"),
            "pointcloud": ("输入点云", "cloud"),
            "classification": ("原始图像", "image"),
            "readout": ("原始分数", "bars"),
        }[task]
        return [panel("input", *first)] + [
            panel(key, title, "bars", "前三类原始概率", [0, 1])
            for key, title in (
                ("baseline", "基线预测"),
                ("candidate", "干预预测"),
                ("control", "机制对照"),
            )
        ]
    if task == "forecasting":
        return [
            panel("input", "历史油温", "series", "输入窗口最后一列，按小时排列。"),
            panel("baseline", "基线与实测", "series"),
            panel("candidate", "干预与实测", "series"),
            panel("residual", "预测偏差", "series", "预测值减去逐小时实测值。"),
        ]
    if task == "retrieval":
        return [
            panel("input", "检索图像", "image"),
            panel("truth", "匹配描述", "text"),
            panel("baseline", "基线首选", "text"),
            panel("candidate", "干预首选", "text"),
        ]
    kind = {"segmentation": "heatmap", "detection": "boxes", "restoration": "image"}[
        task
    ]
    desc = "青绿为正确前景，橙为误检，紫为漏检。" if task == "segmentation" else ""
    return [
        panel("input", "模型输入", "image"),
        panel("truth", "真值", "image" if task == "segmentation" else kind),
        panel("baseline", "基线输出", kind, desc),
        panel("candidate", "干预输出", kind, desc),
    ]


def _sample(task, x, y, caption, pred):
    views = {}
    result = {"views": views}
    if task in _CLASS:
        result.update(truth=_name(task, int(y)), truth_index=int(y))
        if task == "pointcloud":
            views["input"] = {
                "points": x.tolist(),
                "caption": f"{len(x)} 个原始三维坐标，拖动查看。",
            }
        elif task == "graph":
            views["input"] = _graph(x)
        elif task == "readout":
            values = x.mean(0)
            ids = np.argsort(-values)[:3]
            views["input"] = {
                "values": values[ids].tolist(),
                "labels": [_name(task, i) for i in ids],
            }
        else:
            views["input"] = {"url": _image(x)}
        for arm in ("baseline", "candidate", "control"):
            prob = pred[arm]
            top = np.argsort(-prob, kind="stable")[:3]
            views[arm] = {
                "labels": [_name(task, k) for k in top],
                "values": prob[top].tolist(),
                "caption": f"真值类别的预测概率为 {prob[y]:.3%}",
            }
            if arm != "control":
                result[arm] = _name(task, top[0])
                result[arm + "_index"] = int(top[0])
    elif task == "forecasting":
        views["input"] = {"values": x[:, -1].tolist(), "labels": ["历史油温"]}
        for arm, name in (("baseline", "基线"), ("candidate", "干预")):
            views[arm] = {
                "values": [y.tolist(), pred[arm].tolist()],
                "labels": ["实测", name],
            }
        views["residual"] = {
            "values": [
                (pred[k] - y).tolist() for k in ("baseline", "candidate", "control")
            ],
            "labels": ["基线", "干预", "对照"],
        }
        result["truth"] = f"{len(y)} 小时"
    else:
        image = _image(x)
        views["input"] = {"url": image}
        if task == "retrieval":

            def text(j):
                return str(caption[j]) if caption is not None else f"描述编号 {j + 1}"

            views["truth"] = {"caption": text(y)}
            result["truth"] = f"描述 {y + 1}"
            for arm in ("baseline", "candidate"):
                scores = pred[arm]
                top = int(scores.argmax())
                rank = int((scores >= scores[y]).sum())
                result[arm] = f"第 {rank} 名"
                views[arm] = {"caption": text(top) + f"　· 相似度 {scores[top]:.4g}"}
        if task == "detection":
            views["truth"] = _boxes(image, y, True)
            result["truth"] = f"{len(views['truth']['boxes'])} 个标注框"
            for arm in ("baseline", "candidate"):
                views[arm] = _boxes(image, _valid(pred[arm]))
        if task == "segmentation":
            views["truth"] = {"url": _image(y[None])}
            result["truth"] = f"前景 {y.mean():.1%}"
            for arm in ("baseline", "candidate"):
                views[arm] = _overlay(x, y, pred[arm])
        if task == "restoration":
            views["truth"] = {"url": _image(y)}
            result["truth"] = f"{y.shape[-1]} × {y.shape[-2]}"
            for arm in ("baseline", "candidate"):
                mse = ((pred[arm].astype(float) - y) ** 2).mean()
                result[arm] = f"{-10 * math.log10(max(mse, 1e-12)):.2f} dB"
                views[arm] = {
                    "url": _image(pred[arm]),
                    "caption": "PSNR · " + result[arm],
                }
    return result


def exhibit(folder, trial, split, role, task):
    from .gallery import _counts

    x, y, index, captions, pred, signals = _load(folder, trial, role, task)
    audit = trial["audit"]
    losses = {k: _errors(task, p, y) for k, p in pred.items()}
    change = losses["candidate"] - losses["baseline"]
    order = np.argsort(change, kind="stable")
    ids = order[np.linspace(0, len(y) - 1, min(len(y), 24)).round().astype(int)]
    metric, explanation = _DISPLAY.get(
        task,
        ("真值概率误差", "逐例取 1 减去真值类别的预测概率。实际分类对错另行标注。"),
    )
    panels = _panels(task)
    panels.append(
        {
            "id": "signal",
            "kind": "bars",
            "title": "干预读数",
            "description": trial["plan"]["witness"],
        }
    )
    rows = []
    for i in ids:
        row = _sample(task, x[i], y[i], captions, {k: v[i] for k, v in pred.items()})
        row.update(
            id=f"{trial['id']} · {index[i] + 1}",
            row=int(i),
            before=float(losses["baseline"][i]),
            after=float(losses["candidate"][i]),
        )
        row["views"]["signal"] = {
            "values": signals[i].tolist(),
            "labels": ["对照", "干预"],
            "caption": f"干预减对照 {float(signals[i, 1]) - float(signals[i, 0]):+.5g} · 仅读数差异，不能单独判定机制。",
        }
        rows.append(row)
    if task == "forecasting":
        limits = [
            float(
                fn(
                    [
                        row["views"][k]["values"]
                        for row in rows
                        for k in ("baseline", "candidate")
                    ]
                )
            )
            for fn in (np.min, np.max)
        ]
        for panel in panels[1:3]:
            panel["domain"] = limits
    manifest = {
        "title": _TITLES[task] + " · 样本对照",
        "n": len(y),
        "split": split,
        "summary": audit["summary"],
        "sample_metric": metric,
        "source": f"{trial['id']} · {audit['metric']} · 四臂原始输出复算",
        "selection": explanation
        + "按干预相对基线的误差变化从小到大排列，最多等距展示 24 例，保留两端。编号为任务数据行号，展出比例不代表总体。",
        "components": panels,
        "samples": rows,
    }
    context = {
        "trial": trial["id"],
        "task": task,
        "metric": audit["metric"],
        "scores": audit["scores"],
        "sample_metric": metric,
        "n": len(y),
        "split": split,
        "available_focus": ["none"],
        "panels": [
            {"column": j, "role": v["id"], "kind": v["kind"]}
            for j, v in enumerate(panels, 1)
        ],
        "all_vs_baseline": _counts(change),
        "displayed_vs_baseline": _counts(change[ids]),
        "status": {1: "supported", -1: "limited"}.get(
            audit.get("direction"), "undecided"
        ),
    }
    return manifest, context, (pred, y, losses)
