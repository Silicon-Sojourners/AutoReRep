"""Read local inputs for the intake interview. No model calls, HTTP or user-code execution."""

import ast
import json
from pathlib import Path

import numpy as np
import yaml

from .local import timestamp
from .materials import torch_project
from .materials.imports import _sources, bind, inspect_code, ordered_weights
from .openlab import measure
from .uploads import stage


def describe_code(path):
    if path.suffix in (".py", ".zip"):
        ops = []
        functions = classes = files = lines = 0
        known = {
            "Linear",
            "ReLU",
            "GELU",
            "Tanh",
            "Softmax",
            "Conv2d",
            "Dropout",
            "BatchNorm1d",
            "LayerNorm",
            "Attention",
            "Embedding",
            "Sequential",
            "cross_entropy",
            "mse_loss",
            "SGD",
            "Adam",
            "AdamW",
        }
        entries = []
        for _, source in _sources(path):
            tree = ast.parse(source.decode("utf-8-sig"))
            files += 1
            lines += len(source.splitlines())
            for n in ast.walk(tree):
                if isinstance(n, ast.ClassDef):
                    classes += 1
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions += 1
                    if n.name in {
                        "train",
                        "fit",
                        "main",
                        "forward",
                        "evaluate",
                        "predict",
                        "transform",
                        "test",
                    }:
                        entries.append(n.name)
                if isinstance(n, ast.Call):
                    name = getattr(n.func, "attr", getattr(n.func, "id", ""))
                    if name in known:
                        dims = [
                            str(a.value)
                            for a in n.args[:2]
                            if isinstance(a, ast.Constant) and type(a.value) is int
                        ]
                        ops.append(name + ("(" + ", ".join(dims) + ")" if dims else ""))
        return f"{files} 份 Python，{lines} 行，{classes} 个类，{functions} 个函数。可识别入口 {'、'.join(dict.fromkeys(entries)) or '未声明'}。结构线索 {' → '.join(ops[:16]) or '无已知算子'}。仅静态分析。"
    text = path.read_text("utf-8-sig")
    if path.suffix in (".json", ".yml", ".yaml"):
        obj = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
        keys = [
            k
            for k in (
                "model",
                "dataset",
                "layers",
                "epochs",
                "batch_size",
                "optimizer",
                "lr",
                "training",
                "seed",
                "metrics",
            )
            if isinstance(obj, dict) and k in obj
        ]
        return f"配置文档，{len(text.splitlines())} 行，可识别字段 {'、'.join(keys) or '无'}。未执行。"
    return (
        f"说明文本，{len(text.splitlines())} 行。涉及 "
        + (
            "、".join(
                k
                for k in (
                    "模型",
                    "训练",
                    "推理",
                    "表征",
                    "loss",
                    "model",
                    "dataset",
                    "train",
                    "encoder",
                )
                if k in text.lower()
            )
            or "未识别的术语"
        )
        + "。未发送正文。"
    )


def _model_preview(folder, model, checkpoint, manifest, card, fit_inputs, report):
    """Only fit rows may influence a model preview or be summarized to the adviser."""
    if checkpoint in ("pt", "pth") and not manifest:
        raise ValueError("PT / PTH 权重需要同时提供 PyTorch 工程和可训练数据。")
    model_path = stage(folder, model, "model", project_state=bool(manifest))
    weights = None
    if model_path and checkpoint in ("npz", "safetensors"):
        try:
            weights = ordered_weights(model_path, card["n_features"])
        except ValueError:
            if not manifest:
                raise
    if weights:
        inputs = card["n_features"]
        shape = [list(w.shape) for w, _ in weights]
        out = card["n_classes"] or (inputs if card["task"] == "restoration" else 1)
        compatible = shape[0][0] == inputs and (
            len(shape) == 1 or shape[0][1] == shape[1][0]
        )
        model_info = " → ".join(map(str, [shape[0][0]] + [w[1] for w in shape]))
        if compatible:
            arrays = {
                f"{letter}{i}": v
                for i, pair in enumerate(weights)
                for letter, v in zip(("W", "b"), pair)
            }
            np.savez(folder / "checkpoint.npz", **arrays)
            z = fit_inputs[:512] @ weights[0][0] + weights[0][1]
            if len(shape) == 2:
                z = np.maximum(0, z)
            model_info += (
                f" · 首层拟合样本中无变化的坐标 {int(np.sum(z.std(0) < 1e-10))} 个"
            )
            if shape[-1][1] != out and not manifest:
                report.append("读出宽度与当前目标不匹配。只能用于观察表征。")
        elif not manifest:
            report.append("权重与输入或层间宽度不匹配。仅作材料参考。")
        if manifest:
            report.append(
                "下方为线性层预览。选择工程接管时，将按模型的实际参数名与形状严格匹配原权重。"
            )
        report.append("权重结构 " + model_info + "。")
        return shape, compatible, model_info
    if model_path:
        detail = f"PyTorch state_dict · {checkpoint}，仅在本机工程沙箱内严格匹配。"
        report.append(detail)
        return [], False, detail
    return [], False, None


def inspect_materials(folder, dataset, seed, data, model, code):
    if data:
        dataset = "npz"
    if dataset not in measure.DATASETS or (dataset == "npz" and not data):
        raise ValueError("请选择内置数据或上传 NPZ。")
    src = stage(folder, data, "data")
    if dataset == "npz":
        from .experiments.partitions import source_seed

        seed = source_seed(src, seed)
    card, parts = measure.prepare(dataset, seed, src)
    stats = card["fit_stats"]
    s = card["splits"]
    description = f"{card['n_samples']} 行 × {card['n_features']} 维" + (
        f"，{card['n_classes']} 类" if card["n_classes"] else ""
    )
    items = [
        dict(
            kind="data",
            name=Path(data.filename).name
            if data
            else measure.DATASETS[dataset]["title"],
            summary=description,
        )
    ]
    report = [
        f"**{description}**。拟合区 {s['fit']} 行，先导 {s['pilot']} 行，诊断 {s['diagnosis']} 行，留出 {s['target']} 行。",
        f"拟合区内，探查矩阵的中心化秩为 {stats['centered_rank']}，常量列 {stats['constant_columns']} 个。",
    ]
    if card["duplicate_rows"]:
        report.append(
            f"注意，特征重复行 {card['duplicate_rows']} 个。按行划分无法保证实体独立。"
        )
    if "class_counts" in stats:
        report.append(
            "拟合区各类数量为 " + "、".join(map(str, stats["class_counts"][:20])) + "。"
        )
    ext = Path(code.filename).suffix.lower() if code else None
    path = stage(folder, code, "code") if ext in (".py", ".zip") else None
    checkpoint = Path(model.filename).suffix.lower().lstrip(".") if model else None
    manifest = torch_project.describe(path, checkpoint) if path else None
    if card["task"] == "geometry":
        manifest = None
    shape, compatible, model_info = _model_preview(
        folder, model, checkpoint, manifest, card, parts["fit"]["X"], report
    )
    if model_info:
        items.append(
            dict(kind="model", name=Path(model.filename).name, summary=model_info)
        )
    code_shape = []
    if code:
        if ext in (".json", ".yaml", ".yml", ".md", ".txt"):
            content = code.file.read(2 * 1024**2 + 1)
            if len(content) > 2 * 1024**2:
                raise ValueError("文本材料上限 2 MiB。")
            path = folder / ("code" + ext)
            path.write_bytes(content)
        elif not path:
            raise ValueError("请上传 Python、Python ZIP、配置或说明文档。")
        detail = describe_code(path)
        if ext in (".zip", ".py") and card["task"] != "geometry":
            try:
                spec = inspect_code(path)
                inputs = card["n_features"]
                outputs = card["n_classes"] or (
                    inputs if card["task"] == "restoration" else 1
                )
                if spec["dimensions"] and all(
                    type(x) is int for row in spec["dimensions"] for x in row
                ):
                    bind(None, spec, inputs, outputs, False, False)
                    code_shape = spec["dimensions"]
                    report.append(
                        "可在实验沙箱重建代码声明的网络结构，以同一随机初值训练三组。"
                    )
            except ValueError:
                if not manifest:
                    report.append(
                        "无法将该代码的网络声明与输入和目标维度配对，仅供分析。"
                    )
        items.append(dict(kind="code", name=Path(code.filename).name, summary=detail))
        report.append(detail)
    facts = dict(
        task=card["task"],
        dataset=dataset,
        features=card["n_features"],
        classes=card["n_classes"],
        metrics=card["metrics"],
        samples=card["n_samples"],
        split_source=card.get("split_source"),
        splits=s,
        fit=stats,
        structure=[m["summary"] for m in items[1:]],
        shape=shape,
        code_shape=code_shape,
    )
    if manifest:
        facts["project"] = manifest
        report.append(
            "可选择本机 PyTorch 工程接管。启用后将向模型提供模块、签名与调用摘要，源码仅在本机隔离容器内导入。"
        )
    return dict(
        id=folder.name,
        dataset=dataset,
        seed=seed,
        task=card["task"],
        summary="\n\n".join(report),
        materials=items,
        messages=[],
        directions=[],
        run_id=None,
        model_compatible=compatible,
        facts=facts,
        usage={"requests": 0, "tokens": 0},
        updated_at=timestamp(),
    )
