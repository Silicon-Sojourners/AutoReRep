"""Read parameter arrays and a small declarative subset of torch.nn.Sequential.

Source files are never imported, executed, extracted, or sent to a model here.
"""

import ast
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load_file


def _tensor(x):
    if x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError("模型参数必须是有限实数。")
    return np.asarray(x, dtype=np.float64)


def _linear(w, b, *, transpose=False):
    w, b = _tensor(w), _tensor(b)
    if transpose:
        w = w.T
    if w.ndim != 2 or not all(w.shape) or b.shape != (w.shape[1],):
        raise ValueError("检查线性层的二维权重和一维偏置，偏置长度须等于输出宽度。")
    return w, b


def _decode(tensors):
    if set(tensors) in ({"W0", "b0"}, {"W0", "b0", "W1", "b1"}):
        return [_linear(tensors[f"W{i}"], tensors[f"b{i}"]) for i in range(len(tensors) // 2)]
    if "W" in tensors:
        if "b" not in tensors or ("input_weights" in tensors) != ("input_bias" in tensors):
            raise ValueError("NPZ 权重需要 W 和 b，隐藏层需要 input_weights 和 input_bias。")
        output = _linear(tensors["W"], tensors["b"])
        if "input_weights" in tensors:
            return [_linear(tensors["input_weights"], tensors["input_bias"]), output]
        return [output]
    # Torch weights are stored as [output, input]. Never deserialize pickle.
    names = sorted(k for k in tensors.keys() if k == "weight" or k.endswith(".weight"))
    if len(names) not in (1, 2):
        raise ValueError("支持一个线性头，或 Linear → ReLU → Linear 的一对线性层。")
    layers = []
    for name in names:
        w = tensors[name]
        b = tensors.get(name.removesuffix("weight") + "bias")
        if b is None:
            raise ValueError(f"未找到 {name} 的配套偏置。")
        layers.append(_linear(w, b, transpose=True))
    return layers


def read_weights(path):
    path = Path(path)
    try:
        if path.suffix.lower() == ".safetensors":
            return _decode(load_file(str(path)))
        if path.suffix.lower() == ".npz":
            with ZipFile(path) as archive:
                if sum(f.file_size for f in archive.infolist()) > 512 * 1024**2:
                    raise ValueError("模型 NPZ 解压后超过 512 MiB。")
            with np.load(path, allow_pickle=False) as tensors:
                return _decode(tensors)
    except (SafetensorError, KeyError, TypeError, BadZipFile, EOFError, OSError, RuntimeError) as exc:
        raise ValueError("无法读取模型，请提供包含实数线性层参数的 NPZ 或 Safetensors。") from exc
    raise ValueError("模型仅支持 .npz 或 .safetensors。")


def ordered_weights(path, inputs):
    layers = read_weights(path)
    if len(layers) == 2:

        def connects(a, b):
            return a[0].shape[0] == inputs and a[0].shape[1] == b[0].shape[0]

        if not connects(*layers) and connects(*reversed(layers)):
            layers.reverse()
    return layers


def _sources(path):
    budget = 2 * 1024**2
    if path.suffix.lower() == ".py":
        if path.stat().st_size > budget:
            raise ValueError("Python 源码总量须在 2 MiB 以内。")
        yield path.name, path.read_bytes()
    elif path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            files = [f for f in archive.infolist() if f.filename.lower().endswith(".py")]
            if not files or len(files) > 128 or sum(f.file_size for f in files) > budget:
                raise ValueError("ZIP 须含 1–128 个 .py 文件，源码总量不超过 2 MiB。")
            for item in files:
                yield item.filename, archive.read(item)
    else:
        raise ValueError("代码仅支持 .py 或包含 Python 源码的 .zip。")


def _name(node):
    return getattr(node, "attr", getattr(node, "id", ""))


def _dimension(node, position, keyword):
    arg = next((k.value for k in node.keywords if k.arg == keyword), None)
    if arg is None and len(node.args) > position:
        arg = node.args[position]
    if isinstance(arg, ast.Constant) and type(arg.value) is int:
        return arg.value
    if isinstance(arg, (ast.Name, ast.Attribute)):
        return None
    raise ValueError("Linear 的输入、输出宽度应为整数或可通过权重确定的变量。")


def inspect_code(path):
    files, symbols, layers, dims = [], [], [], []
    try:
        for name, source in _sources(Path(path)):
            tree = ast.parse(source.decode("utf-8-sig"), filename=name)
            files.append(name)
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.append(node.name)
                if not isinstance(node, ast.Call) or _name(node.func) != "Sequential":
                    continue
                if layers:
                    raise ValueError("发现多处 Sequential 定义，请单独提供要研究的模型定义。")
                parts = list(node.args)
                layers = [_name(arg.func) if isinstance(arg, ast.Call) else "?" for arg in parts]
                if layers[:1] == ["Flatten"]:
                    if parts[0].args or parts[0].keywords:
                        raise ValueError("仅支持样本维不变的默认 Flatten()。")
                    layers, parts = layers[1:], parts[1:]
                if layers not in (["Linear"], ["Linear", "ReLU", "Linear"]):
                    raise ValueError(
                        "可识别的 Sequential 为 Linear 或 Linear → ReLU → Linear，可前置 Flatten。"
                    )
                for part in parts:
                    if _name(part.func) == "Linear":
                        bias = next((k.value for k in part.keywords if k.arg == "bias"), None)
                        if len(part.args) > 2:
                            bias = part.args[2]
                        if bias is not None and not (isinstance(bias, ast.Constant) and bias.value is True):
                            raise ValueError("当前执行器需要有偏置项的 Linear 层。")
                        dims.append(
                            [_dimension(part, 0, "in_features"), _dimension(part, 1, "out_features")]
                        )
    except SyntaxError as exc:
        raise ValueError(f"Python 语法错误，位置 {exc.filename} 第 {exc.lineno} 行。") from None
    except (UnicodeError, RecursionError, BadZipFile, RuntimeError, OSError) as exc:
        raise ValueError("读取代码失败，请提供 UTF-8 Python 源码或未加密的 ZIP。") from exc
    return dict(
        files=files,
        symbols=symbols[:100],
        layers=layers,
        dimensions=dims,
        matched=False,
        summary="只记录源码结构，未识别到 Sequential。模型计算沿用选定的参数或内置结构。",
    )


def bind(weights, code, width, classes, is_rep, embedded):
    """Match literal layer declarations against data and tensors. Return hidden width or None."""
    if weights and embedded:
        raise ValueError("数据已有 W、b，请移除重复的模型权重。")
    dims = code["dimensions"] if code else []
    hidden = None if is_rep else 48
    if weights:
        if len(weights) == 2:
            first, last = [layer[0].shape for layer in weights]
            if not (first[0] == width and first[1] == last[0] and last[1] == classes):
                weights.reverse()
        hidden = weights[0][0].shape[1] if len(weights) == 2 else None
    elif dims:
        hidden = (
            next((d for d in (dims[0][1], dims[1][0]) if d is not None), None) if len(dims) == 2 else None
        )
        if len(dims) == 2 and (hidden is None or hidden > 4096):
            raise ValueError("请指定不超过 4096 的隐藏层宽度，或导入对应的已训练权重。")
    if hidden is not None and (hidden < 2 or is_rep):
        raise ValueError("隐藏层宽度至少为 2。含隐藏层时请提供 X，已有 Z 表征只需线性头。")
    expected = [(width, classes)] if hidden is None else [(width, hidden), (hidden, classes)]
    if weights and [w.shape for w, _ in weights] != expected:
        raise ValueError(f"权重与数据不匹配，请核对输入宽度 {width}、类别数 {classes} 和层间维度。")
    if dims:
        if len(dims) != len(expected) or any(
            d is not None and d != actual
            for declared, observed in zip(dims, expected)
            for d, actual in zip(declared, observed)
        ):
            raise ValueError(f"代码与当前数据或权重不匹配，期望的线性层形状为 {expected}。")
        source = "使用导入的权重" if weights or embedded else "在拟合集上训练参数"
        code.update(
            matched=True, summary=f"已静态匹配 {' → '.join(code['layers'])}，{source}。未执行上传的源码。"
        )
    return hidden
