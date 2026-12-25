"""Inspect project structure on the host, send Python modules only to the local guest."""

import ast
import json
import re
from io import BytesIO
from pathlib import PurePosixPath
from stat import S_ISLNK
from zipfile import ZipFile

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load_file

from .imports import _sources

_PRIVATE = re.compile(
    r"(^|/)(?:\.env(?:\.[^/]*)?|\.git|\.ssh|\.aws|\.apikey|id_(?:rsa|ed25519)|"
    r"(?:credentials?|secrets?|passwords?|api[_-]?keys?)(?:\.[^/]*)?|[^/]+\.(?:pem|key|p12|pfx))(/|$)",
    re.IGNORECASE,
)
_TRAIN = re.compile(
    r"loss$|cross_entropy|mse_loss|AdamW?|SGD|RMSprop|Adagrad|Adadelta|RAdam|"
    r"Loader$|Scheduler$|LR$|backward|zero_grad|step|clip_grad_norm_|normalize|transform|reshape|view",
    re.IGNORECASE,
)
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SETTING = re.compile(
    r"(lr|learning_rate|decay|momentum|batch|epoch|width|depth|channels|classes|dim|size|heads|layers|dropout|stride|padding|features|scale|seed|eps|steps)",
    re.IGNORECASE,
)
_ARITHMETIC = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Pow: "**",
    ast.MatMult: "@",
}


def sources(path):
    """Never extract a user ZIP on the host. Resolve one optional repository wrapper."""
    if path.suffix == ".py":
        return {"project.py": next(_sources(path))[1].decode("utf-8-sig")}
    with ZipFile(path) as archive:
        seen = set()
        for item in archive.infolist():
            name = item.orig_filename.rstrip("/")
            if (
                name.casefold() in seen
                or "\\" in name
                or ":" in name
                or "\x00" in name
                or name.count("/") > 32
                or any(p in {"", ".", ".."} for p in name.split("/"))
                or S_ISLNK(item.external_attr >> 16)
            ):
                raise ValueError("工程压缩包含歧义路径、链接或同名文件。")
            if _PRIVATE.search(name):
                raise ValueError("请从压缩包移除密钥、凭据、环境或版本管理目录。")
            seen.add(name.casefold())
    files = {name: src.decode("utf-8-sig") for name, src in _sources(path)}

    def imported(top):
        return any(
            re.search(rf"^\s*(?:from|import)\s+{re.escape(top)}\b", text, re.MULTILINE)
            for text in files.values()
        )

    # Preserve real package boundaries, including projects using a src/ namespace.
    while len({s.split("/")[0] for s in files}) == 1:
        top = next(iter(files)).split("/")[0]
        if (
            "/" not in next(iter(files))
            or top == "src"
            or (top.isidentifier() and (top + "/__init__.py" in files or imported(top)))
        ):
            break
        files = {s.split("/", 1)[1]: src for s, src in files.items()}
    strip_src = "src/__init__.py" not in files and not imported("src")
    # A package zipped from inside its own directory needs a parent for relative imports.
    root_package = "__init__.py" in files and (
        len(files) == 1
        or any(
            "/" not in file and re.search(r"^\s*from\s+\.", text, re.MULTILINE)
            for file, text in files.items()
        )
    )
    normalized = {}
    modules = set()
    for name, src in files.items():
        if strip_src:
            name = name.removeprefix("src/")
        if root_package:
            name = "project/" + name
        parts = PurePosixPath(name).with_suffix("").parts
        if not all(p.isidentifier() and len(p) <= 128 for p in parts) or len(parts) > 24:
            raise ValueError("请用有效的 Python 包名和模块名，并移除无关脚本。")
        file = PurePosixPath(name).with_suffix(".py").as_posix()
        module = file.casefold().removesuffix(".py").removesuffix("/__init__")
        if module in modules:
            raise ValueError("压缩包包含同名包和模块，无法唯一定位入口。")
        modules.add(module)
        normalized[file] = src
    return normalized


def _name(node):
    if isinstance(node, ast.Name):
        return node.id[:80]
    if isinstance(node, ast.Attribute):
        parent = _name(node.value)
        return (parent + "." if parent else "") + node.attr[:80]
    return ""


def _symbol(node):
    """Deliberately omit string values, docs, user paths and arbitrary expressions."""
    if isinstance(node, ast.Constant):
        if type(node.value) in (int, float) and abs(node.value) <= 1e9:
            return str(node.value)
        if node.value is None or type(node.value) is bool:
            return str(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return "-" + _symbol(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        return ("(" + _symbol(node.left) + _ARITHMETIC[type(node.op)] + _symbol(node.right) + ")")[:120]
    if isinstance(node, ast.Subscript):
        return (_symbol(node.value) + "[" + _symbol(node.slice) + "]")[:120]
    if isinstance(node, ast.Slice):
        return (
            (_symbol(node.lower) if node.lower else "") + ":" + (_symbol(node.upper) if node.upper else "")
        )
    if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) <= 6:
        return "(" + ",".join(_symbol(a) for a in node.elts) + ")"
    if isinstance(node, ast.Call):
        return (_name(node.func) or "?") + "(…)"
    return _name(node) or "?"


def _signature(node):
    a = node.args
    args = a.posonlyargs + a.args
    defaults = [None] * (len(args) - len(a.defaults)) + a.defaults
    params = [
        k.arg + ("=" + _symbol(v) if v else "")
        for k, v in zip(args, defaults)
        if k.arg not in ("self", "cls")
    ]
    if a.vararg:
        params.append("*" + a.vararg.arg)
    elif a.kwonlyargs:
        params.append("*")
    params.extend(k.arg + ("=" + _symbol(v) if v else "") for k, v in zip(a.kwonlyargs, a.kw_defaults))
    if a.kwarg:
        params.append("**" + a.kwarg.arg)
    return (node.name + "(" + ", ".join(params) + ")")[:300]


def _describe(name, text):
    tree = ast.parse(text)
    if any(
        isinstance(n, (ast.Assign, ast.AnnAssign))
        and isinstance(n.value, ast.Constant)
        and n.value.value
        and re.search(
            r"(api_?key|password|access_?token|private_?key|secret)$",
            _name(n.targets[0] if isinstance(n, ast.Assign) else n.target),
            re.IGNORECASE,
        )
        for n in ast.walk(tree)
    ):
        raise ValueError("请先移除源码中可能包含的明文凭据常量。")
    module = name.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
    entry = {
        "module": module,
        "classes": [],
        "functions": [],
        "imports": [],
        "constants": [],
        "instances": [],
        "calls": [],
    }
    for n in tree.body:
        if isinstance(n, ast.ClassDef):
            entry["classes"].append(
                {
                    "name": n.name,
                    "bases": [_name(b) for b in n.bases],
                    "methods": [_signature(m) for m in n.body if isinstance(m, _FUNCS)][:20],
                }
            )
        elif isinstance(n, _FUNCS):
            entry["functions"].append(_signature(n))
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            prefix = (
                ("." * n.level + (n.module or "") + "." if n.module else "." * n.level)
                if isinstance(n, ast.ImportFrom)
                else ""
            )
            entry["imports"].extend(
                prefix + a.name + (" as " + a.asname if a.asname else "") for a in n.names
            )
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            key = _name(n.targets[0] if isinstance(n, ast.Assign) else n.target)
            if isinstance(n.value, ast.Call):
                fn = _name(n.value.func).rsplit(".", 1)[-1]
                if fn[:1].isupper():
                    entry["instances"].append(f"{key}:{fn}")
            elif _SETTING.search(key) and isinstance(n.value, ast.Constant) and _symbol(n.value) != "?":
                entry["constants"].append(f"{key}={_symbol(n.value)}")

    operators, training = [], []

    def visit(node, scope="", target=""):
        if isinstance(node, (_FUNCS, ast.ClassDef)):
            scope = (scope + "." if scope else "") + node.name
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            key = _name(node.targets[0] if isinstance(node, ast.Assign) else node.target)
            if (
                scope
                and _SETTING.search(key)
                and isinstance(node.value, ast.Constant)
                and _symbol(node.value) != "?"
                and len(entry["calls"]) < 80
            ):
                entry["calls"].append(f"{scope}: {key}={_symbol(node.value)}")
            visit(node.value, scope, key)
            return
        if node is None:
            return
        for child in ast.iter_child_nodes(node):
            visit(child, scope)
        if len(entry["calls"]) >= 80:
            return
        prefix = (scope + ": " if scope else "") + (target + "=" if target else "")
        if isinstance(node, (ast.BinOp, ast.Subscript)) and (target or scope.endswith(".forward")):
            entry["calls"].append((prefix + _symbol(node))[:250])
        if not isinstance(node, ast.Call):
            return
        fn = _name(node.func)
        short = fn.rsplit(".", 1)[-1]
        if not short or short in {"print", "open", "getenv", "save", "load", "write", "read"}:
            return
        if short[:1].isupper():
            operators.append(short)
        if _TRAIN.search(short):
            training.append(short)
        args = [_symbol(a) for a in node.args[:10]]
        args.extend(k.arg + "=" + _symbol(k.value) for k in node.keywords[:12] if k.arg)
        entry["calls"].append((prefix + fn + "(" + ", ".join(args) + ")")[:250])

    visit(tree)
    return entry, operators, training


def describe(path, checkpoint=None, *, details=False):
    modules, operators, training = [], [], []
    for name, source in sources(path).items():
        entry, ops, train = _describe(name, source)
        if name != "__init__.py":
            modules.append(entry)
        operators.extend(ops)
        training.extend(train)
    available = any(m["imports"] and any("torch" in i.split(".")[0] for i in m["imports"]) for m in modules)
    models = sum(
        any(m.startswith("forward(") for m in c["methods"]) or any(b.endswith("Module") for b in c["bases"])
        for e in modules
        for c in e["classes"]
    )
    if not available and not models and "Sequential" not in operators:
        return None
    # Only framework names and counts are visible before the user selects project execution.
    summary = {
        "files": len(modules),
        "models": models,
        "operators": list(
            dict.fromkeys(
                op
                for op in operators
                if re.fullmatch(
                    r"(?:Conv(?:Transpose)?[123]d|Linear|Sequential|ModuleList|ModuleDict|BatchNorm[123]d|LayerNorm|GroupNorm|ReLU|GELU|Sigmoid|Softmax|Dropout|Flatten|Embedding|MultiheadAttention|Transformer(?:Encoder|Decoder)?(?:Layer)?|(?:Adaptive)?(?:Avg|Max)Pool[123]d|LSTM|GRU|RNN)",
                    op,
                )
            )
        ),
        "training": list(
            dict.fromkeys(
                op
                for op in training
                if _TRAIN.fullmatch(op)
                or op
                in {
                    "DataLoader",
                    "CrossEntropyLoss",
                    "MSELoss",
                    "L1Loss",
                    "SmoothL1Loss",
                    "BCEWithLogitsLoss",
                    "StepLR",
                    "CosineAnnealingLR",
                }
            )
        ),
        "checkpoint": checkpoint,
    }
    if details:
        # Keep actual code private. Limit even adversarially large manifests.
        modules.sort(key=lambda e: (not bool(e["classes"] or e["instances"]), not bool(e["calls"])))
        selected = []
        budget = 26000
        for entry in modules:
            size = len(json.dumps(entry, ensure_ascii=False))
            if size <= budget:
                selected.append(entry)
                budget -= size
        if not selected:
            raise ValueError("工程入口过多，请仅提交相关网络和训练文件。")
        summary.update(modules=selected, omitted=len(modules) - len(selected))
    return summary


def state_path(folder):
    return next(
        (
            folder / ("model" + ext)
            for ext in (".pth", ".pt", ".safetensors", ".npz")
            if (folder / ("model" + ext)).is_file()
        ),
        None,
    )


def project_path(folder):
    return folder / ("code.zip" if (folder / "code.zip").is_file() else "code.py")


def payload(folder):
    """Byte arrays travel in the existing numeric input channel; never in a model prompt."""
    blob = json.dumps(sources(project_path(folder)), ensure_ascii=False).encode()
    result = {"project_files": np.frombuffer(blob, dtype=np.uint8)}
    path = state_path(folder)
    if path:
        if path.suffix == ".safetensors":
            try:
                arrays = load_file(str(path))
                buf = BytesIO()
                np.savez(buf, **arrays)
                raw = buf.getvalue()
            except (SafetensorError, ValueError, TypeError, KeyError) as exc:
                raise ValueError("无法读取工程 Safetensors。") from exc
        else:
            raw = path.read_bytes()
        result["project_weights"] = np.frombuffer(raw, dtype=np.uint8)
        result["project_format"] = np.array(int(path.suffix in (".pt", ".pth")), dtype=np.uint8)
    return result
