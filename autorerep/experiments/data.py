"""Small local classification studies. Keep the target examples out of all pilots."""

import gzip
import json
import os
from pathlib import Path
import struct

import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from .partitions import declared_indices, source_seed


def _kmnist_dir():
    if where := os.getenv("AUTOREREP_KMNIST_DIR"):
        return Path(where)
    return (Path(__file__).resolve().parents[3] / "Experiment/01_Challenge_Suite/assets"
            / "autorerep14_assets_20260729/staging/datasets/AutoReRep14__KMNIST/raw")


_KM_FILES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz")


def kmnist_available():
    return all((_kmnist_dir() / name).is_file() for name in _KM_FILES)


def _kmnist(seed):
    if not kmnist_available():
        raise ValueError("未找到 KMNIST 的两个训练集 IDX 文件，请设置 AUTOREREP_KMNIST_DIR。")
    with gzip.open(_kmnist_dir() / _KM_FILES[0]) as f:
        magic, n, h, w = struct.unpack(">IIII", f.read(16))
        if magic != 2051 or (h, w) != (28, 28):
            raise ValueError("KMNIST 图像头应为 28×28 IDX。")
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, h * w)
    with gzip.open(_kmnist_dir() / _KM_FILES[1]) as f:
        if struct.unpack(">II", f.read(8)) != (2049, n):
            raise ValueError("KMNIST 标签与图像记录数不一致。")
        labels = np.frombuffer(f.read(), dtype=np.uint8).reshape(n)
    return images / 255., labels, np.arange(n)


def _input(dataset, seed, npz_path):
    if dataset == "digits":
        x, y = load_digits(return_X_y=True)
        return x / 16., y, np.arange(len(y)), False, None
    if dataset == "kmnist":
        return *_kmnist(seed), False, None
    if dataset != "npz" or not npz_path:
        raise ValueError("请选择 digits、kmnist，或提供 .npz 数据文件。")
    with np.load(npz_path, allow_pickle=False) as source:
        if "task" in source and str(source["task"].item()).strip().lower() != "classification":
            raise ValueError("压缩诊断仅支持分类，不会改写原任务类型。")
        if ("X" in source) == ("Z" in source) or "y" not in source:
            raise ValueError("NPZ 需要 X 与 y，或 Z 与 y，可另附线性头 W 和 b。")
        is_rep = "Z" in source
        x, y = source["Z" if is_rep else "X"].astype(float), source["y"]
        if ("W" in source) != ("b" in source) or ("W" in source and not is_rep):
            raise ValueError("W 与 b 必须配套，并使用 Z 表征。")
        head = (source["W"].astype(float), source["b"].astype(float)) if "W" in source else None
        return x, y, np.arange(len(y)), is_rep, head


def _head(z, y, classes, head, seed):
    if head is not None:
        w, b = head
        if w.shape != (z.shape[1], classes) or b.shape != (classes,):
            raise ValueError("请按 y 标签的升序提供 W[特征数,类别数] 与 b[类别数]。")
        if not (np.isfinite(w).all() and np.isfinite(b).all()):
            raise ValueError("W 和 b 需要有限数值。")
        return w, b, "外部表征与固定线性头"
    probe = LogisticRegression(max_iter=600, random_state=seed).fit(z, y)
    w, b = probe.coef_.T, probe.intercept_
    if classes == 2:
        w = np.column_stack([np.zeros(z.shape[1]), w])
        b = np.r_[0., b]
    return w, b, "外部表征与训练集逻辑回归探针"


def prepare(root: Path, dataset: str, seed=None, *, npz_path=None, weights=None, code=None):
    """Train one fixed readout. Only transform held-out inputs at the target trial."""
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    if (root / "card.json").exists():
        raise ValueError("该目录已有任务卡。请为新任务创建独立目录。")
    if dataset != "npz" and seed is None:
        seed = 17
    x, labels, ids, is_rep, head = _input(dataset, seed, npz_path)
    if x.ndim != 2 or labels.shape != (len(x),) or x.shape[1] < 2:
        raise ValueError("需要逐行配对的二维矩阵 [N,D] 与标签 [N]，D 至少为 2。")
    if not np.isfinite(x).all() or (labels.dtype.kind in "fc" and not np.isfinite(labels).all()):
        raise ValueError("输入包含缺失或非有限值。")
    names, y, counts = np.unique(labels, return_inverse=True, return_counts=True)
    assigned = (
        declared_indices(npz_path, len(x), ("fit", "diagnosis", "target"))
        if dataset == "npz" else None
    )
    if dataset == "npz":
        if assigned is None:
            raise ValueError("压缩诊断需要原数据中的 fit、diagnosis、target 三个独立分区。")
        seed = source_seed(npz_path, seed)
        if not weights and head is None:
            raise ValueError("请提供已训练权重，或在 Z、y 中附上固定线性头 W、b。不会创建替代模型。")
        if weights and len(weights) > 1 and not (code and code.get("dimensions")):
            raise ValueError("多层权重需要对应的原模型定义。无法仅凭权重推断激活函数。")
    if len(names) < 2 or (assigned is None and counts.min() < 5):
        raise ValueError("分层留出需要至少两个类别，每类至少 5 条记录。")
    hidden = None if is_rep else 48
    if weights or code:
        from ..materials.imports import bind
        hidden = bind(weights, code, x.shape[1], len(names), is_rep, head is not None)
    model_source = "imported" if weights else "embedded" if head else "trained"
    if assigned is None:
        train, hold = train_test_split(np.arange(len(x)), test_size=.4, stratify=y, random_state=seed)
        diag, target = train_test_split(hold, test_size=.5, stratify=y[hold], random_state=seed)
    else:
        train, diag, target = (assigned[k] for k in ("fit", "diagnosis", "target"))
        if len(np.unique(y[train])) != len(names):
            raise ValueError("原训练区未覆盖全部类别，无法建立匹配的分类头。")
    params = {}
    with threadpool_limits(1):
        if hidden is None:
            z, zd = x[train], x[diag]
            w, b, model = _head(z, y[train], len(names), weights[-1] if weights else head, seed)
            if not is_rep:
                model = model.replace("外部表征", "输入表征")
        else:
            if weights:
                (u, a), (w, b) = weights
            else:
                mlp = MLPClassifier(hidden_layer_sizes=(hidden,), max_iter=120, tol=.0005,
                                    learning_rate_init=.005, random_state=seed)
                mlp.fit(x[train], y[train])
                u, w = mlp.coefs_
                a, b = mlp.intercepts_
                if len(names) == 2:
                    w, b = np.column_stack([np.zeros(hidden), w]), np.r_[0., b]
                params["training_loss"] = mlp.loss_curve_
            z, zd = np.maximum(x[train] @ u + a, 0), np.maximum(x[diag] @ u + a, 0)
            model = f"ReLU MLP · {x.shape[1]} → {hidden} → {len(names)}"
            params.update(input_weights=u, input_bias=a, x_train=x[train], x_diag=x[diag])
        if not (np.isfinite(z @ w + b).all() and np.isfinite(zd @ w + b).all()):
            raise ValueError("当前权重和输入组合出现非有限输出，请核对输入缩放。")
    np.savez(root / "model.npz", **params, z=z, y=y[train], train_ids=ids[train], W=w, b=b,
             z_diag=zd, y_diag=y[diag], diag_ids=ids[diag], label_order=names)
    np.savez(root / "target.npz", x=x[target], y=y[target], ids=ids[target])
    card = dict(dataset=dataset, model=model, site="Z" if hidden is None else "hidden.relu", seed=seed,
                input_dim=x.shape[1], parameters=w.size + b.size + (u.size + a.size if hidden else 0),
                model_source=model_source,
                split_source="supplied" if assigned is not None else "generated",
                n_samples=len(y), n_features=z.shape[1], n_classes=len(names),
                paired=True, labels=True, modifiable=True, linear_head=True,
                splits=dict(train=len(train), diagnostic=len(diag), target=len(target)),
                provenance={"digits": "sklearn.datasets.load_digits / 16",
                            "kmnist": "完整 KMNIST 训练集 / 255，内部划分，未使用官方测试集",
                            "npz": "用户 NPZ，保留原始分区"}[dataset],
                environment={"numpy": np.__version__, "scikit-learn": sklearn.__version__})
    if code:
        card["code"] = code
    if model_source == "imported":
        card["provenance"] += "。使用导入权重，需要自行核对其训练数据与评估样本是否独立。"
    (root / "card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    return card


def prerequisite(root: Path, card: dict):
    """Small train-only pilot: identify applicability, not hypothesis evidence."""
    with np.load(Path(root) / "model.npz") as model:
        z, y, w, b = (model[key] for key in ("z", "y", "W", "b"))
        ids = model["train_ids"]
    finite = bool(np.isfinite(z).all() and np.isfinite(w).all() and np.isfinite(b).all())
    with threadpool_limits(1):
        rank = int(np.linalg.matrix_rank(z - z.mean(0))) if finite else 0
        accuracy = float(np.mean((z @ w + b).argmax(1) == y))
    checks = {
        "nondegenerate": ("表征非退化", rank >= 2),
        "finite": ("表征与读出头数值有限", finite),
        "sample_size_ok": ("训练及诊断样本量", len(y) >= 30 and card["splits"]["diagnostic"] >= 20),
        "aligned": ("样本索引唯一且与标签逐行配对", len(z) == len(y) == len(np.unique(ids))),
        "classes_present": ("训练集覆盖全部类别", len(np.unique(y)) == card["n_classes"]),
    }
    return {**{k: v for k, (_, v) in checks.items()}, "effective_rank": rank,
            "nonconstant_features": int((np.ptp(z, axis=0) > 0).sum()), "head_accuracy": accuracy,
            "checks": [dict(name=name, passed=ok, detail=f"训练集 n={len(y)}，秩={rank}")
                       for name, ok in checks.values()]}
