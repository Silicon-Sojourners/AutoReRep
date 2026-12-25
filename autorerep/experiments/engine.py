"""Train-only projection fitting and frozen matched trials."""
import json

import numpy as np

from ..knowledge.cards import CARDS, CKA, MEANS, MI, NORM, PCA, STRATEGIES

METHODS = {k: v.title for k, v in CARDS.items()}
ROLES = ("specialist", "baseline", "confirmation")


def protocol(card, kind, methods, *, fraction=.5, round_id=1):
    strategy = methods.get("strategy") or (
        "subspace" if methods["specialist"] in (PCA, MEANS) else "channel")
    main, check, random_control = STRATEGIES[strategy]
    if (methods["baseline"] != NORM or
            {methods["specialist"], methods["confirmation"]} != {main, check}):
        raise ValueError("主方法、基线、复核需要对应同一策略的三个不同实现。")
    if not 0 < fraction < 1:
        raise ValueError("保留比例应在 0 与 1 之间。")
    split = {"hypothesis": "diagnostic", "intervention": "target"}[kind]
    width = card["n_features"]
    rank = min(width - 1, max(1, round(width * fraction)))
    return dict(kind=kind, methods={role: methods[role] for role in ROLES},
                strategy=strategy, controls=[random_control, "label_permutation"],
                dataset=card["dataset"], model=card["model"], site=card["site"],
                seed=card["seed"], round_id=int(round_id),
                width=width, rank=rank, fraction=fraction, split=split,
                sample_size=card["splits"][split], repeats=16, bootstrap=1000,
                margin_pp=2., metric="配对交叉熵差值（nat）",
                criteria=[
                    "主方法交叉熵优于读出范数基线和等秩随机对照，复核优于随机对照。",
                    "监督方法优于置换训练标签后重新拟合的同一方法。",
                    "以上优势的配对 bootstrap 95% 区间下界均须大于 0。",
                    "原模型和基线优于多数类，主方法相对原模型准确率差区间下界不低于 −2 pp。",
                ],
                stopping="同一任务仅使用一次独立目标集，结果不参与方向选择。")


def _channels(width, selected):
    axes = np.zeros((width, len(selected)))
    axes[selected, np.arange(len(selected))] = 1.
    return axes


def _quantile_bins(z):
    edges = np.quantile(z, np.arange(1, 8) / 8, axis=0)
    return (z[:, None, :] > edges[None, :, :]).sum(axis=1)


def _basis(method, z, y, w, rank, seed, bins=None):
    """Return D × rank orthonormal axes. z is centered on the fit split."""
    width = z.shape[1]
    if method == PCA:
        _, s, v = np.linalg.svd(z, full_matrices=False)
        if rank > len(s) or s[rank - 1] <= s[0] * max(z.shape) * np.finfo(s.dtype).eps:
            raise ValueError("保留秩超过拟合样本的有效秩。")
        return v[:rank].T
    if method == MEANS:
        means = np.stack([z[y == j].mean(0) for j in range(w.shape[1])])
        _, s, v = np.linalg.svd(means, full_matrices=False)
        r = min(rank, len(means) - 1, int((s > s[0] * 1e-10).sum()))
        # Equal rank, with nuisance axes drawn without using any validation data.
        noise = np.random.default_rng(seed).normal(size=(width, rank - r))
        axes = np.column_stack([v[:r].T, noise])
        return np.linalg.qr(axes)[0]
    if method == NORM:
        score = np.linalg.norm(w, axis=1)
    elif method == MI:
        if bins is None:
            bins = _quantile_bins(z)
        p = np.zeros((width, 8, w.shape[1]))
        np.add.at(p, (np.arange(width), bins, y[:, None]), 1.)
        p /= len(z)
        independent = p.sum(1, keepdims=True) * p.sum(2, keepdims=True)
        nonzero = p > 0
        p[nonzero] *= np.log(p[nonzero] / independent[nonzero])
        score = p.sum((1, 2))
    elif method == CKA:
        labels = np.eye(w.shape[1])[y]
        labels -= labels.mean(0)
        norm = (z * z).sum(0) * np.linalg.norm(labels.T @ labels)
        valid = (norm > 0) & (np.ptp(z, axis=0) > 0)
        if valid.sum() < rank:
            raise ValueError("CKA 可比较的非恒定通道不足。")
        score = np.divide(((z.T @ labels) ** 2).sum(1), norm,
                          out=np.full(width, -np.inf), where=valid)
    else:
        raise ValueError(f"没有数值实现 {method}")
    top = np.argsort(-score, kind="stable")[:rank]
    return _channels(width, top)


def _records(root, p):
    with np.load(root / "model.npz") as model:
        z, y, w, b = (model[key] for key in ("z", "y", "W", "b"))
        if p["kind"] == "intervention":
            with np.load(root / "target.npz") as data:
                test, truth, ids = (data[k] for k in ("x", "y", "ids"))
            if "input_weights" in model:
                test = np.maximum(test @ model["input_weights"] + model["input_bias"], 0)
            if np.intersect1d(ids, model["diag_ids"]).size:
                raise ValueError("目标样本与诊断样本重叠。")
        else:
            test, truth, ids = model["z_diag"], model["y_diag"], model["diag_ids"]
        if np.intersect1d(ids, model["train_ids"]).size or len(np.unique(ids)) != len(ids):
            raise ValueError("评估样本重复或与拟合样本重叠。")
    if len(truth) != p["sample_size"] or z.shape[1] != p["width"]:
        raise ValueError("样本数或表征维度与协议不匹配。")
    return z, y, w, b, test, truth, ids


def _raw(root, p):
    z, y, w, b, test, truth, ids = _records(root, p)
    center = z.mean(0)
    z -= center
    width, rank = p["width"], p["rank"]
    methods = p["methods"]
    # Label permutations leave the feature bins unchanged. Each independent audit
    # rebuilds its own bins from the archived fit split.
    bins = _quantile_bins(z) if MI in methods.values() else None
    centered = test - center
    intercept = center @ w + b

    def project(axes):
        return centered @ axes @ (axes.T @ w) + intercept

    raw = dict(truth=truth, ids=ids, original=test @ w + b)
    for role in ROLES:
        axes = _basis(methods[role], z, y, w, rank, p["seed"], bins)
        raw[role + "_axes"] = axes
        raw[role] = project(axes)

    rng = np.random.default_rng(p["seed"] + 1)
    random, shuffled = [], []
    supervised = next(role for role in ("specialist", "confirmation")
                      if CARDS[methods[role]].supervised)
    for _ in range(p["repeats"]):
        if p["strategy"] == "subspace":
            axes = np.linalg.qr(rng.normal(size=(width, rank)))[0]
        else:
            axes = _channels(width, rng.choice(width, rank, replace=False))
        random.append(project(axes))
        shuffled.append(project(_basis(methods[supervised], z, rng.permutation(y), w, rank, p["seed"], bins)))
    raw["random"] = np.stack(random)
    raw["permuted"] = np.stack(shuffled)
    if p["strategy"] == "channel":
        raw["permuted_confirmation"] = np.stack([
            project(_basis(methods["confirmation"], z, rng.permutation(y), w, rank, p["seed"], bins))
            for _ in range(p["repeats"])])
    return raw


def stem(p):
    return f"{p['kind']}-{int(p['round_id'])}"


def verify(root, p):
    card = json.loads((root / "card.json").read_text(encoding="utf-8"))
    expected = protocol(card, p["kind"], p["methods"], fraction=p["fraction"], round_id=p["round_id"])
    if p != expected:
        raise ValueError("执行参数与任务卡或预设协议不一致。")
