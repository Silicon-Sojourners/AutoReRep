"""Map the saved fit and diagnostic split to a coordinated visual model.

Diagnostic points retain their sample IDs across the network and method views.
The held-out input and intervention records are never opened here.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import entr, softmax
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from ..knowledge.cards import CARDS
from ..local import read_json


def _plane(fit, seed):
    """Fit axes only on training examples, including the all-constant edge case."""
    if not np.any(np.ptp(fit, axis=0)):
        return np.zeros((fit.shape[1], 2)), [0., 0.]
    solver = "randomized" if fit.size > 1_000_000 else "full"
    components = min(3, *fit.shape)
    pca = PCA(n_components=components, random_state=seed, svd_solver=solver).fit(fit)
    # An arbitrary null-space direction from a rank-deficient fit is not a valid third axis.
    if components == 3 and pca.singular_values_[2] <= pca.singular_values_[0]*max(fit.shape)*np.finfo(float).eps:
        components = 2
    return pca.components_[:components].T, pca.explained_variance_ratio_[:components].tolist()


def _points(coords, y, ids):
    return [[float(pair[0]), float(pair[1]), int(label), int(idx)]
            for pair, label, idx in zip(coords[:400], y, ids)]


def _layer(key, title, operation, fit, diag, y, ids, seed, params=0, input_dim=None):
    basis, variance = _plane(fit, seed)
    coords = (diag[:400] - fit.mean(axis=0)) @ basis
    # Preserve native coordinate order when all dimensions fit the preview.
    # Otherwise rank once using the fit split, never the diagnostic or held-out rows.
    channels = (np.arange(fit.shape[1]) if fit.shape[1] <= 16
                else np.argsort(-fit.var(axis=0), kind="stable")[:16])
    space = dict(channels=channels.tolist(), values=diag[:400, channels].tolist())
    if len(variance) == 3:
        space.update(pc3=variance[2], depth=coords[:, 2].tolist())
    view = dict(id=key, title=title, operation=operation, dim=diag.shape[1],
                input_dim=input_dim or fit.shape[1], parameters=params, variance=variance[:2], space=space,
                points=_points(coords, y, ids), mean=float(diag.mean()), std=float(diag.std()),
                zero_rate=float((diag == 0).mean()))
    return view, basis


def _neighborhood(values, y, previous=None):
    """Use full layer vectors and a common, bounded panel of diagnostic examples."""
    features = values[:400]
    n = len(features)
    k = min(5, n - 1)
    dist = cdist(features, features, metric="sqeuclidean")
    np.fill_diagonal(dist, np.inf)
    # Stable sort makes ties reproducible. Report ties at the kth boundary explicitly.
    order = np.argsort(dist, axis=1, kind="stable")
    near = order[:, :k]
    index = np.arange(n)
    ties = dist[index, order[:, k-1]] == dist[index, order[:, k]]
    same = y[near] == y[:n, None]
    overlap = None
    if previous is not None:
        prev = np.asarray(previous["indices"])
        overlap = float((near[:, :, None] == prev[:, None, :]).any(2).mean())
    counts = np.unique(y[:n], return_counts=True)[1]
    chance = float(counts @ (counts-1) / (n*(n-1)))
    return dict(indices=near.tolist(), k=k, count=n, agreement=float(same.mean()), chance=chance,
                ties=int(ties.sum()), overlap=overlap)


def _impact(centered, compressed, axes, logits, scores, y):
    """Quantify changes that need not be visible in the two principal axes."""
    residual = np.empty(len(y))
    for start in range(0, len(y), 256):
        block = slice(start, start + 256)
        z = centered[block]
        delta = np.linalg.norm(z - compressed[block] @ axes.T, axis=1)
        length = np.linalg.norm(z, axis=1)
        residual[block] = np.divide(delta, length, out=np.zeros_like(delta), where=length != 0)
    original = softmax(logits, axis=1)
    projected = softmax(scores, axis=1)
    tv = np.abs(projected - original).sum(1) * .5
    was_correct = logits.argmax(1) == y
    now_correct = scores.argmax(1) == y
    return dict(residual_mean=float(residual.mean()), tv_mean=float(tv.mean()),
                tv_p95=float(np.quantile(tv, .95)),
                new_errors=int((was_correct & ~now_correct).sum()),
                repaired=int((~was_correct & now_correct).sum()),
                residual=residual[:400].tolist(), tv=tv[:400].tolist()), projected


def _scores(prob, y, ids, projected):
    predicted = prob.argmax(1)
    correct = predicted == y
    conf = prob.max(1)
    groups = np.minimum((conf * 10).astype(int), 9)
    bins = []
    for i in range(10):
        rows = groups == i
        bins.append(dict(low=i / 10, high=(i + 1) / 10, count=int(rows.sum()),
                         accuracy=float(correct[rows].mean()) if rows.any() else None))
    samples = []
    for i, idx in enumerate(ids[:400]):
        item = dict(id=int(idx), actual=int(y[i]), predicted=int(predicted[i]), probabilities=prob[i].tolist())
        if projected is not None:
            item["after"] = projected[i].tolist()
        samples.append(item)
    return dict(accuracy=float(correct.mean()), confidence=float(conf.mean()),
                entropy=float(entr(prob).sum(1).mean()), bins=bins, samples=samples)


def _method(root, exp, z, zd, y, ids, logits, plane, before, w, b):
    if not exp or exp.get("kind") != "hypothesis" or (exp.get("audit") or {}).get("validity") == "X":
        return None, None
    p = exp["protocol"]
    if p.get("split") != "diagnostic":
        return None, None
    base = f"hypothesis-{int(p['round_id'])}"
    path = root / (base + ".npz")
    if not path.is_file():
        return None, None
    if read_json(root / (base + ".json")) != p:
        raise ValueError("可视化所选的诊断协议与存档不符。")
    with np.load(path, allow_pickle=False) as raw:
        if not (np.array_equal(ids, raw["ids"]) and np.array_equal(y, raw["truth"])
                and np.allclose(logits, raw["original"])):
            raise ValueError("当前模型的诊断样本与所选实验不对应。")
        axes, after = raw["specialist_axes"], raw["specialist"]
    centered = zd - z.mean(axis=0)
    compressed = centered @ axes
    scores = compressed @ (axes.T @ w) + (z.mean(axis=0) @ w + b)
    if (axes.shape != (p["width"], p["rank"]) or scores.shape != after.shape
            or not np.allclose(scores, after, rtol=1e-9, atol=1e-10)):
        raise ValueError("保存的投影和读出分数不对应，无法生成同样本比较。")
    # Express both in the original PCA frame, not two independently fitted PCAs.
    coords = compressed[:400] @ (axes.T @ plane)
    channels = before["space"]["channels"]
    reconstructed = compressed[:400] @ axes[channels].T + z.mean(axis=0)[channels]
    after_space = dict(values=reconstructed.tolist())
    if coords.shape[1] == 3:
        after_space.update(depth=coords[:, 2].tolist())
    total = float(np.square(centered).sum())
    ratio = float(np.square(compressed).sum() / total) if total else 0.
    predicted = after.argmax(1)
    key = p["methods"]["specialist"]
    impact, projected = _impact(centered, compressed, axes, logits, after, y)
    return dict(id=key, experiment_id=exp["id"], title=CARDS[key].title, operation=CARDS[key].operation,
                rank=axes.shape[1], width=axes.shape[0], energy=min(1., ratio),
                accuracy=float((predicted == y).mean()), changed=int((predicted != logits.argmax(1)).sum()),
                impact=impact, axes=axes[:48, :24].tolist(), before=before["points"], after=_points(coords, y, ids),
                after_space=after_space), projected


def diagnostic_view(root: Path, experiment=None):
    card = read_json(root / "card.json")
    seed = card["seed"]
    with threadpool_limits(1), np.load(root / "model.npz", allow_pickle=False) as m:
        z, zd, w, b = (m[k] for k in ("z", "z_diag", "W", "b"))
        ids, y = m["diag_ids"], m["y_diag"]
        layers = []

        def add(key, title, op, fit, diag, params=0, input_dim=None):
            view, plane = _layer(key, title, op, fit, diag, y, ids, seed, params, input_dim)
            view["neighborhood"] = _neighborhood(diag, y, layers[-1]["neighborhood"] if layers else None)
            layers.append(view)
            return plane

        hidden_params = 0
        if "input_weights" in m:
            u, a = m["input_weights"], m["input_bias"]
            hidden_params = u.size + a.size
            if "x_train" in m:
                x, xd = m["x_train"], m["x_diag"]
                add("X", "输入特征", "X", x, xd)
                add("hidden.linear", "线性映射", "XU + a", x @ u + a, xd @ u + a, hidden_params, u.shape[0])
                plane = add("hidden.relu", "隐藏表征", "ReLU", z, zd)
            else:
                # Earlier checkpoints retained only the activation after ReLU.
                plane = add("hidden.relu", "隐藏表征", "ReLU(XU + a)", z, zd, hidden_params, u.shape[0])
            card.setdefault("input_dim", u.shape[0])
        else:
            plane = add("Z", "输入表征", "Z", z, zd)
            card.setdefault("input_dim", z.shape[1])
        card.setdefault("parameters", w.size + b.size + hidden_params)
        card.setdefault("model_source", "embedded" if "固定线性头" in card["model"] else "trained")
        before = layers[-1]
        fit_logits, logits = z @ w + b, zd @ w + b
        prob = softmax(logits, axis=1)
        add("logits", "读出分数", "ZW + b", fit_logits, logits, w.size + b.size, w.shape[0])
        add("probabilities", "类别概率", "Softmax", softmax(fit_logits, axis=1), prob)
        method, compressed = _method(root, experiment, z, zd, y, ids, logits, plane, before, w, b)
        return dict(card=card, layers=layers, labels=[str(v) for v in m["label_order"]],
                    loss=m["training_loss"].tolist() if "training_loss" in m else [],
                    probabilities=_scores(prob, y, ids, compressed), method=method)
