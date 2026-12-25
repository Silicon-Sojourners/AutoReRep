"""Additional paired descriptive measurements borrowed from specific research units.

Nothing here selects a trial, certifies evidence or opens a holdout.
"""
import numpy as np
from scipy.special import softmax, rel_entr
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_limits

from .experiments.engine import stem

MEASURES = {
    "M-F01-005": ("样本方向偏转", "度", "中心化后逐样本求夹角，忽略零向量，取平均。"),
    "M-F03-003": ("读出空间最大主角", "度", "以非零读出列空间为参照。维数不足时，未覆盖的方向按直角计。"),
    "M-F03-005": ("稳定秩变化", "", "变换后减变换前。稳定秩为奇异值平方和与最大奇异值平方之比。"),
    "M-F04-001": ("邻域能量保留率", "%", "在原空间 8 近邻图的固定边上，比较变换前后的平方距离和。"),
    "M-F10-001": ("预测 KL 散度", "nat", "原分布相对压缩分布的逐例 KL 散度均值，使用自然对数。"),
    "M-F10-005": ("预测 JS 散度", "nat", "原预测和新预测与两者等权混合的 KL 散度均值，使用自然对数。"),
    "M-F12-008": ("Brier 分数变化", "", "变换后减变换前。多分类概率与独热真值之差的平方和，按样本平均。"),
    "M-F02-007": ("核均值差异平方", "", "高斯核有偏 MMD²，带宽取原空间样本对距离中位数。仅描述分布差异。"),
}
POSITIVE = {"applies", "diagnoses", "defines"}


def catalog(kb):
    graph = kb.graph()
    # Display metadata only. Do not translate the citations used by the researcher.
    for node in graph["nodes"]:
        key = node["id"]
        if key in MEASURES:
            node["companion"] = MEASURES[key][0]
        metadata = kb.detail(key)["metadata"]
        title = metadata.get("name_en") if node["kind"] == "method" else metadata.get("title_original")
        if isinstance(title, str) and title.strip():
            node["title_en"] = title.strip()
    return graph


def paired_value(mid, x, axes, readout, original, scores, y):
    if mid in ("M-F10-001", "M-F10-005","M-F12-008"):
        p, q = softmax(original, axis=1), softmax(scores, axis=1)
        if mid == "M-F12-008":
            def brier(v):
                return np.mean((v*v).sum(1) + 1 - 2*v[np.arange(len(y)),y])
            return brier(q) - brier(p)
        if mid == "M-F10-005":
            m = (p+q)/2
            return .5*(rel_entr(p,m)+rel_entr(q,m)).sum(1).mean()
        # The log-softmax form remains finite even when a probability underflows.
        from scipy.special import log_softmax
        return np.mean(np.sum(p*(log_softmax(original,axis=1)-log_softmax(scores,axis=1)),axis=1))
    if mid == "M-F03-003":
        from scipy.linalg import orth
        basis = orth(readout)
        if not basis.size:
            return None
        if basis.shape[1] > axes.shape[1]:
            return 90.
        cosine = np.linalg.svd(axes.T @ basis, compute_uv=False).min()
        return np.degrees(np.arccos(np.clip(cosine, 0., 1.)))
    after = x @ axes @ axes.T
    if mid == "M-F03-005":
        def stable(z):
            s = np.linalg.svd(z, compute_uv=False)
            return float((s/s[0]) @ (s/s[0])) if s.size and s[0] else None
        a, b = stable(after), stable(x)
        return a-b if a is not None and b is not None else None
    if mid == "M-F01-005":
        den = np.linalg.norm(x, axis=1) * np.linalg.norm(after,axis=1)
        valid = den > 1e-12
        if not valid.any():
            return None
        cosines = (x*after).sum(1)[valid] / den[valid]
        return np.degrees(np.arccos(cosines.clip(-1.,1.))).mean()
    if len(x)<2:
        return None
    if mid == "M-F04-001":
        graph = cdist(x,x,"sqeuclidean")
        np.fill_diagonal(graph,np.inf)
        neighbors = np.argsort(graph,axis=1,kind="stable")[:,:min(8,len(x)-1)]
        rows = np.arange(len(x))[:,None]
        energy = graph[rows,neighbors].sum()
        return 100*cdist(after,after,"sqeuclidean")[rows,neighbors].sum()/energy if energy else None
    if mid == "M-F02-007":
        sigma = np.median(pdist(x))
        if not sigma:
            return None
        def k(u,v):
            return np.exp(-cdist(u,v,"sqeuclidean")/(2*sigma*sigma)).mean()
        return max(0.,k(x,x)+k(after,after)-2*k(x,after))
    raise ValueError("未知补充诊断")


def observations(root, experiment, sources):
    p = experiment["protocol"]
    if (experiment["kind"] != "hypothesis" or p.get("kind") != "hypothesis" or
            p["split"] != "diagnostic" or not experiment.get("audit") or not sources):
        return []
    if experiment["audit"]["validity"] == "X":
        return []
    rows = []
    with threadpool_limits(limits=1), np.load(root/"model.npz") as model, np.load(root/(stem(p)+".npz")) as raw:
        if not np.array_equal(model["diag_ids"],raw["ids"]):
            return []
        x = model["z_diag"] - model["z"].mean(0)
        axes, weights = raw["specialist_axes"], model["W"]
        for source in sources:
            mid = source["method_id"]
            if mid not in MEASURES or any(item["method_id"]==mid for item in rows):
                continue
            title, unit, meaning = MEASURES[mid]
            n = len(x)
            if mid in ("M-F02-007","M-F04-001","M-F03-005"):
                n = min(n,512)
            row = dict(unit_id=source["unit_id"], method_id=mid, title=title, unit=unit,
                       meaning=meaning, n=n, sampled=n<len(x))
            try:
                value = paired_value(mid,x[:n],axes,weights,raw["original"],raw["specialist"],raw["truth"])
                if value is not None and np.isfinite(value):
                    row["value"] = float(value)
                else:
                    row["issue"] = "当前数据退化，无法定义此量。"
            except (np.linalg.LinAlgError, FloatingPointError):
                row["issue"] = "数值计算不稳定，未返回此量。"
            rows.append(row)
    return rows
