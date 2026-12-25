"""Hypothesis-conditioned routing for the fixed-readout compression experiment."""

from math import log2
import re

from .cards import CARDS, CKA, MEANS, MI, NORM, PCA, STRATEGIES


_FACTS = {
    "paired": "表征可与样本逐行配对", "labels": "可在独立样本上评价分类表现",
    "linear_head": "可固定线性读出头", "modifiable": "允许替换指定层的表征",
}
_CHECKS = {
    "aligned": "样本索引与标签对齐", "finite": "表征和读出头数值有限",
    "nondegenerate": "中心化表征秩至少为 2", "sample_size_ok": "训练和诊断样本量充足",
}
_NAMES = {
    PCA: r"(?<![a-z])pca(?![a-z])|主成分|高方差", MEANS: r"条件期望|类(?:别|间|条件)?(?:均值|中心)|centroid",
    MI: r"(?<![a-z])mi(?![a-z])|互信息|mutual information", CKA: r"(?<![a-z])cka(?![a-z])|核对齐|kernel alignment",
}


def _conditions(task, method, strategy):
    checks = _CHECKS.copy()
    if CARDS[method].supervised:
        checks["classes_present"] = "训练标签覆盖全部类别"
    result = []
    diagnostics = task.get("diagnostics", {})
    for prefix, items, data in (("task", _FACTS, task), ("diagnostics", checks, diagnostics)):
        for key, title in items.items():
            v = data.get(key)
            result.append(dict(key=key, title=title, value=None if v is None else int(bool(v)),
                               source=f"{prefix}.{key}"))
    if method != NORM and "fraction" in task:
        width = task["n_features"]
        rank = min(width - 1, max(1, round(width * task["fraction"])))
        key, name = (("effective_rank", "有效秩") if strategy == "subspace" else
                     ("nonconstant_features", "非恒定通道数"))
        available = diagnostics.get(key)
        result.append(dict(key=key, title=f"{name}至少为 {rank}",
                           value=None if available is None else int(available >= rank),
                           source=f"diagnostics.{key}", observed=available, required=rank))
    return result


def _cost(task, algorithm):
    # Comparative work for constructing a transform, excluding shared evaluation.
    n = task.get("splits", {}).get("train")
    d, c = task.get("n_features"), task.get("n_classes")
    if not all((n, d, c)):
        return None
    return dict(readout=d*c, svd=n*d*min(n, d), centroids=n*d+c*d*min(c, d),
                binning=int(n*d*log2(n)), cross_covariance=n*d*c)[algorithm]


def _dominates(left, right):
    """Higher fit, input support, claim ceiling and checks, fewer controls and lower work."""
    a, b = left["attributes"], right["attributes"]
    if None in a.values() or None in b.values():
        return False
    if not set(left["controls"]).issubset(right["controls"]):
        return False
    return (all(a[k] >= b[k] for k in ("fit", "relations", "level", "diagnostics"))
            and a["cost"] <= b["cost"] and (a != b or set(left["controls"]) != set(right["controls"])))


def _pick(pool, role):
    # A cheap method dominated as a specialist may still be the only independent
    # check of the same consequence. Compare like roles before assigning each.
    frontier = []
    for item in pool:
        dominated_by = [x["id"] for x in pool if _dominates(x, item)]
        item["pareto"][role] = dict(retained=not dominated_by, dominated_by=dominated_by)
        if not dominated_by:
            frontier.append(item)
    if not frontier:
        return None
    if role == "baseline":
        choice = min(frontier, key=lambda x: (x["attributes"]["cost"] or float("inf"), x["id"]))
    else:
        choice = min(frontier, key=lambda x: (-x["attributes"]["fit"], -x["attributes"]["level"], x["id"]))
    choice["role"] = role
    return choice["id"]


def route_methods(kb, hits, query, task, strategy, preferred, unit_ids=()):
    first, second, random_control = STRATEGIES[strategy]
    pair = (first, second)
    if preferred not in pair:
        named = [k for k in pair if re.search(_NAMES[k], query, re.I) or k.lower() in query.lower()]
        preferred = named[0] if len(named) == 1 else first

    # Stop when the ranked units have provided an applicable source for each
    # executable operation. Boundary citations remain visible in the full graph.
    wanted = (*pair, NORM)
    sources, units = {}, []
    for hit in hits:
        unit = kb.detail(hit["id"])
        for edge in unit["relations"]:
            key = edge["id"]
            if key not in wanted or key in sources or edge["type"] not in {"applies", "defines", "diagnoses"}:
                continue
            if not edge["executable"]:
                continue
            sources[key] = dict(unit_id=hit["id"], paper_id=unit["metadata"].get("paper_id"),
                                relation_id=edge["relation_id"], type=edge["type"], evidence=edge["evidence"],
                                selected_by="proposal" if hit["id"] in unit_ids else "retrieval",
                                reason=hit["match"]["reason"])
            if hit not in units:
                units.append(hit)
        if len(sources) == len(wanted):
            break

    candidates = []
    for key in wanted:
        if key not in sources:
            continue
        card = CARDS[key]
        conditions = _conditions(task, key, strategy)
        controls = [random_control] + (["label_permutation"] if card.supervised else [])
        eligible = all(c["value"] == 1 for c in conditions)
        attrs = dict(fit=2 if key == preferred else int(key in pair),
                     relations=int(all(c["value"] == 1 for c in conditions if c["key"] in _FACTS)),
                     level=1, diagnostics=int(all(c["value"] == 1 for c in conditions if c["key"] not in _FACTS)),
                     cost=_cost(task, card.cost))
        candidates.append(dict(id=key, title=card.title, record_title=kb.detail(key)["title"],
                               role=None, eligible=eligible, conditions=conditions,
                               operation=card.operation, assumption=card.assumption, limit=card.limit,
                               mapping="operational_proxy", attainable="F", controls=controls,
                               source=sources[key], attributes=attrs, cost_model=card.cost, pareto={}))

    eligible = [x for x in candidates if x["eligible"]]
    primary = [x for x in eligible if x["id"] in pair]
    specialist = _pick(primary, "specialist")
    baseline = _pick([x for x in eligible if x["id"] == NORM], "baseline")
    confirmation = _pick([x for x in primary if x["id"] != specialist
                          and x["assumption"] != CARDS[specialist].assumption], "confirmation")
    controls = list(dict.fromkeys(q for x in eligible if x["role"] for q in x["controls"]))
    return dict(strategy=strategy, units=units, candidates=candidates, specialist=specialist,
                baseline=baseline, confirmation=confirmation, controls=controls,
                complete=all((specialist, baseline, confirmation)),
                comparison_basis=dict(fit="指定假设的直接操作 2，同一目标的替代检验 1，读出基线 0",
                                      relations="任务卡配对关系和可执行接口", level="F=1，固定读出头条件功能检验上限",
                                      diagnostics="训练集前提诊断", controls="适配方法所需对照的集合包含关系",
                                      cost="按训练行数、表征宽度及类别数估计变换拟合工作量"))
