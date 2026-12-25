"""Small, source-linked mathematical search over the whole local unit graph.

No model call or tree of prescribed algorithms. Index headings, operations,
interfaces and edge evidence once per KB. Only selected pairs receive indices.
"""

import re
from collections import Counter
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..knowledge import transfer
from ..knowledge.retrieval import POSITIVE, quote, terms

# A term bridge, not a map to methods. In particular it contains no unit IDs,
# thresholds for selecting an intervention, data sets, or project names.
_TERMS = """
spectrum spectral spectra eigenvalues eigenvectors eigenspace 特征值 特征向量 谱分解
covariance scatter 协方差 散布
projection projecting projected projections 投影
decomposition factorization 分解
rank dimensionality dimensions dimension 维度 维数 秩估计
angular angle angles 夹角 角度
neighborhood neighbour neighbours neighbor neighbors 邻域 近邻
metric distances distance 度量 距离
similarity alignment matching 对齐 相似度
distortion isometry isometric 保距 失真
dependence dependency independence 独立性 依赖性
perturbation perturbations stability stable sensitivity 稳定性 扰动
regularization regularized penalty penalized 正则化 惩罚
sparsity sparse 稀疏
smoothness smooth smoothing 平滑
gradients gradient derivative derivatives 梯度 导数
dual duality 对偶
constrained constraint constraints 约束
residual residuals 残差
velocity flow 速度 向量场
random stochastic 随机
bootstrap resampling resample 重抽样 自助法
sampling samples sample 采样 样本
uncertainty confidence 不确定性 置信
calibration calibrated 校准
distribution distributional distributions 分布
intervention interventions interchange 干预
activation activations 激活
causal causality 因果
invariance invariant 不变性
equivariance equivariant 等变性
transform transformations transformation 变换
rotation rotations 旋转
topology topological 拓扑
persistent persistence 持久性 持久
path paths geodesic 测地线
manifolds manifold 流形
tangent 切空间
curvature curved 曲率
kernel kernels 核函数 核矩阵
graphs graph vertices 图结构 图上
pairwise pairs paired 配对 成对
contrastive 对比学习
entropy 熵正则
transport 输运 传输
orthogonality orthogonal 正交
subspace subspaces 子空间
shrinkage shrink shrinks 收缩
density densities 密度
"""
_GENERIC = "into than could would want only then use using need used data task model between more first after before result other optimizing improve top accuracy"
_IGNORE = set(_GENERIC.split())
_BRIDGE = {}
for line in _TERMS.splitlines():
    words = set(terms(line))
    for word in words:
        _BRIDGE.setdefault(word, set()).update(words)
_ID = re.compile(r"[ump]-[df]\d+-\d+$", re.IGNORECASE)


def _tokens(text):
    return [t for t in terms(text) if t not in _IGNORE]


def _signals(inquiry):
    """Describe observations on fit rows. A query angle is not a conclusion."""
    profile = (inquiry.get("profile") or {}).get("full_training")
    if profile:
        if profile.get("same_rival"):
            yield (
                f"{profile['same_rival']} errors persist with the same rival on the full checkpoints",
                "representation geometry discriminative error correction decision margin rival class separation",
            )
        shared = profile.get("error_overlap", {}).get("shared", {})
        if shared.get("fold_only"):
            yield (
                f"{shared['fold_only']} shared fold errors are correct after full training",
                "sample size learning curve estimation variance generalization stability influence function",
            )
    if rows := inquiry.get("trials"):
        trial = rows[-1]
        if training := trial.get("full_training"):
            if training.get("mismatch"):
                yield (
                    "full training displacement contradicts its equation",
                    "directional derivative normalization numerical stability sign",
                )
            if training.get("shared_harms"):
                yield (
                    f"{training['shared_harms']} correct training decisions lost on every full checkpoint",
                    "constrained optimization preservation margin invariance selective risk",
                )
            if contrast := trial.get("support_contrast"):
                if any(r["lost_fixes"] for r in contrast["rows"]):
                    yield (
                        "full-fit repairs disappear after excluding the query fold from operator fitting",
                        "leave one out sample influence stability memorization conditional generalization sensitivity",
                    )
                if contrast["mean"] * trial["seed_evidence"]["mean"] < 0:
                    yield (
                        "gain reverses when changing checkpoints with the same excluded groups",
                        "distribution shift learning dynamics decision boundary margin transport robustness",
                    )
        if panel := trial.get("seed_evidence"):
            path = trial.get("error_path") or {}
            if path.get("common_errors") and not path["consistently_closer"]:
                yield (
                    "no common error moves toward truth on all seeds",
                    "classification margin discriminative representation error correction decision boundary local risk",
                )
            if any(
                t["median_in_band"] is False or any(t["row_violations"].values())
                for t in path.get("rows", [])
            ):
                yield (
                    "executed scale or activity differs from the derivation",
                    "normalization operator norm perturbation bounds sensitivity projection",
                )
            if panel["worst"] <= 0 < max(r["delta"] for r in panel["rows"]):
                yield (
                    "initializations disagree on benefit",
                    "invariance stability perturbation robust risk distribution stochastic optimization",
                )
            if panel["conflicting"]:
                yield (
                    f"{panel['conflicting']} corrections turn into harms across seeds",
                    "conditional alignment confidence margins error decomposition",
                )
            if panel["beats_controls"] < len(panel["rows"]):
                yield (
                    "specificity fails on a training seed",
                    "causal intervention counterfactual direction geometry random subspace",
                )
        if trial.get("consistency", {}).get("implementation", {}).get("findings"):
            yield (
                "symbolic discrepancy to inspect",
                "projection constrained optimization rank selection sensitivity invariance",
            )
    p = inquiry.get("profile") or {}
    if g := p.get("error_geometry"):
        if g["same_rival"]:
            yield (
                f"{g['same_rival']}/{g['common_errors']} persistent errors choose the same rival across fold checkpoints",
                "conditional representation discriminant contrast margin error correction subspace",
            )
        if t := g.get("transport"):
            if t["local_only"] or t["global_only"]:
                yield (
                    f"local-only rescues {t['local_only']}, global-only {t['global_only']}, both {t['both_fix']}",
                    "local manifold geometry global alignment conditional density discriminative metric",
                )
            if any(t[k]["stable_at_risk"] for k in ("local", "global")):
                yield (
                    f"stable predictions at risk: global {t['global']['stable_at_risk']}, local {t['local']['stable_at_risk']}",
                    "constrained optimization reliable selection projection invariant tangent sensitivity",
                )
            if any(pair["opposed_folds"] for pair in g["pairs"]):
                yield (
                    "error vs protected contrast reverses relative to the class axis",
                    "confounding mixture heterogeneity orthogonality conditional moments",
                )
    for key, query in (
        (
            "conflict",
            "local disagreement metric learning conditional error boundary calibration",
        ),
        ("distant", "distribution extrapolation density support robust risk"),
    ):
        region = p.get("error_structure", {}).get(key)
        if region and region["errors"]:
            yield f"{key} training errors {region['errors']}/{region['n']}", query
    n, d = p.get("n"), p.get("width")
    if n and d and n <= d:
        yield (
            f"n={n}, d={d}: centered covariance is rank deficient",
            "covariance rank regularization shrinkage",
        )
    rank, er = p.get("rank"), p.get("effective_rank")
    if rank and er and er < rank:
        yield (
            f"effective rank {er:.2f} of {rank}",
            "spectral subspace decomposition dimension",
        )
    nn, ref = p.get("neighbor_accuracy"), p.get("permutation_mean")
    if nn is not None and ref is not None:
        yield (
            f"neighbor agreement {nn:.3f} vs permutation {ref:.3f}",
            "neighborhood metric local geometry",
        )
    if n and p.get("groups") and p["groups"] < n:
        yield f"{p['groups']} groups among {n} rows", "cluster bootstrap dependence"
    if p.get("class_support") and len(set(p["class_support"])) > 1:
        yield "unequal class support", "distribution shift importance weighting"
    if q := inquiry.get("trials"):
        last = q[-1]
        if contrast := last.get("decision_transfer"):
            if contrast["mixed_folds"]:
                yield (
                    "the gain changes sign between folds",
                    "domain generalization invariant conditional prediction distribution shift robust estimation",
                )
            if any(r["nearest"]["protected_lost"] for r in contrast["rows"]):
                yield (
                    "original correct decisions lost on proxy disagreements",
                    "selective classification excess risk conditional independence competing predictors uncertainty",
                )
        if panel := last.get("direction_check"):
            if panel["mismatch"]:
                yield (
                    "signed vector disagrees with executable witness",
                    "directional derivative equivalence projection orientation invariance normalization",
                )
            if panel["reverse_wins"]:
                yield (
                    "negative dose wins on a development seed",
                    "local curvature Hessian counterfactual influence sign optimization descent",
                )
            if panel["shared_harms"] >= panel["shared_fixes"]:
                yield (
                    "repeatable damage matches or exceeds repeatable repairs",
                    "selective prediction risk minimization conditional reliability generalization margin",
                )
        if risk := last.get("forecast", {}).get("generalization"):
            if risk["unstable_n"]:
                yield (
                    f"{risk['unstable_n']} locally unstable outcomes",
                    "local sensitivity invariance tangent Lipschitz perturbation smoothness",
                )
            if risk["stable_harms"]:
                yield (
                    f"{risk['stable_harms']} persistent new errors",
                    "conflicting objectives Pareto constrained optimization intervention",
                )
            if risk["tail_n"] and risk["tail_delta"] != risk["core_delta"]:
                yield (
                    f"tail and core differ over {risk['tail_n']} distant rows",
                    "distribution shift importance sampling density transport uncertainty",
                )
        stats = last.get("stats", {})
        if stats.get("stress_reversal"):
            yield (
                "mixture sensitivity reverses gain",
                "prior shift distribution robust risk",
            )
        if stats.get("harmed"):
            yield (
                f"{stats['harmed']} new errors",
                "reliability conditional calibration uncertainty",
            )
        e = last.get("operator", {}).get("effect", {})
        if e.get("actual"):
            if e["actual"].get("changed") == 0:
                yield (
                    "no decision changes",
                    "projection null space sensitivity derivative",
                )
            if e["actual"].get("delta") is not None and any(
                e.get(k, {}).get("delta") is not None
                and e[k]["delta"] >= e["actual"]["delta"]
                for k in ("reverse", "null")
            ):
                yield (
                    "a control matches or exceeds the proposal",
                    "permutation invariance randomization intervention",
                )


class _View:
    """Sparse cosine matching with a vocabulary shared by both languages."""

    def __init__(self, texts):
        self.v = TfidfVectorizer(analyzer=iter, sublinear_tf=True, dtype=np.float32)
        # A corpus of unnumbered example cards may have no premises. Its
        # null token cannot occur in the query tokenizer.
        self.matrix = self.v.fit_transform(_tokens(text) or ["\0"] for text in texts)

    def score(self, queries, extra):
        matrix = self.v.transform(queries) + 0.35 * self.v.transform(extra)
        return (matrix @ self.matrix.T).toarray()


class _Library:
    def __init__(self, kb):
        units = [r for r in kb._records.values() if r["kind"] == "unit"]
        methods = [r for r in kb._records.values() if r["kind"] == "method"]
        ids = {r["id"]: i for i, r in enumerate(methods)}
        self.headings = []
        self.sections = {}
        for m in methods:
            title = m["metadata"].get("name_en") or m["title"]
            self.headings.append(title + " " + m["title"])
            self.sections[m["id"]] = transfer._sections(m["content"])
        self.rows, self.titles, topics = [], {}, []
        for i, unit in enumerate(units):
            uid = unit["id"]
            label = unit["metadata"].get("title_original") or unit["title"]
            self.titles[uid] = label
            source = unit["facets"]
            topics.append(
                " ".join(
                    [
                        label,
                        unit["title"],
                        unit["subtopic"],
                        source["problem"],
                        source["operation"],
                    ]
                )
            )
            for edge in unit["methods"]:
                if edge["evidence"].strip() and edge["type"] in POSITIVE | {
                    "contrasts"
                }:
                    self.rows.append((i, ids[edge["id"]], uid, edge))
        if not self.rows:
            return
        self.u = np.array([r[0] for r in self.rows])
        self.m = np.array([r[1] for r in self.rows])
        self.positive = np.array([r[3]["type"] in POSITIVE for r in self.rows])
        self.degree = np.maximum(
            1, np.bincount(self.u[self.positive], minlength=len(units))
        )
        self.weights = [kb._index.weights[unit["id"]] for unit in units]
        self.unit = _View(topics)
        self.names = _View(self.headings)
        self.context = _View(
            " ".join(s.get(n, "")[:550] for n in (1, 4, 9))
            for s in self.sections.values()
        )
        self.locators = _View(row[3]["evidence"] for row in self.rows)
        self.coverage = {
            "units": len(units),
            "methods": len(methods),
            "links": len(self.rows),
            "positive_units": len(set(self.u[self.positive])),
            "positive_methods": len(set(self.m[self.positive])),
            "positive_links": int(self.positive.sum()),
        }

    def evidence(self, queries):
        """BM25F by unit. Each neighboring unit can cast at most one vote
        split among its documented positive edges. Boundary citations never vote.
        """
        evidence = np.zeros((len(queries), len(self.u)))
        for row, query in zip(evidence, queries, strict=True):
            lexical = np.array(
                [
                    sum(
                        weights[t][0]
                        for t in query
                        if t in weights and weights[t][1] not in ("method", "boundary")
                    )
                    for weights in self.weights
                ],
                dtype=float,
            )
            lexical /= max(float(lexical.max()), 1e-8)
            votes = np.bincount(
                self.m,
                weights=(np.maximum(lexical - 0.30, 0) / self.degree)[self.u]
                * self.positive,
            )
            votes /= max(float(votes.max()), 1e-8)
            row[:] = (lexical[self.u] + votes[self.m]) * 0.5
        return evidence

    def rank(self, texts):
        # Score each specific edge. Never award a unit's contrast to an
        # unrelated positive edge. All channels share the same query rows.
        queries = [sorted(set(_tokens(text))) for text in texts]
        extra = [
            sorted({term for w in q for term in _BRIDGE.get(w, ())} - set(q))
            for q in queries
        ]
        method = self.names.score(queries, extra) * 1.5 + self.context.score(
            queries, extra
        )
        source = self.unit.score(queries, extra)[:, self.u]
        edge = self.locators.score(queries, extra)
        values = source + method[:, self.m] + 0.7 * edge
        evidence = self.evidence(queries)
        return _normalized(_normalized(values) + evidence)


def _normalized(scores):
    return scores / np.maximum(scores.max(axis=1, keepdims=True), 0.001)


@lru_cache(maxsize=2)
def _index(kb):
    return _Library(kb)


def _comparison(state):
    comparisons = state.get("inquiry_log", {}).get("comparisons", [])
    return next(
        (
            c
            for c in reversed(comparisons)
            if c["hypothesis"] == state.get("active_hypothesis")
            and c.get("result")
            and c.get("version") == state.get("grounding", {}).get("version")
        ),
        {},
    )


def _shortlist(kb, state, queries, limit, include_signals, excluded=()):
    graph = _index(kb)
    if not graph.rows:
        return {}
    active = next(
        (
            h
            for h in state.get("hypotheses", [])
            if h["id"] == state.get("active_hypothesis")
        ),
        {},
    )
    q = (state.get("benchmark") or {}).get("inquiry") or {}
    signals = list(_signals(q)) if include_signals else []
    lanes = [("query", v, 1.0) for v in queries]
    if include_signals:
        if active:
            lanes.append(
                (
                    "hypothesis",
                    active.get("claim", "") + " " + active.get("estimand", ""),
                    1.0,
                )
            )
        else:
            lanes.append(("goal", state.get("goal", ""), 1.0))
        lanes.extend(
            ("rival", h.get("claim", ""), 0.55)
            for h in state.get("hypotheses", [])[-3:]
            if h != active
        )
        lanes.extend((why, text, 0.62) for why, text in signals)
        if state.get("kernel_version") == 2 and active:
            grounding = state.get("grounding", {})
            if test := _comparison(state):
                lanes.append((test["id"], test["question"], 1.0))
                outcome = test["result"]["observed"]
                if outcome in ("unstable", "identical"):
                    lanes.append((outcome, test["justification"], 0.72))
                elif test["result"].get("consistent_with") == test["rival"]:
                    rival = next(
                        (h for h in state["hypotheses"] if h["id"] == test["rival"]),
                        None,
                    )
                    if rival:
                        lanes.append((test["rival"], rival["prediction"], 0.97))
            # Search for the missing contrast without assuming an operator family.
            for tag in ("prediction", "falsifier"):
                lanes.append((tag, active.get(tag, ""), 0.92))
            for row in grounding.get("observations", []):
                if row["id"] in active.get("observations", []):
                    lanes.append((row["id"], row.get("finding", ""), 0.68))
            data = grounding.get("data", {})
            lanes.append(
                (
                    "interface",
                    " ".join([active.get("site", ""), *data.get("relations", [])]),
                    0.52,
                )
            )
    lanes = [item for item in lanes if item[1].strip()]
    if not lanes:
        return {}
    matrix = graph.rank([text for _, text, _ in lanes])
    matrix *= np.array([w for _, _, w in lanes])[:, None]
    support = matrix.max(axis=0) + 0.18 * matrix.sum(axis=0)
    used = Counter(
        mid
        for bundle in state.get("routes", [])
        for role in transfer.ROLES
        if (mid := bundle.get(role))
    )
    for t in q.get("trials", []):
        used.update(k.split("/")[-1] for k in t.get("cards", []))
    lookup = state.setdefault("lookup", [])
    cards = state.get("cards", {})
    # One citation can support an idea without having to monopolize the shortlist.
    allowed = graph.positive.copy()
    if excluded:
        for i, (_, _, _, edge) in enumerate(graph.rows):
            if edge["id"] in excluded:
                allowed[i] = False
    positive = np.where(allowed, support, 0)
    for i, (_, _, uid, edge) in enumerate(graph.rows):
        mid = edge["id"]
        positive[i] /= 1 + 0.2 * min(used[mid], 3) + 0.1 * int(uid + "/" + mid in cards)
    ordered = []

    def take(i):
        if positive[i] <= 0 or len(ordered) >= limit:
            return
        ordered.append(i)
        positive[graph.u == graph.u[i]] *= 0.4
        positive[graph.m == graph.m[i]] *= 0.23
        positive[i] = 0

    for row in matrix[: len(queries)]:
        i = int(np.argmax(row * allowed))
        if row[i] > 0:
            take(i)
    # Marginal coverage rewards an additional observation or a rival rather
    # than six papers supporting the same dominating mechanism.
    for _ in range(limit - len(ordered)):
        covered = matrix[:, ordered].max(axis=1) if ordered else np.zeros(len(lanes))
        marginal = np.maximum(matrix - covered[:, None], 0).max(axis=0)
        i = int(np.argmax(positive * (1 + 0.75 * marginal)))
        if not positive[i]:
            break
        take(i)
    hints, rows, unseen = [], [], set()
    for i in ordered:
        _, m, uid, edge = graph.rows[i]
        mid = edge["id"]
        method = kb.detail(mid)
        source = kb.detail(uid)
        pair = [uid, mid]
        key = uid + "/" + mid
        if pair not in lookup:
            lookup.append(pair)
        idx = lookup.index(pair)
        why, text, _ = lanes[int(matrix[:, i].argmax())]
        phrase = (
            graph.headings[m]
            + " "
            + edge["evidence"]
            + " "
            + graph.titles[uid]
            + " "
            + source["facets"]["operation"]
            + " "
            + graph.sections[mid].get(4, "")[:550]
        )
        tokens = set(_tokens(text))
        hit = tokens.intersection(_tokens(phrase)) or tokens.intersection(
            graph.weights[graph.u[i]]
        )
        label = quote(graph.titles[uid], 100)
        name = quote(method["metadata"].get("name_en") or method["title"], 86)
        matches = sorted(hit, key=lambda x: (-len(x), x))[:6]
        role = (
            "primary"
            if not rows
            else (
                "rival"
                if why == "rival"
                else "complement"
                if method["group"] not in unseen
                else "alternative"
            )
        )
        unseen.add(method["group"])
        rows.append([idx, uid, label, mid, name, matches, used[mid], key in cards])
        hints.append(
            {
                "index": idx,
                "key": key,
                "role": role,
                "why": why,
                "terms": matches,
                "source": label,
                "method": name,
                "family": method["group"],
                "relation_id": edge["relation_id"],
                "status": source["metadata"].get("record_status", "unspecified"),
                "premise": quote(graph.sections[mid].get(4, ""), 108),
            }
        )
    boundaries = []
    relevant = {graph.m[i] for i in ordered}
    for i in np.argsort(
        -support * (1 + 0.4 * np.isin(graph.m, list(relevant))), kind="stable"
    ):
        if graph.positive[i] or not support[i]:
            continue
        _, _, uid, edge = graph.rows[i]
        mid = edge["id"]
        sections = graph.sections[mid]
        method = kb.detail(mid)
        boundaries.append(
            {
                "boundary_only": uid + "/" + mid,
                "source": quote(graph.titles[uid], 88),
                "method": method["metadata"].get("name_en") or method["title"],
                "contrast": quote(edge["evidence"], 154),
                "unit_limit": kb.detail(uid)["facets"]["limit"],
                "assumptions": quote(sections.get(4, ""), 110),
                "counterexample": quote(sections.get(10, ""), 110),
            }
        )
        if len(boundaries) == 2:
            break
    return {
        "hypothesis": active.get("id"),
        "actions_to_read": rows,
        "failure_cases_only": boundaries,
        "inspirations": hints,
        "signals": [why for why, _ in signals],
        "coverage": {**graph.coverage, "matched_units": len(set(graph.u[support > 0]))},
        "use": "Read relevant indices with read_units. Roles suggest complementary angles, not verified suitability. Check premises and source status. Failure cases are objections, never positive links.",
    }


def suggestions(kb, study, query=""):
    """Compact handoff for a hypothesis. No source adopted or read by the agent."""
    queries = [query] if isinstance(query, str) else query
    return _shortlist(kb, study, [v.strip() for v in queries if v.strip()], 8, True)


def refresh(kb, state, probes):
    """Branch-local automatic retrieval for all V2 executors. Keep explicit search free."""
    active = state.get("active_hypothesis")
    if not active:
        return
    hub = state["hub"]
    grounding = state.get("grounding", {})
    scoped = [p for p in probes if p.get("hypothesis") == active]
    # A failed premise excludes a particular operation at this site. Unresolved
    # measurements remain leads, and a sibling branch may have a different scope.
    excluded = {p["method"] for p in scoped if p["status"] == "falsified"}
    revision = [
        active,
        grounding.get("version"),
        sorted(excluded),
        len(grounding.get("observations", [])),
        len(hub.get("decisions", [])),
        _comparison(state).get("id"),
    ]
    if hub.get("retrieval", {}).get("revision") == revision:
        return
    result = _shortlist(kb, state, [], 6, True, excluded)
    candidates = []
    for hint in result.get("inspirations", []):
        uid, _ = state["lookup"][hint["index"]]
        unit = kb.detail(uid)
        candidates.append(
            {
                "index": hint["index"],
                "key": hint["key"],
                "method": hint["method"],
                "why": hint["why"],
                "domain": unit["group"],
                "status": hint["status"],
                "process": quote(
                    unit["facets"]["experiment"] or unit["facets"]["operation"], 92
                ),
                "premise": hint["premise"],
            }
        )
    hub["retrieval"] = {
        "revision": revision,
        "hypothesis": active,
        "coverage": result.get("coverage", {}),
        "candidates": candidates,
        "objections": [
            {k: b[k] for k in ("boundary_only", "contrast")}
            for b in result.get("failure_cases_only", [])
        ],
        "excluded_by_premise": sorted(excluded),
        "use": "Read relevant indices first. A draft or cross-domain analogy suggests a test, never eligibility. Objections are boundary-only.",
    }


def search(kb, state, queries, limit=24, contrasts=False):
    """Drop-in search with stable references and unchanged exact ID/boundary semantics."""
    if isinstance(queries, str):
        queries = [queries]
    requests = list(dict.fromkeys(q.strip() for q in queries if q.strip()))
    if not requests or limit < 1:
        return []
    if contrasts or any(_ID.fullmatch(v) for v in requests):
        return transfer.search(kb, state, requests, limit, contrasts)
    return _shortlist(kb, state, requests, limit, False).get("actions_to_read", [])
