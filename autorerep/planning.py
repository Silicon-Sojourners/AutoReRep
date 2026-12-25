"""Build testable alternatives. The advisor proposes, the scheduler binds to real operations."""
import re
from itertools import pairwise
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .advisor import NAMES, STRATEGIES, Exploration, ModelUnavailable, Revision
from .knowledge.cards import CARDS
from .literature import attach
from .local import timestamp


class ResearchInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    title: str = Field(default="", max_length=160)
    question: str = Field(min_length=1, max_length=4000)
    research_mode: Literal["autonomous", "quick", "guided"] = "autonomous"
    engine: Literal["compression", "openlab"] = "compression"
    unit_id: str | None = Field(default=None, pattern=r"^U-[a-zA-Z0-9-]{1,55}$")
    dataset: Literal["digits", "kmnist", "npz", "wine", "breast_cancer", "iris",
                     "diabetes", "digits_noise", "digits_geometry"] = "digits"
    seed: int | None = Field(default=None, ge=0, le=2**32-4)
    rounds: int = Field(default=12, ge=1, le=32)
    objective: Literal["explore", "compress", "focused"] = "explore"
    max_minutes: int | None = Field(default=None, ge=1, le=1440)
    goal: Literal["diagnosis", "intervention"] = "intervention"
    mode: Literal["auto", "offline", "model"] = "model"
    strategy: Literal["auto", "subspace", "channel"] = "auto"
    fraction: float | None = Field(default=None, ge=.1, le=.9)
    upload: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    initialization: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")

    @model_validator(mode="after")
    def source_or_example(self):
        if self.upload and not self.initialization and self.dataset != "npz":
            raise ValueError("已上传的材料不能自动替换为内置示例。")
        if self.seed is None and not self.upload and not self.initialization:
            # Built-in exercises and task-bank studies own this documented example seed.
            self.seed = 17
        return self


def new_run(spec, model):
    if spec.upload and not spec.initialization and spec.seed is None:
        raise ValueError("请提供上传数据对应的原始实验种子。")
    now = timestamp()
    fields = spec.model_dump()
    fields["title"] = spec.title or spec.question[:48]
    return dict(**fields, id=uuid4().hex, created_at=now, updated_at=now,
                model="本地策略" if spec.mode == "offline" else model,
                status="queued", stage="ground", next="ground", round=0, summary="等待本地计算",
                usage={"requests": 0, "tokens": 0}, interactions=[], events=[], card=None,
                hypotheses=[], routes=[], experiments=[], directions=[], validated=[],
                conclusion="", error=None, model_issue=None,
                budget=dict(limit=spec.rounds, used=0, remaining=spec.rounds, completed=0, eligible=0,
                            active_seconds=0., max_minutes=spec.max_minutes, holdout_used=False))


OBJECTIVES = {
    "explore": "比较不同假设与维度，选择相对基线交叉熵优势下界最高的合格方案",
    "compress": "在通过全部原判据的方案中寻找最低维数，同维时优先交叉熵优势下界最高者",
    "focused": "首个合格方案或指定的同维比较完成后即可收束",
}


def constraints(run):
    result = {k: run[k] for k in ("question", "goal", "strategy", "fraction", "rounds")}
    result["objective"] = OBJECTIVES[run.get("objective", "focused")]
    return result


def compare_both(run):
    q = run["question"]
    return bool(run["strategy"] == "auto" and re.search(r"通道|互信息|核对齐|channel|cka|\bmi\b", q, re.I)
                and re.search(r"低秩|投影|子空间|主成分|pca|subspace", q, re.I)
                and re.search(r"比较|对比|哪种|哪个|还是|相比|compare|versus|\bvs\b|which", q, re.I))


def search_plan(run, width):
    """UI overrides text. Keep a starting point separate from a fixed constraint."""
    q = run["question"].lower()
    fixed = start = run.get("fraction")
    if fixed is None:
        percent = re.search(r"(保留|留取|压缩至|压缩到|retain|keep|去除|移除|从|start (?:at|with|from))\s*(\d+(?:\.\d+)?)\s*[%％]", q)
        count = re.search(r"(?:保留|留取|压缩至|压缩到|retain|keep|从|start (?:at|with|from))\s*(\d+)\s*(?:维|个通道|channels|dimensions)", q)
        if percent:
            start = float(percent[2]) / 100
            if percent[1] in {"去除", "移除"}:
                start = round(1-start, 5)
        elif count:
            start = int(count[1]) / width
        elif re.search(r"一半|半数|半宽|\bhalf\b", q):
            start = .5
        variable = re.search(
            r"起步|为起点|为初始|作为起点|从.{1,15}开始|开始[，,、再 ]|(?:调整|探索|改变|搜索)(?:保留|压缩)?(?:维数|维度|秩|比例)|"
            r"(?:其他|不同|多种|多个)(?:维数|维度|秩|比例)|(?:逐步|继续)(?:压缩|降维)|"
            r"\bstart (?:at|with|from)\b|\b(?:other|different|vary|adjust|lower) (?:ranks?|dimensions?|fractions?)\b", q)
        if not variable or re.search(r"(?:始终|全程|严格)(?:固定|保留)|固定(?:保留|维数|维度|比例|秩)|\bfixed (?:rank|fraction)", q):
            fixed = start
    return dict(objective=run.get("objective", "focused"), fixed_fraction=fixed,
                start_fraction=start, max_minutes=run.get("max_minutes"))


def retained(run):
    plan = run["card"].get("search") or search_plan(run, run["card"]["n_features"])
    return plan["fixed_fraction"] if run["hypotheses"] else plan["start_fraction"]


def rank(card, fraction):
    return max(1, min(card["n_features"] - 1, round(fraction * card["n_features"])))


def local_options(run):
    query = run["question"]
    channel = re.search(r"通道|互信息|核对齐|channel|cka|\bmi\b", query, re.I)
    space = re.search(r"低秩|投影|子空间|主成分|pca|subspace", query, re.I)
    order = ["subspace", "channel"]
    if channel and (not space or channel.start() < space.start()):
        order.reverse()
    if run["strategy"] != "auto":
        order = [run["strategy"]]
    target = retained(run)
    for f in ([target] if target is not None else [.5, .7, .35]):
        for family in order:
            methods = list(STRATEGIES[family])
            if (family == "channel" and re.search(r"核对齐|cka", query, re.I)
                    or family == "subspace" and re.search(r"类中心|类条件|centroid", query, re.I)):
                methods.reverse()
            for method in methods:
                yield dict(strategy=family, preferred=method, fraction=f, origin="local",
                           reason=f"用{CARDS[method].title}检验{NAMES[family]}，保留 {f:.0%} 的表征维度。")


def matched_pair(run):
    return bool(run.get("compare_both") and len(run["hypotheses"]) == 1 and run["hypotheses"][0].get("evidence"))


def rank_limits(run, strategy):
    card, diag = run["card"], run.get("diagnostics", {})
    width = card["n_features"]
    upper = diag.get("effective_rank" if strategy == "subspace" else "nonconstant_features", width)
    low, high = rank(card, .1), min(rank(card, .9), upper)
    if matched_pair(run):
        previous = run["hypotheses"][0]
        if previous["strategy"] == strategy:
            return 1, 0
        low, high = previous["rank"], min(previous["rank"], high)
    elif run.get("objective") == "compress":
        high = min(high, min((h["rank"] for h in run["hypotheses"] if h["status"] == "supported"), default=high))
    return low, high


def admissible(run, proposal):
    strategy, method, f = (proposal[k] for k in ("strategy", "preferred", "fraction"))
    if not .1 <= f <= .9 or run["strategy"] not in ("auto", strategy) or method not in STRATEGIES[strategy]:
        return False
    k = rank(run["card"], f)
    constraint = retained(run)
    if constraint is not None and k != rank(run["card"], constraint):
        return False
    low, high = rank_limits(run, strategy)
    return low <= k <= high and all(h["preferred"] != method or h["rank"] != k for h in run["hypotheses"])


def _rank_midpoints(tested, lo, hi, compress):
    """Prioritize observed boundaries without assuming a monotone rank effect."""
    cuts = sorted({lo - 1, hi + 1, *(k for k in tested if lo <= k <= hi)})
    gaps = [(a, b) for a, b in pairwise(cuts) if b - a > 1]

    def priority(span):
        a, b = span
        bracket = a in tested and b in tested and (tested[a] == "supported") != (tested[b] == "supported")
        return bracket, len(tested) == 1 and tested.get(b) == "supported", b - a, -a if compress else a

    return [(a + b) // 2 for a, b in sorted(gaps, key=priority, reverse=True)]


def candidates(run):
    """Compact proposals, not a grid mandate. The model can choose any new feasible pair."""
    history, card = run["hypotheses"], run["card"]
    first = history[0]["fraction"]
    fixed, width = retained(run), card["n_features"]
    compress = run.get("objective") == "compress"
    for family, methods in STRATEGIES.items():
        if run["strategy"] not in ("auto", family):
            continue
        lo, hi = rank_limits(run, family)
        if lo > hi:
            continue
        for method in methods:
            tested = {h["rank"]:h["status"] for h in history if h["preferred"] == method}
            if fixed is not None or matched_pair(run):
                fractions = [fixed if fixed is not None else first]
            else:
                mids = _rank_midpoints(tested, lo, hi, compress)
                fractions = [first, *(min(.9, max(.1, k/width)) for k in mids[:2])]
            seen = set()
            for f in fractions:
                k = rank(card, f)
                if k not in tested and k not in seen and lo <= k <= hi:
                    yield dict(strategy=family, preferred=method, rank=k, fraction=f)
                    seen.add(k)


def explore(run, advisor):
    question = run["question"]
    fraction = retained(run)
    if fraction is not None and not .1 <= fraction <= .9:
        run["scope_issue"] = "当前支持保留 10%–90% 的表征维度。指定的目标超出范围，未更改比例。"
        return []
    answer = advisor.ask(run, "explore",
        "Form two executable, competing explanations grounded in the question and observed task. Prioritize the one best aligned with the objective. preferred must be a valid primary operation ID. Honor the supplied strategy and first fraction when specified. Choose freely for auto or omitted values. Only task.search.fixed_fraction fixes later fractions. Set applicable=false when the question falls outside the legacy fixed-head compression experiment.",
        {**constraints(run), "fraction": fraction, "task": {k:v for k,v in run["card"].items()
            if k not in ("code", "materials", "files")}}, Exploration, tools=True,
        review=lambda result: ("Match the requested strategy and initial fraction with an executable primary operation."
            if result.applicable and not any(admissible(run, p.model_dump()) for p in result.hypotheses) else None))
    if answer:
        run["interpretation"] = answer.interpretation
        if not answer.applicable:
            return []
    elif not re.search(r"表征|压缩|分类|通道|投影|维度|降维|低秩|互信息|特征|主成分|子空间|剪枝|"
                       r"digits|kmnist|pca|cka|classif|compres|represent|channel|rank|prun|subspace", question, re.I):
        return []
    proposals = [attach(dict(**p.model_dump(), origin="model"),run["interactions"][-1]) for p in answer.hypotheses] if answer else []
    if run["mode"] == "model":
        valid = [p for p in proposals if admissible(run, p)]
        if not valid:
            raise ModelUnavailable("模型未给出满足任务参数的可执行假设，请重新规划。")
        return valid
    return [p for p in [*proposals, *local_options(run)] if admissible(run, p)]


def hypothesis(run, proposal, reason=""):
    method, f = proposal["preferred"], proposal["fraction"]
    op = CARDS[method]
    fixed = retained(run)
    if fixed is not None:
        f = fixed
    card = run["card"]
    k = rank(card, f)
    parent = run["hypotheses"][-1]["id"] if run["hypotheses"] else None
    # Only the executable consequence is tested, even when a draft makes a wider claim.
    return dict(id=f"H{len(run['hypotheses']) + 1}", parent=parent, site=card["site"],
                strategy=proposal["strategy"], fraction=f, preferred=method, rank=k,
                origin=proposal["origin"], transfers=proposal.get("transfers", []), draft=proposal if proposal["origin"] == "model" else None,
                claim=f"在 {card['site']} 保留 {k}/{card['n_features']} 维时，{op.title}能保持分类能力并优于读出范数筛选。",
                estimand=card["estimand"],
                prediction="配对交叉熵优于同维基线与随机对照，准确率相对固定模型的损失不超过 2 个百分点，复核与置换检验同时通过。",
                limit=op.limit, status="active", reason=reason or proposal["reason"])


def revise(run, advisor, audit):
    last = run["hypotheses"][-1]
    objective = run.get("objective", "focused")
    options = list(candidates(run))
    if not options:
        run["stop_reason"] = "当前目标、保留维度和训练检查下，已无新的可区分方案。"
        return None
    strict = run["mode"] == "model"
    request = {**constraints(run), "fraction": retained(run),
               "width": run["card"]["n_features"],
               "previous": [{k:h[k] for k in ("id", "preferred", "rank", "status")} for h in run["hypotheses"]],
               "audits": [audit["summary"]], "last_checks": audit["checks"], "comparisons": audit["comparisons"],
               "distribution": {k: audit["distribution"][k] for k in ("top_confusions", "missing")},
               "remaining": run["rounds"] - run["round"], "candidates": options,
               "diagnostics_only": run["experiments"][-1].get("companions", [])}
    for h, row in zip(run["hypotheses"], request["previous"]):
        prior = next((e["audit"] for e in run["experiments"] if e["id"] == h.get("evidence")), None)
        if prior and prior["comparisons"]:
            gain, accuracy = prior["comparisons"][0], prior["comparisons"][-1]
            row.update(gain_low_nat=round(gain["low"], 5), accuracy_low_pp=round(accuracy["low"], 4))
    if matched_pair(run):
        request["required"] = "Test the other method family at the same rank."
    else:
        request["rank_bounds"] = {s: rank_limits(run, s) for s in STRATEGIES if run["strategy"] in ("auto", s)}
    def review(result):
        if result.next_test and not admissible(run, result.next_test.model_dump()):
            return "This repeats an earlier pair, exceeds rank bounds or violates the requested comparison. Select an untested operation and fraction from candidates."
        if not result.next_test and (matched_pair(run) or (run["round"] == 1 and objective != "focused")):
            return "Only the first round has been evaluated. Recheck the sources and candidates and explain any decision to stop if there is no discriminating test left."

    revision = advisor.ask(run, "revise",
        "Compare the objective with the audited measurements. Identify the most important unresolved comparison and propose a test that could separate at least two explanations. An interval crossing the threshold is inconclusive. Diagnostics do not establish replication or causality. Even after support, consider an untested matched alternative, an unexplored rank, or a boundary implied by conflicting observations. Reusing a split is not independent replication. Do not access target data. Provide an untested primary method and rank using next_test.preferred and fraction, respecting required and rank_bounds where present. Choose from the feasible candidate pairs or derive an admissible alternative. Continue when there is information to gain. Otherwise return next_test=null with a specific stopping reason.",
        request, Revision, tools=strict, review=review)
    if revision:
        if not revision.next_test:
            run["stop_reason"] = revision.reason
            return None
        choice = attach(dict(**revision.next_test.model_dump(), origin="model"),run["interactions"][-1])
        if admissible(run, choice):
            return hypothesis(run, choice, revision.reason)
    if strict:
        raise ModelUnavailable("模型建议的操作与上轮重复或超出任务约束，请继续修订。")

    # Explicit offline / auto fallback only. Use new operations first for comparison,
    # or reduce the rank of an already supported operation when seeking compression.
    failures = [c["name"] for c in audit["checks"] if not c["passed"]]
    history = run["hypotheses"]
    def priority(p):
        method = p["preferred"]
        tried = sum(h["preferred"] == method for h in history)
        same = p["strategy"] == last["strategy"]
        if objective == "compress":
            supported = [h for h in history if h["status"] == "supported"]
            if supported:
                return (not any(h["preferred"] == method for h in supported), p["rank"] >= min(h["rank"] for h in supported),
                        tried, same)
        if objective == "focused" and audit["validity"] == "U" and "准确率较原模型" in failures:
            return (not (same and p["rank"] > last["rank"]), method != last["preferred"], abs(p["rank"]-last["rank"]))
        return (tried, same)
    choice = min(options, key=priority)
    why = "、".join(failures) or "诊断获得支持"
    action = (f"固定 {choice['rank']} 维，对比不同方法族" if matched_pair(run) else
              "比较同维度的不同操作" if choice["rank"] == last["rank"] else "检查另一保留维数下的适用边界")
    reason = f"{last['id']} {'未通过的检查包括' if failures else ''}{why}。{action}，用{CARDS[choice['preferred']].title}保留 {choice['rank']} 维。"
    return hypothesis(run, dict(**choice, origin="local", reason=reason))


def signatures(options, card):
    """Keep distinct, ordered alternatives for inspection and replanning."""
    seen = set()
    for p in options:
        key = (p["preferred"], rank(card, p["fraction"]))
        if key not in seen:
            yield p
            seen.add(key)
