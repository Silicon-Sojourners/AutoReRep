"""CRC research cycle. Every graph edge checkpoints a complete, inspectable run."""
from threading import Event
from time import monotonic
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import experiments as lab
from .companions import observations
from .advisor import Advisor, Commentary, ModelUnavailable, summary_instruction
from .local import read_json, save_json, timestamp
from .planning import (OBJECTIVES, explore, hypothesis, signatures, revise, admissible,
                       compare_both, candidates, search_plan)

TITLES = dict(ground="建立任务卡", explore="提出竞争假设", prerequisite="核对方法前提",
              route="选择研究方法", plan="登记实验协议", execute="执行配对实验",
              audit="独立复算", decide="更新假设", intervene="设计留出干预", finish="归纳研究结论")


class State(TypedDict):
    run: dict


def note(r, following, summary, **details):
    stage = r["stage"]
    r.update(next=following, summary=summary)
    r["events"].append(dict(stage=stage, title=TITLES[stage], round=r["round"],
                            time=timestamp(), summary=summary, details=details))


def stop(r, reason):
    r["stop_reason"] = reason
    if r.get("budget") is not None:
        r["budget"].setdefault("stop", reason)
    note(r, "finish", reason)


def evidence(r):
    return [dict(id=e["id"], subject=e.get("direction_id") or e["hypothesis_id"],
                 protocol=e["id"], **{k: e["audit"][k] for k in ("validity", "direction", "level", "summary")})
            for e in r["experiments"] if e["audit"]]


def qualified(a):
    return (a["validity"] == "V" and a["direction"] == 1 and a["level"] == "F"
            and a["eligible"] and bool(a["checks"]) and all(c["passed"] for c in a["checks"]))


def direction_status(a):
    if a["validity"] != "V":
        return "pending"
    if a["direction"] == 1 and a["level"] == "A" and a["checks"] and all(c["passed"] for c in a["checks"]):
        return "validated"
    return "rejected" if a["direction"] == -1 else "delimited"


def update_budget(run, seconds):
    diagnostics = [e for e in run["experiments"] if e["kind"] == "hypothesis" and e["audit"]]
    budget = run.setdefault("budget", {})
    used = len(run["hypotheses"])
    budget.update(limit=run["rounds"], used=used, remaining=run["rounds"] - used,
                  completed=len(diagnostics), eligible=sum(qualified(e["audit"]) for e in diagnostics),
                  active_seconds=round(budget.get("active_seconds", 0) + seconds, 4),
                  max_minutes=run.get("max_minutes"),
                  holdout_used=any(e["kind"] == "intervention" and e["result"] for e in run["experiments"]))


class Research:
    def __init__(self, workspace, kb, run, pause=None, client=None):
        self.ws, self.kb = workspace, kb
        self.root = workspace.folder(run["id"])
        self.pause = pause or Event()
        self.advisor = Advisor(workspace.key_for(run["model"]), run["model"], kb, client)
        self.started = None

    def _elapsed(self):
        return monotonic() - self.started if self.started is not None else 0.

    def _time_limit(self, r):
        minutes = r.get("max_minutes")
        return bool(minutes and r["budget"]["active_seconds"] + self._elapsed() >= 60 * minutes)

    def ground(self, r):
        upload = self.ws.uploads / (r["upload"] + ".npz") if r.get("upload") else None
        file = self.root / "card.json"
        card = read_json(file) if file.exists() else lab.prepare(self.root, r["dataset"], r["seed"], npz_path=upload)
        r["card"] = dict(**card, version=1, graph=["X", card["site"], "linear", "logits"]
                         if card["site"] != "Z" else ["Z", "linear", "logits"],
                         estimand="同样本、同维数下的交叉熵优势与相对原模型的准确率差",
                         allowed="仅替换指定表征处的投影，保持样本、分类头和偏置不变",
                         search=search_plan(r, card["n_features"]),
                         selection=OBJECTIVES[r.get("objective", "focused")] + "，平局取先登记者。",
                         materials=["model.npz", "target.npz"], entry="autorerep.experiments.execute",
                         goal=r["goal"], max_rounds=r["rounds"], knowledge=self.kb.stats())
        save_json(self.root / "task-v1.json", r["card"])
        note(r, "explore", f"{card['model']}，{card['n_samples']:,} 个样本。拟合、诊断与留出集已分开。", card=r["card"])

    def explore(self, r):
        if self._time_limit(r):
            return stop(r, "建立任务卡时已达到探索时限，未开始诊断。")
        r["round"] = 1
        pool = list(signatures(explore(r, self.advisor), r["card"]))
        r["alternatives"] = pool
        if not pool:
            r["related"] = self.kb.search(r["question"], "unit", 4)
            return stop(r, r.get("scope_issue", "当前计算支持固定分类头下的表征压缩。该问题超出范围，未产生实验结论。"))
        h = hypothesis(r, pool[0])
        r["compare_both"] = compare_both(r)
        r["hypotheses"].append(h)
        initial = self._route(r, h)
        unresolved = sorted({c["title"] for m in initial["candidates"] for c in m["conditions"] if c["value"] is None})
        if unresolved:
            plan = dict(kind="prerequisite", task_version=1, split="train", site=h["site"],
                        seed=r["seed"], conditions=unresolved, stopping="仅更新适用资格")
            save_json(self.root / "prerequisite.json", plan)
            r["experiments"].append(dict(id="P1", hypothesis_id=h["id"], kind="prerequisite",
                                         protocol=plan, result=None, audit=None))
        note(r, "prerequisite" if unresolved else "route", h["claim"], alternatives=pool[:4],
             unresolved=unresolved, retrieval=initial["units"], advisor=r["interactions"][-1:] or None,
             model_issue=r["model_issue"])

    def prerequisite(self, r):
        pilot = lab.prerequisite(self.root, r["card"])
        save_json(self.root / "prerequisite.result.json", pilot)
        r["experiments"][-1]["result"] = pilot
        r["diagnostics"] = pilot
        note(r, "route", f"训练表征有效秩 {pilot['effective_rank']}。先导诊断只更新方法资格。", checks=pilot["checks"])

    def _route(self, r, h):
        task = {**r["card"], "fraction": h["fraction"], "diagnostics": r.get("diagnostics", {})}
        return self.kb.route(r["question"] + " " + h["claim"], task, h["strategy"], h["preferred"],
                             unit_ids=[v["unit_id"] for v in h.get("transfers",[]) if v["method_id"] == h["preferred"]])

    def route(self, r):
        h = r["hypotheses"][-1]
        route = self._route(r, h)
        route["hypothesis_id"] = h["id"]
        r["routes"].append(route)
        save_json(self.root / (h["id"] + ".route.json"), route)
        if not route["complete"] or route["specialist"] != h["preferred"]:
            h["status"] = "abstained"
            fail = {c["title"] for m in route["candidates"] for c in m["conditions"] if c["value"] != 1}
            h["outcome"] = "、".join(sorted(fail)) or "无法组成来源完整的同目标方法组"
            if r["round"] >= r["rounds"] or self._time_limit(r):
                return self._end_search(r, "已达到探索预算，不再尝试下一项假设。")
            pool = r["alternatives"] if r["mode"] == "model" else [
                dict(**p, origin="local", reason=h["outcome"]) for p in candidates(r)]
            alt = next((p for p in pool if admissible(r, p)
                        and self._route(r, hypothesis(r, p))["complete"]), None)
            if alt:
                r["hypotheses"].append(hypothesis(r, alt, h["outcome"] + "，改用可执行的备选方案。"))
                r["round"] += 1
                return note(r, "route", h["outcome"], route=route)
            return self._end_search(r, h["outcome"] + "。本分支暂缓判断。")
        labels = [lab.METHODS[route[role]] for role in ("specialist", "baseline", "confirmation")]
        note(r, "plan", f"选择{labels[0]}，以{labels[1]}为基线，使用{labels[2]}复核。", route=route)

    def _schedule(self, r, kind):
        h = r["hypotheses"][r["selected"] if kind == "intervention" else -1]
        route = next(x for x in r["routes"] if x["hypothesis_id"] == h["id"])
        p = lab.protocol(r["card"], kind, route, fraction=h["fraction"], round_id=r["round"])
        item = dict(id=f"E{r['round']}" + ("A" if kind == "intervention" else ""),
                    task_version=1, hypothesis_id=h["id"], kind=kind, protocol=p, result=None, audit=None)
        if kind == "intervention":
            item["direction_id"] = r["directions"][-1]["id"]
        r["experiments"].append(item)
        save_json(self.root / (item["id"] + ".plan.json"), {**item, "hypothesis": h, "route": route})
        return p

    def plan(self, r):
        p = self._schedule(r, "hypothesis")
        note(r, "execute", f"诊断集 {p['sample_size']} 例，保留 {p['rank']}/{p['width']} 维。已登记对照、区间和停止条件。", protocol=p)

    def execute(self, r):
        e = r["experiments"][-1]
        def perform():
            return lab.execute(self.root, e["protocol"])
        e["result"] = self.advisor.run_trial(r, e, perform) if r["mode"] == "model" else perform()
        note(r, "audit", f"{e['id']} 已保存原模型、主方法、基线、复核和对照的逐样本预测。", result=e["result"])

    def audit(self, r):
        e = r["experiments"][-1]
        a = lab.audit(self.root, e["protocol"])
        record = read_json(self.root / (e["id"] + ".plan.json"))
        route = read_json(self.root / (e["hypothesis_id"] + ".route.json"))
        roles = {m["role"]: m for m in route["candidates"] if m["role"]}
        h, p = record["hypothesis"], e["protocol"]
        valid = (record["route"] == route and route in r["routes"] and record["protocol"] == p
                 and read_json(self.root / "task-v1.json") == r["card"]
                 and h["id"] == e["hypothesis_id"] == route["hypothesis_id"]
                 and all(h[k] == p[k] for k in ("site", "rank", "fraction", "strategy"))
                 and h["preferred"] == route["specialist"]
                 and set(route["controls"]) == set(e["protocol"]["controls"])
                 and all(roles.get(role, {}).get("id") == mid and roles[role]["eligible"]
                         and roles[role]["source"]["evidence"] for role, mid in e["protocol"]["methods"].items()))
        a["checks"].append(dict(name="方法与来源一致", passed=bool(valid),
                                 detail="核对登记操作、方法引用、角色及对照范围。"))
        if not valid:
            a.update(validity="X", direction=None, level=None, eligible=False, summary="方法来源或任务登记与执行记录不一致。")
        filename = f"{e['kind']}-{e['protocol']['round_id']}.audit.json"
        save_json(self.root / filename, a)
        e["audit"] = a
        if filename not in e["result"]["artifacts"]:
            e["result"]["artifacts"].append(filename)
        if h.get("transfers") and p["kind"] == "hypothesis":
            e["companions"] = observations(self.root, e, h["transfers"])
        r["evidence"] = evidence(r)
        note(r, "decide", a["summary"], evidence=r["evidence"][-1], checks=a["checks"])

    def decide(self, r):
        h, e = r["hypotheses"][-1], r["experiments"][-1]
        a = e["audit"]
        if e["kind"] == "intervention":
            d = r["directions"][-1]
            d.update(status=direction_status(a), outcome=a["summary"], evidence=e["id"])
            if d["status"] == "validated":
                r["validated"].append(d["id"])
            return stop(r, "留出试验结束，已验证该方向。" if r["validated"] else
                        "留出试验未能验证该方向。目标数据不再用于调整方案。")
        h.update(outcome=a["summary"], evidence=e["id"])
        if a["validity"] == "V":
            h["status"] = {1: "supported", -1: "rejected", 0: "limited"}[a["direction"]]
        else:
            h["status"] = "abstained"
        if a["validity"] == "X":
            return stop(r, "实验记录未通过复算，关闭该分支，保留原始记录供排查。")
        if r["round"] >= r["rounds"]:
            return self._end_search(r, f"已达到 {r['rounds']} 轮诊断假设上限。")
        if self._time_limit(r):
            return self._end_search(r, "已达到诊断时间预算，当前实验已完成独立复算。")
        if r.get("objective", "focused") == "focused" and not (r["compare_both"] and r["round"] == 1):
            if any(x["audit"] and qualified(x["audit"]) for x in r["experiments"]):
                return self._end_search(r, "已找到满足指定检验的方案。")
        r.pop("stability", None)
        if a["validity"] == "U":
            # Do not turn a wide interval into a negative finding or keep sampling the target.
            r["stability"] = dict(sample_size=e["protocol"]["sample_size"],
                                  uncertain=[c["name"] for c in a["checks"] if not c["passed"]],
                                  action="当前样本量或区间不足，保留未决状态。只检验不同操作。")
        revised = revise(r, self.advisor, a)
        if not revised:
            return self._end_search(r, r.get("stop_reason") or "没有新的可区分方案，本轮研究结束。")
        if self._time_limit(r):
            return self._end_search(r, "修订期间达到探索时限，不再发起新的诊断。")
        r["hypotheses"].append(revised)
        note(r, "route", revised["reason"], revision=revised, stability=r.get("stability"))
        r["round"] += 1

    def _end_search(self, r, reason):
        r["budget"]["stop"] = reason
        eligible = [x for x in r["experiments"]
                    if x["kind"] == "hypothesis" and x["audit"] and qualified(x["audit"])]
        if not eligible:
            return stop(r, reason + " 未发现通过全部诊断条件的方向。")
        compress = r.get("objective") == "compress"
        def key(x):
            return (-x["protocol"]["rank"] if compress else 0, x["audit"]["comparisons"][0]["low"])
        selected = max(eligible, key=key)
        hid = selected["hypothesis_id"]
        r["selected"] = next(i for i, item in enumerate(r["hypotheses"]) if item["id"] == hid)
        r["selection"] = dict(evidence=selected["id"], hypothesis=hid, rank=selected["protocol"]["rank"],
                              low=key(selected)[1], criterion=r["card"]["selection"])
        if r["goal"] == "intervention":
            return note(r, "intervene", reason + f" 选定 {hid}，进入一次独立留出检验。", selection=r["selection"])
        return stop(r, reason + f" 已测方案中选定 {hid}，未开展独立干预。")

    def intervene(self, r):
        h = r["hypotheses"][r["selected"]]
        d = dict(id=f"D{len(r['directions']) + 1}", hypothesis_id=h["id"], status="pending",
                 operation=f"在 {h['site']} 应用{lab.METHODS[h['preferred']]}，保留 {h['rank']} 维",
                 scope=r["card"]["provenance"], prediction=h["prediction"], target="target",
                 invariants=r["card"]["allowed"], source=h["evidence"])
        r["directions"].append(d)
        p = self._schedule(r, "intervention")
        d.update(controls=p["controls"], stopping=p["stopping"], protocol=r["experiments"][-1]["id"])
        note(r, "execute", d["operation"] + "。仅在独立留出样本上检验一次。", direction=d, protocol=p)

    def finish(self, r):
        r["evidence"] = evidence(r)
        reason = r["stop_reason"]
        if r["evidence"]:
            last = r["evidence"][-1]
            if r.get("selection") and not r["directions"]:
                last = next(e for e in r["evidence"] if e["id"] == r["selection"]["evidence"])
            comment = self.advisor.ask(r, "interpret",
                "Interpret the audited results in English. Name a plausible alternative and explain which measurement would discriminate it. Supplementary diagnostics are descriptive. Preserve unresolved and negative findings. Functional support alone does not establish a validated intervention." + summary_instruction(r),
                dict(question=r["question"], diagnostics_only=[
                         dict(experiment=e["id"],observations=e["companions"]) for e in r["experiments"] if e.get("companions")],
                     evidence=r["evidence"], decisions=r["directions"],
                     selected=r.get("selection"), boundary=reason), Commentary)
            if comment:
                comment.save_summary(r)
                r["commentary"] = comment.model_dump(exclude={"executive_summary"})
            comparison = ""
            if r["compare_both"]:
                results = [x for x in r["experiments"] if x["kind"] == "hypothesis" and x["audit"]]
                if (len(results) < 2 or len({x["protocol"]["strategy"] for x in results[:2]}) < 2
                        or len({x["protocol"]["rank"] for x in results[:2]}) != 1):
                    comparison = "未完成同维双方法比较。"
                else:
                    comparison = "同维诊断准确率分别为" + "，".join(
                        lab.METHODS[x["protocol"]["methods"]["specialist"]] + " " +
                        next((f"{m['value']:.2f}%" for m in x["audit"]["metrics"] if m["name"] == "主方法准确率"), "未决")
                        for x in results[:2]) + "。"
            if r["validated"]:
                trial = r["experiments"][-1]
                p, a = trial["protocol"], trial["audit"]
                name = lab.METHODS[p["methods"]["specialist"]]
                acc = next(m["value"] for m in a["metrics"] if m["name"] == "主方法准确率")
                gain = a["comparisons"][0]["delta"]
                r["conclusion"] = (comparison + f"{name}保留 {p['rank']}/{p['width']} 维，在 {p['sample_size']} 例留出样本上"
                                   f"准确率为 {acc:.2f}%，交叉熵比等维基线低 {gain:.4f} nat，通过干预验证。")
            else:
                r["conclusion"] = comparison + last["summary"] + " " + reason
        else:
            r["conclusion"] = reason
        note(r, END, r["conclusion"], validated=r["validated"], commentary=r.get("commentary"))
        r.update(status="completed", finished_at=r["events"][-1]["time"])

    def _step(self, name):
        def advance(state):
            run = state["run"]
            if self.pause.is_set():
                run["status"] = "paused"
            else:
                run.update(stage=name, status="running")
                self.ws.save(run)
                try:
                    getattr(self, name)(run)
                except ModelUnavailable as exc:
                    saved = self.ws.load(run["id"])
                    saved.update(usage=run["usage"], interactions=run["interactions"], status="paused",
                                 error=str(exc), summary="在线模型步骤暂停，未使用离线策略。")
                    run = saved
                update_budget(run, self._elapsed())
                self.started = None if run["budget"].get("stop") else monotonic()
            self.ws.save(run)
            return {"run": run}
        return advance

    def compile(self):
        graph = StateGraph(State)
        def next_node(state):
            run = state["run"]
            return END if run["status"] == "paused" else run["next"]
        edges = dict(ground=["explore"], explore=["prerequisite", "route", "finish"],
                     prerequisite=["route"], route=["plan", "route", "intervene", "finish"], plan=["execute"],
                     execute=["audit"], audit=["decide"], decide=["route", "intervene", "finish"],
                     intervene=["execute"], finish=[])
        graph.add_conditional_edges(START, next_node, [*edges, END])
        for name, targets in edges.items():
            graph.add_node(name, self._step(name))
            graph.add_conditional_edges(name, next_node, [*targets, END])
        return graph.compile()

    def run(self, run):
        run.update(status="queued", error=None)
        update_budget(run, 0)
        pipeline = self.compile()
        self.started = None if run["budget"].get("stop") else monotonic()
        return pipeline.invoke({"run": run}, {"recursion_limit": 5 * run["rounds"] + 16})["run"]
