import json
from threading import Event

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from autorerep.graph import Research, direction_status, qualified
from autorerep.knowledge import KnowledgeBase
from autorerep.local import Workspace, save_json, read_json
from autorerep.planning import ResearchInput, new_run


@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path)


def research(ws, question, *, client=None, **fields):
    fields.setdefault("objective", "focused")  # Legacy first-support behaviour.
    spec = ResearchInput(question=question, mode="auto" if client else "offline", **fields)
    r = new_run(spec, "deepseek-flash")
    return Research(ws, KnowledgeBase(), r, client=client).run(r)


def test_cycle_changes_method_and_uses_holdout_once(ws):
    r = research(ws, "先用互信息选择通道，保留 24 维能否保持分类性能？")
    assert r["status"] == "completed"
    assert r["usage"] == {"requests": 0, "tokens": 0}
    assert [h["status"] for h in r["hypotheses"]] == ["rejected", "supported"]
    assert [h["rank"] for h in r["hypotheses"]] == [24, 24]
    assert r["hypotheses"][1]["parent"] == "H1"
    assert [(e["subject"], e["level"], e["direction"]) for e in r["evidence"]] == [
        ("H1", "F", -1), ("H2", "F", 1), ("D1", "A", 1)]
    assert r["directions"][0]["hypothesis_id"] == "H2"
    assert r["validated"] == ["D1"]
    assert len(list(ws.folder(r["id"]).glob("intervention-*.npz"))) == 1
    assert r["experiments"][0]["audit"] is None
    assert r["experiments"][0]["result"]["effective_rank"] > 1
    assert ws.load(r["id"]) == r


def test_compare_both_before_selecting_first(ws):
    r = research(ws, "比较低秩投影与通道筛选，哪种方法更好？")
    assert [e["hypothesis_id"] for e in r["experiments"][1:]] == ["H1", "H2", "H1"]
    assert r["experiments"][1]["protocol"]["methods"] == r["experiments"][3]["protocol"]["methods"]
    assert "PCA" in r["conclusion"] and "MI" in r["conclusion"]


def test_diagnosis_does_not_touch_target_or_retest(ws):
    r = research(ws, "低秩投影保留 50%", goal="diagnosis", rounds=6)
    assert r["evidence"][0]["level"] == "F"
    assert r["round"] == 1 and not r["directions"] and not r["validated"]
    assert not list(ws.folder(r["id"]).glob("intervention-*"))


def test_unrelated_question_not_claimed_as_answered(ws):
    r = research(ws, "帮我预测股票收益率")
    assert r["status"] == "completed" and r["evidence"] == []
    assert "超出范围" in r["conclusion"]


def test_out_of_range_does_not_override_fraction(ws):
    r = research(ws, "用 PCA 保留 95% 的表征维度")
    assert "超出范围" in r["conclusion"] and r["evidence"] == []


def test_prediction_collapse_is_visible():
    import numpy as np
    from autorerep.experiments.auditor import distribution
    raw = dict(truth=np.array([0, 1, 1, 0]), original=np.eye(3)[[0, 1, 1, 0]],
               specialist=np.eye(3)[[1, 1, 1, 1]])
    stats = distribution(raw)
    assert stats["missing"] == [0, 2]
    assert stats["top_confusions"] == [dict(actual=0, predicted=1, count=2)]
    assert stats["classes"][0]["recall"] == 0.0 and stats["classes"][0]["original_recall"] == 100
    assert stats["classes"][2]["recall"] is None


@pytest.mark.parametrize("validity,direction,level", [("X", None, None), ("U", None, None),
                                                      ("V", -1, "F"), ("V", 0, "F")])
def test_unqualified_never_validated(validity, direction, level):
    a = dict(validity=validity, direction=direction, level=level, eligible=True, checks=[dict(passed=True)])
    assert not qualified(a) and direction_status(a) != "validated"


def test_pause_after_execution_resume_and_detect_mismatched_provenance(ws, monkeypatch):
    r = new_run(ResearchInput(question="低秩投影", mode="offline"), "unused")
    flag = Event()
    kb = KnowledgeBase()
    graph = Research(ws, kb, r, flag)
    original = graph.execute
    def pause_here(data):
        original(data)
        flag.set()
    monkeypatch.setattr(graph, "execute", pause_here)
    paused = graph.run(r)
    assert paused["status"] == "paused" and paused["next"] == "audit"
    root = ws.folder(r["id"])
    plan = read_json(root / "E1.plan.json")
    plan["hypothesis"]["rank"] = 3
    save_json(root / "E1.plan.json", plan)
    out = Research(ws, kb, paused).run(ws.load(r["id"]))
    assert out["status"] == "completed"
    assert len([e for e in out["events"] if e["stage"] == "execute"]) == 1
    assert out["evidence"][0]["validity"] == "X" and not out["directions"]


def proposal(strategy, preferred):
    return dict(strategy=strategy, preferred=preferred, fraction=.5, claim="保留分类能力",
                prediction="准确率下降小于界限", limit="仅固定分类头", reason="判别信息集中于少数方向")


class ScriptedChat:
    """API double at LangChain's message boundary. All experiments are real."""
    def __init__(self):
        self.calls = 0

    def bind_tools(self, tools):
        assert {t.name for t in tools} == {"search_units", "read_method"}
        return self

    def bind(self, **kwargs):
        return self

    def invoke(self, messages):
        self.calls += 1
        usage = dict(input_tokens=50, output_tokens=10, total_tokens=60)
        if self.calls == 1:
            return AIMessage(content="", tool_calls=[
                dict(name="search_units", args={"query": "通道筛选"}, id="u"),
                dict(name="read_method", args={"method_id": "M-F10-002"}, id="m")
            ], usage_metadata=usage)
        if self.calls == 2:
            texts = [m.content for m in messages if isinstance(m, ToolMessage)]
            assert len(texts) == 2 and "U-channel" in texts[0] and "互信息" in texts[1]
            return AIMessage(content="{}", usage_metadata=usage)
        if self.calls == 3:
            answer = dict(applicable=True, interpretation="通道假设", hypotheses=[proposal("channel", "M-F10-002")])
        elif self.calls == 4:
            assert "主方法较基线" in messages[1].content and "90.25%" in messages[1].content
            answer = dict(reason="准确率不达标，改用投影", next_test=proposal("subspace", "M-F03-006"))
        else:
            answer = dict(interpretation="投影通过本次检验", alternative="需进一步考虑初始化影响")
        return AIMessage(content=json.dumps(answer, ensure_ascii=False), usage_metadata=usage)


def test_langchain_tools_json_repair_and_evidence_driven_revision(ws):
    r = research(ws, "哪些操作能保留分类性能？", client=ScriptedChat())
    assert r["usage"] == dict(requests=5, tokens=300) and not r["model_issue"]
    assert r["hypotheses"][1]["reason"] == "准确率不达标，改用投影"
    assert r["hypotheses"][0]["origin"] == r["hypotheses"][1]["origin"] == "model"
    assert len(r["interactions"][0]["tools"]) == 2
    assert r["validated"] == ["D1"] and r["commentary"]["alternative"]


def test_provider_unavailable_still_completes_without_secrets(ws):
    class Unavailable(ScriptedChat):
        def invoke(self, messages):
            raise RuntimeError("sensitive-response-body")
    r = research(ws, "低秩压缩", client=Unavailable())
    assert r["validated"] == ["D1"] and r["model_issue"]
    assert "sensitive-response-body" not in json.dumps(r)
    assert r["usage"]["requests"] == 1


def test_fixed_task_exhausts_distinct_methods_and_never_opens_holdout(ws):
    out = research(ws, "比较低秩投影与通道筛选，固定保留一半。", objective="explore", rounds=32, goal="diagnosis")
    tests = {(h["preferred"], h["rank"]) for h in out["hypotheses"]}
    assert len(tests) == len(out["hypotheses"]) == 4
    assert {rank for _,rank in tests} == {24}
    assert out["budget"]["remaining"] == 28 and "无新的" in out["budget"]["stop"]
    assert out["budget"]["completed"] == 4 and not out["budget"]["holdout_used"]
    assert not list(ws.folder(out["id"]).glob("intervention-*"))


def test_compression_frontier_starts_equal_and_locks_one_direction(ws):
    from autorerep.report import report
    out = research(ws, "先从一半开始，比较低秩投影和通道选择，再尝试更低维度。",
                   objective="compress", rounds=8)
    tests = [(h["preferred"], h["rank"]) for h in out["hypotheses"]]
    assert len(tests) == len(set(tests)) == 8
    assert tests[0][1] == tests[1][1] == 24
    assert out["hypotheses"][0]["strategy"] != out["hypotheses"][1]["strategy"]
    assert out["selection"]["rank"] < 24
    qualified_trials = [e for e in out["experiments"] if e["audit"] and qualified(e["audit"])]
    assert len(qualified_trials) == out["budget"]["eligible"] >= 2
    best = min(qualified_trials, key=lambda e: (e["protocol"]["rank"], -e["audit"]["comparisons"][0]["low"]))
    assert out["selection"]["evidence"] == best["id"] == out["directions"][0]["source"]
    assert out["budget"]["holdout_used"] and out["experiments"][-1]["protocol"]["rank"] == best["protocol"]["rank"]
    assert len(list(ws.folder(out["id"]).glob("intervention-*.npz"))) == 1
    assert "自适应选择" in report(out) and "8/8" in report(out)


@pytest.mark.parametrize("q, field, expected", [
    ("比较低秩投影与通道并保留 24 维", None, (.5, .5)),
    ("固定保留 24 维，比较不同方法", None, (.5, .5)),
    ("先从一半开始探索其他维数", None, (.5, None)),
    ("以保留 12 维作为起点，允许逐步降维。", None, (.25, None)),
    ("start with 60% and compare other ranks", None, (.6, None)),
    ("去除 30% 的特征", None, (.7, .7)),
    ("保留 25%，尝试其他比例", .5, (.5, .5)),
    ("固定分类头，调整保留比例", None, (None, None)),
])
def test_dimension_constraints_distinguish_start_and_fixed(q, field, expected):
    from autorerep.planning import search_plan
    plan = search_plan(dict(question=q, fraction=field), 48)
    assert (plan["start_fraction"], plan["fixed_fraction"]) == expected


def test_budget_stops_at_round_boundary_and_paused_time_does_not_count(ws, monkeypatch):
    from autorerep import graph
    clock = [100.]
    monkeypatch.setattr(graph, "monotonic", lambda: clock[0])
    task = ResearchInput(question="投影压缩能力", mode="offline", max_minutes=1)
    run, flag = new_run(task, "offline"), Event()
    researcher = Research(ws, KnowledgeBase(), run, flag)
    original = researcher.audit

    def after_audit(data):
        clock[0] += 30.
        original(data)
        flag.set()

    monkeypatch.setattr(researcher, "audit", after_audit)
    first = researcher.run(run)
    assert first["status"] == "paused" and first["budget"]["active_seconds"] == 30.
    clock[0] += 3600.  # Worker paused for an hour.
    flag.clear()
    second = researcher.run(first)
    assert second["status"] == "paused" and second["budget"]["completed"] == 2
    assert second["budget"]["active_seconds"] == 60.
    flag.clear()
    monkeypatch.setattr(researcher, "audit", original)
    final = researcher.run(second)
    assert final["status"] == "completed" and "时间预算" in final["budget"]["stop"]
    assert final["budget"]["completed"] == final["budget"]["used"] == 2
    assert final["budget"]["remaining"] == 10 and final["budget"]["holdout_used"]
    assert final["budget"]["active_seconds"] == 60.


def test_legacy_resume_keeps_original_first_support_policy(ws):
    run = new_run(ResearchInput(question="PCA 是否保留分类能力", rounds=2, mode="offline"), "offline")
    for key in ("objective", "budget", "max_minutes"):
        del run[key]
    out = Research(ws, KnowledgeBase(), run).run(run)
    assert out["card"]["search"]["objective"] == "focused"
    assert out["status"] == "completed" and out["budget"]["used"] == 1


def test_one_round_can_overrun_and_only_that_round_is_audited_before_holdout(ws, monkeypatch):
    from autorerep import graph
    clock = [0.]
    monkeypatch.setattr(graph, "monotonic", lambda: clock[0])
    execute = Research.execute
    audit = Research.audit

    def delayed_execute(self, run):
        execute(self, run)
        clock[0] += 62 if run["experiments"][-1]["kind"] == "hypothesis" else 120

    def delayed_audit(self, run):
        audit(self, run)
        clock[0] += 8 if run["experiments"][-1]["kind"] == "hypothesis" else 120

    monkeypatch.setattr(Research, "execute", delayed_execute)
    monkeypatch.setattr(Research, "audit", delayed_audit)
    out = research(ws, "检验低秩投影", objective="explore", max_minutes=1)
    assert out["budget"]["completed"] == out["budget"]["used"] == 1
    assert out["budget"]["eligible"] == 1 and out["budget"]["holdout_used"]
    assert clock[0] == 310 and out["budget"]["active_seconds"] == 70
    assert out["budget"]["remaining"] == 11 and "时间预算" in out["budget"]["stop"]
    assert out["selection"]["evidence"] == "E1"
    assert [e["id"] for e in out["experiments"] if e["audit"]] == ["E1", "E1A"]


@pytest.mark.parametrize("stage, completed", [("setup", 0), ("revision", 1)])
def test_no_new_trial_if_budget_expires_while_preparing_next_step(ws, monkeypatch, stage, completed):
    from autorerep import graph
    clock = [1.]
    monkeypatch.setattr(graph, "monotonic", lambda: clock[0])
    if stage == "setup":
        ground = Research.ground

        def delayed(self, run):
            ground(self, run)
            clock[0] += 61
        monkeypatch.setattr(Research, "ground", delayed)
    else:
        revise = graph.revise

        def delayed(*args):
            proposal = revise(*args)
            assert proposal is not None
            clock[0] += 61
            return proposal
        monkeypatch.setattr(graph, "revise", delayed)
    out = research(ws, "通道压缩检验", objective="explore", max_minutes=1)
    assert out["budget"]["completed"] == out["budget"]["used"] == out["round"] == completed
    assert out["budget"]["active_seconds"] == 61 and "时限" in out["budget"]["stop"]
    assert not out["directions"] and not out["budget"]["holdout_used"]
    assert len(list(ws.folder(out["id"]).glob("hypothesis-*.npz"))) == completed
