"""Strict mode with a scripted LangChain endpoint. Retrieval and experiments stay real."""
import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from autorerep import advisor
from autorerep.graph import Research
from autorerep.knowledge import KnowledgeBase
from autorerep.local import Workspace, read_json
from autorerep.planning import ResearchInput, new_run


@pytest.fixture
def ws(monkeypatch, tmp_path):
    monkeypatch.setattr(advisor, "model_client", lambda *_: pytest.fail("unexpected network client"))
    workspace = Workspace(tmp_path)
    workspace.update({"api_key": ""})
    return workspace


def start():
    task = ResearchInput(question="比较通道筛选和低秩投影，保留 24 维。", mode="model", objective="focused")
    return new_run(task, "deepseek-flash")


def proposal(strategy, method):
    return dict(strategy=strategy, preferred=method, fraction=.5, claim="保留判别信息",
                prediction="准确率下降不超过两个百分点", limit="只考察固定分类头", reason="比较相同维数下的压缩损失")


def execute(experiment_id):
    return "execute_trial", dict(experiment_id=experiment_id, rationale="按登记协议验证压缩后的分类效果")


EXPLORE = [
    ("search_units", {"query": "通道筛选"}),
    ("read_method", {"method_id": "M-F10-002"}),
    dict(applicable=True, interpretation="先筛选通道", hypotheses=[proposal("channel", "M-F10-002")]),
]
REVISE = [
    ("inspect_audit", {"experiment_id": "E1"}),
    ("read_method", {"method_id": "M-F03-006"}),
    dict(reason="通道筛选损失过大，按相同维数改用低秩投影。", next_test=proposal("subspace", "M-F03-006")),
]
REPORT = dict(interpretation="投影在该设置下通过了留出检验。", alternative="不同初始化仍需另行研究。")


class Script:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.contexts = []

    def bind_tools(self, tools):
        self.names = [tool.name for tool in tools]
        return self

    def bind(self, *, response_format):
        assert response_format == {"type": "json_object"}
        self.names = []
        return self

    def invoke(self, messages):
        context = json.loads(messages[1].content)
        returned = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
        self.contexts.append((context, returned))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        usage = dict(input_tokens=30, output_tokens=10, total_tokens=40)
        if isinstance(response, tuple):
            name, args = response
            assert self.names == [name]
            call = dict(name=name, args=args, id=f"call-{len(self.contexts)}")
            return AIMessage(content="", tool_calls=[call], usage_metadata=usage)
        assert self.names == []
        return AIMessage(content=json.dumps(response), usage_metadata=usage)


def test_model_tools_carry_evidence_across_rounds(ws):
    run = start()
    chat = Script(*EXPLORE, execute("E1"), *REVISE, execute("E2"), execute("E2A"), REPORT)
    r = Research(ws, KnowledgeBase(), run, client=chat).run(run)
    assert r["status"] == "completed", r["error"]
    assert r["validated"] == ["D1"] and r["commentary"] == REPORT
    assert [h["origin"] for h in r["hypotheses"]] == ["model", "model"]
    assert r["hypotheses"][1]["reason"] == REVISE[-1]["reason"]
    assert r["usage"] == {"requests": 10, "tokens": 400}
    log = ws.load(r["id"])["interactions"]
    assert [(item["role"], [c["tools"] for c in item["calls"]]) for item in log] == [
        ("explore", [["search_units"], ["read_method"], []]),
        ("execute", [["execute_trial"]]),
        ("revise", [["inspect_audit"], ["read_method"], []]),
        ("execute", [["execute_trial"]]),
        ("intervene", [["execute_trial"]]),
        ("interpret", [[]]),
    ]
    units, method = chat.contexts[2][1]
    assert units and method["id"] == "M-F10-002"
    first, second, held = [e for e in r["experiments"] if e["audit"]]
    audit, method = chat.contexts[6][1]
    assert method["id"] == "M-F03-006"
    assert audit == log[2]["tools"][0]["result"]
    assert audit["comparisons"] == first["audit"]["comparisons"]
    assert audit["failed"] == [c for c in first["audit"]["checks"] if not c["passed"]]
    root = ws.folder(r["id"])
    for index, trial in [(3, first), (7, second), (8, held)]:
        context = chat.contexts[index][0]
        assert context["experiment_id"] == trial["id"]
        assert context["protocol"] == trial["protocol"] == read_json(root / (trial["id"] + ".plan.json"))["protocol"]
    assert chat.contexts[-1][0]["evidence"] == r["evidence"]


@pytest.mark.parametrize("responses", [
    pytest.param([], id="missing-key"),
    pytest.param([ConnectionError("private-response")], id="unreachable"),
    pytest.param([*EXPLORE[:2], {}, {}], id="invalid-reply"),
    pytest.param([("search_units", {"query": "zxqv439qxaz"})] * 2, id="no-units"),
])
def test_model_failure_pauses_without_local_substitution(ws, responses):
    client = Script(*responses) if responses else None
    run = start()
    r = Research(ws, KnowledgeBase(), run, client=client).run(run)
    assert r["status"] == "paused" and r["next"] == "explore" and r["error"]
    assert not r["hypotheses"] and not r["experiments"] and not r["conclusion"]
    assert r["usage"]["requests"] == len(responses)
    assert "private-response" not in json.dumps(ws.load(run["id"]))


def test_wrong_trial_cannot_run_and_resume_uses_original_protocol(ws):
    kb, run = KnowledgeBase(), start()
    chat = Script(*EXPLORE, execute("E2"), execute("E1A"))
    paused = Research(ws, kb, run, client=chat).run(run)
    assert paused["status"] == "paused" and paused["next"] == "execute"
    assert paused["experiments"][-1]["id"] == "E1" and not paused["experiments"][-1]["result"]
    assert not list(ws.folder(run["id"]).glob("hypothesis-*.npz"))
    saved = ws.load(run["id"])
    retry = Script(execute("E1"), *REVISE, execute("E2"), execute("E2A"), REPORT)
    out = Research(ws, kb, saved, client=retry).run(saved)
    assert out["status"] == "completed" and out["validated"] == ["D1"]
    assert retry.contexts[0][0] == chat.contexts[-1][0]
    assert [e["stage"] for e in out["events"]].count("execute") == 3


@pytest.mark.parametrize("reply", [
    pytest.param(ConnectionError("offline"), id="network-loss"),
    pytest.param(dict(reason="改变维数", next_test={**proposal("subspace", "M-F03-006"), "fraction": .7}),
                 id="different-rank"),
    pytest.param(dict(reason="重复当前方法", next_test=proposal("channel", "M-F10-002")), id="repeated-test"),
])
def test_failed_revision_keeps_completed_audit_without_repeating_it(ws, reply):
    kb, run = KnowledgeBase(), start()
    chat = Script(*EXPLORE, execute("E1"), *REVISE[:2], reply)
    paused = Research(ws, kb, run, client=chat).run(run)
    assert paused["status"] == "paused" and paused["next"] == "decide"
    assert len(paused["hypotheses"]) == 1 and not paused["directions"]
    assert paused["evidence"][0]["id"] == "E1"
    saved = ws.load(run["id"])
    retry = Script(*REVISE, execute("E2"), execute("E2A"), REPORT)
    out = Research(ws, kb, saved, client=retry).run(saved)
    assert out["status"] == "completed" and out["validated"] == ["D1"]
    assert out["evidence"][0] == paused["evidence"][0]
    assert [e["stage"] for e in out["events"]].count("audit") == 3


def test_deep_model_corrects_duplicate_and_explores_after_functional_support(ws):
    run = new_run(ResearchInput(question="先用互信息检验通道，若不支持就改检验低秩投影。", rounds=3), "deepseek-flash")
    correction = dict(reason="在已有支持上进一步压缩以检验边界。",
                      next_test={**proposal("subspace", "M-F03-006"), "fraction": .25})
    chat = Script(*EXPLORE, execute("E1"), *REVISE, execute("E2"),
                  ("inspect_audit", {"experiment_id": "E2"}), ("read_method", {"method_id": "M-F03-006"}),
                  REVISE[-1], correction, execute("E3"), execute("E3A"), REPORT)
    out = Research(ws, KnowledgeBase(), run, client=chat).run(run)
    assert out["status"] == "completed", out["error"]
    assert out["budget"]["completed"] == 3 and out["budget"]["holdout_used"]
    assert [h["origin"] for h in out["hypotheses"]] == ["model"] * 3
    assert [h["rank"] for h in out["hypotheses"]] == [24, 24, 12]
    assert [h["status"] for h in out["hypotheses"]] == ["rejected", "supported", "supported"]
    decision, tools = chat.contexts[10]
    assert tools[0]["id"] == "E2"
    assert decision["previous"][-1]["gain_low_nat"] > 0
    assert not any(o["preferred"] == "M-F03-006" and o["rank"] == 24 for o in decision["candidates"])
    assert any("correction" in item for item in out["interactions"])
    assert out["directions"][0]["source"] == "E3"
    assert sum(e["kind"] == "intervention" for e in out["experiments"]) == 1
    assert [m["role"] for m in out["interactions"]][-2:] == ["intervene", "interpret"]


def test_model_can_close_before_round_limit_with_reason_and_keep_earlier_support(ws):
    task = ResearchInput(question="比较低秩投影和通道筛选。", rounds=18, goal="diagnosis")
    run = new_run(task, "deepseek-flash")
    closure = dict(reason="已比较指定操作并完成等维对照，暂无新的可区分预测。", next_test=None)
    chat = Script(EXPLORE[0], REVISE[1], dict(applicable=True, interpretation="先投影",
                  hypotheses=[proposal("subspace", "M-F03-006")]), execute("E1"),
                  REVISE[0], EXPLORE[1], dict(reason="同维换用通道选择。", next_test=proposal("channel", "M-F10-002")),
                  execute("E2"), ("inspect_audit", {"experiment_id":"E2"}), REVISE[1],
                  closure, dict(interpretation="本次只诊断，未使用留出集。", alternative="其他秩可能不同。"))
    out = Research(ws, KnowledgeBase(), run, client=chat).run(run)
    assert out["status"] == "completed" and out["budget"]["remaining"] == 16
    assert out["budget"]["stop"] == closure["reason"]
    assert not out["directions"] and out["selection"]["evidence"] == "E1"
    assert out["evidence"][0]["summary"] in out["conclusion"]
    assert out["evidence"][1]["summary"] not in out["conclusion"]
