"""Exercise the production LangGraph routes using a scripted offline message transport."""

from threading import Event

import numpy as np
import pytest
from langchain_core.messages import AIMessage, ToolMessage

from autorerep.local import Workspace, read_json, save_json
from autorerep.openlab import repoagent as ra


class Script:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.messages = []

    def bind_tools(self, tools, **opts):
        self.allowed = {v.name for v in tools}
        return self

    def invoke(self, messages):
        self.messages.append(messages)
        item = next(self.actions)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            return AIMessage(content=item)
        name, params = item
        assert name in self.allowed
        return AIMessage(
            content="",
            tool_calls=[
                {"name": name, "args": params, "id": "call_" + str(len(self.messages))}
            ],
            usage_metadata={
                "input_tokens": 20,
                "output_tokens": 10,
                "total_tokens": 30,
            },
        )


@pytest.fixture()
def agent(tmp_path):
    ws = Workspace(tmp_path)
    p = ra.source_dir(ws, "demo")
    save_json(p / "meta.json", {"title": "Example", "goal": "improve", "metric": "mse"})
    (p / "source").mkdir()
    (p / "source/model.py").write_text("original=True\n")
    s = ra.create_study(
        ws, "demo", ra.Start(goal="Improve unseen performance", gpu=False)
    )
    return ra.ProjectAgent(ws, None, s, Event())


def test_notes_preserve_verified_observations_on_resume(agent):
    agent.active["turns"] = [
        {
            "calls": [
                {
                    "name": "shell",
                    "args": {"command": "cat result"},
                    "id": f"x{i}",
                    "type": "tool_call",
                }
            ],
            "results": ['{"returncode":0,"output":"verified 101"}'],
        }
        for i in range(14)
    ]
    agent.client = Script("handoff: verified 101", done("engineer report"), done("ok"))
    agent.run()
    assert agent.s["events"][0]["tool"] == "memo"
    assert "verified 101" in agent.client.messages[1][-1].content


def node(key, parents=None):
    return "plan", {
        "node": key,
        "parents": parents or [],
        "title": "Study " + key,
        "note": "finding",
    }


def done(report):
    return "finish", {"report": report}


def test_dynamic_handoff_branch_merge_revert_and_research_log(agent):
    agent.client = Script(
        ("read_file", {"path": "model.py"}),
        done("located training"),
        node("a"),
        ("checkpoint", {"label": "seed"}),
        ("delegate", {"role": "scientist", "mission": "Compare three mechanisms"}),
        ("write_file", {"path": "diag/probe.py", "text": "print(3)"}),
        node("b", ["a"]),
        done("rival"),
        node("c", ["a"]),
        node("d", ["a", "c", "b"]),
        node("a", ["d"]),
        ("changes", {}),
        ("restore", {"key": "S1"}),
        ("edit_file", {"path": "model.py", "old": "True", "new": "False"}),
        done("no formal evidence"),
    )
    result = agent.run()
    assert (
        result["status"] == "completed" and result["conclusion"] == "no formal evidence"
    )
    assert [v["role"] for v in result["notes"]] == ["Engineer", "Mechanism researcher"]
    assert (
        result["route"][-1]["parents"] == ["a", "c", "b"]
        and not result["route"][0]["parents"]
    )
    assert any("acyclic" in e["detail"] for e in result["events"])
    assert any(
        "probe.py" in e["detail"] and e["tool"] == "changes" for e in result["events"]
    )
    assert not (agent.root / "diag/probe.py").exists()
    assert (agent.root / "model.py").read_text() == "original=False\n"
    assert (agent.source / "source/model.py").read_text() == "original=True\n"
    assert any(isinstance(m, ToolMessage) for m in agent.client.messages[-1])
    assert result["usage"]["tokens"] == 30 * result["usage"]["requests"]


def test_recovery_uses_prior_tools_and_keeps_delegation(agent):
    agent.client = Script(
        ("write_file", {"path": "first", "text": "value"}), ConnectionError("offline")
    )
    s = agent.run()
    assert s["status"] == "paused"
    recovered = read_json(agent.base / "study.json")
    agent = ra.ProjectAgent(
        agent.ws, None, recovered, Event(), Script(done("ok"), done("complete"))
    )
    assert agent.run()["status"] == "completed"
    assert sum(1 for e in agent.s["events"] if e["tool"] == "write_file") == 1


def test_paused_before_next_command(agent):
    agent.client = Script()
    agent.pause.set()
    assert agent.run()["status"] == "paused" and not agent.client.messages


def test_pending_call_after_resume_uses_the_advertised_tool_set(agent):
    # After the engineer returns, the PI still lacks a panel to evaluate.
    agent.s["frames"].pop()
    assert agent.active["role"] == ra.PI
    assert not agent.s["panels"]
    agent.s.update(status="running", pending=[{"name": "evaluate", "args": {}}])
    agent.act(None)
    response = agent.active["turns"][-1]["results"][0]
    assert response.startswith("This tool is unavailable")
    assert "evaluate" not in response and "verify" not in response
    assert "plan" in response
    assert not agent.s["evaluations"]


def test_cannot_report_with_unread_methods(agent):
    agent.s["panels"] = 1
    agent.s["frames"].pop()
    proposal = {
        "node": "q",
        "claim": "claim",
        "command": "true",
        "alternative": "alt",
        "prediction": "test",
        "sign": "lower",
        "units": ["U-not-read"],
        "rationale": "link",
        "control": "ctrl",
        "reference": "other",
    }
    agent.client = Script(node("q"), ("evaluate", proposal), done("done"))
    s = agent.run()
    assert not s["evaluations"]
    assert any("actually read" in e["detail"] for e in s["events"])


def test_continues_after_support_and_only_best_snapshot_reaches_target(
    agent, monkeypatch
):
    s = agent.s
    s["panels"] = 2
    s["cards"] = {
        "a": {"unit_id": "U1", "unit_title": "test", "method_title": "invariance"}
    }
    calls = []

    def judge(source, base, study, p, resources):
        calls.append(p)
        eid = p["id"]
        v = {"E1": [0.5, 0.7, 0.01], "E2": [0.15, 0.1, 0.11], "T1": [0.1, 0.1, 0.12]}[
            eid
        ]
        (base / eid / "tree").mkdir(parents=True)
        return dict(
            **p,
            verdict="supported",
            stage="target" if eid == "T1" else "diagnosis",
            reviewed=True,
            eligible=eid != "T1",
            reason="host-based score",
            comparisons=[{"low": x} for x in v],
        ) | {"node": "h"}

    monkeypatch.setattr(ra.repojudge, "judge", judge)
    p = {
        "node": "h",
        "claim": "claim",
        "command": "python train.py",
        "alternative": "alt",
        "prediction": "test",
        "sign": "higher",
        "units": ["U1"],
        "rationale": "r",
        "control": "ctrl",
        "reference": "reference",
    }
    agent.client = Script(
        done("verified"),
        node("h"),
        ("evaluate", p),
        "analysis one",
        node("z", ["h"]),
        ("evaluate", dict(p, node="z")),
        "analysis two",
        done("first"),
        "no role authority to veto",
        done("final"),
    )
    agent.run()
    assert calls[-1] == {"id": "T1", "from": "E2"} and len(calls) == 3
    assert s["conclusion"] == "final"
    assert s["evaluations"][-1]["analysis"] == "no role authority to veto"
    assert s["project"]["holdout_used"]
    assert all(e["verdict"] == "supported" for e in s["evaluations"])


def test_project_revision_note_separate_from_independent_result(agent):
    rev = agent.base / "E1/tree"
    rev.mkdir(parents=True)
    (rev / "aaa.py").write_text("a" * 50000)
    (rev / "real.py").write_text("model=17")
    packet = ra.review_material(
        agent.base,
        {
            "id": "E1",
            "stage": "diagnosis",
            "telemetry": [{"stage": "diagnosis", "executed_files": ["real.py"]}],
        },
    )
    assert next(iter(packet["changes"])) == "real.py"
    assert "aaa.py" in packet["incomplete"]


@pytest.mark.parametrize(
    "attempt", ["../secret", "c:/outside", "/mount", "private/foo", "x/.env", "/.aws"]
)
def test_tool_path_is_scoped(agent, attempt):
    write = next(t for t in agent.file_tools() if t.name == "write_file")
    with pytest.raises(ValueError):
        write.invoke({"path": attempt, "text": "x"})


def test_review_separates_raw_guard_direction_from_interval_decision():
    checks = [
        {"metric": "log_loss", "against": "baseline", "passed": True, "delta": 0.174},
        {"metric": "ssim", "against": "control", "passed": False, "delta": 0.001},
    ]
    e = {
        "guard_checks": checks,
        "by_arm": {
            "candidate": {"log_loss": 0.869, "ssim": 0.991},
            "baseline": {"log_loss": 1.043},
            "control": {"ssim": 0.990},
        },
    }
    loss, structural = ra.view_result(e)["guard_checks"]
    assert loss["better"] == "lower" and loss["point_estimate"] == "improved"
    assert loss["comparator_value"] == 1.043 and loss["candidate_value"] == 0.869
    assert structural["better"] == "higher" and not structural["passed"]
    assert structural["point_estimate"] == "improved"
    assert "better" not in checks[0]
    assert ra.view_result({"guard_checks": checks})["guard_checks"] == checks


def test_no_credentials_in_events_or_review_payload():
    assert "abc123abcdef123456" not in ra.scrub("OPENAI_API_KEY=sk-" "abc123abcdef123456")
    assert "localuser" not in ra.scrub(
        r"C:\Users\localuser\.autorerep-studio\project-runs\abc"
    )
