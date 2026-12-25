"""Continuity, real source isolation and model routing. No credentials or external calls."""

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from autorerep import __version__
from autorerep.advisor import Advisor
from autorerep.knowledge import KnowledgeBase
from autorerep.local import Workspace, save_json
from autorerep.openlab import continuity, taskstudy
from autorerep.report import bundle
from autorerep.server import Supervisor, create_app


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    for name in (
        "OPENAI_API_KEY",
        "DS_APIKEY",
        "DEEPSEEK_API_KEY",
        "AUTOREREP_KEY_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    w = Workspace(tmp_path)
    (w.home / ".env").write_text(
        "OPENAI_API_KEY=sample-open\nDEEPSEEK_API_KEY=sample-deep\n"
    )
    w.update(dict(model="gpt-6.3-astra", kb_path=""))
    monkeypatch.setattr(
        taskstudy.sandbox, "status", lambda *_: dict(available=True, detail="fixture")
    )
    monkeypatch.setattr(taskstudy.sandbox, "local_endpoint", lambda: "unix:///var/run/docker.sock")
    bank = w.home / "taskbench"
    bank.mkdir()
    rows = 120
    role = np.repeat(["fit", "pilot", "diagnosis", "target"], [40, 10, 40, 30])
    np.savez(
        bank / "graph.npz",
        X=np.zeros((rows, 28, 35)),
        y=np.arange(rows) % 2,
        role=role,
        groups=np.arange(rows),
    )
    save_json(
        bank / "graph.json",
        dict(
            note="test fixture", counts=dict(fit=40, pilot=10, diagnosis=40, target=30)
        ),
    )
    return w


def test_provider_scoped_keys_and_response_blocks(fixture):
    w = fixture
    import tomllib
    from pathlib import Path
    release=tomllib.loads((Path(__file__).resolve().parents[1]/"pyproject.toml").read_text(encoding="utf8"))
    assert __version__ == release["project"]["version"] == "2.0.0.dev0"
    assert w.key == "sample-open"
    w.update(dict(model="deepseek-flash", api_key="replaced"))
    assert w.key == "replaced" and w.key_for("gpt-6.3-astra") == "sample-open"
    assert "sample-open" not in str(w.describe())
    assert "replaced" not in w.preferences.read_text()
    msg = AIMessage(
        content=[dict(type="text", text='{"ok":true}')],
        usage_metadata=dict(total_tokens=5, input_tokens=3, output_tokens=2),
    )
    run = dict(usage=dict(tokens=0, requests=0))
    assert (
        Advisor._call(SimpleNamespace(invoke=lambda _: msg), [], run).content
        == '{"ok":true}'
    )
    assert run["usage"] == dict(tokens=5, requests=1)


def test_effect_cannot_confirm_a_contradicted_mechanism():
    q = dict(
        verdict="contradicted",
        active_hypothesis="H1",
        hypotheses=[dict(id="H1", parents=[])],
    )
    t = dict(id="T1", audit=dict(validity="V", direction=1, level="A"), inquiry=q)
    r = {}
    continuity.record(r, t)
    continuity.record(r, t)
    assert t["effect"] == "supported"
    assert (
        t["mechanism"] == "contradicted"
        and q["hypotheses"][0]["status"] == "contradicted"
    )
    assert len(r["research"]["history"]) == 1


def test_after_success_continue_then_rank_by_weakest_bound(fixture):
    kb = KnowledgeBase()
    r = taskstudy.make_task(fixture, kb, "graph", continuity.Request(rounds=2))
    job = taskstudy.TaskResearch(fixture, kb, r)
    job.ground(r)

    def trial(id, lower):
        a = dict(
            validity="V",
            level="F",
            eligible=True,
            direction=1,
            checks=[dict(passed=True)],
            comparisons=[
                dict(low=x, against=k)
                for x, k in zip(lower, ("baseline", "control", "reference"))
            ],
        )
        return dict(id=id, audit=a, attempts=[{}], plan=dict(adaptation="proposal"))

    r["lab"].update(stop=True, next_question="", trials=[trial("E1", [0.2, 0.01, 0.9])])
    r.update(stage="decide")
    job.decide(r)
    assert r["next"] == "search" and r["round"] == 2 and not r["lab"]["target"]
    r["lab"]["trials"].append(trial("E2", [0.1, 0.1, 0.1]))
    job.decide(r)
    assert r["lab"]["selected"] == "E2" and r["lab"]["target"]["from"] == "E2"


def test_branch_keeps_parent_and_prevents_reusing_holdout(fixture, monkeypatch):
    ws = fixture

    def submit(self, r):
        self.ws.save(r)
        return r

    monkeypatch.setattr(Supervisor, "submit", submit)
    with TestClient(create_app(ws)) as c:
        a = c.get("/api/tasks").json()
        assert len(a) == 8 and sum(t["available"] for t in a) == 1
        assert (
            c.post("/api/tasks/graph/start", json={"profile": "../bad"}).status_code
            == 422
        )
        parent = c.post(
            "/api/tasks/graph/start", json={"research_mode": "autonomous", "rounds": 2}
        ).json()
        parent["lab"]["trials"] = [
            dict(id="E1", audit=dict(direction=1, validity="V", level="F"))
        ]
        parent.update(status="completed", stage="finish")
        ws.save(parent)
        path = ws.folder(parent["id"]) / "run.json"
        old = path.read_bytes()
        branch = c.post(
            "/api/runs/" + parent["id"] + "/continue",
            json={"research_mode": "guided", "question": "new goal"},
        )
        assert branch.status_code == 201
        child = branch.json()
        assert (
            child["research"]["parent_id"] == parent["id"]
            and child["goal"] == "diagnosis"
        )
        assert child["question"] == "new goal" and child["research_mode"] == "guided"
        assert path.read_bytes() == old
        assert (
            c.get("/api/runs/" + parent["id"]).json()["research"]["children"][0]["id"]
            == child["id"]
        )
        job = taskstudy.TaskResearch(ws, KnowledgeBase(), child)
        job.ground(child)
        assert not (job.root / "private/target.npz").exists()
        assert b"sample-open" not in bundle(job.root, child)
        save_json(ws.home / "taskbench/graph.used.json", {})
        assert c.post("/api/tasks/graph/start", json={}).json()["goal"] == "diagnosis"


def test_independent_units_do_not_introduce_cross_panel_leakage():
    groups = np.repeat(np.arange(60), 3)
    y = groups % 2
    panels = taskstudy.split_panels(y, groups, "graph", 3)
    assert len(panels) == 3
    assert len(set(np.concatenate(panels))) == len(y)
    assert sum(len(set(groups[i])) for i in panels) == 60
    assert all(set(y[i]) == {0, 1} for i in panels)


def test_witness_is_exploratory_with_mechanically_positive_direction():
    raw = dict(candidate_signal=np.ones(10), control_signal=np.zeros(10))
    assert (
        taskstudy.score_prediction("higher", raw, np.arange(10), 1, 2)["state"]
        == "exploratory"
    )
    assert (
        taskstudy.score_prediction("lower", raw, np.arange(10), 1, 2)["state"]
        == "contradicted"
    )
    assert (
        taskstudy.score_prediction("lower", raw, np.zeros(10), 1, 2)["state"]
        == "unresolved"
    )
