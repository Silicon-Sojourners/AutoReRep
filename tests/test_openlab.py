"""Deterministic structural tests. Live model studies are explicit opt-in via tools.open_studies."""

from io import BytesIO
from time import sleep, monotonic
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from autorerep.advisor import ModelUnavailable
from autorerep.knowledge import KnowledgeBase
from autorerep.local import Workspace, read_json, save_json
from autorerep.openlab import workflow as w
from autorerep.openlab.scientist import Analysis, Review, visible_card
from autorerep.planning import ResearchInput
from autorerep.server import create_app
from tools.check_open_study import check


class Writer:
    """A test double never used by the app or live assessments."""

    def __init__(self, *args):
        self.questions = []

    def design(self, r):
        self.questions.append(r["lab"]["next_question"])
        plan = dict(
            title="Test",
            unit_id="U-x",
            method_id="M-y",
            unit_title="unit",
            method_title="method",
            source="page",
            reason="why",
            claim="hypothesis",
            alternative="alternative",
            prediction="prediction",
            math="y=x0",
            adaptation="estimate",
            prerequisite="rank",
            probe="variance",
            threshold=0.0,
            operator=">=",
            metric="mse",
            margin=0.0,
            baseline="offset",
            control="second offset",
            limit="synthetic",
        )
        return plan, dict(
            unit=dict(id="U-x", methods=[dict(id="M-y", evidence="page")]), method=dict(id="M-y")
        )

    def write(self, r, t, src):
        return f"# generated {r['round']} v{len(t['attempts']) + 1}\n"

    def correct_design(self, r, t):
        return {**t["plan"], "control": "fixed once"}

    def independent(self, r, t):
        return "# alternate implementation"

    def review(self, *args):
        return Review(finding="checked design", approved=True)

    def interpret(self, r, t):
        assert t["audit"]["validity"] in ("V", "U", "X")
        return Analysis(
            interpretation="measured", alternative="offset", next_question="q-" + t["id"], stop=False
        )


@pytest.fixture
def lab(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    ws.update(dict(api_key="unit-test-key", kb_path=""))
    uid = "f" * 32
    X = np.random.default_rng(90).normal(size=(240, 3))
    np.savez(ws.uploads / (uid + ".npz"), X=X, y=X[:, 0], task="regression", seed=17,
             role=np.repeat(["fit", "pilot", "diagnosis", "target"], [120, 24, 48, 48]))
    batches = []

    def execute(code, data, seed):
        assert set(data) == {"X_train", "y_train", "X_eval"}
        x = data["X_eval"][:, 0]
        assert not set(data["X_train"][:, 0]).intersection(x)
        batches.append((code, x.copy()))
        return dict(
            candidate=x, baseline=x + 1.0, control=x + 2.0, probe=np.array(np.var(data["X_train"][:, 0]))
        )

    monkeypatch.setattr(w.sandbox, "status", lambda: dict(available=True, detail="fixture"))
    monkeypatch.setattr(w.sandbox, "execute", execute)
    monkeypatch.setattr(w, "Scientist", Writer)
    spec = ResearchInput(engine="openlab", dataset="npz", upload=uid, question="test", rounds=2, seed=17)
    kb = KnowledgeBase()
    r = w.begin(ws, kb, spec)
    ws.save(r)
    return w.OpenResearch(ws, kb, r), r, batches


def test_adaptive_and_one_shot(lab):
    job, r, batches = lab
    r = job.run(r)
    assert r["validated"] == ["D1"]
    assert r["lab"]["target"]["audit"]["level"] == "A"
    assert job.agent.questions == ["", "q-E1"]
    roles = read_json(job.root / "roles.json")
    assert sum(map(len, roles.values())) == len(set(sum(roles.values(), []))) == 240
    assert len(batches) == 9
    assert len(np.unique(batches[0][1])) == len(roles["pilot"])
    assert len(batches[0][1]) == len(roles["target"])
    assert all(not set(rows).intersection(batches[-1][1]) for _, rows in batches[:-1])
    assert check(job.root, job.ws.uploads / (r["upload"] + ".npz"))["ok"]
    # Even if a target's output is lost, never run that batch again.
    (job.root / "T1.outputs.npz").unlink()
    r["stage"] = "execute"
    job.execute(r)
    assert len(batches) == 9 and w.current(r)["audit"]["validity"] == "X"


def test_rejected_design_without_code_does_not_break_next_trial(lab, monkeypatch):
    job, r, batches = lab
    original = job.agent.design

    def design(r):
        plan, src = original(r)
        if r["round"] == 1:
            plan["design_review"] = {"approved": False, "finding": "invalid tensor shape"}
        return plan, src

    monkeypatch.setattr(job.agent, "design", design)
    run = job.run(r)
    a, b = run["lab"]["trials"]
    assert a["audit"]["validity"] == "X" and not a["attempts"]
    assert b["audit"]["validity"] == "V" and run["lab"]["selected"] == "E2"
    assert run["validated"] == ["D1"] and len(batches) == 5
    assert check(job.root, job.ws.uploads / (r["upload"] + ".npz"))["ok"]


def test_diagnosis_only(lab):
    job, r, batches = lab
    r["goal"] = "diagnosis"
    r = job.run(r)
    assert len(batches) == 8 and r["lab"]["selected"]
    assert not r["lab"]["target"] and not r["validated"]
    assert not (job.root / "target.started.json").exists()


def test_failed_prerequisite_never_scores(lab, monkeypatch):
    job, r, batches = lab
    design = job.agent.design

    def infeasible(run):
        p, s = design(run)
        return {**p, "threshold": 1e6}, s

    monkeypatch.setattr(job.agent, "design", infeasible)
    r = job.run(r)
    assert all(t["audit"]["validity"] == "U" and not t["audit"]["scores"] for t in r["lab"]["trials"])
    assert len(batches) == 4 and not list(job.root.glob("*.protocol.json"))


def test_repair_before_scoring(lab, monkeypatch):
    job, r, batches = lab
    initial = w.sandbox.execute

    def bad(code, data, seed):
        raw = initial(code, data, seed)
        if "v1" in code:
            raw["candidate"] = raw["candidate"] + data["X_eval"].mean()
        return raw

    monkeypatch.setattr(w.sandbox, "execute", bad)
    r = job.run(r)
    for t in r["lab"]["trials"]:
        assert "批次" in t["attempts"][0]["error"]
        assert (
            t["attempts"][0]["superseded"]["control"] != "fixed once"
            and t["plan"]["control"] == "fixed once"
        )
        assert read_json(job.root / (t["id"] + ".protocol.json"))["version"] == 2
    assert r["validated"]


def test_reject_review_and_pause_resume(lab, monkeypatch):
    job, r, batches = lab
    r["engine_version"] = "5.8"  # Persisted legacy runs retain their original review node.

    def unavailable(*args):
        raise ModelUnavailable("interrupted")

    monkeypatch.setattr(job.agent, "review", unavailable)
    r = job.run(r)
    assert r["status"] == "paused" and r["next"] == "review" and not batches
    r["status"] = "queued"
    monkeypatch.setattr(job.agent, "review", lambda *args: Review(finding="wrong formula", approved=False))
    r = job.run(r)
    assert len(r["lab"]["trials"]) == 2 and not batches
    for t in r["lab"]["trials"]:
        assert len(t["attempts"]) == 3 and t["audit"]["validity"] == "X"


@pytest.mark.parametrize("problem", ["indices", "source", "code", "seed", "overlap"])
def test_reject_tampering_before_batch(lab, problem):
    job, r, batches = lab
    for node in ("ground", "search", "code", "review", "pilot", "freeze"):
        job.advance(node)({"run": r})
    file = job.root / "E1.protocol.json"
    p = read_json(file)
    if problem == "source":
        (job.root / "E1.v1.py").write_text("changed", encoding="utf8")
    elif problem == "overlap":
        roles = read_json(job.root / "roles.json")
        roles["pilot"].append(p["indices"][0])
        save_json(job.root / "roles.json", roles)
    else:
        p[problem] = [9999] if problem == "indices" else 123
        save_json(file, p)
    job.advance("execute")({"run": r})
    assert w.current(r)["audit"]["validity"] == "X" and len(batches) == 3


def test_contract(lab):
    job, r, _ = lab
    kb = job.kb
    spec = ResearchInput(engine="openlab", question="x")
    assert w.begin(job.ws, kb, spec)["rounds"] == 3
    with pytest.raises(ValueError):
        w.begin(job.ws, kb, spec.model_copy(update={"unit_id": "U-missing"}))
    job.ws.update(dict(api_key=""))
    with pytest.raises(ValueError):
        w.begin(job.ws, kb, spec)
    for val in (True, np.nan, np.inf, [2.0, 3.0]):
        with pytest.raises(ValueError):
            w.probe(dict(probe=val), {})
    assert visible_card(dict(card=dict(reference="hidden", duplicate_rows=5, other=2))) == {"other": 2}


def test_http_and_portable_bundle(lab, tmp_path):
    job, r, batches = lab
    with TestClient(create_app(job.ws)) as client:
        assert client.get("/api/openlab").json()["available"]
        inp = dict(engine="openlab", dataset="npz", question="http", rounds=1, upload=r["upload"])
        assert client.post("/api/runs", json={**inp, "mode": "offline"}).status_code == 422
        assert (
            client.post("/api/runs", json={**inp, "engine": "compression", "dataset": "wine"}).status_code
            == 422
        )
        created = client.post("/api/runs", json=inp)
        assert created.status_code == 201
        path = "/api/runs/" + created.json()["id"]
        until = monotonic() + 10
        while monotonic() < until:
            record = client.get(path).json()
            if record["status"] not in {"queued", "running"}:
                break
            sleep(0.03)
        assert record["status"] == "completed" and record["validated"]
        assert client.get(path + "/observations/E2").status_code == 404
        for stage in ["E1", "T1"]:
            obs = client.get(path + "/observations/" + stage).json()
            assert obs["metric"] == "mse" and len(obs["arms"]["candidate"]) == 48
            assert all(x == 1.0 for x in np.round(obs["arms"]["baseline"], 8))
        assert client.get(path + "/files/roles.json").status_code == 200
        assert client.get(path + "/files/fit.npz").status_code == 404
        out = tmp_path / "export"
        with ZipFile(BytesIO(client.get(path + "/bundle.zip").content)) as z:
            assert {"E1.v1.py", "report.md", "T1.outputs.npz", "E1.source.json"} <= set(z.namelist())
            assert all("private" not in f and b"unit-test-key" not in z.read(f) for f in z.namelist())
            z.extractall(out)
        assert check(out, job.ws.uploads / (r["upload"] + ".npz"))["ok"]


def test_independent_reference_detects_bad_centering(lab, monkeypatch):
    job, r, batches = lab
    initial = w.sandbox.execute

    def drift(code, data, seed):
        raw = initial(code, data, seed)
        if "alternate" in code:
            raw["control"] = raw["control"] + 0.2
        return raw

    monkeypatch.setattr(w.sandbox, "execute", drift)
    r = job.run(r)
    for t in r["lab"]["trials"]:
        assert t["audit"]["validity"] == "X" and "control" in t["audit"]["summary"]
    assert not list(job.root.glob("*.protocol.json")) and not r["budget"]["holdout_used"]


def test_explicit_metric_scope():
    from autorerep.openlab.scientist import requested_metric

    assert (
        requested_metric("归一化距离失真", {"metrics": ["neighbor_loss", "distance_stress"]})
        == "distance_stress"
    )
    assert requested_metric("以 Brier 评分", {"metrics": ["log_loss", "brier"]}) == "brier"
    assert requested_metric("同时考虑 MAE 和 MSE", {"metrics": ["mae", "mse"]}) is None
    assert requested_metric("选择合适的指标", {"metrics": ["mae", "mse"]}) is None
