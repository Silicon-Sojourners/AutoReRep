"""Material → visual workspace → run integration without a model or personal workspace."""
from io import BytesIO
import json
import time

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

from autorerep import advisor, studio
from autorerep.local import Workspace
from autorerep.materials import initialize
from autorerep.server import create_app


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREREP_KB", "")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "placeholder-not-a-secret")
    fail = lambda *_args, **_kwargs: pytest.fail("real model client invoked during isolated test")
    monkeypatch.setattr(studio, "model_client", fail)
    monkeypatch.setattr(advisor, "model_client", fail)
    ws = Workspace(tmp_path / "workspace")
    ws.update({"mode": "offline", "api_key": "placeholder-not-a-secret"})
    with TestClient(create_app(ws)) as client:
        yield client, ws


def complete(client, spec):
    started = client.post("/api/runs", json=spec)
    assert started.status_code == 201, started.text[:200]
    assert started.json()["id"] == spec["initialization"]
    path = "/api/runs/" + spec["initialization"]
    for _ in range(400):
        run = client.get(path).json()
        if run["status"] not in ("running", "queued"):
            assert run["status"] == "completed", run["error"]
            assert run["usage"] == {"requests": 0, "tokens": 0}
            return run
        time.sleep(.025)
    pytest.fail("offline research did not complete")


def test_uploaded_model_and_source_become_single_checkpoint(local, tmp_path, monkeypatch):
    c, ws = local
    fitted = tmp_path / "reference"
    initialize(fitted, "digits")
    code = b"model = nn.Sequential(nn.Linear(64,48),nn.ReLU(),nn.Linear(48,10))\nraise Exception('not run')"
    model = (fitted / "model.npz").read_bytes()
    monkeypatch.setattr(MLPClassifier, "fit", lambda *_: pytest.fail("checkpoint was retrained"))
    created = c.post("/api/initialize", data={"dataset":"digits", "seed":"17"},
                     files={"model":("net.npz", model), "code":("net.py", code)})
    assert created.status_code == 200, created.text[:200]
    rid = created.json()["id"]
    data = created.json()["data"]
    assert data["card"]["model_source"] == "imported" and data["card"]["code"]["matched"]
    assert not data["loss"] and data["method"] is None
    assert not any(ws.uploads.iterdir())
    assert c.get("/api/runs").json() == []
    assert c.get(f"/api/visual/{rid}?experiment=E1").status_code == 404
    root = ws.folder(rid)
    before = (root / "model.npz").stat().st_mtime_ns
    spec = dict(initialization=rid, mode="offline", dataset="digits", seed=17, question="PCA 低秩压缩保留 24 维")
    for invalid in [dict(seed=22), dict(dataset="npz"), dict(upload="a"*32)]:
        assert c.post("/api/runs", json={**spec, **invalid}).status_code == 409
    run = complete(c, spec)
    assert run["validated"] == ["D1"]
    assert (root / "model.npz").stat().st_mtime_ns == before
    assert c.post("/api/runs", json=spec).status_code == 409
    assert c.delete("/api/initialize/" + rid).status_code == 409
    # Even a completed intervention must not become a browsable diagnostic sample.
    (root / "target.npz").rename(root / "held.npz")
    trial = run["experiments"][-1]
    assert trial["kind"] == "intervention"
    (root / f"intervention-{trial['protocol']['round_id']}.npz").rename(root / "trial.npz")
    assert c.get(f"/api/visual/{rid}?experiment={trial['id']}").status_code == 404
    viz = c.get(f"/api/visual/{rid}?experiment=E1").json()["data"]
    assert viz["method"]["experiment_id"] == "E1"
    ids = [s["id"] for s in viz["probabilities"]["samples"]]
    with np.load(root / "held.npz") as hidden:
        assert not np.intersect1d(hidden["ids"], ids).size
    assert [p[-1] for p in viz["method"]["after"]] == ids
    assert all(len(s["after"]) == 10 for s in viz["probabilities"]["samples"])


def test_data_npz_draft_can_be_discarded_or_consumed(local):
    c, ws = local
    x, y = load_digits(return_X_y=True)
    stream = BytesIO()
    np.savez(stream, Z=x, y=y, W=np.eye(x.shape[1], 10) / 100, b=np.zeros(10), seed=73,
             role=np.repeat(["fit", "diagnosis", "target"], [1000, 400, len(x)-1400]))
    def draft():
        return c.post("/api/initialize", data={"dataset":"npz"},
                      files={"data":("custom.npz", stream.getvalue())}).json()
    abandoned = draft()["id"]
    assert c.delete("/api/initialize/" + abandoned).status_code == 204
    assert not ws.folder(abandoned).exists()
    assert c.get("/api/visual/" + abandoned).status_code == 404
    item = draft()
    rid = item["id"]
    assert item["data"]["card"]["site"] == "Z"
    run = complete(c, dict(initialization=rid, dataset="npz", mode="offline",
                           question="固定读出头的低秩投影", goal="diagnosis", rounds=1))
    assert run["card"]["n_features"] == x.shape[1]
    assert run["seed"] == run["card"]["seed"] == 73
    assert not run["directions"]


def test_invalid_imports_leave_no_partial_draft(local):
    c, ws = local
    for files in ({"model":("bad.pkl", b"bad")}, {"data":("invalid.npz", b"bad")},
                  {"model":("bad.npz", b"bad")}, {"code":("bad.zip", b"bad")},
                  {"code":("bad.py", b"def broken(")}):
        response = c.post("/api/initialize", data={"dataset":"digits"}, files=files)
        assert response.status_code == 422
    assert c.post("/api/initialize", data={"dataset":"npz"}).status_code == 422
    assert not list(ws.runs.iterdir()) and not list(ws.uploads.iterdir())


class ViewReader:
    requested = ("model", "representation", "probability", "method")
    journey = []
    references = ["change","fake","energy","energy"]
    def __init__(self):
        self.calls = []
        self.tools = []

    def bind_tools(self, tools):
        assert [t.name for t in tools] == ["inspect_view"]
        return self

    def bind(self, response_format):
        assert response_format["type"] == "json_object"
        return self

    def invoke(self, messages):
        self.calls.append([m.content for m in messages])
        usage = {"input_tokens":9, "output_tokens":2, "total_tokens":11}
        if len(self.calls) == 1:
            return AIMessage(content="", usage_metadata=usage, tool_calls=[
                dict(name="inspect_view", id=view, args=dict(view=view))
                for view in self.requested])
        self.tools = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
        answer = dict(title="压缩前后", focus="比较准确率", observations=self.references,
                      caution="只解释诊断集", views=["method"], journey=self.journey)
        return AIMessage(content=json.dumps(answer), usage_metadata=usage)


def test_agent_gets_aggregates_only_and_uses_local_facts(local, monkeypatch):
    c, ws = local
    code = b"def project_private_name(): pass\n# private-code-comment"
    rid = c.post("/api/initialize", data={"dataset":"digits"}, files={"code":("source.py",code)}).json()["id"]
    complete(c, dict(initialization=rid, dataset="digits", mode="offline", goal="diagnosis",
                     question="优先选择互信息来检验通道压缩", rounds=1))
    client = ViewReader()
    monkeypatch.setattr(studio, "model_client", lambda *_: client)
    uri = "/api/visual/" + rid
    response = c.post(uri + "/guide", json={"question":"压缩如何改变预测？", "experiment":"E1"})
    assert response.status_code == 200
    result = response.json()
    assert result["usage"] == dict(requests=2, tokens=22)
    assert len(client.tools) == 4 and len(client.calls) == 2
    sent = json.dumps(client.calls)
    for private in ("private-code-comment", "project_private_name", ".py", "npz", "placeholder-not-a-secret",
                    "points", "samples", "axes", "labels", "train_ids", "input_weights", '"after"'):
        assert private not in sent
    assert set(client.tools[3]) == {"id","title","rank","width","energy","accuracy","changed"}
    saved = c.get(uri + "?experiment=E1").json()
    facts = studio.visual_facts(saved["data"])
    assert saved["brief"] == result and result["observations"] == [facts["change"], facts["energy"]]
    assert c.get(uri).json()["brief"] is None
    ws.update({"api_key":""})
    assert c.post(uri + "/guide", json={"question":"查看概率"}).status_code == 422

def test_long_visual_reply_keeps_the_measured_change(local, monkeypatch):
    c, _ = local
    rid = c.post("/api/initialize", data={"dataset":"digits"}).json()["id"]
    complete(c, dict(initialization=rid, dataset="digits", mode="offline", goal="diagnosis",
                     question="检验互信息通道筛选效果", rounds=1))
    client = ViewReader()
    client.references = ["layer0","layer1","layer2","layer3","readout","uncertainty","facts.change","energy"]
    monkeypatch.setattr(studio, "model_client", lambda *_: client)
    uri = "/api/visual/" + rid
    response = c.post(uri + "/guide", json={"question":"解释压缩改变了哪些预测", "experiment":"E1", "locale":"zh"})
    assert response.status_code == 200
    observations = response.json()["observations"]
    data = c.get(uri + "?experiment=E1").json()["data"]
    assert len(observations) == 4
    assert observations[0] == studio.visual_facts(data)["change"]
    assert f"{data['method']['changed']} predictions changed class" in observations[0]
    assert "in English regardless of interface language" in client.calls[0][0]


def test_guided_steps_locate_layers_and_prioritise_locally_without_sample_ids(local, monkeypatch):
    c, _ = local
    rid = c.post("/api/initialize", data={"dataset":"digits"}).json()["id"]
    complete(c, dict(initialization=rid, dataset="digits", mode="offline", goal="diagnosis",
                     question="保留 24 维 PCA", rounds=1))
    client = ViewReader()
    client.requested = ["impact","neighborhood"]
    client.references = ["impact","neighbors","change"]
    client.journey = ["untrusted","layer2","impact","impact","max_shift","network"]
    monkeypatch.setattr(studio, "model_client", lambda *_: client)
    uri = "/api/visual/" + rid
    result = c.post(uri+"/guide", json={"question":"分析前两维看不到的表征变化", "experiment":"E1", "locale":"zh"}).json()
    assert result["actions"] == [{"kind":"layer","layer":"hidden.relu"},{"kind":"impact"},{"kind":"max_shift"}]
    assert result["views"] == client.requested
    assert all(not isinstance(v, list) for v in client.tools[0].values())
    assert all("indices" not in layer and "points" not in layer for layer in client.tools[1])
    assert len(client.tools[1]) == 5
    assert not {"impact","max_shift","projection","flips","algorithm"} & set(studio.destinations(c.get(uri).json()["data"]))
    assert "total variation" in result["observations"][1]
    assert c.get(uri+"?experiment=E1").json()["brief"] == result

def test_agent_tours_use_aggregate_variance_without_transmitting_channels_or_points(local, monkeypatch):
    c, _ = local
    rid = c.post("/api/initialize", data={"dataset":"digits"}).json()["id"]
    uri = "/api/visual/" + rid
    data = c.get(uri).json()["data"]
    space = data["layers"][2]["space"]
    client = ViewReader()
    client.requested = ["representation"]
    client.references = ["layer2"]
    client.journey = ["orbit2", "channels2", "layer2"]
    monkeypatch.setattr(studio, "model_client", lambda *_: client)
    result = c.post(uri+"/guide", json={"question":"对照隐藏层三维投影与通道", "locale":"zh"}).json()
    assert result["actions"] == [{"kind":kind, "layer":"hidden.relu"} for kind in ("orbit","channels","layer")]
    assert "third component" in result["observations"][0]
    assert client.tools[0][2]["variance"] == data["layers"][2]["variance"]+[space["pc3"]]
    for item in client.tools[0]:
        assert set(item) == {"title","operation","dim","parameters","variance","zero_rate","mean","std"}
    text = '\n'.join(client.calls[-1])
    assert all(key not in text for key in ('"points"', '"depth"', '"values"', '"channels"', '"space"', '"indices"'))
    assert str(space["depth"][1]) not in text
    assert str(space["values"][2][0]) not in text or space["values"][2][0] == 0
    del data["layers"][2]["space"]
    assert not {"channels2","orbit2"} & set(studio.destinations(data))
