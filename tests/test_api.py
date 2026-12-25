from io import BytesIO
import time
from zipfile import ZipFile

from fastapi.testclient import TestClient
import numpy as np
import pytest
from sklearn.datasets import load_digits

from autorerep.graph import Research
from autorerep.local import Workspace
from autorerep.planning import new_run, ResearchInput
from autorerep.server import create_app


def test_local_exhibition_is_opt_in_and_only_serves_its_manifest_and_panels(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREREP_KB", "")
    monkeypatch.delenv("AUTOREREP_EXHIBITION", raising=False)
    workspace = Workspace(tmp_path / "workspace")
    with TestClient(create_app(workspace)) as c:
        assert not c.get("/api/status").json()["exhibition"]
        assert c.get("/api/exhibition/index.json").status_code == 404
    public = tmp_path / "panels"
    public.mkdir()
    manifest = '[{"samples":[{"file":"demo-1.png"}]}]'
    (public / "index.json").write_text(manifest)
    (public / "demo-1.png").write_bytes(b"pixels")
    (public / "private.png").write_bytes(b"local")
    (public / "private.json").write_text("not for display")
    monkeypatch.setenv("AUTOREREP_EXHIBITION", str(public))
    with TestClient(create_app(workspace)) as c:
        assert c.get("/api/status").json()["exhibition"]
        assert c.get("/api/exhibition/index.json").text == manifest
        assert c.get("/api/exhibition/demo-1.png").content == b"pixels"
        assert c.get("/api/exhibition/private.json").status_code == 404
        assert c.get("/api/exhibition/private.png").status_code == 404
        assert c.get("/api/exhibition/..%5Csecret.png").status_code == 404
        assert c.post("/api/exhibition/index.json").status_code == 405
        (public / "index.json").write_text("[")
        assert c.get("/api/exhibition/index.json").status_code == 422


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREREP_KB", "")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "placeholder-private")
    w = Workspace(tmp_path)
    w.update({"mode": "offline"})
    with TestClient(create_app(w)) as c:
        yield c


def await_run(c, path):
    for _ in range(500):
        state = c.get(path).json()
        if state["status"] not in ("queued", "running"):
            return state
        time.sleep(.025)
    pytest.fail("local worker did not finish")


def test_api_research_and_export(api):
    assert api.get("/api/runs").json() == []
    created = api.post("/api/runs", json={"question": "比较低秩投影与通道筛选能否保留分类能力"})
    assert created.status_code == 201
    rid = created.json()["id"]
    path = "/api/runs/" + rid
    result = await_run(api, path)
    assert result["status"] == "completed" and result["validated"]
    assert result["mode"] == "offline"
    assert result["objective"] == "explore" and result["rounds"] == 12
    assert result["budget"]["completed"] == 12 and result["budget"]["holdout_used"]
    assert api.get("/api/runs").json()[0]["id"] == rid
    assert api.get(path + "/files/model.npz").status_code == 404
    assert api.get(path + "/files/target.npz").status_code == 404
    assert api.get(path + "/files/hypothesis-1.npz").status_code == 200
    report = api.get(path + "/report.md").text
    assert "## H1" in report and "已验证方向　D1" in report and "95%" in report
    with ZipFile(BytesIO(api.get(path + "/bundle.zip").content)) as z:
        assert z.testzip() is None
        assert {"intervention-12.npz", "H1.route.json", "report.md", "run.json", "task-v1.json"} <= set(z.namelist())
        assert not {"model.npz", "target.npz", "settings.json"} & set(z.namelist())
        assert b"placeholder-private" not in z.read("run.json")
    assert api.post(path + "/resume").status_code == 409
    assert api.patch(path, json={"title": "对比结果"}).json()["title"] == "对比结果"
    assert api.delete(path).status_code == 204
    assert api.get(path).status_code == 404


def test_settings_and_kb(api):
    assert api.get("/api/status").json()["kb"]["methods"] == 5
    kb = api.get("/api/knowledge").json()
    assert len(kb["nodes"]) == 7
    hits = api.get("/api/knowledge/search", params={"q": "PCA", "kind": "method"}).json()
    m = api.get("/api/knowledge/" + hits[0]["id"]).json()
    assert "主成分" in m["title"] and m["relations"]
    assert api.get("/api/knowledge/missing").status_code == 404
    assert api.put("/api/settings", json={"kb_path": "missing-path"}).status_code == 422
    assert api.put("/api/settings", json={"api_key": "transient-only"}).status_code == 200
    info = api.get("/api/settings")
    assert "transient-only" not in info.text and info.json()["connected"]
    from pathlib import Path
    assert "transient-only" not in (Path(info.json()["data_dir"]) / "settings.json").read_text()
    assert api.post("/api/runs", headers={"Origin":"https://unrelated.example"}, json={}).status_code == 403
    assert api.post("/api/runs", json={"question":"  "}).status_code == 422
    assert api.post("/api/runs", json={"question":"test", "upload":"../dummy"}).status_code == 422


def test_reindex_refreshes_matching_and_keeps_last_good_index(api, monkeypatch):
    before = api.get("/api/knowledge").json()
    assert api.post("/api/knowledge/reindex").json() == before
    question = {"q": "主成分分析"}
    matches = api.get("/api/knowledge/match", params=question).json()
    assert matches and all(hit["kind"] == "unit" for hit in matches)

    def invalid_catalog(path):
        raise ValueError("unreadable new card")

    monkeypatch.setattr("autorerep.server.library", invalid_catalog)
    assert api.post("/api/knowledge/reindex").status_code == 422
    assert api.get("/api/knowledge").json() == before
    assert api.get("/api/knowledge/match", params=question).json() == matches


def test_npz_upload_and_invalid_files(api):
    assert api.post("/api/uploads", files={"file": ("bad.npz", b"text")}).status_code == 422
    assert api.post("/api/runs", json={"question":"分类", "dataset":"npz"}).status_code == 422
    x, y = load_digits(return_X_y=True)
    buffer = BytesIO()
    np.savez(buffer, Z=x, y=y, W=np.eye(x.shape[1], 10) / 100, b=np.zeros(10), seed=31,
             role=np.repeat(["fit", "diagnosis", "target"], [1000, 400, len(x)-1400]))
    key = api.post("/api/uploads", files={"file": ("data.npz", buffer.getvalue())}).json()["id"]
    data = dict(question="低秩投影能否保留分类能力", dataset="npz", upload=key, goal="diagnosis")
    rid = api.post("/api/runs", json=data).json()["id"]
    study = await_run(api, "/api/runs/" + rid)
    assert study["seed"] == 31 and study["card"]["splits"]["train"] == 1000
    assert study["status"] == "completed" and study["card"]["site"] == "Z"
    assert study["evidence"] and not study["directions"]


def test_real_upload_is_never_replaced_with_defaults(api):
    buf = BytesIO()
    np.savez(buf, Z=np.ones((80, 2)), y=np.arange(80) % 2, W=np.eye(2), b=np.zeros(2))
    uid = api.post("/api/uploads", files={"file": ("real.npz", buf.getvalue())}).json()["id"]
    request = {"dataset": "npz", "upload": uid, "question": "Inspect uploaded model"}
    assert api.post("/api/runs", json=request).status_code == 422
    assert api.post("/api/runs", json={**request, "seed": 0}).status_code == 422
    assert api.post("/api/runs", json={**request, "dataset": "digits"}).status_code == 422
    assert api.get("/api/runs").json() == []


def test_stop_queued_and_resume(api, monkeypatch):
    from threading import Event
    started, proceed = Event(), Event()
    ground = Research.ground
    def delayed(self, record):
        started.set()
        proceed.wait(3)
        ground(self, record)
    monkeypatch.setattr(Research, "ground", delayed)
    rid = api.post("/api/runs", json={"question": "低秩压缩"}).json()["id"]
    assert started.wait(3)
    path = "/api/runs/" + rid
    assert api.delete(path).status_code == 409
    assert api.post(path + "/stop").status_code == 200
    proceed.set()
    paused = await_run(api, path)
    assert paused["status"] == "paused" and paused["next"] == "explore"
    assert api.post(path + "/resume").status_code == 200
    out = await_run(api, path)
    assert out["status"] == "completed" and out["validated"] == ["D1"]
    assert len([e for e in out["events"] if e["stage"] == "ground"]) == 1


def test_restart_recovers_unfinished(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREREP_KB", "")
    ws = Workspace(tmp_path)
    r = new_run(ResearchInput(question="PCA 低秩投影", mode="offline"), "local")
    r["status"] = "running"
    ws.save(r)
    with TestClient(create_app(ws)) as c:
        path = "/api/runs/" + r["id"]
        assert c.get(path).json()["status"] == "paused"
        assert c.post(path + "/resume").status_code == 200
        assert await_run(c, path)["status"] == "completed"
