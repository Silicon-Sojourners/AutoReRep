"""Offline fault injection for local HTTP, journal, uploads and execution boundaries."""

from io import BytesIO
from threading import Lock
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile

import pytest
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient

from autorerep import intake, local, server, supervisor, uploads
from autorerep.planning import ResearchInput, new_run


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREREP_KB", "")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-local")
    workspace = local.Workspace(tmp_path)
    workspace.update({"mode": "offline"})
    return workspace


def record(ws, **extra):
    run = new_run(ResearchInput(question="Local test", mode="offline"), "local")
    run["status"] = "paused"
    run.update(extra)
    ws.save(run)
    return run


def test_failed_setting_write_keeps_current_key_provider_and_index(ws, monkeypatch):
    original = ws.preferences.read_bytes()
    with TestClient(server.create_app(ws)) as client:
        before = client.get("/api/status").json()
        monkeypatch.setattr(
            server, "library", lambda _: SimpleNamespace(stats=lambda: {"units": 9})
        )

        def unavailable(*_):
            raise PermissionError("fixture")

        monkeypatch.setattr(local, "save_json", unavailable)
        response = client.put(
            "/api/settings",
            json={"model": "deepseek-new", "api_key": "temporary", "kb_path": ""},
        )
        assert response.status_code == 503
        assert "temporary" not in response.text
        assert client.get("/api/status").json() == before
        assert ws.key == "test-local"
        assert ws.preferences.read_bytes() == original


def test_submission_failure_then_immediate_retry_dispatches_once(ws, monkeypatch):
    run = record(ws, error="previous error")
    before = dict(run)
    seen = []

    class Job:
        def __init__(self, *_):
            pass

        def run(self, state):
            seen.append((state["id"], state["status"]))

    def unavailable(*_):
        raise OSError("fixture")

    monkeypatch.setattr(supervisor, "_engine", lambda _: Job)
    jobs = server.Supervisor(ws)
    try:
        with jobs.lock:
            # Keep both dispatches pending to exercise a stale callback for the same id.
            with monkeypatch.context() as patch:
                patch.setattr(ws, "save", unavailable)
                with pytest.raises(OSError):
                    jobs.submit(run)
            assert not jobs.active
            assert run == before == ws.load(run["id"])
            jobs.submit(run)
    finally:
        jobs.shutdown()
    assert seen == [(run["id"], "queued")]
    assert not jobs.active
    with pytest.raises(HTTPException) as closed:
        jobs.submit(run)
    assert closed.value.status_code == 503


def test_run_listing_handles_disappearance_and_missing_stop(ws, monkeypatch):
    gone, kept = record(ws), record(ws)
    with TestClient(server.create_app(ws)) as client:
        load = ws.load

        def concurrent_delete(rid):
            if rid == gone["id"]:
                raise FileNotFoundError
            return load(rid)

        monkeypatch.setattr(ws, "load", concurrent_delete)
        assert [r["id"] for r in client.get("/api/runs").json()] == [kept["id"]]
        assert client.get("/api/runs/" + gone["id"]).status_code == 404
        assert client.post("/api/runs/invalid/stop").status_code == 404


def test_completed_index_refreshes_on_edit_annotation_and_deletion(ws, monkeypatch):
    item = record(
        ws,
        status="completed",
        engine="openlab",
        lab={"kind": "autonomous"},
        project={"title": "Project"},
        evidence=[],
        hypotheses=[],
    )
    rid = item["id"]
    with TestClient(server.create_app(ws)) as client:
        loads = []
        load = ws.load

        def counted(key):
            loads.append(key)
            return load(key)

        monkeypatch.setattr(ws, "load", counted)
        before = client.get("/api/runs").json()
        assert before[0]["id"] == rid
        assert client.get("/api/runs").json() == before
        assert loads == [rid]
        local.save_json(ws.folder(rid) / "family_review.json", {"holm_p": 0.01})
        assert client.get("/api/runs").status_code == 200
        assert loads == [rid, rid]
        assert (
            client.patch(f"/api/runs/{rid}", json={"title": "Renamed"}).status_code
            == 200
        )
        assert client.get("/api/runs").json()[0]["title"] == "Renamed"
        assert client.delete(f"/api/runs/{rid}").status_code == 204
        assert client.get("/api/runs").json() == []


def test_recovery_never_rewrites_unreadable_or_misdirected_journals(ws):
    good = record(ws)
    rid = uuid4().hex
    bad = ws.folder(rid) / "run.json"
    local.save_json(bad, {**good, "status": "running"})
    legacy = ws.home / "project-runs" / uuid4().hex / "study.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("{", encoding="utf8")
    with TestClient(server.create_app(ws)) as client:
        assert [row["id"] for row in client.get("/api/runs").json()] == [good["id"]]
        assert client.get(f"/api/runs/{rid}").status_code == 409
        assert client.get("/api/projects").json()["runs"] == []
        assert ws.load(good["id"]) == good
        assert local.read_json(bad)["status"] == "running"
        assert legacy.read_text(encoding="utf8") == "{"
        with pytest.raises(ValueError):
            list(ws.journals())


def test_legacy_result_can_be_read_but_not_scheduled_or_edited(ws):
    rid = uuid4().hex
    ws.save({"id": rid, "title": "Historical result"})
    before = ws.load(rid)
    path = f"/api/runs/{rid}"
    with TestClient(server.create_app(ws)) as client:
        assert client.get(path).json()["title"] == before["title"]
        assert client.post(path + "/resume").status_code == 409
        assert client.patch(path, json={"title": "edit"}).status_code == 409
        assert client.delete(path).status_code == 409
    assert ws.load(rid) == before


def test_legacy_direct_access_checks_the_same_identity_as_recovery(ws):
    rid = uuid4().hex
    path = ws.home / "project-runs" / rid / "study.json"
    wrong = {"id": uuid4().hex, "status": "paused", "project": {"title": "old"}}
    local.save_json(path, wrong)
    with TestClient(server.create_app(ws)) as client:
        url = f"/api/projects/runs/{rid}"
        assert client.get(url).status_code == 404
        assert client.patch(url, json={"title": "other"}).status_code == 404
    assert local.read_json(path) == wrong


def test_rename_uses_raw_journal_and_display_remains_enriched(ws):
    run = record(ws, engine="openlab", lab={})
    folder = ws.folder(run["id"])
    local.save_json(
        folder / "presentation.json", {"title": "Local preview", "secret": "ignored"}
    )
    local.save_json(folder / "reassessment.json", {"note": "display annotation"})
    url = "/api/runs/" + run["id"]
    with TestClient(server.create_app(ws)) as client:
        response = client.patch(url, json={"title": "Edited"}).json()
        assert response["presentation"] == {"title": "Local preview"}
        assert client.get(url).json()["lab"]["review_note"] == "display annotation"
    saved = ws.load(run["id"])
    assert saved["title"] == "Edited" and saved["lab"] == {}
    assert "presentation" not in saved and "research" not in saved


def test_shared_upload_is_retained_until_last_owner_is_deleted(ws):
    key = uuid4().hex
    file = ws.uploads / (key + ".npz")
    file.write_bytes(b"shared")
    first = record(ws, upload=key)
    last = record(ws, upload=key, archived=True)
    legacy = record(ws, engine="openlab", lab={})
    legacy.pop("upload")
    ws.save(legacy)
    # Neither reference counting nor deletion should parse this optional sidecar.
    (ws.folder(legacy["id"]) / "presentation.json").write_text(
        "invalid", encoding="utf8"
    )
    with TestClient(server.create_app(ws)) as client:
        assert client.delete("/api/runs/" + first["id"]).status_code == 204
        assert file.read_bytes() == b"shared"
        assert client.delete("/api/runs/" + last["id"]).status_code == 204
        assert not file.exists()
        assert client.delete("/api/runs/" + legacy["id"]).status_code == 204


def test_interrupted_matrix_copy_leaves_no_partial_upload(ws, monkeypatch):
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("X.npy", "feature")
        archive.writestr("y.npy", "target")

    def interrupted(source, target):
        target.write(source.read(4))
        raise OSError("read failed")

    monkeypatch.setattr(uploads, "copyfileobj", interrupted)
    with pytest.raises(OSError):
        uploads.store_npz(ws.uploads, UploadFile(buf, filename="inputs.npz"))
    assert not list(ws.uploads.iterdir())


def test_staging_bounds_reads_without_declared_sizes(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "MIB", 1)
    source = BytesIO(b"x" * 1024)
    with pytest.raises(ValueError, match="16 MiB"):
        uploads.stage(tmp_path, UploadFile(source, filename="source.py"), "code")
    assert source.tell() == 17


@pytest.mark.parametrize("failure", ["copy", "prepare", "submit"])
def test_failed_launch_preserves_draft_and_removes_only_its_own_materials(
    ws, monkeypatch, failure
):
    key = uuid4().hex
    folder = ws.home / "intake" / key
    folder.mkdir(parents=True)
    original = folder / "data.npz"
    original.write_bytes(b"keep")
    existing = record(ws)
    option = dict(
        id="d",
        title="Test",
        objective="Analyze",
        success="Observe",
        scope="Local",
        kind="analyze",
    )
    draft = dict(
        id=key,
        task="geometry",
        facts={"features": 4, "structure": []},
        usage={},
        directions=[option],
        dataset="npz",
        seed=17,
    )
    request = intake.Launch(direction="d", resources={})
    monkeypatch.setattr(
        intake.project,
        "inspect_runtime",
        lambda *_: dict(available=True, detail="fixture"),
    )

    def fail(*_):
        raise OSError("fixture")

    if failure == "copy":

        def copy(_, target):
            target.write_bytes(b"partial")
            fail()

        monkeypatch.setattr(intake, "copyfile", copy)
    if failure == "prepare":
        monkeypatch.setattr(intake.project, "prepare", fail)
    else:
        monkeypatch.setattr(intake.project, "prepare", lambda *_: None)
    jobs = SimpleNamespace(submit=fail, lock=Lock(), kb=None)
    with pytest.raises(OSError, match="fixture"):
        intake.launch(ws, jobs, draft, request)
    assert list(ws.runs.iterdir()) == [ws.folder(existing["id"])]
    assert not list(ws.uploads.iterdir())
    assert original.read_bytes() == b"keep" and "run_id" not in draft
