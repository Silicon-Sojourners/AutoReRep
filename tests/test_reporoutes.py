"""Exercise the local project HTTP surface and real supervisor, without launching a model or GPU."""

import json
import os
from io import BytesIO
from threading import Event
from time import monotonic, sleep
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from autorerep.local import Workspace, read_json, save_json
from autorerep.openlab import repoexec
from autorerep.openlab.repoagent import ProjectAgent, run_dir, source_dir
from autorerep.server import create_app

API = "/api/projects"
SECRET = "sk-" "test-only-dummy-credential"
GOAL = "降低未来时段预测误差"


def archive(files):
    buf = BytesIO()
    with ZipFile(buf, "w") as out:
        for path, content in files.items():
            out.writestr(path, content)
    return buf.getvalue()


SOURCE = archive(
    {
        "author-project/train.py": "print('original')\n",
        "author-project/README.md": "example credential: " + SECRET,
        "author-project/.env": "KEY=" + SECRET,
        "author-project/.git/config": "hidden",
        "author-project/model.bin": b"\0binary",
    }
)


def dataset(reverse=False, change=False, recode=False, swap_roles=False):
    # Almost all columns tie, including every column sampled by the fast row comparison.
    x = np.zeros((60, 17), dtype=np.float32)
    x[:, 1] = np.arange(len(x))
    if change:
        x[5, 1] += 0.5
    arrays = {
        "X": x,
        "y": np.arange(60) ** 2,
        "groups": np.arange(60) // 2,
        "role": np.repeat(["fit", "pilot", "diagnosis", "target"], [10, 6, 28, 16]),
    }
    if recode:
        arrays["X"] = x.astype(np.float64)
        arrays["X"][::2, 0] = -0.0
    if swap_roles:
        # Swap whole groups; both files are valid alone, with identical role counts.
        arrays["role"][[0, 1, 58, 59]] = ["target", "target", "fit", "fit"]
    buf = BytesIO()
    np.savez(buf, **{k: v[::-1] if reverse else v for k, v in arrays.items()})
    return buf.getvalue()


def upload(client, data=None, source=SOURCE, **form):
    files = {"source": ("repo.zip", source)}
    if data is not None:
        files["data"] = ("records.npz", data)
    fields = {"title": "  预测  ", "goal": GOAL, "metric": "mse", **form}
    return client.post(API + "/import", files=files, data=fields)


def start(client, project, **options):
    if project.get("has_data"):
        url=f"{API}/{project['id']}/protocol"
        current=client.get(API).json()["projects"]
        spec=next(t["source_protocol"] for t in current if t["id"]==project["id"])
        if spec["status"]=="pending":
            assert client.post(f"{API}/{project['id']}/start", json={"goal":GOAL}).status_code==422
            request={"revision":spec["revision"],"confirmed":True,
                     "values":{f["key"]:f["value"] or "explicit test setting" for f in spec["fields"]},
                     "constraints":{"metric":project["metric"],"seed":71}}
            response=client.post(url,json=request)
            assert response.status_code==200,response.text
            project.update(response.json())
    result = client.post(f"{API}/{project['id']}/start", json={"goal": GOAL, **options})
    assert result.status_code == 200, result.text
    queued = result.json()
    assert queued["status"] == "queued"
    return f"{API}/runs/{queued['id']}"


def wait(client, url, status):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        state = client.get(url).json()
        if state["status"] == status:
            return state
        sleep(0.01)
    pytest.fail(f"Expected {status}, got {state['status']}: {state['summary']}")


def complete(agent):
    agent.s.update(status="completed", conclusion="研究结论")
    agent.save()


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREREP_KB", "")
    monkeypatch.setenv("AUTOREREP_KEY_FILE", str(tmp_path / "absent"))
    monkeypatch.setattr(ProjectAgent, "run", complete)
    workspace = Workspace(tmp_path)
    workspace.update({"model": "deepseek-flash", "api_key": SECRET})
    return workspace


@pytest.fixture
def client(ws):
    with TestClient(create_app(ws)) as c:
        yield c


def test_geometry_only_replays_exact_registered_correspondences(client, ws):
    from tools.register_geometry import pack_scene

    project = upload(client, dataset()).json()
    url = start(client, project, gpu=False)
    state = wait(client, url, "completed")
    base = run_dir(ws, state["id"])
    study = read_json(base / "study.json")
    source = base / "measured"
    source.mkdir()
    # The calibration view and missing depth must both stay out of the overlay.
    xyz = np.arange(12, dtype=np.float32).reshape(2, 1, 2, 3)
    np.savez(
        source / "scene.npz",
        xyz=xyz,
        reference_xyz=xyz + [0.125, 0, 0],
        rgb=xyz.astype(np.uint8),
        valid=np.array([[[True, True]], [[True, False]]]),
    )
    save_json(source / "inference.json", {})
    save_json(
        source / "metrics.json",
        {
            "pooled": {
                "point_mean_m": 0.125,
                "depth_rmse_m": 0,
                "depth_abs_rel": 0,
            }
        },
    )
    out = base / "original" / "scene0"
    scene = pack_scene(source, out, "mock")
    path = url + "/geometry/"
    assert client.get(path + "0").status_code == 404
    study["project"]["geometry"] = [scene]
    save_json(base / "study.json", study)
    raw = client.get(path + "0").content
    assert len(raw) == 28
    assert list(raw[-4:]) == [6, 7, 8, 159]
    assert client.get(path + "-1").status_code == 404
    assert client.get(path + "1").status_code == 404
    (out / "points.bin").write_bytes(b"short")
    assert client.get(path + "0").status_code == 404


def test_samples_replay_only_registered_reviewed_rows(client, ws):
    project = upload(client, dataset()).json()
    url = start(client, project, gpu=False)
    rid = wait(client, url, "completed")["id"]
    path = url + "/samples/E1"
    base = run_dir(ws, rid)
    folder = base / "E1"
    folder.mkdir()
    state = read_json(base / "study.json")
    state["evaluations"] = [
        {
            "id": "E1",
            "reviewed": False,
            "metric": "mse",
            "n": 2,
            "verdict": "unresolved",
        }
    ]
    save_json(base / "study.json", state)
    protocol = {
        "study_id": rid,
        "metric": "mse",
        "stage": "diagnosis",
        "ids": [16, 17],
        "proposal": {"id": "E1"},
    }
    save_json(folder / "protocol.json", protocol)
    arms = {
        key: [1.5, 2.5] for key in ("candidate", "control", "reference", "baseline")
    }
    np.savez(
        folder / "matrix.npz", index=[16, 17], truth=[256, 289], groups=[8, 8], **arms
    )
    assert client.get(path).status_code == 404
    assert "descriptive" not in client.get(url).json()["evaluations"][0]
    state["evaluations"][0]["reviewed"] = True
    save_json(base / "study.json", state)
    row = client.get(path + "?index=1").json()
    result = client.get(url).json()["evaluations"][0]
    assert result["descriptive"]["baseline"]["tied"] == 1
    assert result["verdict"] == "unresolved"
    assert "descriptive" not in read_json(base / "study.json")["evaluations"][0]
    assert row["truth"] == [289] and row["input"][1] == 17 and row["shape"] == []
    assert row["total"] == 2 and row["arms"] == {k: [2.5] for k in arms}
    for suffix in ("?index=2", "?index=-1"):
        assert client.get(path + suffix).status_code == 404
    assert client.get(url + "/samples/T1").status_code == 404
    np.savez(folder / "matrix.npz", index=[16, 44], truth=[256, 289], **arms)
    assert client.get(path + "?index=1").status_code == 409
    save_json(folder / "protocol.json", {**protocol, "ids": [16, 44]})
    assert client.get(path + "?index=1").status_code == 409


@pytest.mark.parametrize("with_data", [True, False])
def test_import_launch_and_public_workspace(client, ws, monkeypatch, with_data):
    resources = {}

    def inspect(agent):
        resources.update(agent.resources())
        complete(agent)

    monkeypatch.setattr(ProjectAgent, "run", inspect)
    assert client.get(API).json() == {"projects": [], "runs": []}
    project = upload(
        client, dataset() if with_data else None, data_note="公开说明"
    ).json()
    assert project["title"] == "预测" and project["goal"] == GOAL
    assert project["files"] == 3 and project["has_data"] is with_data
    assert project["dataset"] == ("records.npz" if with_data else "")
    assert project["metric"] == ("mse" if with_data else "")
    url = start(client, project, gpu=False, cpus=3, memory_mb=4096, minutes=7, rounds=1)
    state = wait(client, url, "completed")
    assert state["minutes"] == 7 and state["rounds"] == 1
    assert (
        resources["cpus"] == 3
        and resources["memory_mb"] == 4096
        and not resources["gpu"]
    )
    assert state["panels"] == int(with_data)
    assert state["files"] == ["README.md", "model.bin", "train.py"]
    assert (
        not {"frames", "pid", "calls", "cards", "notes", "pending", "commands"}
        & state.keys()
    )
    catalog = client.get(API)
    assert catalog.json()["projects"] == [project]
    (entry,) = catalog.json()["runs"]
    assert entry["id"] == state["id"] and "files" not in entry and "events" not in entry
    assert SECRET not in catalog.text + client.get(url).text
    base = run_dir(ws, state["id"])
    assert {f.name for f in (base / "explore").iterdir()} == (
        {"fit.npz", "pilot.npz"} if with_data else set()
    )
    assert not (base / "work" / "data.npz").exists()
    assert client.get(url + "/diff").json() == {"text": ""}
    assert (
        client.get(url + "/file", params={"path": "README.md"})
        .json()["text"]
        .endswith("[redacted]")
    )
    for path in (
        "../study.json",
        "..\\private\\data.npz",
        "/train.py",
        "C:/train.py",
        ".env",
        "model.bin",
        "missing",
    ):
        assert client.get(url + "/file", params={"path": path}).status_code == 422


def test_reject_invalid_uploads_without_partial_projects(client, ws, monkeypatch):
    for source in (
        b"not zip",
        archive({}),
        archive({".env": SECRET}),
        archive({"../bad.py": "bad"}),
        archive({"dir\\..\\bad.py": "bad"}),
        archive({"/bad.py": "bad"}),
        archive({"D:/bad.py": "bad"}),
    ):
        assert upload(client, source=source).status_code == 422
    assert upload(client, b"not npz").status_code == 422
    assert upload(client, dataset(), metric="unknown").status_code == 422
    assert (
        client.post(
            API + "/import",
            files={"data": ("x.npz", dataset())},
            data={"title": "缺少源码"},
        ).status_code
        == 422
    )
    monkeypatch.setattr(repoexec, "MAX_BYTES", len(SOURCE) - 1)
    assert upload(client).status_code == 422
    assert not list((ws.home / "projects").iterdir())


def test_start_and_resume_request_validation(client, ws):
    project = upload(client).json()
    url = f"{API}/{project['id']}/start"
    for bad in (
        {"goal": "  "},
        {"minutes": 0},
        {"minutes": 1441},
        {"cpus": 33},
        {"memory_mb": 1535},
        {"memory_mb": 65537},
        {"rounds": 33},
        {"rounds": 0},
    ):
        assert client.post(url, json={"goal": GOAL, **bad}).status_code == 422
    assert (
        client.post(
            url, json={"goal": GOAL}, headers={"Origin": "https://example.org"}
        ).status_code
        == 403
    )
    assert client.post(API + "/missing/start", json={"goal": GOAL}).status_code == 404
    assert (
        client.post(API + "/invalid!id/start", json={"goal": GOAL}).status_code == 422
    )
    for rid in ("bad", "0" * 32):
        assert client.get(f"{API}/runs/{rid}").status_code == 404
    ws.update({"api_key": ""})
    assert client.post(url, json={"goal": GOAL}).status_code == 422
    assert not list((ws.home / "project-runs").iterdir())


def test_sanitize_input_and_legacy_fields_on_all_public_views(client, ws):
    raw = GOAL + " " + SECRET
    uploaded = upload(client, title=raw, data_note=raw, goal=raw)
    assert SECRET not in uploaded.text
    project = uploaded.json()
    meta = source_dir(ws, project["id"]) / "meta.json"
    assert SECRET not in meta.read_text(encoding="utf-8")
    created = client.post(f"{API}/{project['id']}/start", json={"goal": raw})
    assert SECRET not in created.text and created.json()["goal"] == GOAL + " [redacted]"
    url = f"{API}/runs/{created.json()['id']}"
    state = wait(client, url, "completed")
    study = run_dir(ws, state["id"]) / "study.json"
    assert SECRET not in study.read_text(encoding="utf-8")
    # Existing journals predate import-time redaction and may contain nested strings.
    save_json(meta, {**read_json(meta), "title": raw})
    save_json(
        study, {**read_json(study), "summary": raw, "events": [{"detail": [raw]}]}
    )
    for response in (client.get(API), client.get(url), client.post(url + "/pause")):
        assert response.status_code == 200 and SECRET not in response.text


@pytest.mark.parametrize("running", [False, True])
def test_unexpected_worker_exit_is_recoverable(client, monkeypatch, running, caplog):
    def interrupt(agent):
        if running:
            agent.s.update(status="running", current="N1")
            agent.save()
        raise RuntimeError("private detail " + SECRET)

    monkeypatch.setattr(ProjectAgent, "run", interrupt)
    url = start(client, upload(client).json())
    state = wait(client, url, "failed")
    assert SECRET not in caplog.text + state["summary"]
    monkeypatch.setattr(ProjectAgent, "run", complete)
    assert client.post(url + "/resume", json={}).status_code == 200
    assert wait(client, url, "completed")["id"] == state["id"]


@pytest.mark.parametrize("recode", [False, True])
def test_reimport_reuses_assessment_even_with_permuted_rows(client, ws, recode):
    first = upload(client, dataset()).json()
    owner = source_dir(ws, first["id"])
    duplicate = upload(client, dataset(reverse=True, recode=recode)).json()
    assert duplicate["id"] != first["id"] and "dataset_owner" not in duplicate
    assert not duplicate["assessment_id"] and not duplicate["holdout_used"]
    save_json(owner / "assessment.json", {"id": "f" * 32})
    save_json(owner / "holdout.json", {"study_id": "f" * 32, "source": "E1"})
    third = upload(client, dataset()).json()
    assert third["assessment_id"] == "f" * 32 and third["holdout_used"]
    for p in client.get(API).json()["projects"]:
        assert p["assessment_id"] == "f" * 32 and p["holdout_used"]
    study = wait(client, start(client, duplicate), "completed")
    assert study["panels"] == 0 and study["project"]["holdout_used"]
    distinct = upload(client, dataset(change=True)).json()
    assert not distinct["assessment_id"] and not distinct["holdout_used"]
    assert wait(client, start(client, distinct), "completed")["panels"] > 0


def test_reimport_cannot_move_holdout_groups_to_fit(client):
    first = upload(client, dataset()).json()
    result = upload(client, dataset(reverse=True, recode=True, swap_roles=True))
    assert result.status_code == 422 and "分区" in result.json()["detail"]
    assert client.get(API).json()["projects"] == [first]


def test_pause_resume_and_followup_preserve_workspace(client, ws, monkeypatch):
    entered = Event()

    def block(agent):
        repoexec.write(agent.root, "work.py", "x = 2")
        agent.s.update(status="running", current="N1")
        agent.save()
        entered.set()
        agent.s["status"] = "paused" if agent.pause.wait(5) else "failed"
        agent.save()

    monkeypatch.setattr(ProjectAgent, "run", block)
    url = start(client, upload(client).json(), minutes=3)
    assert entered.wait(3)
    assert client.post(url + "/resume", json={}).status_code == 409
    assert client.post(url + "/pause").status_code == 200
    state = wait(client, url, "paused")
    base = run_dir(ws, state["id"])
    (base / "pause").touch()
    assert client.post(url + "/resume", json={"minutes": 0}).status_code == 422
    monkeypatch.setattr(ProjectAgent, "run", complete)
    ws.update({"api_key": ""})
    assert client.post(url + "/resume", json={}).status_code == 422
    assert client.get(url).json()["minutes"] == 3
    ws.update({"api_key": SECRET})
    assert client.post(url + "/resume", json={"minutes": 2}).status_code == 200
    assert wait(client, url, "completed")["minutes"] == 5
    assert not (base / "pause").exists()
    assert client.get(url + "/file", params={"path": "work.py"}).json() == {
        "text": "x = 2"
    }
    assert client.post(url + "/resume", json={"message": " "}).status_code == 422
    followup = client.post(url + "/resume", json={"message": "补做比较 " + SECRET})
    assert followup.status_code == 200 and followup.json()["conclusion"] == ""
    study = wait(client, url, "completed")
    assert study["minutes"] == 20 and study["events"][-1]["tool"] == "resume"
    assert study["events"][-1]["detail"] == "补做比较 [redacted]"
    saved = read_json(base / "study.json")
    assert saved["notes"][-1]["report"] == "研究结论"
    assert all("补做比较" in f["turns"][-1]["note"] for f in saved["frames"])


def test_pause_queued_job_does_not_pause_running_job(client, monkeypatch):
    started, release = Event(), Event()
    observed = []

    def worker(agent):
        if not started.is_set():
            started.set()
            release.wait(5)
        observed.append((agent.s["goal"], agent.pause.is_set()))
        agent.s["status"] = "paused" if agent.pause.is_set() else "completed"
        agent.save()

    monkeypatch.setattr(ProjectAgent, "run", worker)
    project = upload(client).json()
    first = start(client, project, goal="任务一")
    try:
        assert started.wait(3)
        second = start(client, project, goal="任务二")
        assert client.post(second + "/pause").json()["status"] == "queued"
    finally:
        release.set()
    wait(client, first, "completed")
    wait(client, second, "paused")
    assert observed == [("任务一", False), ("任务二", True)]


def test_recover_dead_worker_leave_live_worker_and_retire(ws):
    with TestClient(create_app(ws)) as client:
        project = upload(client).json()
        url = start(client, project)
        dead = wait(client, url, "completed")
        live_url = start(client, project)
        live = wait(client, live_url, "completed")
    base = run_dir(ws, dead["id"])
    live_base = run_dir(ws, live["id"])
    for folder, pid in ((base, 0), (live_base, os.getpid())):
        path = folder / "study.json"
        save_json(path, {**read_json(path), "status": "running", "pid": pid})
    with TestClient(create_app(ws)) as client:
        assert client.get(url).json()["status"] == "paused"
        assert client.get(live_url).json()["status"] == "running"
        assert client.post(live_url + "/pause").status_code == 200
        assert (live_base / "pause").is_file()
        assert client.post(live_url + "/resume", json={}).status_code == 409
        assert client.post(url + "/resume", json={}).status_code == 200
        wait(client, url, "completed")
        for path in (source_dir(ws, project["id"]) / "meta.json", base / "study.json"):
            save_json(path, {**read_json(path), "retired": True})
        catalog = client.get(API).json()
        assert catalog["projects"] == []
        assert any(s["id"] == dead["id"] and s["retired"] for s in catalog["runs"])
        assert client.get(url).json()["retired"]
        assert client.post(url + "/resume", json={"message": "继续"}).status_code == 409
        assert (
            client.post(f"{API}/{project['id']}/start", json={"goal": GOAL}).status_code
            == 422
        )
        assert client.get(url + "/bundle.zip").status_code == 200


def test_export_distinguishes_frozen_trial_from_worktree_and_scrubs_secrets(
    client, monkeypatch
):
    def trial(agent):
        folder = agent.base / "E1"
        repoexec.write(agent.root, "train.py", "print('trial')\n# " + SECRET)
        repoexec.prepare(agent.root, folder / "tree")
        save_json(
            folder / "protocol.json", {"claim": "首轮", "command": "echo " + SECRET}
        )
        save_json(folder / "audit.json", {"verdict": "unresolved"})
        (folder / "predictions.npz").write_bytes(b"private-predictions")
        repoexec.write(agent.root, "train.py", "print('revised')\n# " + SECRET)
        agent.s["evaluations"].append({"id": "E1", "stage": "diagnosis"})
        agent.s["calls"].append({"detail": SECRET})
        agent.s["cards"]["A"] = {"title": "资料", "details": [SECRET]}
        complete(agent)

    monkeypatch.setattr(ProjectAgent, "run", trial)
    url = start(client, upload(client, dataset()).json())
    wait(client, url, "completed")
    diff = client.get(url + "/diff").json()["text"]
    assert (
        "-print('original')" in diff
        and "+print('revised')" in diff
        and SECRET not in diff
    )
    result = client.get(url + "/bundle.zip")
    assert result.headers["content-type"] == "application/zip"
    assert "attachment;" in result.headers["content-disposition"]
    with ZipFile(BytesIO(result.content)) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {
            "study.json",
            "calls.json",
            "sources.json",
            "conclusion.md",
            "changes.diff",
            "source_protocol.json",
            "source_comparison.json",
            "E1/audit.json",
            "E1/protocol.json",
            "E1/changes.diff",
        }
        assert z.read("changes.diff").decode() == diff
        assert b"+print('trial')" in z.read("E1/changes.diff")
        assert json.loads(z.read("E1/audit.json"))["verdict"] == "unresolved"
        assert z.read("conclusion.md").decode() == "研究结论"
        assert all(SECRET.encode() not in z.read(key) for key in z.namelist())

    def busy(*args):
        raise PermissionError("private " + SECRET)

    monkeypatch.setattr(repoexec, "diff", busy)
    transient = client.get(url + "/diff")
    assert transient.status_code == 409 and SECRET not in transient.text
