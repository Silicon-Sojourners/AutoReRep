"""Offline integration of the project conversation, private materials and sandbox."""

import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import save as tensors

from autorerep import intake, server
from autorerep.local import Workspace, read_json
from autorerep.openlab import measure, project, sandbox
from autorerep.openlab.workflow import OpenResearch


def npz(**arrays):
    buf = BytesIO()
    if "X" in arrays:
        n = len(arrays["X"])
        arrays["role"] = np.repeat(["fit", "pilot", "diagnosis", "target"],
                                   [n // 2, n // 10, n // 5, n // 5])
    np.savez(buf, **arrays)
    return buf.getvalue()


X = np.random.default_rng(19).normal(size=(120, 4))
W = np.arange(20).reshape(4, 5) / 9
B = np.arange(5) / 3
DATA = npz(X=X, y=np.arange(len(X)) % 3, task="classification")
MODEL = npz(input_weights=W, input_bias=B, W=np.ones((5, 3)), b=np.zeros(3))
INTAKE = "/api/intake"


def option(kind):
    return intake.Direction(
        kind=kind,
        title=f"Study {kind}",
        objective="Observe new inputs",
        success="Improve on held-out examples",
        scope="Keep data partitions unchanged",
    )


@pytest.fixture
def lab(monkeypatch, tmp_path):
    ws = Workspace(tmp_path)
    ws.update({"api_key": "fixture-only", "kb_path": ""})
    state = SimpleNamespace(ws=ws, calls=[], jobs=[], docker=[])
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".ssh").mkdir()
    (tmp_path / ".ssh/config").write_text(
        "Host *\n  ServerAliveInterval 15\nHost lab\n  HostName example.invalid\n"
    )
    monkeypatch.setattr(sandbox, "local_endpoint", lambda: "unix:///var/run/docker.sock")

    def fake_docker(command, *args, **kwargs):
        state.docker.append(command[2])
        return {"info": "linux 8 8589934592", "image": "linux", "run": "Fixture GPU, 4096"}[args[0]]

    def respond(self, record, messages, schema, check):
        assert schema is intake.Guidance
        assert record["interactions"][-1]["role"] == "intake"
        payload = json.loads(messages[-1].content)
        state.calls.append(payload)
        record["usage"]["requests"] += 1
        record["usage"]["tokens"] += 25
        ans = schema(reply="How should we evaluate the representation?", directions=[option("analyze")])
        state.check = check
        if payload["materials"]["task"] == "geometry":
            assert check(schema(reply=ans.reply, directions=[option("intervene")]))
        else:
            ans.directions.extend([option("optimize"), option("intervene")])
        assert not check(ans)
        return ans

    def submit(self, r):
        state.jobs.append(r["id"])
        self.ws.save(r)
        return r

    monkeypatch.setattr(sandbox, "_docker", fake_docker)
    monkeypatch.setattr(intake.Scientist, "respond", respond)
    monkeypatch.setattr(server.Supervisor, "submit", submit)
    with TestClient(server.create_app(ws)) as c:
        state.client = c
        yield state


def post(c, url, status=200, **kw):
    if url==INTAKE and "data" in kw.get("files",{}):
        kw.setdefault("data",{}).setdefault("seed",19)
    res = c.post(url, **kw)
    assert res.status_code == status, res.text[:400]
    return res.json()


def discuss(c, **kw):
    draft = post(c, INTAKE, **kw)
    url = INTAKE + "/" + draft["id"]
    return url, post(c, url + "/chat", json={"message": "Study generalization", "locale": "en"})


def test_draft_resume_summary_only_and_commit_once(lab, tmp_path, monkeypatch):
    marker = tmp_path / "must-not-execute"
    z = BytesIO()
    with ZipFile(z, "w") as f:
        f.writestr(
            "private_impl.py",
            f"from pathlib import Path\nPath({str(marker)!r}).touch()\nclass PrivateModel:\n    def forward(self,x): return nn.Linear(4,5)(x)\n",
        )
    c = lab.client
    url, draft = discuss(
        c,
        files={
            "data": ("secret.npz", DATA),
            "model": ("secret_weights.npz", MODEL),
            "code": ("private.zip", z.getvalue()),
        },
    )
    assert draft["model_compatible"] and draft["facts"]["shape"] == [[4, 5], [5, 3]]
    assert "Linear(4, 5)" in draft["summary"] and "forward" in draft["summary"]
    assert lab.calls[0]["locale"] == "en" and lab.calls[0]["materials"] == draft["facts"]
    assert all(
        s not in str(lab.calls)
        for s in ["must-not-execute", "PrivateModel", "secret", "private_impl", "fixture-only"]
    )
    assert not marker.exists()
    assert c.get(INTAKE).json()[0]["title"] == "Study generalization"
    with TestClient(server.create_app(lab.ws)) as fresh:
        assert fresh.get(url).json() == draft
        lab.ws.update({"api_key": ""})
        post(fresh, url + "/chat", 503, json={"message": "Continue"})
        assert fresh.get(url).json() == draft
        lab.ws.update({"api_key": "fixture-only"})
        now = post(fresh, url + "/chat", json={"message": "Observer seulement", "locale": "fr"})
        assert lab.calls[-1]["conversation"] == draft["messages"] and lab.calls[-1]["locale"] == "fr"
        assert len(now["messages"]) == 4 and now["usage"] == {"requests": 2, "tokens": 50}
        launch = url + "/launch"
        item = {
            "resources": {"cpus": 3, "memory_mb": 1024, "timeout": 60},
            "rounds": 2,
            "use_model": True,
            "direction": draft["directions"][0]["id"],
        }
        post(fresh, launch, 422, json=item)
        item.update(direction=now["directions"][0]["id"])
        post(fresh, launch, 422, json={**item, "resources": {"gpu": True}})
        assert not lab.jobs
        entered, release = Event(), Event()
        submit = server.Supervisor.submit

        def blocked(self, r):
            entered.set()
            assert release.wait(10)
            return submit(self, r)

        monkeypatch.setattr(server.Supervisor, "submit", blocked)
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(post, fresh, launch, 201, json=item)
            try:
                assert entered.wait(10)
                post(fresh, launch, 409, json=item)
            finally:
                release.set()
            r = future.result()
        post(fresh, launch, 409, json=item)
        post(fresh, url + "/chat", 409, json={"message": "Continue"})
        assert fresh.get(INTAKE).json() == []
        assert fresh.get(url).json()["run_id"] == r["id"]
    assert lab.jobs == [r["id"]] and r["intake_usage"] == now["usage"]
    assert r["brief"] == now["directions"][0] and not r.get("unit_id")
    assert r["goal"] == "diagnosis" and r["rounds"] == 2
    root = lab.ws.folder(r["id"])
    assert (root / "private/code.zip").read_bytes() == z.getvalue()
    assert not marker.exists()
    assert (root / "private/checkpoint.npz").is_file()
    assert (lab.ws.uploads / (r["upload"] + ".npz")).read_bytes() == DATA
    job = OpenResearch(lab.ws, SimpleNamespace(stats=dict), r)
    job.ground(r)
    card = r["card"]
    assert card["task"] == "geometry" and card["n_features"] == 5 and card["n_classes"] == 0
    assert card["representation"] == "first_layer" and not card["trainable"]
    original = measure.prepare("npz", draft["seed"], lab.ws.uploads / (r["upload"] + ".npz"))[1]
    for role, base in original.items():
        part = job.parts("diagnosis-1" if role == "diagnosis" else role)
        np.testing.assert_array_equal(part["index"], base["index"])
        np.testing.assert_allclose(part["X"], np.maximum(base["X"] @ W + B, 0))
        np.testing.assert_array_equal(part["y"], part["X"])
    assert set(job.inputs(r, job.parts("pilot")["X"])) == {"X_train", "X_eval"}


def test_inspect_only_unlabeled_geometry(lab):
    url, d = discuss(lab.client, files={"data": ("features.npz", npz(X=X, task="geometry"))})
    assert [o["kind"] for o in d["directions"]] == ["analyze"]
    item = {"direction": d["directions"][0]["id"], "resources": {}}
    post(lab.client, url + "/launch", 422, json={**item, "use_model": True})
    r = post(lab.client, url + "/launch", 201, json=item)
    assert not r["use_model"] and not r["resources"]["torch"]
    job = OpenResearch(lab.ws, SimpleNamespace(stats=dict), r)
    job.ground(r)
    assert r["card"]["representation"] == "input"
    fit = job.parts("fit")
    np.testing.assert_array_equal(fit["X"], X[fit["index"]])


@pytest.mark.parametrize("shape,compatible", [((6, 3), False), ((4, 2), True)])
def test_readout_mismatch_cannot_train(lab, shape, compatible):
    model = npz(W=np.ones(shape), b=np.zeros(shape[1]))
    url, d = discuss(lab.client, files={"data": ("data.npz", DATA), "model": ("m.npz", model)})
    assert d["model_compatible"] is compatible
    launch = {"direction": d["directions"][1]["id"], "resources": {"torch": True, "epochs": 12}, "use_model": True}
    post(lab.client, url + "/launch", 422, json=launch)
    assert not lab.jobs and not list(lab.ws.uploads.iterdir())
    launch.update(resources={}, direction=d["directions"][0]["id"])
    post(lab.client, url + "/launch", 201 if compatible else 422, json=launch)


@pytest.mark.parametrize(
    "file",
    [
        {"code": ("model.py", b"def ???")},
        {"data": ("d.npz", b"broken")},
        {"model": ("weights.npz", npz(W=W, b=np.full(5, np.nan)))},
        {"code": ("c.zip", b"invalid zip")},
    ],
)
def test_failed_inspection_leaves_no_partial_draft(lab, file):
    post(lab.client, INTAKE, 422, data={"dataset": "wine"}, files=file)
    assert not list((lab.ws.home / "intake").iterdir()) and not lab.calls


def test_local_runtime_quotas_and_unknown_remote(lab):
    c = lab.client
    caps = c.get("/api/resources").json()
    assert caps["cpus"] == 8 and caps["memory_mb"] == 8192 and caps["gpus"][0]["memory_mb"] == 4096
    check = "/api/resources/check"
    for invalid in (
        {"cpus": 0},
        {"epochs": 501},
        {"timeout": 14},
        {"memory_mb": 511},
        {"gpu": True, "memory_mb": 1024},
        {"location": "ssh", "host": "user@host"},
        {"password": "ignored"},
    ):
        post(c, check, 422, json=invalid)
    for excess in ({"cpus": 9}, {"memory_mb": 8193}, {"gpu": True, "gpu_memory_mb": 4097}):
        assert not post(c, check, json=excess)["available"]
    lab.docker.clear()
    unknown = {"location": "ssh", "host": "nowhere"}
    assert not post(c, check, json=unknown)["available"]
    assert not lab.docker
    url, d = discuss(c, data={"dataset": "wine"})
    body = {"direction": d["directions"][1]["id"], "resources": unknown, "cloud_confirmed": True}
    post(c, url + "/launch", 422, json=body)
    body.update(resources={"location": "ssh", "host": "lab"}, cloud_confirmed=False)
    post(c, url + "/launch", 422, json=body)
    assert not lab.jobs and not lab.docker
    r = post(c, url + "/launch", 201, json={**body, "cloud_confirmed": True})
    assert set(lab.docker) == {"ssh://lab"}
    script = (lab.ws.folder(r["id"]) / "environment/check.sh").read_text()
    assert "ssh://lab" in script and "example.invalid" not in script


def test_experiment_directory_and_private_files(lab):
    c = lab.client
    url, d = discuss(
        c,
        files={
            "data": ("data.npz", DATA),
            "model": ("model.npz", MODEL),
            "code": ("recipe.json", b'{"epochs":10,"model":"private-identifier"}'),
        },
    )
    assert "private-identifier" not in str(lab.calls)
    opts = {"gpu": True, "cpus": 4, "epochs": 18, "memory_mb": 3072, "gpu_memory_mb": 2048, "timeout": 115}
    r = post(
        c,
        url + "/launch",
        201,
        json={"direction": d["directions"][2]["id"], "resources": opts, "use_model": True},
    )
    root = lab.ws.folder(r["id"])
    assert r["goal"] == "intervention" and r["resources"]["torch"]
    assert read_json(root / "brief.json")["resources"] == r["resources"]
    env = read_json(root / "environment/resources.json")
    assert env["image"] == sandbox.TORCH_IMAGE and env["timeout"] == 115
    assert "epochs" not in env
    assert (root / "private/code.json").is_file()
    for script in ("check.sh", "check.ps1"):
        text = (root / "environment" / script).read_text()
        assert "nvidia-smi" in text and "fixture-only" not in text
    job = OpenResearch(lab.ws, SimpleNamespace(stats=dict), r)
    job.ground(r)
    assert job.inputs(r, job.parts("pilot")["X"]).keys() == {
        "X_train",
        "y_train",
        "X_eval",
        "W0",
        "W1",
        "b0",
        "b1",
    }
    run = "/api/runs/" + r["id"]
    tree = run + "/sandbox"
    project.archive_source(root, {"id": "E1", "plan": {"study": "A"}}, "E1.py", "print(1)\n")
    listing = post(c, tree + "/folders", json={"path": "projects/探索/phase 1"})
    assert "projects/探索/phase 1" in listing["folders"]
    assert c.get(tree).json() == listing
    files = {f["path"] for f in listing["files"]}
    assert {"projects/E1/design.json", "projects/E1/E1.py", "environment/check.sh", "brief.json"} <= files
    assert all(not p.startswith("private") for p in files)
    assert c.get(tree + "/files/projects/E1/design.json").json() == {"study": "A"}
    for name in (
        "private/checkpoint.npz",
        "private/code.json",
        "private/target.npz",
        "run.json",
        "projects/%2e%2e/private/model.npz",
    ):
        assert c.get(tree + "/files/" + name).status_code == 404
    assert c.get(run + "/files/checkpoint.npz").status_code == 404
    for path in (
        "projects/E1",
        "projects/T1",
        "projects/../private",
        "private/x",
        "projects/.hidden",
        "projects/foo.",
        "projects/a\\b",
    ):
        post(c, tree + "/folders", 422, json={"path": path})
    with ZipFile(BytesIO(c.get(run + "/bundle.zip").content)) as bundle:
        assert not any("private/" in name or name.endswith("checkpoint.npz") for name in bundle.namelist())
        assert all(b"private-identifier" not in bundle.read(name) for name in bundle.namelist())


def test_guidance_limits_goals_in_reply_and_direction(lab):
    discuss(lab.client, data={"dataset": "wine"})
    plain = option("analyze")
    reply = "Which structure should be preserved?"
    assert lab.check(intake.Guidance(reply=reply, directions=[plain, plain]))
    bad=option("optimize").model_copy(update={"success":"以 fit 区分类损失下降为准"})
    assert lab.check(intake.Guidance(reply=reply,directions=[bad]))
    good=bad.model_copy(update={"success":"以诊断区分类损失下降为准"})
    assert not lab.check(intake.Guidance(reply=reply,directions=[good]))
    for text in ("Run PCA first", "建议用PCA提取特征"):
        assert lab.check(intake.Guidance(reply=text, directions=[plain]))
        specific = plain.model_copy(update={"scope": text})
        assert lab.check(intake.Guidance(reply=reply, directions=[specific]))


def test_small_labeled_upload_rejects_observation_before_queue(lab):
    data = npz(X=X[:20], y=np.arange(20) % 2, task="classification")
    url, draft = discuss(lab.client, files={"data": ("small.npz", data)})
    assert draft["facts"]["splits"]["diagnosis"] == 4
    observation = next((d for d in draft["directions"] if d["kind"] == "analyze"), None)
    if observation:
        post(lab.client, url + "/launch", 422, json={"resources": {}, "direction": observation["id"]})
    assert not lab.jobs and not list(lab.ws.uploads.iterdir())
    assert not lab.client.get(url).json()["run_id"]


def test_safetensors_head_before_encoder_with_equal_input_and_output_width(lab):
    data = npz(X=X, y=np.arange(len(X)) % 4, task="classification")
    weights = tensors(
        {
            "classifier.weight": np.ones((4, 5)),
            "classifier.bias": np.zeros(4),
            "encoder.weight": W.T.copy(),
            "encoder.bias": B,
        }
    )
    d = post(
        lab.client, INTAKE, files={"data": ("features.npz", data), "model": ("export.safetensors", weights)}
    )
    assert d["model_compatible"] and d["facts"]["shape"] == [[4, 5], [5, 4]]
    root = lab.ws.home / "intake" / d["id"]
    with np.load(root / "checkpoint.npz", allow_pickle=False) as layers:
        np.testing.assert_array_equal(layers["W0"], W)
        np.testing.assert_array_equal(layers["b0"], B)
    for f in ("model.safetensors", "checkpoint.npz"):
        card, parts = measure.prepare("npz", 17, root / "data.npz", observe=True, checkpoint=root / f)
        assert card["task"] == "geometry" and card["n_features"] == 5
        fit = parts["fit"]
        np.testing.assert_allclose(fit["X"], np.maximum(X[fit["index"]] @ W + B, 0))


def test_single_linear_observation_preserves_negative_coordinates(tmp_path):
    data = tmp_path / "data.npz"
    model = tmp_path / "head.npz"
    data.write_bytes(DATA)
    model.write_bytes(npz(W=W, b=B))
    card, parts = measure.prepare("npz", 17, data, observe=True, checkpoint=model)
    assert card["reference"] is None and "class_counts" not in card["fit_stats"]
    assert np.min(parts["fit"]["X"]) < 0
    for part in parts.values():
        np.testing.assert_allclose(part["X"], X[part["index"]] @ W + B)


def test_declared_architecture_for_training(lab):
    c = lab.client
    snippet = b"import torch.nn as nn\nnet=nn.Sequential(nn.Linear(4, 11),nn.ReLU(),nn.Linear(11, 3))\nraise RuntimeError('never run')"
    url, d = discuss(c, files={"data": ("data.npz", DATA), "code": ("net.py", snippet)})
    assert d["facts"]["code_shape"] == [[4, 11], [11, 3]]
    task = dict(direction=d["directions"][1]["id"], resources={}, use_code=True)
    assert c.post(url + "/launch", json=task).status_code == 422
    task["resources"].update(torch=True,epochs=12)
    assert c.post(url + "/launch", json=dict(**task, use_model=True)).status_code == 422
    r = post(c, url + "/launch", 201, json=task)
    job = OpenResearch(lab.ws, SimpleNamespace(stats=dict), r)
    job.ground(r)
    assert r["card"]["initial_state"] == "declared" and r["model_shape"] == [[4, 11], [11, 3]]
    assert set(job.inputs(r, job.parts("pilot")["X"])) == {"X_train", "y_train", "X_eval"}
