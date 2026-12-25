"""Study galleries are projections of archived, already scored records only."""

import base64
import json
from io import BytesIO

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from autorerep.local import Workspace, save_json
from autorerep.openlab import gallery, taskmetrics

RID = "d" * 32
ARMS = ("candidate", "baseline", "control", "reference")


def fixture(task):
    rng = np.random.default_rng(123)
    x = rng.random((4, 3, 16, 16))
    if task in ("classification", "pointcloud", "graph", "readout"):
        if task == "graph":
            x = np.zeros((4, 3, 10))
            x[:, :3, :3] = 1 - np.eye(3)
            x[:, :3, 3:6] = np.eye(3)
        elif task == "pointcloud":
            x = rng.random((4, 256, 3))
        elif task == "readout":
            x = rng.random((4, 2, 2))
        else:
            x = x[:, :1]
        y = np.array([1, 0, 1, 0])
        p = np.eye(2)[y] * 0.8 + 0.1
    elif task == "retrieval":
        y = np.array([3, 0, 1, 2])
        p = np.eye(4)[y]
    elif task == "segmentation":
        y = (x[:, 0] > 0.5).astype(int)
        p = x[:, 0]
    elif task == "restoration":
        y = x.copy()
        p = x * 0.98
    elif task == "detection":
        y = np.tile([[[0.1, 0.1, 0.8, 0.6, 1.0]]], (4, 1, 1))
        y[:, 0, 0] = np.arange(4) / 8.0
        p = y.copy()
    else:
        x = rng.random((4, 72, 7))
        y = x[:, 48:, -1]
        p = y + 0.01
    return x, y, {k: np.roll(p, i, axis=0) for i, k in enumerate(ARMS)}


def stage(ws, task, trial_id="E1"):
    folder = ws.folder(RID)
    role = "diagnosis-" + trial_id[1:] if trial_id.startswith("E") else "target"
    (folder / "private").mkdir(parents=True, exist_ok=True)
    x, y, raw = fixture(task)
    ids = np.arange(4) + 17
    data = {"X": x, "y": y, "groups": np.array([0, 1, 1, 2]), "index": ids}
    if task == "retrieval":
        data["captions"] = np.array([f"PRIVATE caption {i}" for i in range(4)])
    np.savez(folder / "private" / (role + ".npz"), **data)
    np.savez(
        folder / (trial_id + ".outputs.npz"),
        **raw,
        control_signal=np.arange(4),
        candidate_signal=np.arange(4) + 2,
    )
    key = "classification" if task == "readout" else task
    metric = next(row["primary"] for row in taskmetrics.catalog() if row["id"] == key)
    result = {arm: taskmetrics.evaluate(key, p, y) for arm, p in raw.items()}
    scores = {k: s[metric] for k, s in result.items()}
    plan = {"witness": "PRIVATE observed scalar", "sign": "lower"}
    save_json(
        folder / (trial_id + ".protocol.json"),
        {"role": role, "ids": ids.tolist(), "plan": plan},
    )
    return {
        "id": trial_id,
        "plan": plan,
        "audit": {
            "n": 4,
            "metric": metric,
            "scores": scores,
            "by_arm": result,
            "summary": "PRIVATE report",
            "validity": "U",
            "direction": None,
        },
        "task_study": {"prediction_test": {"delta": -2, "n": 3}},
    }


def run(ws, task):
    return {
        "engine": "openlab",
        "id": RID,
        "model": "gpt-6.3-astra",
        "budget": {"holdout_used": False},
        "lab": {"kind": "taskbench", "trials": [stage(ws, task)]},
        "card": {"task": task},
    }


@pytest.mark.parametrize(
    "task,kind",
    [
        ("classification", "bars"),
        ("pointcloud", "bars"),
        ("graph", "bars"),
        ("readout", "bars"),
        ("detection", "boxes"),
        ("restoration", "image"),
        ("segmentation", "heatmap"),
        ("retrieval", "text"),
        ("forecasting", "series"),
    ],
)
def test_views_derive_from_scored_rows(tmp_path, task, kind):
    ws = Workspace(tmp_path)
    study = run(ws, task)
    exhibit = gallery.prepare(ws, study)
    assert exhibit["n"] == len(exhibit["samples"]) == 4
    assert exhibit["trial"] == "E1" and exhibit["trials"] == ["E1"]
    assert exhibit["split"] == "diagnostic" and exhibit["sample_metric"]
    panels = {c["id"]: c["kind"] for c in exhibit["components"]}
    assert panels["candidate"] == kind
    json.dumps(exhibit, allow_nan=False)
    for sample in exhibit["samples"]:
        views = sample["views"]
        i = sample["row"]
        assert sample["id"] == f"E1 · {18 + i}"
        assert set(views) == panels.keys()
        assert views["signal"]["values"] == [i, i + 2]
        if task == "pointcloud":
            assert len(views["input"]["points"]) == 256
        if task == "retrieval":
            assert views["truth"]["caption"] == f"PRIVATE caption {(i - 1) % 4}"
            assert sample["candidate"] == "第 1 名"
            assert sample["before"] == 0.75 and sample["after"] == 0
        if task == "detection":
            assert views["candidate"]["boxes"][0]["x"] == i / 8
            assert sample["after"] == 0.0
        if task == "forecasting":
            assert len(views["input"]["values"]) == 72
            assert np.allclose(views["residual"]["values"][1], 0.01)
            assert sample["after"] == pytest.approx(0.01)
        if task in ("segmentation", "restoration", "graph", "classification"):
            png = base64.b64decode(views["input"]["url"].split(",")[1])
            assert Image.open(BytesIO(png)).format == "PNG"


def test_trial_navigation_and_curation_exclude_raw_assets(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    study = run(ws, "retrieval")
    study["lab"]["trials"].append(stage(ws, "retrieval", "E2"))
    study["lab"]["target"] = stage(ws, "retrieval", "T1")
    accesses = []
    original = np.load

    def watch(path, **kwargs):
        accesses.append(path.name)
        return original(path, **kwargs)

    monkeypatch.setattr(np, "load", watch)

    def curate(workspace, context, model):
        assert model == study["model"]
        payload = json.dumps(context)
        assert "PRIVATE" not in payload and "base64" not in payload
        return {
            "context": context,
            "interpretation": "已整理",
            "order": [1, 2, 3, 4, 5],
            "focus": "none",
        }

    monkeypatch.setattr(gallery, "_curate", curate)
    api = FastAPI()
    api.include_router(gallery.router(ws, lambda *_: study))
    endpoint = f"/api/runs/{RID}/gallery"
    with TestClient(api) as client:
        assert not client.get(endpoint + "?trial=T1").json()["samples"]
        assert not client.get(endpoint + "?trial=../../target").json()["samples"]
        assert accesses == []
        early = client.post(endpoint + "?trial=E1").json()
        assert early["agent"] == "已整理" and early["trial"] == "E1"
        latest = client.get(endpoint).json()
        assert latest["trial"] == "E2" and latest["trials"] == ["E2", "E1"]
        assert "agent" not in latest and "target.npz" not in accesses
        study["budget"]["holdout_used"] = True
        final = client.get(endpoint).json()
        assert final["trial"] == "T1" and final["split"] == "holdout"


@pytest.mark.parametrize("damage", ["signal", "index", "metrics", "protocol", "scores"])
def test_mismatches_cannot_be_curated(tmp_path, monkeypatch, damage):
    ws = Workspace(tmp_path)
    study = run(ws, "forecasting")
    trial = study["lab"]["trials"][0]
    if damage == "signal":
        trial["task_study"]["prediction_test"]["delta"] = 1
    if damage == "index":
        path = ws.folder(RID) / "private/diagnosis-1.npz"
        with np.load(path) as bundle:
            values = dict(bundle)
        np.savez(path, **{**values, "index": values["index"][::-1]})
    if damage == "metrics":
        trial["audit"]["by_arm"]["control"]["mae"] = 100
    if damage == "protocol":
        trial["plan"]["witness"] = "unverified"
    if damage == "scores":
        trial["audit"]["scores"]["candidate"] = 500
    monkeypatch.setattr(
        gallery, "_curate", lambda *_: pytest.fail("should refuse to curate")
    )
    assert not gallery.prepare(ws, study, regenerate=True)["samples"]
