"""Exhibits use scored partitions only. Model outputs cannot change sample data or audits."""

import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from autorerep.local import Workspace, read_json, save_json
from autorerep.openlab import gallery, measure
from autorerep.server import load_run

RID = "e" * 32
PATH = f"/api/runs/{RID}/gallery"


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    w = Workspace(tmp_path)
    folder = w.folder(RID)
    (folder / "private").mkdir(parents=True)
    y = np.arange(20) % 3
    p = np.array([[0.5, 0.4, 0.1], [0.3, 0.55, 0.15]])
    out = {
        "baseline": p[np.arange(20) % 2],
        "candidate": p[np.arange(20) % 2][:, ::-1],
        "control": np.broadcast_to([0.3, 0.3, 0.4], (20, 3)),
    }
    card = {"task": "classification", "n_classes": 3, "reference": [1 / 3] * 3}
    audit = measure.audit(out, y, card, "log_loss", 0, 2)
    np.savez(folder / "E1.outputs.npz", **out)
    np.savez(folder / "private" / "diagnosis-1.npz", y=y)
    w.save(
        {
            "engine": "openlab",
            "id": RID,
            "budget": {"holdout_used": False},
            "title": "SECRET PROJECT",
            "card": card,
            "lab": {"trials": [{"id": "E1", "audit": audit}], "target": None},
        }
    )
    return w


@pytest.fixture
def api(ws):
    app = FastAPI()
    app.include_router(gallery.router(ws, load_run))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def source(ws):
    src = {
        "title": "SECRET TITLE",
        "selection": "SECRET SELECTION",
        "source": "SECRET SOURCE",
        "n": 20,
        "split": "diagnostic",
        "components": [
            {"id": "input", "kind": "image", "title": "SECRET TITLE"},
            {"id": "response", "kind": "heatmap", "title": "Feature energy"},
            {"id": "baseline", "kind": "bars", "title": "Baseline"},
            {"id": "candidate", "kind": "bars", "title": "Candidate"},
            {"id": "SECRET COLUMN", "kind": "gaussian", "title": "3D"},
        ],
        "samples": [
            {
                "id": "SECRET ID",
                "row": 0,
                "truth": "SECRET TRUTH",
                "truth_index": 0,
                "baseline_index": 0,
                "candidate_index": 2,
                "before": float(-np.log(0.5)),
                "after": float(-np.log(0.1)),
                "views": {
                    "input": {
                        "url": "data:image/jpeg;base64,AQIDBA==",
                        "caption": "SECRET CAPTION",
                    },
                    "response": {"values": [[0, 1], [0.1, 0.3]]},
                    "baseline": {
                        "values": [0.5, 0.4, 0.1],
                        "labels": ["SECRET LABEL", "b", "c"],
                    },
                    "candidate": {"values": [0.5, 0.4, 0.1], "labels": ["c", "b", "a"]},
                    "SECRET COLUMN": {"points": [[1.0, 2.0, 3.0, 4, 5, 6, 0.1, 0.3]]},
                },
            }
        ],
        "agent": "unverified AI text",
    }
    save_json(ws.folder(RID) / "gallery.source.json", src)
    return src


def test_legacy_rows_cover_both_extremes_and_never_touch_unopened_holdout(
    ws, api, monkeypatch
):
    run = ws.load(RID)
    run["lab"]["target"] = {"id": "T1", "audit": run["lab"]["trials"][0]["audit"]}
    ws.save(run)
    accessed = []
    original = np.load

    def track(path, **kwargs):
        accessed.append(path.name)
        return original(path, **kwargs)

    monkeypatch.setattr(np, "load", track)
    data = api.get(PATH).json()
    assert data["split"] == "diagnostic"
    assert data["n"] == 20 and len(data["samples"]) == 12
    assert data["samples"][0]["after"] < data["samples"][0]["before"]
    assert data["samples"][-1]["after"] > data["samples"][-1]["before"]
    assert accessed == ["E1.outputs.npz", "diagnosis-1.npz"]
    run["lab"]["trials"] = []
    ws.save(run)
    assert not api.get(PATH).json()["samples"]
    assert api.get("/api/runs/missing/gallery").status_code == 404


def test_restoration_uses_truth_and_shared_range(ws, api):
    run = ws.load(RID)
    z = np.arange(160, dtype=float).reshape(20, 8)
    arms = {"baseline": z + 2, "candidate": z - 1, "control": z - 4}
    run["card"] = {"task": "restoration"}
    audit = measure.audit(arms, z, run["card"], "mse", 0, 2, target=True, X_eval=z + 5)
    run["lab"]["target"] = {"id": "T1", "audit": audit}
    run["budget"]["holdout_used"] = True
    folder = ws.folder(RID)
    np.savez(folder / "T1.outputs.npz", **arms)
    np.savez(folder / "private" / "target.npz", X=z + 5, y=z)
    ws.save(run)
    data = api.get(PATH).json()
    assert data["split"] == "holdout"
    assert all(
        p["domain"] == [-4, 161] and p["kind"] == "series" for p in data["components"]
    )
    assert data["samples"][0]["views"]["candidate"]["values"] == [
        z[0].tolist(),
        (z[0] - 1).tolist(),
    ]
    run["lab"]["target"]["audit"]["scores"]["candidate"] += 1
    ws.save(run)
    assert not api.get(PATH).json()["samples"]


def test_model_only_receives_anonymous_aggregate_and_layout_is_read_only(
    ws, api, source, monkeypatch
):
    prompts = []

    def call(self, record, messages):
        prompts.append([m.content for m in messages])
        order = [1, 1] if len(prompts) == 1 else [1, 2, 5, 3, 4]
        record["usage"]["requests"] += 1
        return AIMessage(
            content=json.dumps(
                {"order": order, "interpretation": "先比较全体和展出样本的损失变化。"}
            )
        )

    monkeypatch.setattr(gallery.Scientist, "call", call)
    run_before = ws.load(RID)
    initial = api.get(PATH).json()
    assert not prompts and "agent" not in initial
    assert initial["components"][3]["domain"] == [0, 1]
    assert initial["samples"][0]["candidate_index"] == 2
    after = api.post(PATH).json()
    assert (
        len(prompts) == 2
        and "SECRET" not in str(prompts)
        and "base64" not in str(prompts)
    )
    payload = json.loads(prompts[0][1])
    assert payload["displayed_vs_baseline"] == {"lower": 0, "higher": 1, "equal": 0}
    assert (
        payload["mean_losses"]["baseline"]
        == run_before["lab"]["trials"][0]["audit"]["scores"]["baseline"]
    )
    assert after["components"][2]["kind"] == "gaussian"
    assert initial["samples"] == after["samples"]
    assert ws.load(RID) == run_before
    assert read_json(ws.folder(RID) / "gallery.layout.json")["usage"]["requests"] == 2
    assert api.get(PATH).json() == after and len(prompts) == 2
    save_json(ws.folder(RID) / "reassessment.json", {"note": "需复核"})
    assert "agent" not in api.get(PATH).json()


@pytest.mark.parametrize(
    "bad",
    [
        "split",
        "duplicate",
        "label",
        "score",
        "index",
        "id",
        "probability",
        "media",
        "kind",
    ],
)
def test_wrong_material_is_never_exhibited_or_sent(ws, api, source, bad, monkeypatch):
    monkeypatch.setattr(
        gallery, "_curate", lambda *_: pytest.fail("Unverified source reached model")
    )
    sample = source["samples"][0]
    if bad == "split":
        source["split"] = "holdout"
    if bad == "duplicate":
        source["samples"].append(sample)
    if bad == "label":
        sample["truth_index"] = 1
    if bad == "score":
        sample["before"] = 8.0
    if bad == "index":
        sample["row"] = 35
    if bad == "id":
        sample["baseline_index"] = 1
    if bad == "probability":
        sample["views"]["baseline"]["values"] = [1.0, 0.0, 0.0]
    if bad == "media":
        sample["views"]["input"]["url"] = "https://example.org/img.jpg"
    if bad == "kind":
        source["components"][0]["kind"] = "script"
    save_json(ws.folder(RID) / "gallery.source.json", source)
    assert not api.post(PATH).json()["samples"]


def test_unavailable_model_never_breaks_read_only_access(ws, api, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    monkeypatch.delenv("DS_APIKEY", raising=False)
    monkeypatch.setenv("AUTOREREP_KEY_FILE", str(ws.home / "missing"))
    assert api.post(PATH).status_code == 503
    assert api.get(PATH).json()["samples"]


def test_only_registered_local_images_are_served(ws, api, source):
    media = ws.folder(RID) / "gallery-media"
    media.mkdir()
    (media / "one.png").write_bytes(b"png")
    (media / "two.png").write_bytes(b"png")
    path = PATH + "/media/one.png"
    source["samples"][0]["views"]["input"]["url"] = path
    save_json(ws.folder(RID) / "gallery.source.json", source)
    assert api.get(path).content == b"png"
    assert api.get(PATH + "/media/two.png").status_code == 404
    assert api.get(PATH + "/media/run.json").status_code == 404
    source["split"] = "holdout"
    save_json(ws.folder(RID) / "gallery.source.json", source)
    assert api.get(path).status_code == 404


def test_true_label_probability_panel_is_computed_locally(ws, api, monkeypatch):
    suggested = []

    def call(self, record, messages):
        options = json.loads(messages[1].content)["available_focus"]
        assert set(options) == {"true_probability", "loss", "none"}
        choice = "true_probability" if suggested else "residual"
        suggested.append(choice)
        return AIMessage(
            content=json.dumps(
                {
                    "order": [1, 2, 3],
                    "focus": choice,
                    "interpretation": "先比较真值概率，分类排序相同也可能出现损失变化。",
                }
            )
        )

    monkeypatch.setattr(gallery.Scientist, "call", call)
    original = api.get(PATH).json()
    presented = api.post(PATH).json()
    assert suggested == ["residual", "true_probability"]
    assert presented["components"][-1]["id"] == "focus"
    assert presented["components"][-1]["domain"] == [0, 1]
    with np.load(ws.folder(RID) / "E1.outputs.npz") as z:
        for x, s in zip(original["samples"], presented["samples"], strict=True):
            values = s["views"].pop("focus")["values"]
            assert x == s
            assert values == pytest.approx(
                [
                    z[k][x["row"], x["truth"]]
                    for k in ("baseline", "control", "candidate")
                ]
            )
    assert len(api.get(PATH).json()["components"]) == 4


@pytest.mark.parametrize("kind", ["regression", "restoration", "geometry"])
def test_additional_numeric_views_follow_scoring_order(kind):
    y = (
        np.array([[1.0, 2.0], [3.0, 4.0]])
        if kind == "restoration"
        else np.array([1.0, 2.0])
    )
    vectors = {"baseline": y + 1.0, "candidate": y - 2.0, "control": y + 3.0}
    loss = {k: np.array([2.0, 1.0]) for k in vectors}
    g = {"components": [], "samples": [{"row": 1, "views": {}}]}
    gallery._add_focus(
        g, "loss" if kind == "geometry" else "residual", (vectors, y, loss)
    )
    view = g["samples"][0]["views"]["focus"]
    assert g["components"][0]["kind"] == ("series" if kind == "restoration" else "bars")
    assert (
        view["values"]
        == {
            "regression": [1.0, 3.0, -2.0],
            "restoration": [[1.0, 1.0], [3.0, 3.0], [-2.0, -2.0]],
            "geometry": [1.0, 1.0, 1.0],
        }[kind]
    )


def test_scored_target_material_cannot_be_shown_before_holdout_is_enabled(
    ws, source, api
):
    root = ws.folder(RID)
    run = ws.load(RID)
    audit = run["lab"]["trials"][0]["audit"]
    run["lab"]["target"] = {"id": "T1", "audit": audit}
    ws.save(run)
    source["split"] = "holdout"
    save_json(root / "gallery.source.json", source)
    (root / "T1.outputs.npz").write_bytes((root / "E1.outputs.npz").read_bytes())
    (root / "private" / "target.npz").write_bytes(
        (root / "private" / "diagnosis-1.npz").read_bytes()
    )
    assert api.get(PATH).json()["samples"] == []
    run["budget"]["holdout_used"] = True
    ws.save(run)
    shown = api.get(PATH).json()
    assert shown["split"] == "holdout" and len(shown["samples"]) == 1
    assert shown["samples"][0]["truth"] == source["samples"][0]["truth"]
