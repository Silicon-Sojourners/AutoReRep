"""Offline HTTP round trip on synthetic paired images. No provider, GPU or authored runs."""

import json
from io import BytesIO
from time import monotonic, sleep
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from PIL import Image

from autorerep import advisor
from autorerep.knowledge import KnowledgeBase
from autorerep.local import Workspace, save_json
from autorerep.openlab import registered, repoexec
from autorerep.server import create_app

GOAL = "Improve held-out image quality."
REFERENCE = "def baseline(X,y,Q): return Q[:,1:,3:]\n"
SELECTED = "def predict(X,y,Q): return Q[:,1:,3:] - 4/255\n"
RIVAL = "def predict(X,y,Q): return Q[:,1:,3:] + 4/255\n"


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREREP_KB", "")
    monkeypatch.setenv("AUTOREREP_HOME", str(tmp_path))
    ws = Workspace(tmp_path)
    ws.update({"model": "deepseek-flash", "api_key": "offline-transport"})
    source = ws.home / "projects/restormer"
    (source / "source").mkdir(parents=True)
    (source / "source/pretrained.py").write_text(REFERENCE)
    save_json(
        source / "descriptor.json",
        {
            "title": "Synthetic images",
            "model": "Fixture",
            "dataset": "Paired RGB",
            "metric": "psnr",
            "higher": True,
            "unit": "dB",
            "data_note": "Two rows per photo.",
            "goal": GOAL,
        },
    )
    for split, start, n in (("fit", 1, 12), ("target", 21, 6)):
        ids = start + np.arange(n) // 2
        X = np.full((n, 65, 6), 112 / 255, dtype=np.float32)
        X[:, 0, :2] = 8
        X[:, 0, 2] = ids
        y = np.full((n, 64, 3), 100, dtype=np.uint8)
        np.savez(source / f"{split}.npz", X=X, y=y, groups=ids)
    return ws, source


def test_reject_nonbaseline_inputs_and_split_overlap(project):
    _, source = project
    stray = source / "source/candidate.py"
    stray.write_text(SELECTED)
    with pytest.raises(ValueError):
        registered.register(source)
    stray.unlink()
    (source / "target.npz").write_bytes((source / "fit.npz").read_bytes())
    with pytest.raises(ValueError, match="Overlapping"):
        registered.register(source)
    assert not (source / "meta.json").exists()


def actions():
    yield "read_file", {"path": "pretrained.py"}
    yield "shell", {"command": "python -c 'print(112-100)'"}
    yield (
        "ground",
        {
            "entry": "pretrained.py:baseline",
            "architecture": "Frozen",
            "checkpoint": "Cached",
            "sites": ["rgb"],
            "modifiable": ["rgb"],
            "sample_unit": "photo",
            "relations": ["same group"],
            "procedure": "paired",
            "estimand": "mean PSNR",
            "baseline": "pretrained",
            "scope": "fit",
            "observations": [
                {
                    "title": "Residual",
                    "finding": "Gap of 12",
                    "command": 1,
                    "sites": ["rgb"],
                }
            ],
        },
    )
    yield (
        "hypothesize",
        {
            "hypotheses": [
                {
                    "claim": sign,
                    "estimand": "PSNR",
                    "site": "rgb",
                    "prediction": sign,
                    "falsifier": "opposite shift",
                    "observations": ["O1"],
                }
                for sign in ("high bias", "low bias")
            ],
            "choose_index": 0,
            "parents": [],
        },
    )
    yield "search_units", {"queries": ["U-D01-001"]}
    yield "read_units", {"indices": [0]}
    yield (
        "design_experiment",
        {
            "indices": [0],
            "derivation": "Subtract offset",
            "rival": "Opposite sign",
            "limitation": "Only one documented relation is available in this fixture.",
            "falsifier": "Higher residual",
        },
    )
    for i, code in enumerate((SELECTED, RIVAL)):
        if i:
            yield (
                "hub_decision",
                {
                    "choice": "switch",
                    "target": "H2",
                    "rationale": "Test the alternative predicted sign on the same rows.",
                },
            )
            yield (
                "design_experiment",
                {
                    "indices": [0],
                    "derivation": "Add the offset instead",
                    "rival": "Subtract offset",
                    "falsifier": "Higher residual",
                    "limitation": "Only one documented relation.",
                },
            )
        if i == 0:
            yield "write_file", {"path": "candidate.py", "text": code}
        yield (
            "measure_candidate",
            {
                "title": f"test {i}",
                "formula": "signed shift",
                "forecast": "Compare both signs",
                **({"source": code} if i else {}),
            },
        )
        yield (
            "interpret_trial",
            {"analysis": "Gain" if not i else "Loss", "next_step": "Compare signs"},
        )
    yield (
        "freeze_selection",
        {"selected": "D1", "rationale": "Lower fit errors", "forecast": "Positive"},
    )
    yield (
        "publish_review",
        {
            "review": "The synthetic held-out comparison improved. Only three photos.",
            "en": "Gain",
            "zh": "改善",
            "fr": "Gain",
        },
    )
    yield (
        "verify_implementation",
        {
            "verdict": "aligned",
            "assessment": "The selected program shifts the prediction.",
            "note": {"en": "Offset", "zh": "偏移", "fr": "Décalage"},
            "summary": {
                "en": "Reviewed gain",
                "zh": "复核后改善",
                "fr": "Gain vérifié",
            },
        },
    )


class OfflineModel:
    def __init__(self, interrupt):
        self.steps = list(actions())
        self.interrupt = interrupt
        self.calls = []
        self.last = None

    def bind_tools(self, tools, **options):
        self.allowed = {t.name for t in tools}
        return self

    def invoke(self, messages):
        name, args = self.steps[len(self.calls)]
        self.last = (name, self.allowed, messages[-2].content[-420:])
        assert name in self.allowed
        if name == "verify_implementation":
            assert len(messages) == 2 and self.allowed == {name}
            assert (
                "predict(X, y, Q)" in messages[1].content
                and "original_report" in messages[1].content
            )
        else:
            assert messages[1].content == GOAL
        if name == "freeze_selection":
            assert len(messages) == 3
            assert "host_evaluations_available" in messages[-1].content
            assert "measured_choices" in messages[-1].content
            assert "candidate.py" not in messages[-1].content
        if name == "publish_review":
            assert self.allowed == {"publish_review"}
            assert (
                "target" in messages[-1].content and "candidate" in messages[-1].content
            )
            assert len(messages) == 3  # No copied scientist conversation.
        if name == self.interrupt:
            self.interrupt = None
            raise TimeoutError("Simulated provider interruption")
        self.calls.append(name)
        return AIMessage(
            content="",
            tool_calls=[{"name": name, "args": args, "id": f"call{len(self.calls)}"}],
        )


def wait_for_stop(ws, rid):
    deadline = monotonic() + 35
    while monotonic() < deadline:
        state = ws.load(rid)
        if state["status"] not in ("queued", "running"):
            return state
        sleep(0.03)
    pytest.fail(f"Unexpectedly long run at {state['stage']}")


@pytest.mark.parametrize("interrupt", [None, "freeze_selection", "publish_review"])
def test_registered_workbench_end_to_end(project, monkeypatch, interrupt):
    ws, source = project
    assert registered.register(source) == (12, 6)

    def library(self):
        self._add("U-D01-001", "unit", "Residual", "D01", "## 4. Operation\nCenter", {})
        self._add("M-F01-001", "method", "Correction", "F01", "## 4. Inputs\nRGB", {})
        self._link("R1", "U-D01-001", "M-F01-001", "applies", "fixture")

    model = OfflineModel(interrupt)
    evaluations = []

    def container(root, command, resources, *, readonly, prediction_file=None):
        info = {
            "returncode": 0,
            "device": "cpu",
            "peak_mb": 1,
            "seconds": 0.01,
            "output": "12",
        }
        if prediction_file is None:
            assert set(readonly) == {"data"}
            assert {p.name for p in readonly["data"].iterdir()} == {"fit.npz"}
            return info
        assert set(readonly) == {"fit.npz", "query.npz"}
        with (
            np.load(readonly["fit.npz"]) as fit,
            np.load(readonly["query.npz"]) as query,
        ):
            assert set(query.files) == {"X"}
            Q = query["X"]
            train = fit["X"][:, 0, 2]
            ids = Q[:, 0, 2]
            assert not set(train).intersection(ids)
            assert max(train) <= 6
            assert "y" in fit
        candidate = root / "candidate.py"
        code = candidate.read_text() if candidate.exists() else None
        target = min(ids) > 20
        if target:
            assert model.calls[-1] == "freeze_selection" and len(train) == 12
        evaluations.append((target, code))
        offset = {None: 0, SELECTED: -4, RIVAL: 4}[code]
        np.savez(prediction_file, prediction=Q[:, 1:, 3:] + offset / 255)
        return info

    monkeypatch.setattr(KnowledgeBase, "_read_examples", library)
    monkeypatch.setattr(advisor, "model_client", lambda *args, **kwargs: model)
    monkeypatch.setattr(repoexec, "run", container)
    with TestClient(create_app(ws)) as client:
        response = client.post(
            "/api/projects/restormer/start",
            json={"goal": GOAL, "rounds": 2, "gpu": False},
        )
        assert response.status_code == 200, response.text
        queued = response.json()
        assert queued["status"] == "queued"
        rid = queued["id"]
        url = f"/api/runs/{rid}"
        state = wait_for_stop(ws, rid)
        if interrupt:
            assert state["status"] == "paused" and model.interrupt is None
            if interrupt == "freeze_selection":
                assert not any(final for final, _ in evaluations)
                assert client.get(url + "/research-samples/0.png").status_code == 404
            else:
                assert state["study_results"]["status"] == "scored"
                assert not state["evidence"][-1]["reviewed"]
    # A fresh supervisor should resume without repeating the host evaluation.
    with TestClient(create_app(ws)) as client:
        if interrupt:
            response = client.post(url + "/resume")
            assert response.status_code == 200, response.text
            state = wait_for_stop(ws, rid)
        assert state["status"] == "completed", (
            state["summary"],
            state.get("error"),
            model.last,
            state["events"][-1:],
        )
        assert model.calls == [step for step, _ in actions()]
        assert [code for final, code in evaluations if final] == [None, SELECTED]
        assert sum(not final for final, _ in evaluations) == 9
        view = client.get(url).json()
        results = view["study_results"]
        assert [trial["hypothesis"] for trial in results["trials"]] == ["H1", "H2"]
        assert [j["trial"] for j in view["hub"]["decisions"]] == ["D1", "D2", "I1"]
        assert view["hub"]["status"] == "reported" and not view["validated"]
        assert view["hub"]["decisions"][-1]["hypothesis"] == "H1"
        assert results["status"] == "reviewed" and results["selected"] == "D1"
        assert [t["result"]["scope"] for t in results["trials"]] == ["cross_fit"] * 2
        assert results["trials"][0]["units"] == ["U-D01-001/M-F01-001"]
        score = results["final"]
        assert (score["n"], score["n_groups"], score["wins"]) == (6, 3, 3)
        assert score["candidate"] - score["baseline"] == pytest.approx(
            20 * np.log10(12 / 8), abs=0.0001
        )
        assert view["evidence"][-1]["reviewed"] and view["evaluations"][-1]["reviewed"]
        assert results["implementation_review"]["original_summary"]["zh"] == "改善"
        assert view["executive_summary"]["zh"] == "复核后改善"
        assert (
            client.post(f"/api/projects/runs/{rid}/verify-implementation").json()[
                "study_results"
            ]
            == results
        )
        assert model.calls.count("verify_implementation") == 1
        assert (
            client.get(f"/api/projects/runs/{rid}").json()["study_results"] == results
        )
        (row,) = client.get("/api/runs").json()
        assert row["id"] == rid and row["registered"]
        assert row["project_result"]["status"] == "positive"
        report = client.get(url + "/report.md")
        assert report.status_code == 200
        assert (
            "Frozen selection · D1" in report.text
            and "Host evaluation · I1" in report.text
        )
        for route in (url, f"/api/projects/runs/{rid}"):
            download = client.get(route + "/bundle.zip")
            assert download.status_code == 200
            with ZipFile(BytesIO(download.content)) as files:
                assert files.read("conclusion.md") == report.content
                assert files.read("fit/D1/candidate.py").decode() == SELECTED
                assert files.read("fit/D2/candidate.py").decode() == RIVAL
                assert json.loads(files.read("I1/audit.json")) == {
                    "selected": "D1",
                    "result": score,
                }
                assert (
                    json.loads(files.read("I1/implementation_review.json"))[
                        "original_summary"
                    ]["zh"]
                    == "改善"
                )
                assert not any(n.endswith((".npz", ".npy")) for n in files.namelist())
        assert model.calls.count("verify_implementation") == 1
        png = client.get(url + "/research-samples/5.png")
        assert png.status_code == 200 and png.headers["content-type"] == "image/png"
        with Image.open(BytesIO(png.content)) as image:
            assert image.format == "PNG"
            image.verify()
        for index in (-1, 6):
            assert client.get(f"{url}/research-samples/{index}.png").status_code == 404
