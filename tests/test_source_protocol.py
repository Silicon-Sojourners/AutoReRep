"""Offline source discovery, confirmation and registration at both import routes."""

import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from autorerep import intake, server
from autorerep.local import Workspace, read_json, save_json
from autorerep.openlab import source_protocol as sp

PAPER = b"We train for 20 epochs on the official dataset.\nSelection by best validation loss.\n"
SOURCE = {
    "cfg.yaml": "epochs: 6\nbatch_size: 12\ntest_batch_size: 32\nseed: 0\nmetric: accuracy\n",
    "train.py": "raise RuntimeError('Do not run on host')\nvalidation = 'best'\n",
    "pretrained.py": "def load_model(device): raise NotImplementedError\n",
    "loader.py": "dataset='example-v2'\ntransforms = 'crop'\n# official split train/val/test\n",
    "split_v2.json": '{"test":[["private-person.jpg", 1]]}',
    "data/anything.csv": "name,label\nprivate-person.jpg,1",
    "README.md": "Baseline pretrained weights\nAPI_KEY=sk-" "secret-sample-credential\n",
}


def bundle():
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        for name, text in SOURCE.items():
            z.writestr("author/" + name, text)
    return buf.getvalue()


def dataset(split=True):
    data = BytesIO()
    n = 60
    roles = np.repeat(["train", "val", "test"], [20, 14, 26])
    rows = [
        {"path": f"private-subject-{i}", "role": role, "label": i % 2}
        for i, role in enumerate(roles)
    ]
    np.savez(
        data,
        X=np.arange(n * 3).reshape(n, 3),
        y=np.arange(n) % 2,
        **({"role": roles, "groups": np.arange(n)} if split else {}),
    )
    return data.getvalue(), rows


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREREP_KEY_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AUTOREREP_KB", "")
    ws = Workspace(tmp_path)
    ws.update({"api_key": "fixture-only", "kb_path": ""})
    monkeypatch.setattr(server.Supervisor, "submit", lambda self, study: study)
    with TestClient(server.create_app(ws)) as client:
        yield ws, client


def review(p):
    return {
        "revision": p["revision"],
        "confirmed": True,
        "values": {
            f["key"]: f["value"] or "Original per-image inputs" for f in p["fields"]
        },
        "reasons": {
            "training": "Paper specifies 20 epochs; config is for a short run."
        },
        "constraints": {**p["constraints"], "epochs": 20},
    }


def test_primary_paper_conflicts_and_old_project_api(workspace):
    ws, client = workspace
    data, rows = dataset()
    response = client.post(
        "/api/projects/import",
        files={
            "source": ("code.zip", bundle()),
            "paper": ("original.tex", PAPER),
            "data": ("samples.npz", data),
            "manifest": ("samples.json", json.dumps(rows)),
            "population": ("source_population.json", json.dumps(rows)),
        },
        data={"title": "Original"},
    )
    assert response.status_code == 200, response.text
    assert not any(
        x in response.text
        for x in ("private-person", "private-subject", "sk-" "secret-sample")
    )
    project = response.json()
    p = project["source_protocol"]
    assert p["status"] == "pending" and p["origin"] == "paper" and not p["assisted"]
    fields = {f["key"]: f for f in p["fields"]}
    training = fields["training"]
    assert training["status"] == "conflict" and "20 epochs" in training["value"]
    assert (
        training["evidence"][0]["line"] == 1
        and training["evidence"][0]["kind"] == "paper"
    )
    assert any(e["path"] == "cfg.yaml" and e["line"] == 1 for e in training["evidence"])
    assert fields["samples"]["status"] == "missing"
    assert p["constraints"] == {
        "batch_size": 12,
        "test_batch_size": 32,
        "seed": 0,
        "metric": "accuracy",
    }
    assert p["inputs"]["manifest"] == {"rows": 60, "matched": True}
    folder = ws.home / "projects" / project["id"]
    assert (folder / "withheld" / "split_v2.json").is_file()
    assert (folder / "source" / "loader.py").is_file()
    assert not (folder / "source" / "data" / "anything.csv").exists()
    url = f"/api/projects/{project['id']}/protocol"
    request = review(p)
    for change in (
        {"reasons": {}},
        {"values": {}},
        {"confirmed": False},
        {"constraints": {"batch_size": -1}},
    ):
        assert client.post(url, json={**request, **change}).status_code == 422
    assert read_json(folder / "source_protocol.json") == p
    registered = client.post(url, json=request).json()["source_protocol"]
    assert registered["revision"] == 2 and registered["status"] == "confirmed"
    assert (
        registered
        == client.get("/api/projects").json()["projects"][0]["source_protocol"]
    )
    assert registered["fields"][4]["status"] == "conflict"
    assert client.post(url, json=request).status_code == 422
    observed = {**request["values"], "constraints": request["constraints"]}
    assert sp.compare(p, observed)["status"] == "unverified"
    assert sp.compare(registered, observed)["status"] == "matched"
    assert (
        "selection" in sp.compare(registered, {**observed, "selection": ""})["missing"]
    )
    different = sp.compare(registered, {**observed, "constraints": {"epochs": 19}})
    assert different["status"] == "mismatch"
    assert different["mismatches"] == [{"key": "epochs", "expected": 20, "actual": 19}]


def test_source_only_chat_and_task_snapshot(workspace, monkeypatch):
    ws, client = workspace
    data, rows = dataset()
    response = client.post(
        "/api/intake",
        files={
            "code": ("code.zip", bundle()),
            "data": ("samples.npz", data),
            "manifest": ("manifest.json", json.dumps(rows)),
            "model": ("source.pth", b"unloaded"),
        },
        data={"dataset": "npz", "autonomous_lab": True},
    )
    assert response.status_code == 200, response.text
    draft = response.json()
    url = f"/api/intake/{draft['id']}"
    p = draft["source_protocol"]
    assert p["origin"] == "repository" and not p["assisted"]
    assert p["inputs"]["rows"] == {"fit": 20, "pilot": 0, "diagnosis": 14, "target": 26}
    assert p["inputs"]["weights"] == [{"path": "weights/source.pth", "bytes": 8}]

    def respond(self, record, messages, schema, check):
        payload = json.loads(messages[-1].content)
        assert payload["evaluation_scope"] == {
            "train": 20,
            "validation": 14,
            "test": 26,
            "independent_panels": 0,
            "reference_interface": True,
        }
        evidence = payload["protocol_evidence"]
        assert evidence["training"][0]["quote"] == "epochs: 6"
        assert (
            "private-person" not in messages[-1].content
            and "private-subject" not in messages[-1].content
        )
        answer = schema(
            reply="Study generalization.",
            directions=[
                {
                    "title": "Original",
                    "objective": "Reduce errors",
                    "kind": "intervene",
                    "success": "Improve accuracy",
                    "scope": "Preserve author settings",
                }
            ],
            protocol=[{"key": "training", "value": "Six epochs", "citations": [999]}],
        )
        assert "training: got [999]" in check(answer)
        answer.protocol[0].citations = [1]
        assert not check(answer)
        option = answer.directions[0]
        option.kind = "optimize"
        option.success = "Improve on the independent diagnostic split"
        assert "no additional diagnostic" in check(answer)
        option.success = "Improve accuracy over the original on the full test after training-only exploration"
        assert not check(answer)
        return answer

    monkeypatch.setattr(intake.Scientist, "respond", respond)
    draft = client.post(url + "/chat", json={"message": "Study generalization"}).json()
    protocol = draft["source_protocol"]
    assert protocol["assisted"] and protocol["status"] == "pending"
    assert (
        next(f for f in protocol["fields"] if f["key"] == "training")["value"]
        == "Six epochs"
    )
    assert client.post(url + "/protocol", json=review(p)).status_code == 422
    registration = client.post(
        url + "/protocol",
        json={**review(protocol), "constraints": protocol["constraints"]},
    )
    assert registration.status_code == 200, registration.text
    confirmed = registration.json()["source_protocol"]
    assert client.get(url).json()["source_protocol"] == confirmed
    result = client.post(
        url + "/launch",
        json={
            "direction": draft["directions"][0]["id"],
            "autonomous_lab": True,
            "resources": {"torch": True, "gpu": False},
        },
    )
    assert result.status_code == 201, result.text
    study = result.json()
    assert study["source_protocol"] == confirmed
    root = ws.folder(study["id"])
    assert read_json(root / "source_protocol.json") == confirmed
    assert (root / "private" / "manifest.json").is_file()
    assert (root / "work" / "loader.py").is_file()
    assert not (root / "work" / "manifest.json").exists()
    assert not (root / "work" / "split_v2.json").exists()
    assert "private-subject" not in result.text
    with np.load(root / "explore" / "fit.npz", allow_pickle=False) as fit:
        np.testing.assert_array_equal(fit["X"], np.arange(60).reshape(20, 3))
    np.testing.assert_array_equal(
        np.load(root / "private" / "T1.npy"), np.arange(34, 60)
    )
    saved = ws.load(study["id"])
    saved.update(status="completed", conclusion="Independent benchmark review.")
    saved["benchmark"].update(
        review=saved["conclusion"],
        status="scored",
        candidate={
            "title": "Frozen trial",
            "description": "One comparison",
            "limitations": "One seed",
        },
        result={
            "baseline": {"correct": 16},
            "candidate": {"correct": 17},
            "n": 26,
            "delta": 1 / 26,
            "low": -0.02,
            "high": 0.1,
        },
    )
    saved["source_protocol"]["comparison"] = sp.compare(confirmed, {})
    ws.save(saved)
    evidence = root / "F1"
    for name in ("registration", "audit", "review", "baseline", "candidate"):
        save_json(evidence / (name + ".json"), {"kind": name})
    (evidence / "checked.py").write_text("# frozen", encoding="utf-8")
    np.savez(evidence / "raw.npz", truth=[1])
    base = f"/api/projects/runs/{study['id']}"
    for request in ({}, {"message": "Repeat the test"}):
        assert client.post(base + "/resume", json=request).status_code == 409
    with ZipFile(BytesIO(client.get(base + "/bundle.zip").content)) as z:
        assert {
            "F1/registration.json",
            "F1/audit.json",
            "F1/review.json",
            "F1/baseline.json",
            "F1/candidate.json",
            "F1/candidate.py",
            "source_comparison.json",
        } <= set(z.namelist())
        assert "comparison" not in json.loads(z.read("source_protocol.json"))
        assert "F1/raw.npz" not in z.namelist()
        assert b"95% paired bootstrap interval" in z.read("conclusion.md")
        assert b"Independent benchmark review" in z.read("conclusion.md")
        assert not any(b"private-subject" in z.read(name) for name in z.namelist())


def test_invalid_or_absent_identity_evidence(workspace):
    ws, client = workspace
    data, rows = dataset()
    for invalid in (
        rows[:-1],
        [rows[1], *rows[1:]],
        [{**rows[0], "role": "test"}, *rows[1:]],
    ):
        response = client.post(
            "/api/intake",
            files={
                "data": ("test.npz", data),
                "manifest": ("manifest.json", json.dumps(invalid)),
            },
            data={"dataset": "npz", "autonomous_lab": True},
        )
        assert response.status_code == 422
    data, _ = dataset(split=False)
    response = client.post(
        "/api/intake",
        files={
            "code": ("code.zip", bundle()),
            "data": ("test.npz", data),
        },
        data={"dataset": "npz", "autonomous_lab": True},
    )
    assert response.status_code == 422
    assert "No split will be generated" in response.json()["detail"]
    assert not list((ws.home / "intake").glob("*/draft.json"))


def test_separate_partitions_and_confirmed_metric(workspace):
    ws, client = workspace
    buf = BytesIO()
    x = np.arange(120).reshape(60, 2)
    y = np.linspace(0, 1, len(x))
    np.savez(
        buf,
        X_train=x[:20],
        y_train=y[:20],
        X_val=x[20:30],
        y_val=y[20:30],
        X_test=x[30:],
        y_test=y[30:],
    )
    result = client.post(
        "/api/intake",
        data={"dataset": "npz", "autonomous_lab": True},
        files={
            "code": ("train.py", b"metric='mae'\nseed=39\n"),
            "data": ("parts.npz", buf.getvalue()),
        },
    )
    assert result.status_code == 200, result.text
    draft = result.json()
    folder = ws.home / "intake" / draft["id"]
    assert (folder / "source-partitions.npz").read_bytes() == buf.getvalue()
    p = draft["source_protocol"]
    assert p["inputs"]["groups_inferred"] and p["inputs"]["split_origin"] == "provided"
    assert any("row numbers" in msg for msg in p["warnings"])
    assert p["constraints"]["metric"] == "mae" and draft["metric"] == "mse"
    draft["directions"] = [
        {
            "id": "a",
            "title": "Study",
            "objective": "Reduce error",
            "success": "Lower error",
            "scope": "Original",
            "kind": "optimize",
        }
    ]
    save_json(folder / "draft.json", draft)
    url = f"/api/intake/{draft['id']}"
    assert client.post(url + "/protocol", json=review(p)).status_code == 200
    launched = client.post(
        url + "/launch", json={"direction": "a", "resources": {"gpu": False}}
    )
    assert launched.status_code == 201, launched.text
    study = launched.json()
    assert study["project"]["metric"] == "mae"
    root = ws.folder(study["id"])
    with np.load(root / "private" / "data.npz") as a:
        np.testing.assert_array_equal(a["X"], x)
        np.testing.assert_array_equal(a["y"], y)
    np.testing.assert_array_equal(
        np.load(root / "private" / "T1.npy"), np.arange(30, 60)
    )


def test_optional_project_assistance_cannot_replace_review(workspace, monkeypatch):
    _, client = workspace

    def respond(self, record, messages, schema, check):
        assert "cfg.yaml" in messages[-1].content
        answer = schema(
            protocol=[
                {
                    "key": "training",
                    "value": "Use the published epoch count.",
                    "citations": [2],
                }
            ]
        )
        assert check(answer)
        answer.protocol[0].citations = [1, 2]
        assert not check(answer)
        return answer

    monkeypatch.setattr(intake.Scientist, "respond", respond)
    project = client.post(
        "/api/projects/import",
        files={
            "source": ("code.zip", bundle()),
            "paper": ("paper.md", PAPER),
        },
        data={"title": "Example"},
    ).json()
    url = f"/api/projects/{project['id']}/protocol"
    reply = client.post(url + "/assist")
    assert reply.status_code == 200, reply.text
    p = reply.json()["source_protocol"]
    assert p["assisted"] and p["status"] == "pending"
    assert client.post(url, json=review(p)).status_code == 200
    assert client.post(url + "/assist").status_code == 422


def test_pdf_evidence_locations_and_unreadable_paper(tmp_path):
    (tmp_path / "source").mkdir()
    doc = PdfWriter()
    doc.add_blank_page(300, 300)
    page = doc.add_blank_page(300, 300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 12 200 Td (Training lasts 45 epochs.) Tj ET")
    page[NameObject("/Contents")] = stream
    paper = tmp_path / "paper.pdf"
    doc.write(paper)
    p = sp.discover(tmp_path, {"split_origin": "none"})
    assert p["origin"] == "paper"
    entry = next(f for f in p["fields"] if f["key"] == "training")
    assert entry["evidence"][0]["page"] == 2 and entry["evidence"][0]["line"] == 1
    assert p["constraints"]["epochs"] == 45
    paper.write_bytes(b"unreadable")
    p = sp.discover(tmp_path, {"split_origin": "none"})
    assert all(f["status"] == "missing" for f in p["fields"])
    assert any("PDF extraction failed" in text for text in p["warnings"])
