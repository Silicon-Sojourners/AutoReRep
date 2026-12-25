"""Local edition selection without external corpora, models or research runs."""

import json

import pytest
from fastapi.testclient import TestClient

from autorerep import local
from autorerep.knowledge.transfer import read
from autorerep.server import Supervisor, create_app


@pytest.fixture
def editions(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOREREP_KB", raising=False)
    monkeypatch.setattr(local, "ROOT", tmp_path / "AutoReRep")
    directory = local.ROOT / "AutoReRep-Skill/autorerep/knowledge"
    for name, count in [("AutoReRep-252", 1), ("AutoReRep-752", 2)]:
        folder = directory / name
        catalog = folder / "catalog"
        catalog.mkdir(parents=True)
        papers = []
        for i in range(count):
            paper = {
                "id": f"P-D01-00{i}",
                "title_zh": ["original", "optional"][i],
                "domain": "D01",
                "analysis_path": f"{i}.md",
            }
            if i:
                paper["collection"] = "frontiers26"
            (folder / f"{i}.md").write_text(paper["title_zh"])
            papers.append(paper)
        (catalog / "papers.jsonl").write_text("\n".join(map(json.dumps, papers)))
        for part in ("relations", "sources", "methods"):
            (catalog / f"{part}.jsonl").touch()
    return local.Workspace(tmp_path / "workspace")


def test_default_history_and_switch_are_separate(editions):
    paths = editions.libraries
    assert editions.config["kb_path"] == paths["paper"]
    with TestClient(create_app(editions)) as api:
        assert api.get("/api/settings").json()["libraries"] == paths
        detail = "/api/knowledge/U-D01-001"
        assert api.get(detail).status_code == 404
        assert api.get(detail + "?historical=true").json()["historical"]
        assert api.get("/api/status").json()["kb"]["units"] == 1
        assert not any(
            h["id"] == "U-D01-001"
            for h in api.get("/api/knowledge/search?q=optional").json()
        )
        for edition, count in (("extended", 2), ("paper", 1)):
            response = api.put("/api/settings", json={"kb_path": paths[edition]})
            assert response.is_success
            assert api.get("/api/knowledge").json()["stats"]["units"] == count
            assert local.Workspace(editions.home).library_profile() == edition
            assert api.get(detail).is_success == (edition == "extended")


def test_no_silent_opt_in_when_core_is_missing(editions):
    from pathlib import Path

    (Path(editions.libraries["paper"]) / "catalog/relations.jsonl").unlink()
    assert local.Workspace(editions.home).config["kb_path"] == ""


def test_study_uses_its_original_edition_without_polluting_search(editions):
    jobs = Supervisor(editions)
    try:
        pending = {}
        assert jobs._study_index(pending) is jobs.kb
        assert pending["reference_library"] == "paper"
        old = {"lookup": [["U-D01-001", "M"]]}
        assert jobs._study_index(old).detail("U-D01-001")
        assert old["reference_library"] == "extended"
        assert jobs._study_index({"knowledge_count": 752}) is jobs._study_index(old)
        assert jobs.kb.detail("U-D01-001") is None
        with pytest.raises(ValueError, match="absent"):
            read(jobs.kb, old, [0])
    finally:
        jobs.shutdown()
