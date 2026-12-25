"""The UI may localize a readout but must not mix study arms or expose early scores."""
import pytest

from autorerep.companions import catalog
from autorerep.knowledge import KnowledgeBase
from autorerep.openlab.repoagent import benchmark_summary


def test_atlas_labels_are_metadata_not_rewritten_research_sources():
    kb = KnowledgeBase()
    original = kb.graph()
    methods = [n for n in catalog(kb)["nodes"] if n["kind"] == "method"]
    assert methods
    for method in methods:
        original_card = kb.detail(method["id"])
        assert method["title_en"] == original_card["metadata"]["name_en"]
        assert method["title"] == original_card["title"]
    assert kb.graph() == original


@pytest.fixture
def completed():
    return {"status": "completed", "benchmark": {
        "status": "scored", "name": "Held-out", "test_count": 100, "seed": 8,
        "metric": "accuracy", "seed_review": {"replication": {"mean": -0.012}},
        "result": {"metric": "accuracy", "n": 100, "baseline": {"accuracy": 0.79},
                   "candidate": {"accuracy": 0.82}, "samples": ["private"]},
    }}


def test_workspace_separates_development_and_replication(completed):
    row = benchmark_summary(completed)
    assert set(row) == {"status", "name", "metric", "test_count", "outcome"}
    assert row["outcome"] == {"baseline": 0.79, "candidate": 0.82, "development": True,
                              "seed": 8, "replication_mean": -0.012}
    completed["benchmark"].pop("seed_review")
    assert set(benchmark_summary(completed)["outcome"]) == {"baseline", "candidate", "seed"}


@pytest.mark.parametrize("change", ["running", "retired", "frozen", "metric", "count", "invalid"])
def test_workspace_requires_the_final_matched_score(completed, change):
    b = completed["benchmark"]
    if change == "running":
        completed["status"] = "running"
    elif change == "retired":
        completed["retired"] = True
    elif change == "frozen":
        b["status"] = "frozen"
    elif change == "metric":
        b["result"]["metric"] = "macro_f1"
    elif change == "count":
        b["result"]["n"] -= 1
    elif change == "invalid":
        b["result"]["candidate"]["accuracy"] = float("nan")
    assert "outcome" not in benchmark_summary(completed)
