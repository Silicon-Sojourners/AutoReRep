"""Offline regression tests for the evidence-linked results editor."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from autorerep import run_api
from autorerep.local import Workspace
from autorerep.openlab import research_story as editor


@pytest.fixture
def study():
    return {
        "id": "a" * 32,
        "status": "completed",
        "lab": {"kind": "autonomous"},
        "model": "offline-stub",
        "goal": "Improve accuracy",
        "grounding": {
            "observations": [{"id": "O1", "finding": "Errors cluster at edges."}]
        },
        "hypotheses": [
            {"id": "H1", "claim": "Edge noise matters.", "observations": ["O1"]}
        ],
        "directions": [{"id": "D1"}],
        "study_results": {
            "metric": "accuracy",
            "trials": [
                {
                    "id": "D1",
                    "hypothesis": "H1",
                    "formula": "p_i^2",
                    "result": {"baseline": 70, "candidate": 70, "n": 10},
                }
            ],
        },
        "evidence": [
            {"id": "E1", "direction_id": "D1", "kind": "performance", "stage": "fit"}
        ],
        "hub": {
            "status": "closed",
            "decisions": [
                {
                    "id": "J1",
                    "trial": "D1",
                    "hypothesis": "H1",
                    "evidence": "E1",
                    "choice": "close",
                }
            ],
        },
        "executive_summary": {"zh": "原始实验报告"},
        "usage": {"requests": 2, "tokens": 120},
    }


@pytest.fixture
def workspace(tmp_path, study):
    ws = Workspace(tmp_path)
    ws.save(study)
    return ws


def draft():
    return {
        "title": {
            "zh": "边缘误差未消失",
            "en": "Edge errors persisted",
            "fr": "Les erreurs persistent",
        },
        "observation": {
            "zh": "误差集中在边缘。",
            "en": "Errors clustered at edges.",
            "fr": "Les erreurs se concentrent aux bords.",
            "refs": ["O1"],
        },
        "hypothesis": {
            "zh": "边缘噪声可能是原因。",
            "en": "Edge noise may explain this.",
            "fr": "Le bruit pourrait expliquer ces erreurs.",
            "refs": ["H1"],
        },
        "design": {
            "zh": "用 $p_i^2$ 压低小概率。",
            "en": "Use $p_i^2$ to reduce small probabilities.",
            "fr": "Utiliser $p_i^2$ pour réduire les petites probabilités.",
            "refs": ["D1"],
        },
        "lesson": {
            "zh": "训练准确率不变，未做独立测试。",
            "en": "Fit accuracy was unchanged. No test was run.",
            "fr": "Précision inchangée. Aucun test indépendant.",
            "refs": ["E1", "J1"],
        },
    }


class Writer:
    sheet = (
        "O1: Edge errors. H1: Noise? D1: Square probabilities. E1: No gain. J1: Closed."
    )

    def __init__(self, *answers):
        self.answers = iter(answers)
        self.calls = []
        self.sequence = []

    def invoke(self, messages):
        self.sequence.append("report")
        self.calls.append([m.content for m in messages])
        return SimpleNamespace(
            content=self.sheet, usage_metadata={"total_tokens": 7}, tool_calls=[]
        )

    def bind_tools(self, tools, *, tool_choice):
        assert tools == [editor.ResearchStory] and tool_choice == "required"
        self.sequence.append("bind")
        return SimpleNamespace(invoke=self.edit)

    def edit(self, messages):
        self.sequence.append("edit")
        self.calls.append([m.content for m in messages])
        answer = next(self.answers)
        data = answer() if callable(answer) else answer
        return SimpleNamespace(
            content="",
            usage_metadata={"total_tokens": 12},
            tool_calls=[{"name": "ResearchStory", "args": data}],
        )


def test_repair_cites_only_graph_nodes_without_regenerating_the_source_sheet(study):
    packet = editor.build_packet(study)
    bad = draft()
    bad["design"]["refs"].append("D404")
    good = draft()
    good["lesson"]["refs"].append("E1")
    writer = Writer(bad, good)
    result = editor.compose(writer, study["model"], packet)
    assert writer.sequence == ["report", "bind", "edit", "edit"]
    for call in writer.calls:
        assert json.loads(call[1]) == packet
    assert writer.sheet not in writer.calls[0][-1]
    assert writer.sheet in writer.calls[1][2] and writer.sheet in writer.calls[2][2]
    assert writer.sheet not in json.dumps(result)
    assert "design" in writer.calls[2][-1]
    assert result["usage"] == {"requests": 3, "tokens": 31}
    assert result["lesson"]["refs"] == ["E1", "J1"]
    for lang in ["zh", "en", "fr"]:
        assert "$p_i^2$" in result["design"][lang]


@pytest.mark.parametrize(
    "key,value",
    [
        ("refs", ["O1"]),
        ("refs", []),
        ("zh", "English only"),
        ("en", "中文"),
        ("en", "A broken equation $p_i^2."),
        ("fr", ""),
        ("en", "Use $p_i^3$ instead."),
        ("zh", "使用平方运算。"),
        ("fr", "Comparer $p_i^2$ et $p_i^3$."),
    ],
)
def test_rejects_misplaced_references_and_invalid_localizations(study, key, value):
    data = draft()
    data["design"][key] = value
    with pytest.raises(ValueError):
        editor.checked(data, editor.build_packet(study))


def test_lesson_must_link_the_actual_test_measurement_and_decision_when_available(
    study,
):
    data = draft()
    data["lesson"]["refs"] = ["E1"]
    with pytest.raises(ValueError, match="decision"):
        editor.checked(data, editor.build_packet(study))
    study["study_results"].update(
        selected="D1", final={"baseline": 70, "candidate": 70, "n": 10}
    )
    study["evidence"].append({"id": "I1", "direction_id": "D1", "stage": "target"})
    data["lesson"] = {
        "zh": "测试准确率不变。",
        "en": "Test accuracy was unchanged.",
        "fr": "Précision inchangée sur le test.",
        "refs": ["E1", "J1"],
    }
    with pytest.raises(ValueError, match="target"):
        editor.checked(data, editor.build_packet(study))
    data["lesson"]["refs"] = ["I1", "J1"]
    assert editor.checked(data, editor.build_packet(study)) == data


def test_editor_sidecar_is_reusable_only_for_identical_evidence(workspace, study):
    folder = workspace.folder(study["id"])
    journal = folder / "run.json"
    before = journal.read_bytes()
    original = deepcopy(study)
    writer = Writer(draft())
    editor.after_completion(workspace, study, writer)
    saved = editor.read_story(folder, study)
    assert saved["model"] == study["model"]
    assert (
        editor.generate(workspace, {**study, "title": "Renamed"}, client=writer)
        == saved
    )
    assert saved["usage"] == {"requests": 2, "tokens": 19}
    assert writer.sequence == ["report", "bind", "edit"]
    assert study == original and journal.read_bytes() == before
    changed = deepcopy(study)
    changed["study_results"]["trials"][0]["result"]["candidate"] = 80
    assert editor.read_story(folder, changed) is None
    assert editor.read_story(folder, {**study, "retired": True}) is None


def test_corrupt_cache_is_never_presented_and_can_be_rebuilt(workspace, study):
    folder = workspace.folder(study["id"])
    cache = folder / "research_story.json"
    editor.generate(workspace, study, client=Writer(draft()))
    record = json.loads(cache.read_text(encoding="utf8"))
    record["story"]["observation"]["refs"] = ["O999"]
    cache.write_text(json.dumps(record), encoding="utf8")
    assert editor.read_story(folder, study) is None
    cache.write_text('{"sources":', encoding="utf8")
    assert editor.read_story(folder, study) is None
    restored = editor.generate(workspace, study, client=Writer(draft()))
    assert editor.read_story(folder, study) == restored


def test_failed_rewrite_preserves_previous_story_and_releases_writer(workspace, study):
    folder = workspace.folder(study["id"])
    saved = editor.generate(workspace, study, client=Writer(draft()))
    writer = Writer({}, {})
    with pytest.raises(ValueError):
        editor.generate(workspace, study, client=writer, rewrite=True)
    assert writer.sequence == ["report", "bind", "edit", "edit"]
    assert not editor.writing(folder)
    assert editor.read_story(folder, study) == saved


def test_reentrant_requests_do_not_launch_a_second_writer(workspace, study):
    folder = workspace.folder(study["id"])
    other = Writer(draft())

    def during_generation():
        assert editor.writing(folder)
        assert editor.generate(workspace, study, client=other) is None
        return draft()

    assert editor.generate(workspace, study, client=Writer(during_generation))
    assert not other.calls and not editor.writing(folder)


def test_changing_the_source_during_writing_discards_the_stale_brief(workspace, study):
    def revise():
        workspace.save({**study, "goal": "A different question"})
        return draft()

    with pytest.raises(ValueError):
        editor.generate(workspace, study, client=Writer(revise))
    assert editor.read_story(workspace.folder(study["id"]), study) is None


def test_editor_failure_cannot_reopen_a_completed_study(workspace, study):
    def unavailable():
        raise RuntimeError("Offline")

    writer = Writer(unavailable)
    editor.after_completion(workspace, {**study, "status": "running"}, writer)
    assert not writer.calls
    editor.after_completion(workspace, study, writer)
    assert writer.sequence == ["report", "bind", "edit"]
    assert workspace.load(study["id"]) == study
    assert editor.read_story(workspace.folder(study["id"]), study) is None


@pytest.fixture
def api(workspace, study, monkeypatch):
    jobs = SimpleNamespace(active={})
    app = FastAPI()
    app.include_router(run_api.router(workspace, jobs))
    workspace.update(
        {"model": study["model"], "mode": "model", "api_key": "offline-stub"}
    )
    writer = Writer(draft(), draft())
    monkeypatch.setattr(editor.advisor, "model_client", lambda key, model: writer)
    with TestClient(app) as client:
        yield client, "/api/runs/" + study["id"] + "/research-story", writer, jobs


def test_api_read_never_spends_and_post_reuses_the_published_story(
    api, workspace, study
):
    client, url, writer, jobs = api
    assert client.get(url).json() == {"status": "missing", "story": None}
    jobs.active[study["id"]] = object()
    assert client.get(url).json()["status"] == "writing"
    assert client.post(url).json()["status"] == "writing"
    assert not writer.calls
    jobs.active.clear()
    published = client.post(url).json()
    assert published["status"] == "ready"
    assert published["story"]["design"] == draft()["design"]
    assert "sources" not in published and writer.sheet not in json.dumps(published)
    assert client.get(url).json() == client.post(url).json() == published
    assert writer.sequence == ["report", "bind", "edit"]
    assert client.post(url, params={"rewrite": True}).json()["status"] == "ready"
    assert writer.sequence == ["report", "bind", "edit"] * 2
    assert workspace.load(study["id"]) == study


def test_api_sanitizes_refresh_failure_and_retains_last_good_brief(api):
    client, url, writer, _ = api
    published = client.post(url).json()

    def failure():
        raise RuntimeError("private provider payload")

    writer.answers = iter([failure])
    response = client.post(url, params={"rewrite": True})
    assert response.status_code == 502
    assert "private provider payload" not in response.text
    assert client.get(url).json() == published


def test_api_rejects_withdrawn_or_missing_projects_without_calling_the_model(
    api, workspace, study
):
    client, url, writer, _ = api
    workspace.save({**study, "retired": True})
    assert client.get(url).json()["status"] == "unavailable"
    assert client.post(url).status_code == 409
    missing = url.replace(study["id"], "b" * 32)
    assert client.get(missing).status_code == client.post(missing).status_code == 404
    assert not writer.calls


def test_focus_invites_a_revision_only_for_current_evidence(api):
    client, url, writer, _ = api
    assert client.post(url).status_code == 200
    assert (
        client.post(
            url + "?rewrite=true", json={"focus": "Discuss the outlier."}
        ).status_code
        == 200
    )
    assert "Previous draft" not in str(writer.calls[1])
    assert "Previous draft" in str(writer.calls[-1])
    assert "Discuss the outlier." in writer.calls[-1][-1]


def test_design_must_link_to_a_reported_hypothesis(study):
    study["hypotheses"].append({"id": "H2", "claim": "Another explanation."})
    wrong = draft()
    wrong["hypothesis"]["refs"] = ["H2"]
    with pytest.raises(ValueError, match="recorded hypothesis"):
        editor.checked(wrong, editor.build_packet(study))


def test_only_complete_tool_payload_can_recover_from_a_trailing_brace():
    def malformed(text):
        return SimpleNamespace(
            tool_calls=[], invalid_tool_calls=[{"name": "ResearchStory", "args": text}]
        )

    valid = json.dumps(draft())
    assert editor._submission(malformed(valid + "}")) == draft()
    for broken in (valid[:-1], valid + "unrelated", valid + valid):
        with pytest.raises(ValueError):
            editor._submission(malformed(broken))


def test_real_but_unrelated_trial_nodes_cannot_substitute_for_cited_result(study):
    packet = editor.build_packet(study)
    packet["nodes"]["E2"] = {"kind": "evidence", "direction_id": "D2"}
    packet["nodes"]["J2"] = {"kind": "decision", "evidence": "E2"}
    data = draft()
    data["lesson"]["refs"] = ["E2", "J2"]
    with pytest.raises(ValueError, match="outcome"):
        editor.checked(data, packet)
    data["lesson"]["refs"] = ["E1", "J2"]
    with pytest.raises(ValueError, match="matching decision"):
        editor.checked(data, packet)
