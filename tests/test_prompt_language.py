"""Offline checks for the instructions and localized briefs sent to the model."""

import ast
import inspect
import re
from types import SimpleNamespace

import pytest
import numpy as np

from autorerep import advisor, graph, intake, planning, studio, visual_guide
from autorerep.openlab import (
    benchmark,
    benchmark_score,
    cycle,
    fit_inquiry,
    repo_files,
    gallery,
    inquiry,
    native,
    notebook,
    readout,
    repoagent,
    scientist,
    takeover,
    taskprobe,
    taskstudy,
    training,
    workflow,
)


@pytest.mark.parametrize("module", [
    advisor, graph, intake, planning, studio, visual_guide, gallery, inquiry, native, notebook,
    readout, scientist, takeover, taskprobe, taskstudy, training,
    benchmark, benchmark_score, cycle, fit_inquiry, repoagent, repo_files,
])
def test_model_instructions_are_english(module):
    """Inspect instruction text, never constrain the language of supplied evidence."""
    tree = ast.parse(inspect.getsource(module))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(d, ast.Name) and d.id == "tool" for d in node.decorator_list
        ):
            instruction = ast.get_docstring(node)
            assert instruction
        elif isinstance(node, ast.keyword) and node.arg == "description":
            instruction = ast.unparse(node.value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (
            node.func.id in {"SystemMessage", "HumanMessage"}
        ):
            instruction = ast.unparse(node)
        elif isinstance(node, (ast.Assign, ast.AugAssign)) and isinstance(node.value, ast.Constant):
            instruction = node.value.value
            if not isinstance(instruction, str) or not re.match(
                r"^(?:[A-Z_]+|prompt|guide|instruction) ", ast.unparse(node)
            ):
                continue
        else:
            continue
        assert not re.search(r"[\u4e00-\u9fff]", instruction), (module.__name__, node.lineno)


@pytest.mark.parametrize("locale,language", [("zh", "Simplified Chinese"), ("fr", "French"), ("en", "English")])
def test_intake_and_display_language_do_not_change_scientific_output(monkeypatch, locale, language):
    question = {"zh": "比较不同层的学习行为。", "fr": "Comparer les couches.", "en": "Compare layers."}[locale]
    payload = dict(kind="analyze", title="Signal", objective="Compare layers.",
                   success="Quantify uncertainty", scope="Original observations")

    def reply(self, run, messages, schema, check):
        assert "the reply and every direction field in English" in messages[0].content
        assert "executive_summary" not in messages[0].content
        assert question in messages[1].content
        answer = schema(reply="A testable question.", directions=[payload])
        assert not check(answer)
        return answer

    monkeypatch.setattr(scientist.Scientist, "respond", reply)
    ws = SimpleNamespace(key="offline", config={"model": "offline"})
    draft = dict(facts={}, task="classification", messages=[], usage={})
    intake.advise(ws, draft, intake.Message(message=question, locale=locale))
    assert draft["directions"][0]["objective"] == "Compare layers."

    run = dict(locale=locale, interactions=[], round=1)
    agent = scientist.Scientist("", "offline", None)
    prompt = agent.context(run, "reflect", scientist.REFLECT, {})[0].content
    assert f"current interface uses {language}" in prompt
    assert "All other research text remains in English" in prompt
    assert "U is unresolved" in prompt and "X is invalid" in prompt


@pytest.mark.parametrize("schema", [scientist.Analysis, taskstudy.Reflection, advisor.Commentary])
def test_multilingual_brief_preserves_the_original_research_record(schema):
    review = dict(interpretation="The diagnostic is unresolved.", alternative="Consider a confound.",
                  next_question="What would disambiguate it?", stop=False)
    summaries = {"en": "Unresolved.", "zh": "尚未判定。", "fr": "Résultat indéterminé."}
    run = dict(locale="fr")
    result = schema(**review, executive_summary=summaries)
    assert result.save_summary(run) == summaries["fr"]
    assert run["executive_summary"] == summaries
    assert result.interpretation == review["interpretation"]
    assert schema(**review).save_summary(run) == review["interpretation"]
    assert not run["executive_summary"]


def test_final_brief_uses_the_selected_experiment_and_never_relabels_a_diagnostic():
    def experiment(eid):
        return dict(id=eid, executive_summary={"en": eid}, analysis=eid,
                    audit=dict(summary=eid, direction=1))

    first, second = experiment("E1"), experiment("E2")
    lab = dict(trials=[first, second], selected="E1", target=None)
    run = dict(lab=lab, executive_summary=second["executive_summary"], validated=[],
               events=[], round=2, stage="finish")
    workflow.OpenResearch.finish(None, run)
    assert run["executive_summary"] == {"en": "E1"}
    lab["target"] = experiment("T1")
    workflow.OpenResearch.finish(None, run)
    assert run["executive_summary"] == {"en": "T1"}
    lab["target"].pop("executive_summary")
    workflow.OpenResearch.finish(None, run)
    assert run["executive_summary"] == {}


def test_readout_rejects_unknown_indices_and_accepts_a_read_source(monkeypatch):
    card = dict(unit_id="unit", method_id="method", unit_title="Unit",
                method_title="Method", relation="direct")

    def references(kb, queries, units, methods, options):
        units["unit"] = {}
        return [[0, "unit", "Unit", "Method"]]

    def respond(run, messages, schema, validate):
        if schema is readout.Question:
            return schema(diagnosis="shift", alternative="scale", searches=["error"])
        if schema is readout.Read:
            assert validate(schema(indices=[1]))
            assert not validate(schema(indices=[0]))
            return schema(indices=[0])
        fields = {name: "derivation" for name in schema.model_fields if name != "source_index"}
        assert validate(schema(source_index=-1, **fields))
        assert validate(schema(source_index=1, **fields))
        first = schema(source_index=0, **fields)
        assert not validate(first)
        return first

    monkeypatch.setattr(notebook, "references", references)
    monkeypatch.setattr(notebook, "readings", lambda *_: [card])
    agent = SimpleNamespace(kb=None, respond=respond)
    run = dict(lab={"tools": []}, round=1, interactions=[], question="Improve readout", seed=7)
    scores = np.random.default_rng(7).normal(size=(40, 2, 4))
    result = readout.design(agent, run, scores, np.arange(40) % 4)
    assert result["plan"]["unit_id"] == card["unit_id"]
