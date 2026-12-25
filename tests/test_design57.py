"""Offline design regressions based on the 5.6 project trials."""

import json
from types import SimpleNamespace

import pytest

from autorerep.openlab import scientist as s


@pytest.fixture
def run():
    return {
        "round": 1,
        "interactions": [],
        "card": {
            "task": "classification",
            "trainable": True,
            "splits": {"fit": 900},
            "reference": "private",
        },
        "torch_project": {
            "modules": [
                {
                    "calls": [
                        "Inactive.forward: other()",
                        "Block.forward: attention()",
                        "Net.forward: reshape()",
                    ]
                }
            ]
        },
        "lab": {
            "takeover": {
                "model": "Net",
                "source": "private",
                "projection": ["private"],
                "native": True,
                "native_trace": {"fit_rows": 765, "steps": 21, "projection": ["private"]},
                "layers": [
                    dict(name="branch", type="Block", shape=[16, 32], weights={"weight": [32, 12]}),
                    dict(name="last", type="ReLU", shape=[32], weights={}),
                ],
                "probe_rows": 64,
            },
            "trials": [],
        },
    }


def test_native_project_card_filters_other_architectures_and_points(run):
    visible = s.visible_card(run)
    assert "private" not in json.dumps(visible)
    project = visible["project"]
    assert project["forward"] == ["Net.forward: reshape()", "Block.forward: attention()"]
    assert project["native_trace"] == {"steps": 21, "fit_rows": 765}
    assert run["lab"]["takeover"]["projection"] == ["private"]


def test_long_native_training_sequences_stay_local(run):
    trace = run["lab"]["takeover"]
    trace["native_trace"]["learning_rates"] = [0.05, 0.1, 0.01] * 300
    trace["train_curve"] = [1.1, 0.9]
    overview = s.visible_card(run)["project"]["native_trace"]
    assert "learning_rates" not in overview
    assert overview["observed_lr"]["maximum"] == 0.1
    assert overview["observed_lr"]["count"] == 900
    assert overview["observed_training_loss"]["last"] == 0.9


@pytest.mark.parametrize("scope,n", [("none", 0), ("fit", 765), ("probe", 64)])
def test_site_axes_and_calibration_scope(run, scope, n):
    spec = s._site_contract(run, dict(site="branch", mode="gradient", calibration=scope))
    assert spec["calibration_rows"] == n
    assert spec["h_probe"] == [64, 16, 32] and spec["h_elements_per_row"] == 512
    assert spec["g0_w0"] == ("weight", [32, 12])
    assert spec["current_matrices"] == {"weight": [32, 12]}
    run["lab"]["takeover"]["native"] = False
    spec = s._site_contract(run, dict(site="last", mode="activation", calibration="fit"))
    assert spec["calibration_rows"] == 900
    assert spec["h_elements_per_row"] == 32 and spec["g0_w0"] is None


def test_prior_feedback_uses_corrected_intervals_and_not_the_holdout(run):
    trial = dict(
        id="E1",
        plan=dict(
            title="test",
            claim="claim",
            adaptation="a",
            unit_id="U1",
            method_id="M1",
            control="strong",
            margin=0.005,
            site="branch",
            mode="gradient",
        ),
        audit=dict(
            summary="unresolved",
            direction=None,
            validity="U",
            n=182,
            comparisons=[
                dict(against="baseline", low=0.08, high=0.11),
                dict(against="control", low=-0.01, high=0.02, raw_low=0.006),
                dict(against="reference", low=0.57, high=0.62),
            ],
        ),
        analysis="",
    )
    run["lab"].update(
        trials=[trial],
        target={"id": "T1", "audit": {"summary": "do not read"}},
        training={
            "E1": {"curves": {"candidate": [2, 1.1, 1.0], "control": [2, 1.35, 3.0], "baseline": [2, 1.5]}}
        },
    )
    (record,) = s.history(run)
    assert "do not read" not in json.dumps(record)
    feedback = record["evidence"]
    assert feedback["common_epochs"] == 1
    assert feedback["max_training_loss_gap"]["control"] == pytest.approx(0.25)
    assert feedback["max_training_loss_gap"]["control_vs_baseline"] == pytest.approx(0.15)
    assert "not yet distinguished" in feedback["focus"]
    c = feedback["unresolved"]["control"]
    assert c["shortfall"] == pytest.approx(0.015) and not c["below_margin"]
    trial["audit"]["comparisons"][0].update(low=-0.00125, high=0.001669)
    assert s.history(run)[0]["evidence"]["unresolved"]["baseline"]["below_margin"]
    trial["audit"]["validity"] = "X"
    assert "unresolved" not in s.history(run)[0]["evidence"]
    trial["audit"].update(validity="U", comparisons=[])
    assert "No score" in s.history(run)[0]["evidence"]["focus"]


def test_rank_interleaves_competing_queries():
    hits = {"a": ["A", "B", "C"], "b": ["D", "A", "E"]}
    kb = SimpleNamespace(search=lambda q, *_: [dict(id=k) for k in hits[q]])
    assert s._retrieval_order(kb, ["a", "b", "b", " "]) == ["A", "D", "B", "C", "E"]


def test_reviewer_keeps_every_generated_line(monkeypatch, run):
    monkeypatch.setattr(s.takeover, "_driver", lambda native: "fixed" if native else "other")
    source = "original project binding\nfixed\nintervention\nCONFIG = ...\n"
    assert s._review_code(run, source + "fixed") == source
    assert s._review_code(run, source + "modified") == source + "modified"


BODY = """
class Transform:
    def forward(self,h): return h
def make_component(arm,shape): return Transform()
def prerequisite(h,z,y,x,g0,w0): return h.mean()
def counterexample(h,z,y,x,g0,w0): return h*0,z,y,x,g0,w0
"""


def test_interface_feedback_never_runs_source():
    body = "raise AssertionError('no project code on host')\n" + BODY
    assert not s._component_issue(body, "none")
    assert "fit_inputs" in s._component_issue(body, "fit")
    assert "calibrate" in s._component_issue(body, "probe")
    assert "counterexample" in s._component_issue(body.replace("counterexample", "negative"), "none")
    assert "prerequisite" in s._component_issue(body.replace("x,g0,w0):", "x):"), "none")
    assert "Syntax error" in s._component_issue(body + "def", "none")


def test_independent_author_only_sees_own_repair(monkeypatch, run):
    trial = {
        "plan": dict(
            site="branch", mode="activation", calibration="none", design_review={"finding": "private"}
        ),
        "attempts": [{"code": "private", "error": "private"}],
    }
    agent = s.Scientist(None, "test", None)
    trace = []

    def call(run, messages, **kwargs):
        trace.append([m.content for m in messages])
        return SimpleNamespace(content=BODY if len(trace) == 2 else BODY.replace("w0):", ""))

    monkeypatch.setattr(agent, "call", call)
    monkeypatch.setattr(s.takeover, "assemble", lambda r, p, source: source)
    assert agent.independent(run, trial).strip() == BODY.strip()
    assert len(trace) == 2 and "private" not in json.dumps(trace)
    assert s.takeover.NATIVE_CONTRACT in trace[0][0]
    assert json.loads(trace[0][1])["site_contract"]["h_probe"] == [64, 16, 32]
    assert "Syntax error" in trace[1][-1]
