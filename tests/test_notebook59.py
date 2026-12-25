"""Tests for free inquiry. No provider or GPU credentials are read here."""

from types import SimpleNamespace

import numpy as np
import pytest

from autorerep.local import read_json
from autorerep.openlab import inquiry as iq, notebook as nb, report
from autorerep.server import summary


def run_record():
    trace = dict(
        loss=1.0,
        gradient_norm=0.1,
        rows=12,
        errors={"mean": 1.0},
        dynamics={"steps": 6},
        target="project",
        layers=[dict(name="mix", scale_derivative=-0.1)],
    )
    bridge = dict(
        fit_signals=trace,
        optimizer="Adam",
        lr=0.1,
        model="Mixer",
        probe_rows=12,
        layers=[dict(name="mix", shape=[2], type="Linear")],
    )
    return dict(
        id="new",
        card=dict(metrics=["mse"], task="regression", n_features=2),
        interactions=[],
        round=1,
        goal="intervention",
        torch_project={},
        question="minimize mse",
        lab=dict(trials=[], takeover=bridge, tools=[]),
    )


def test_scoped_diagnostic_memory_ignores_targets_and_blind_groups(tmp_path):
    folder = tmp_path / "runs" / "old"
    old = dict(run_record(), id="old", cohort="pilot")
    t = dict(
        id="E1",
        plan=dict(method_id="M", site="mix", title="A"),
        audit=dict(validity="U", summary="measured"),
        analysis="hypothesis",
    )
    nb.remember(folder, old, t)
    nb.remember(folder, old, dict(t, id="T1", analysis="unseen"))
    nb.remember(folder, old, dict(t, id="E2", **{"from": "E1"}))
    run = run_record()
    assert not nb.recall(folder, old)
    assert not nb.recall(folder, dict(run, cohort="pilot"))
    assert not nb.recall(folder, dict(run, memory_off=True))
    assert not nb.recall(folder, dict(run, card={"task": "classification"}))
    memory = nb.recall(folder, run)
    assert [m["trial"] for m in memory] == ["E1"] and "unseen" not in str(memory)


def test_math_is_in_a_cpu_guest_without_materials(monkeypatch):
    def execute(code, data, seed, resources, timeout):
        assert not data and seed == 4 and not resources["gpu"] and resources["torch"]
        assert timeout == 45 and "sympy" in code
        return dict(answer=np.frombuffer(b'{"x":5}', dtype=np.uint8))

    monkeypatch.setattr(nb.sandbox, "execute", execute)
    run = dict(seed=4, resources=dict(gpu=True, timeout=90))
    assert nb.math_workspace(run, "def calculate(): return dict(x=2+3)") == {"x": 5}
    with pytest.raises(ValueError):
        nb.math_workspace(run, "1+2")


def test_choose_a_controlled_single_arm():
    s = iq.SingleSketch(candidate="h+x", control="h-x")
    assert iq.arms_for(s) == ("candidate", "control")
    assert "b_only" not in iq.compile_sketch(s)
    s = iq.Sketch(
        terms=["p = x*h", "b = h*2"],
        candidate="b+p",
        control="b/2",
        a_only="p",
        b_only="b",
    )
    r = dict(
        formal_control="control",
        candidate_arm="b_only",
        action="retain",
        measurements={"rows": 3},
        workspace_version=1,
        equations=s.model_dump(),
        contributions=[
            dict(unit_id="A", method_id="a"),
            dict(unit_id="B", method_id="b"),
        ],
        site="mix",
    )
    actual = iq.transfer(r)
    assert (
        actual["unit_id"] == "B"
        and not actual["condition_on_input"]
        and "p =" not in actual["math"]
    )
    assert not iq.transfer(dict(r, candidate_arm="control"))
    assert not iq.transfer(dict(r, action="abandon"))


def test_local_caption_is_display_only(tmp_path):
    from types import SimpleNamespace
    from autorerep.server import load_run
    from autorerep.local import save_json

    ws = SimpleNamespace(
        load=lambda _: {"engine": "openlab", "lab": {}}, folder=lambda _: tmp_path
    )
    save_json(
        tmp_path / "presentation.json",
        {"title": "Example", "note": "Caveat", "holdout": True},
    )
    entry = summary(load_run("x", ws))
    assert entry["presentation"] == {"title": "Example", "note": "Caveat"}
    assert entry["holdout"] is None


def test_no_promotion_for_partial_or_reviewed_research():
    r = run_record()
    r["engine_version"] = "5.9"
    assert summary(r)["holdout"] is None
    r["lab"].update(
        review_note="pending",
        target={
            "audit": dict(
                validity="V",
                level="A",
                direction=1,
                n=960,
                metric="mse",
                scores={"candidate": 0.2},
            )
        },
    )
    entry = summary(r)
    assert entry["holdout"]["reviewed"] and entry["holdout"]["n"] == 960
    assert "interactions" not in entry


def test_model_directed_probe_is_checkpointed_and_reusable(tmp_path, monkeypatch):
    r = run_record()
    h = dict(
        claim="possible bottleneck",
        alternative="noise",
        site="mix",
        prediction="lower",
        falsifier="higher",
        evidence=[0, 1],
    )
    choices = iter(
        [
            dict(
                question="signal?",
                site="mix",
                code="def observe(model,x,y,h,z,g): return dict(a=1)",
            ),
            dict(hypotheses=[h, dict(h, claim="other")], queries=["spectral"]),
            dict(tool="probe", hypothesis=1, site="mix", question="test?", sources=[0]),
            dict(
                site="mix",
                roles=["rescale"],
                synthesis="idea",
                control="matched",
                prediction="gain",
                expected="candidate",
                equations=dict(candidate="h*2", control="h*3"),
            ),
            dict(tool="diagnosis", hypothesis=2, question="unresolved"),
        ]
    )

    def respond(run, messages, schema, validate):
        result = schema.model_validate(next(choices))
        assert not validate or not validate(result)
        return result

    def referenced(kb, queries, units, methods, options, anchor):
        options.append(["U", "M"])
        units["U"] = dict(
            title="unit", methods=[dict(id="M", evidence="text")], excerpts=["test"]
        )
        methods["M"] = dict(title="method", definition="def")
        return [[0, "U", "unit", "method"]]

    monkeypatch.setattr(nb, "references", referenced)
    monkeypatch.setattr(nb.takeover, "observe_fit", lambda *args: {"values": {"a": 1}})
    monkeypatch.setattr(iq, "preflight", lambda *args: None)
    path = tmp_path / "private" / "E1.notebook.json"
    calls = []

    def probe(root, run, fit, site, body, arms):
        assert fit == {"fit": 1} and site == "mix" and arms == ("candidate", "control")
        assert read_json(path)["pending"]["predicted_at"]
        calls.append(1)
        return dict(
            rows=12,
            baseline_loss=1.0,
            arms={
                a: dict(
                    loss=1.0 - v, benefit=v, half_benefits=[v, v], first_order_benefit=v
                )
                for a, v in zip(arms, (0.2, 0.1))
            },
        )

    monkeypatch.setattr(nb.takeover, "probe_mechanism", probe)
    agent = SimpleNamespace(respond=respond, kb=None)
    args = (agent, r, tmp_path, lambda: {"fit": 1}, lambda: None)
    assert nb.investigate(*args, lambda: bool(calls)) is None
    p, source = nb.investigate(*args, lambda: False)
    q = p["inquiry"]
    assert p["observation_only"] and q["active_hypothesis"] == "H2"
    assert len(calls) == 1 and q["history"][0]["verdict"] == "consistent"
    assert q["workspace"][0]["phase"] == "initial" and "U" in source["units"]
    assert "未登记干预" in "".join(report.inquiry_section(dict(plan=p, inquiry=q)))


def test_only_explicit_valid_measurements_constrain_design():
    fields = nb.requested_constraints(
        "site=readout, mode=activation, condition_on_input=true, signal_test=positive_alignment",
        ["readout"],
        ["positive_alignment"],
    )
    assert fields == dict(
        site="readout",
        mode="activation",
        condition_on_input=True,
        signal_test="positive_alignment",
    )
    assert not nb.requested_constraints(
        "site=hidden signal_test=predict_test_score", ["mix"], []
    )
    assert not nb.requested_constraints(
        "Investigate activation at readout", ["readout"], []
    )


def test_profile_never_includes_inner_validation_or_rows_beyond_prefix():
    fit = dict(X=np.arange(200).reshape(100, 2), y=np.arange(200).reshape(100, 2))
    bridge = run_record()["lab"]["takeover"]
    first = nb.signal_profile(bridge, lambda: fit)
    assert first["rows"] == 12 and first["centered_cross_moment"] == 0.25
    fit["y"][:15] *= -7
    fit["X"][27:] *= 12
    assert nb.signal_profile(bridge, lambda: fit) == first
    fit["y"][17] *= -1
    assert nb.signal_profile(bridge, lambda: fit) != first
    assert nb.signal_profile(dict(bridge, reconstruct_input=True), lambda: fit) == {}


@pytest.mark.parametrize(
    "key",
    [
        "informative_detail",
        "positive_alignment",
        "excess_common_noise",
        "adjacent_coherence",
    ],
)
def test_analytic_witness_in_synthetic_guest(key):
    from autorerep.openlab.project import Resources

    if not nb.sandbox.status(dict(torch=True))["available"]:
        pytest.skip("CPU tensor guest unavailable")
    run = run_record()
    run.update(seed=1, resources=Resources().model_dump())
    run["card"].update(n_features=32, task="restoration")
    test = nb.analytic_witness(key, 32)
    c = nb.Construction(**test)
    c.code = "import torch, math\n" + c.code
    result = nb.check_construction(
        run, dict(test, site="mix", mode="activation", calibration="none"), c
    )
    assert "issue" not in result
    assert result["values"] == pytest.approx([test["counterexample_expected"]] * 2)
    assert all(v < test["threshold"] for v in result["values"])


def test_explicit_paired_estimator_keeps_requested_weight_in_both_arms():
    text = "site=mix mode=activation condition_on_input=true signal_test=positive_alignment paired_blend=0.35"
    fields = nb.requested_constraints(text, ["mix"], ["positive_alignment"])
    assert fields["paired_blend"] == 0.35
    assert "paired_blend" not in nb.requested_constraints(
        text.replace(".35", ".0"), ["mix"], ["positive_alignment"]
    )
    assert "paired_blend" not in nb.requested_constraints(
        "paired_blend=0.35", ["mix"], []
    )
    trial = dict(
        plan=fields,
        inquiry=dict(
            construction_attempts=[nb.analytic_witness("positive_alignment", 2)]
        ),
    )
    agent = SimpleNamespace(
        context=lambda *args: [],
        program=lambda *args, **kwargs: "def correct(x):\n    return 2*x",
    )
    body = nb.paired_body(agent, run_record(), trial, {})
    assert "return (1-0.35)*h + 0.35*mapped" in body
    assert "if self.candidate else signal" in body
    assert "return 2*x" in body
    trial["inquiry"]["construction_attempts"][0]["issue"] = "bad witness"
    with pytest.raises(ValueError):
        nb.paired_body(agent, run_record(), trial, {})
