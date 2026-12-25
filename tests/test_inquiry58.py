from types import SimpleNamespace

import pytest

from autorerep.local import read_json
from autorerep.openlab import inquiry as q
from autorerep.openlab.native import explain
from autorerep.openlab.report import inquiry_section


@pytest.fixture
def sketch():
    return q.Sketch(
        terms=["z = h - h.mean()", "u = torch.tanh(z)", "v = x.mean()"],
        a_only="h + 0.2*z",
        b_only="h+u",
        candidate="h+0.2*z+u",
        control="h+v",
    )


def probes(a=0.3, b=0.2, c=0.4, d=0.1):
    return {
        "arms": {
            arm: dict(benefit=x, half_benefits=[x, x], first_order_benefit=x, loss=1 - x)
            for arm, x in zip(q.ARMS, (a, b, c, d))
        },
        "rows": 10,
        "baseline_loss": 1.0,
    }


def test_strict_order_must_hold_on_both_halves():
    m = probes()
    assert q.verdict(m, "candidate") == "consistent"
    assert q.verdict(m, "control") == "contradicted"
    m["arms"]["candidate"]["half_benefits"][0] = 0.3
    assert q.verdict(m, "candidate") == "mixed"
    assert q.verdict(probes(-0.1, -0.3, -0.2, -0.25), "a_only") == "contradicted"
    assert q.verdict(probes(c=0.3), "candidate") == "mixed"
    assert q.verdict({}, "candidate") == "unavailable"


def test_transfer_preserves_original_site_and_only_referenced_inputs(sketch):
    q0 = dict(
        equations=sketch.model_dump(),
        measurements=probes(),
        site="stage.0",
        contributions=[dict(unit_id="u", method_id="m")],
        formal_control="a_only",
        action="retain",
    )
    assert "torch.vmap(single)" in q.compile_sketch(sketch)
    out = q.transfer(q0)
    assert out["site"] == "stage.0" and not out["condition_on_input"]
    assert "x.mean()" not in out["math"] and "h + 0.2*z" in out["math"]
    assert q.transfer(dict(q0, formal_control="control"))["condition_on_input"]
    for update in [
        dict(formal_control="redesign"),
        dict(measurements={}),
        dict(action="abandon"),
    ]:
        assert not q.transfer(dict(q0, **update))


def test_formalization_gets_only_fixed_operator_and_no_probe_scores(sketch):
    record = dict(
        equations=sketch.model_dump(),
        measurements=probes(),
        site="block",
        contributions=[dict(unit_id=u, method_id="m") for u in ["u", "v"]],
        diagnosis="局部尺度解释",
        formal_control="a_only",
        action="retain",
        revision="private fit scores",
        history=[{"verdict": "consistent"}],
    )
    run = dict(
        question="q",
        card=dict(n_features=12, task="classification", metrics=["log_loss"]),
        lab=dict(
            takeover=dict(
                layers=[dict(name="block", shape=[10], type="Linear")],
                fit_signals=dict(target="CE"),
                probe_rows=12,
            )
        ),
    )
    actual = q.transfer(record)
    context = q.transfer_context(run, record, actual, "log_loss", 0)
    assert context["margin"] == 0 and context["shape_per_row"] == [10]
    assert context["sources"] == record["contributions"]
    assert "private fit scores" not in str(context) and "benefit" not in str(context)
    note = q.Transfer(
        title="test",
        claim="scale",
        alternative="shift",
        control_rationale="仅 A",
        prerequisite="p",
        probe="h.square().mean() - 2*h.mean().square()",
        operator=">=",
        threshold=0,
        example=[1, -1],
        counterexample=[1],
        counterexample_expected=-1,
        metric="log_loss",
        margin=0,
        reason="r",
        limit="l",
        principle="a",
        source_use="analogy",
    )
    plan = q.narrative(note, actual)
    assert all(plan[k] == v for k, v in actual.items())
    assert plan["control"] == "仅 A" and "log_loss" in plan["prediction"]
    assert "control_rationale" not in plan
    assert note.probe in plan["probe"] and "[1.0]" in plan["counterexample"]


@pytest.mark.parametrize(
    "op,yes,no,estimate,ok",
    [
        (">=", 1.0, -1.0, -1.0, True),
        (">=", 0.0, -1.0, -1.0, True),
        (">=", 1.0, 0.0, 0.0, False),
        (">=", 1.0, -1.0, -2.0, False),
        ("<=", -1.0, 1.0, 1.0, True),
        ("<=", 1.0, 2.0, 2.0, False),
        ("<=", -1.0, 0.0, 0.0, False),
    ],
)
def test_both_sides_use_the_same_expression_on_synthetic_cpu_inputs(
    monkeypatch, op, yes, no, estimate, ok
):
    seen = []

    def fake(body, rows, seed, resources):
        assert not rows and resources["torch"] and not resources["gpu"]
        assert body.count("h.mean()") == 1
        seen.append(seed)
        return {"values": [(0, yes), (1, no), (4, 0.25)]}

    monkeypatch.setattr(q.sandbox, "execute", fake)
    note = SimpleNamespace(
        probe="h.mean()",
        threshold=0.0,
        operator=op,
        counterexample_expected=estimate,
        example=[yes],
        counterexample=[no],
    )
    run = dict(seed=5, resources={"gpu": True})
    output = q.witnesses(run, [3], note)
    assert ("issue" not in output) == ok
    if not ok:
        assert output["synthetic_values"][-1] == ([0, 0, 0, 1], 0.25)
    assert output["counterexample_value"] == no and output["example_value"] == yes
    for expr in ["y.mean()", "value=h", "h.__class__", "torch.randn(3).mean()"]:
        note.probe = expr
        assert q.witnesses(run, [3], note)["issue"]
    assert seen == [5]


@pytest.mark.parametrize(
    "term",
    [
        "print(h)",
        "h = 0",
        "t = torch.rand(6)",
        "x = y",
        "value = globals()",
        "a = unknown_h",
        "v = h.argsort()",
        "1+",
    ],
)
def test_reject_unavailable_or_side_effecting_equations(sketch, term):
    sketch.terms.append(term)
    assert q.sketch_issue(sketch)


def signals():
    return dict(
        rows=10,
        loss=1.0,
        gradient_norm=1.0,
        dynamics=dict(steps=3),
        errors=dict(mean=1.0),
        layers=[dict(name="block", scale_derivative=n) for n in (-1.0, 0.0, 1.0)],
    )


def test_real_observation_references_and_gradient_sign():
    facts = q.facts(signals())
    assert "increase scale" in facts[3] and "no direction" in facts[4] and "decrease scale" in facts[5]
    assert "independent" not in str(facts)
    assert "independent test assets" in explain(
        TypeError("missing 2 required positional arguments: 'test_x' and 'test_y'"), ""
    )
    assert "secret" not in explain(
        TypeError("missing 2 required positional arguments: 'secret' and 'k'"), "k"
    )


def test_pre_registered_before_fit_replay_and_resume(tmp_path, monkeypatch, sketch):
    root = tmp_path
    run = dict(
        lab={"takeover": {"layers": [dict(name="block", shape=[5])]}, "tools": []},
        round=1,
        question="test",
        card=dict(n_features=9),
    )
    diagnosis = dict(
        diagnosis="低秩线索",
        alternative="尺度",
        falsifier="方向相反",
        evidence=["观测一", "观测二"],
    )
    units = {
        name: dict(title=name, methods=[dict(id="m", evidence="direct")]) for name in ["u", "v"]
    }
    methods = {"m": dict(title="M", definition="method")}
    pairs = [("u", "m"), ("v", "m")]
    state = []

    def respond(r, m, schema, check=None):
        if schema == q.Response:
            return q.Response(
                revision="保留局部机制进行重训",
                action="retain",
                formal_control="control",
            )
        item = q.Proposal(
            site="block",
            role_a="结构变换",
            role_b="幅度变换",
            synthesis="两因素贡献说明",
            control="单因素机制控制",
            prediction="候选效果较优",
            pair_choice=0,
            expected="candidate",
            equations=sketch,
        )
        assert check(item) is None
        return item

    def measure(root, run, fit, site, code):
        rec = read_json(root / "private/E1.forecast-1.json")
        assert (
            rec["expected"] == "candidate"
            and rec["probe_code"] == code
            and "measurements" not in rec
        )
        assert fit == {"fit": True}
        state.append(site)
        return probes()

    monkeypatch.setattr(q.takeover, "probe_mechanism", measure)
    monkeypatch.setattr(q, "preflight", lambda *args: None)
    agent = SimpleNamespace(context=lambda *a: None, respond=respond)

    def invoke():
        return q.explore(
            agent,
            run,
            dict(question="test", first_unit=None),
            diagnosis,
            units,
            methods,
            pairs,
            root,
            lambda: dict(fit=True),
        )

    record = invoke()
    assert record["verdict"] == "consistent"
    assert [c["unit_id"] for c in record["contributions"]] == ["u", "v"]
    assert invoke() == record and state == ["block"]
    report = "".join(inquiry_section(dict(inquiry=record, plan={"from_probe": "control"})))
    assert "拟合探查" in report and "匹配对照" in report and "病因假设" in report
