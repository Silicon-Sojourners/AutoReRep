"""Counterexamples are rehearsed on synthetic tensors only, before registration."""

import ast
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from autorerep.advisor import ModelUnavailable
from autorerep.openlab import notebook as nb
from autorerep.openlab import sandbox, scientist, takeover
from autorerep.openlab.project import Resources


@pytest.fixture
def run():
    # A GPU research task must still rehearse its construction in a CPU container.
    return {
        "engine_version": "5.9",
        "seed": 173,
        "round": 1,
        "interactions": [],
        "resources": Resources(gpu=True).model_dump(),
        "torch_project": {"modules": []},
        "card": {
            "task": "classification",
            "trainable": True,
            "n_features": 12,
            "n_classes": 3,
            "reference": "PRIVATE_REFERENCE",
        },
        "lab": {
            "takeover": {
                "model": "Net",
                "native": True,
                "source": "PRIVATE_ORIGINAL_PROGRAM",
                "probe_rows": 7,
                "fit_signals": {"loss": 987654.321},
                "layers": [
                    {
                        "name": "layer",
                        "type": "Linear",
                        "shape": [2, 4],
                        "weights": {"weight": [4, 5]},
                    }
                ],
            }
        },
    }


@pytest.fixture
def plan():
    return {
        "site": "layer",
        "mode": "activation",
        "calibration": "none",
        "probe": "mean of all h",
        "threshold": 0.0,
        "operator": ">=",
        "margin": 0.05,
        "counterexample": "initial proposal",
        "counterexample_expected": -1.0,
    }


def construction(
    measure="h.mean()", negative="torch.full_like(h,-2.),z,y,x,g0,w0", expected=-2.0
):
    return nb.Construction(
        code=f"""def prerequisite(h,z,y,x,g0,w0):
    return {measure}
def counterexample(h,z,y,x,g0,w0):
    return {negative}
""",
        counterexample="same-size synthetic replacement",
        counterexample_expected=expected,
    )


def test_invalid_program_remains_available_for_repair():
    assert (
        nb.reuse_construction("def incomplete(", [construction().model_dump()])
        == "def incomplete("
    )


def test_paired_operator_rehearsal_detects_replaced_raw_control(run, cpu_guest):
    plan = {"paired_blend": 0.5}
    trial = {
        "plan": plan,
        "inquiry": {
            "construction_attempts": [nb.analytic_witness("positive_alignment", 12)]
        },
    }
    agent = SimpleNamespace(
        context=lambda *args: [],
        program=lambda *args, **kwargs: (
            "def correct(x):\n    assert x.ndim == 2\n    return 2*x"
        ),
    )
    body = nb.paired_body(agent, run, trial, {})
    contract = {"h_probe": [5, 3, 4]}
    nb.check_pair(run, plan, contract, body)
    wrong = body.replace(
        "else signal", "else signal.mean(1, keepdim=True).expand_as(signal)"
    )
    with pytest.raises(ModelUnavailable, match="配对对照"):
        nb.check_pair(run, plan, contract, wrong)
    assert len(cpu_guest) == 2


@pytest.fixture
def cpu_guest(monkeypatch, run):
    if not sandbox.status({"torch": True})["available"]:
        pytest.skip("local CPU PyTorch container required")
    execute = sandbox.execute
    calls = []

    def only_synthetic(code, arrays, seed, *, resources, **kwargs):
        assert arrays == {} and seed == run["seed"]
        assert (
            resources["location"] == "local"
            and resources["torch"]
            and not resources["gpu"]
        )
        assert "PRIVATE_" not in code and "987654.321" not in code
        calls.append(code)
        return execute(code, arrays, seed, resources=resources, **kwargs)

    monkeypatch.setattr(sandbox, "execute", only_synthetic)
    return calls


@pytest.mark.parametrize(
    "task,mode,output",
    [
        ("classification", "activation", 3),
        ("restoration", "objective", 12),
        ("regression", "gradient", 1),
    ],
)
def test_synthetic_shapes_and_dtypes_match_native_site(
    run, plan, cpu_guest, task, mode, output
):
    run["card"].update(task=task, n_classes=3 if task == "classification" else 0)
    plan["mode"] = mode
    target = (
        "y.shape==(7,) and y.dtype==torch.long"
        if task == "classification"
        else "y.shape==z.shape and y.dtype==torch.float64"
    )
    weights = (
        "g0.shape==w0.shape==(4,5)"
        if mode == "gradient"
        else "g0 is None and w0 is None"
    )
    if mode == "gradient":
        c = construction(
            "(g0*w0).sum(1).mean()",
            "h,z,y,x,torch.ones_like(g0),-torch.ones_like(w0)",
            -5.0,
        )
    elif mode == "objective":
        plan.update(operator="<=")
        c = construction(
            "(x-y).square().mean()",
            "h,z,torch.zeros_like(y),torch.full_like(x,2.),g0,w0",
            4.0,
        )
    else:
        c = construction()
    c.code = c.code.replace(
        "    return ",
        f"""    assert h.shape==(7,2,4) and x.shape==(7,12)
    assert z.shape==(7,{output}) and h.dtype==x.dtype==z.dtype==torch.float64
    assert {target}
    assert {weights}
    return """,
        1,
    )
    outcome = nb.check_construction(run, plan, c)
    assert outcome == {"values": [c.counterexample_expected] * 2}
    assert len(cpu_guest) == 1 and run["resources"]["gpu"] is True


@pytest.mark.parametrize(
    "bad",
    [
        construction(negative="h,z,y,x,g0"),
        construction(negative="h[:,0],z,y,x,g0,w0"),
        construction(negative="h,z,y.double(),x,g0,w0"),
        construction(negative="h,z,y,x,h,w0"),
        construction(negative="h,z,y,x*float('nan'),g0,w0"),
        construction(measure="h.mean(0)"),
        construction(measure="h.sum()*float('nan')"),
        construction(measure="h.mean()>0", expected=0),
    ],
)
def test_invalid_tuple_or_statistic_cannot_be_reused(run, plan, cpu_guest, bad):
    # Make the boolean False a numerical counterexample, so dtype alone distinguishes it.
    plan["threshold"] = 1.0
    result = nb.check_construction(run, plan, bad)
    assert result.get("issue") and "values" not in result
    assert (
        nb.reuse_construction("original", [dict(bad.model_dump(), **result)])
        == "original"
    )


@pytest.mark.parametrize(
    "operator,threshold,expected",
    [
        (">=", -2.0, -2.0),
        ("<=", -2.0, -2.0),
        (">=", 0.0, -1.0),
    ],
)
def test_equality_and_wrong_forecasts_are_not_counterexamples(
    run, plan, cpu_guest, operator, threshold, expected
):
    plan.update(operator=operator, threshold=threshold)
    result = nb.check_construction(run, plan, construction(expected=expected))
    assert result["issue"] and result["values"] == [-2.0, -2.0]


def test_partial_replacement_depends_on_uncontrolled_inputs(run, plan, cpu_guest):
    c = construction(measure="h.mean()+x.mean()")
    result = nb.check_construction(run, plan, c)
    assert result["issue"] and result["values"][0] != result["values"][1]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda code: "raise RuntimeError('never execute')\n" + code,
        lambda code: code.replace("counterexample(", "other("),
        lambda code: code.replace("x,g0,w0):", "x,g0):"),
        lambda code: code.replace("def prerequisite", "@decorator\ndef prerequisite"),
        lambda code: code + "def",
    ],
)
def test_bad_entry_rejected_without_starting_guest(monkeypatch, run, plan, mutate):
    monkeypatch.setattr(
        sandbox, "execute", lambda *a, **k: pytest.fail("unexpected guest")
    )
    c = construction()
    c.code = mutate(c.code)
    assert nb.check_construction(run, plan, c)["issue"]


BODY = """class Transform(torch.nn.Module):
    def forward(self,h): return h*1.25
    def prerequisite(self,h): return h
def make_component(arm,shape): return Transform()
def prerequisite(h,z,y,x,g0,w0): return h.sum()/h.numel()
def counterexample(h,z,y,x,g0,w0): return h*0-2,z,y,x,g0,w0
"""


def test_real_rehearsal_repair_is_not_exposed_to_independent_author(
    run, plan, cpu_guest, monkeypatch
):
    agent = scientist.Scientist(None, "offline", None)
    bad = construction(negative="torch.full_like(h,-37.125),z,y,x,g0,w0", expected=-1)
    good = construction()
    good.code = good.code.replace(
        "    return h.mean()", "    private_stat=h.mean()\n    return private_stat"
    )
    good.counterexample = "replace h by -2"
    proposals = iter([bad, good])
    dialogs = []

    def call(r, messages, **options):
        dialogs.append([m.content for m in messages])
        if options.get("raw"):
            return SimpleNamespace(content=BODY)
        return SimpleNamespace(content=next(proposals).model_dump_json())

    monkeypatch.setattr(agent, "call", call)
    monkeypatch.setattr(takeover, "assemble", lambda run, plan, body: body)
    q = {
        "active_hypothesis": "H1",
        "workspace": [],
        "measurements": {"baseline_loss": 852468.123},
    }
    original = deepcopy(plan)
    nb.rehearse(agent, run, plan, q)
    assert len(cpu_guest) == 2
    assert plan == dict(
        original, counterexample="replace h by -2", counterexample_expected=-2.0
    )
    attempts = q["construction_attempts"]
    assert attempts[0]["issue"] and attempts[0]["values"] == [-37.125] * 2
    assert not attempts[1].get("issue") and attempts[1]["values"] == [-2.0] * 2
    assert q["workspace"][-1]["tool"] == "math"
    assert q["workspace"][-1]["hypothesis"] == "H1"
    assert (
        "-37.125" in dialogs[1][-1]
    )  # feedback only to the author of the construction
    assert "852468.123" not in str(dialogs)
    trial = {"plan": plan, "inquiry": q, "attempts": []}
    source = {"method": {"definition": "PRIVATE_METHOD"}}
    primary = agent.write(run, trial, source)
    assert "private_stat" in primary and "return h*0-2" not in primary
    top = [n.name for n in ast.parse(primary).body if isinstance(n, ast.FunctionDef)]
    assert top == ["make_component", "prerequisite", "counterexample"]
    assert (
        "def prerequisite(self, h)" in primary
    )  # unrelated nested names are preserved
    trial["attempts"].append({"code": primary, "error": "PRIVATE_FAILURE"})
    independent = agent.independent(run, trial)
    assert independent.strip() == BODY.strip()
    unseen = json.dumps(dialogs[-1], ensure_ascii=False)
    for token in (
        "PRIVATE_",
        "private_stat",
        "construction_attempts",
        "-37.125",
        "852468.123",
        "987654.321",
        "workspace",
    ):
        assert token not in unseen
    # The registered mathematical definition and forecast are common to both authors.
    assert json.loads(dialogs[-1][1])["plan"] == plan
    # Repaired code must not be overwritten by the construction from the initial attempt.
    assert agent.write(run, trial, source).strip() == BODY.strip()


def test_failed_or_missing_rehearsal_does_not_overwrite_new_program(
    run, plan, monkeypatch
):
    original = deepcopy(plan)
    trial = {"active_hypothesis": "H1", "workspace": []}
    c = construction()

    def rejected(agent, run, stage, prompt, data, schema, validate):
        assert validate(c)
        raise ModelUnavailable("模型未返回可执行的登记内容，进度已保留。")

    monkeypatch.setattr(nb, "ask", rejected)
    monkeypatch.setattr(
        nb, "check_construction", lambda *args: {"issue": "invalid", "values": [0, 0]}
    )
    nb.rehearse(None, run, plan, trial)
    assert original == plan and trial["workspace"][-1]["error"]
    assert nb.reuse_construction(BODY, trial["construction_attempts"]) == BODY
    assert nb.reuse_construction(BODY, []) == nb.reuse_construction(BODY, None) == BODY

    def unavailable(*args):
        raise ModelUnavailable("offline")

    monkeypatch.setattr(nb, "ask", unavailable)
    with pytest.raises(ModelUnavailable, match="offline"):
        nb.rehearse(None, run, plan, trial)


def test_transfer_synthetic_values_never_reach_independent_context(
    run, plan, monkeypatch
):
    agent = scientist.Scientist(None, "offline", None)
    dialogs = []

    def reply(r, messages, **kw):
        dialogs.append([m.content for m in messages])
        return SimpleNamespace(content=BODY)

    monkeypatch.setattr(agent, "call", reply)
    monkeypatch.setattr(takeover, "assemble", lambda r, p, code: code)
    plan.update(
        from_probe="control",
        math="h*1.25",
        synthetic_check={
            "expression": "PRIVATE_REHEARSAL_FUNCTION",
            "example_value": 814591.552,
        },
        design_review={"finding": "PRIVATE_REVIEW"},
    )
    trial = {
        "plan": plan,
        "attempts": [{"code": "PRIVATE_CODE"}],
        "inquiry": {
            "workspace": [{"result": {"values": [12486.17]}}],
            "history": [
                {"probe_code": "PRIVATE_CODE", "measurements": {"loss": 45168.72}}
            ],
        },
    }
    assert agent.independent(run, trial).strip() == BODY.strip()
    text = str(dialogs)
    for value in ("PRIVATE_", "synthetic_check", "814591.552", "12486.17", "45168.72"):
        assert value not in text
    payload = json.loads(dialogs[0][1])
    assert payload["plan"]["math"] == plan["math"]
    assert plan["synthetic_check"]["example_value"] == 814591.552
