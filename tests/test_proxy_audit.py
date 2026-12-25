"""Development audit with caller-independent controls. No benchmark-specific fixtures."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from autorerep.openlab import discrimination as pair
from autorerep.openlab import premise_lab, proxy_audit, research_kernel


def test_trial_is_not_an_interpretable_failure_when_controls_fail():
    rec = {"relation": "equal", "tolerance": 0.001}
    raw = {"trial": [[0.9], [1]], "good": [[0.95], [1]], "broken": [[0], [1]]}
    premise_lab.calibrated_reading(rec, raw)
    assert rec["violations"] == 1 and rec["status"] == "unmeasured"
    assert rec["calibration"]["good_violations"] == 1
    rec = {"relation": "at_most", "tolerance": 0.001}
    raw.update(good=[[1], [1]], broken=[[0.25], [1]])
    premise_lab.calibrated_reading(rec, raw)
    assert rec["calibration"]["state"] == "invalid_instrument"
    assert not rec["calibration"]["broken_violations"]


def test_same_witness_requires_passing_controls_and_domain_review():
    rec = {"relation": "custom"}
    probe = {"trial": [0, -1e-5], "good": [0.01, 0], "broken": [-1e-5, 0]}
    premise_lab.calibrated_reading(rec, probe)
    assert rec["status"] == "counterexample"
    assert rec["calibration"]["state"] == "controls_passed"
    del probe["good"]
    premise_lab.calibrated_reading(rec, probe)
    assert rec["status"] == "uncalibrated_witness"
    assert rec["calibration"]["state"] == "uncalibrated"
    with pytest.raises(ValueError):
        premise_lab.calibrated_reading(rec, dict(probe, good=[np.nan]))


def fixture(root):
    d = root / "explore"
    d.mkdir()
    rng = np.random.default_rng(39)
    x = rng.normal(size=(54, 12)) * np.linspace(1, 30, 12)
    np.savez(d / "fit.npz", X=x, y=np.zeros(len(x)), groups=np.repeat(np.arange(6), 9))
    np.savez(d / "validation.npz", X=x[::-1] + 0.01)
    return d


def test_one_class_condition_and_missing_or_ineligible_roles(tmp_path):
    data = fixture(tmp_path)
    f = "def predict(X,y,g,q): return q.sum(1)"
    assert proxy_audit.applies(data, "auroc", f)
    assert not proxy_audit.applies(data, "accuracy", f)
    assert not proxy_audit.applies(data, "auroc", "not python?")
    assert not proxy_audit.applies(data, "auroc", "def train(): pass")
    np.savez(data / "fit.npz", X=np.eye(8), y=np.arange(8) % 2)
    assert not proxy_audit.applies(data, "auroc", f)
    assert "target" not in proxy_audit.program("op.py")
    assert "validation.npz" in proxy_audit.program("op.py")


def test_response_can_look_perfect_while_blind_on_three_strata(tmp_path):
    data = fixture(tmp_path)
    y = np.arange(54, dtype=float)
    report = proxy_audit.summarize(data, [[y, y + 1, y, y, y, y + 2], y])
    assert report["global_response"] == 1
    assert report["blind_strata"] == [0, 1, 2]
    assert report["stratum_response"] == [0.5, 0.5, 0.5, 1.0]
    assert report["risk"] == ["blind_strata"]
    report = proxy_audit.summarize(
        data, [[y, y - 1, y + 1, y + 1, y + 1, y + 2], y + 1]
    )
    assert set(report["risk"]) == {"direction_reversal", "batch_dependence"}
    with pytest.raises(ValueError):
        proxy_audit.summarize(data, [[y, y + 1, y, y, y, y + 2], y[:-1]])
    with pytest.raises(ValueError):
        proxy_audit.summarize(data, [[y, y + 1, y, y, y, y * np.nan], y])


def test_proxy_program_exercises_real_function_and_no_target(
    tmp_path, monkeypatch, capsys
):
    folder = fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "op.py").write_text("def predict(X,y,groups,Q): return Q[:,-1]**2")
    script = proxy_audit.program("op.py").replace("/data/", folder.as_posix() + "/")
    exec(compile(script, "test_script", "exec"), {})  # noqa: S102 - local fixture only
    raw = json.loads(capsys.readouterr().out)
    report = proxy_audit.summarize(folder, raw)
    assert report["n"] == 54 and report["blind_strata"] == [0, 1, 2]


def test_second_measurement_cannot_overrule_a_context_reversal(tmp_path):
    fixture(tmp_path)
    assert pair.layout(tmp_path)["distinct_groups"] == 6
    assert pair.layout(tmp_path)["X"] == [[54, 12], "float64"]
    out = tmp_path / "private"
    out.mkdir()
    plan = {
        "id": "Q1",
        "readout": "absolute_error",
        "margin": 0.01,
        "hypothesis": "H1",
        "rival": "H2",
        "primary_prediction": "lower",
        "rival_prediction": "higher",
        "second_context": "Independent nuisance",
    }
    a = np.arange(54) / 54

    def read(l, r):
        np.savez(
            out / "Q1.npz",
            row=np.arange(54),
            left=a,
            right=a + 2,
            alt_left=l,
            alt_right=r,
        )
        return pair.read_comparison(tmp_path, plan)

    row = read(a + 2, a)
    assert row["numerical_match"] == "H1"
    assert row["groups_lower"] == 6 and row["groups_higher"] == 0
    assert row["consistent_with"] is None
    assert (
        row["transfer"]["status"] == "reversal"
        and row["transfer"]["numerical_match"] == "H2"
    )
    row = read(a, a + 2)
    assert (
        row["transfer"]["status"] == "identical_contexts"
        and row["consistent_with"] is None
    )
    row = read(a + 1, a + 2)
    assert (
        row["transfer"]["status"] == "agreement_on_fit"
        and row["consistent_with"] == "H1"
    )
    with pytest.raises(ValueError):
        read(a[:-1], a[:-1])


def test_repair_layout_uses_the_same_rows_and_measurements_as_the_host():
    full = pair.repair_layout({})
    assert full["row"] == "np.arange(len(X))" and "alt_left" not in full["save"]
    held = pair.repair_layout({"group_folds": 3, "second_context": "group swap"})
    assert "% 3 == 0" in held["row"]
    assert "alt_left=alt_left, alt_right=alt_right" in held["save"]
    assert held["fit"] == "complementary groups only"


def test_instrument_repair_does_not_move_the_goalposts(tmp_path):
    fixture(tmp_path)
    state = {
        "active_hypothesis": "H1",
        "grounding": {"version": 3},
        "hypotheses": [{"id": "H1"}, {"id": "H2"}],
        "inquiry_log": {"comparisons": []},
    }
    failure = pair.register(
        state,
        pair.Contrast(
            question="Does the mechanism transfer?",
            rival="H2",
            left="genuine",
            right="nuisance",
            unit="loss",
            margin=0.01,
            justification="sensor precision",
            primary_prediction="lower",
            rival_prediction="higher",
            consequence="reject transfer",
            program="raise KeyError('x')",
            second_context="group swap",
        ),
    )
    failure.update(status="error", error="KeyError")
    script = "print('instrument corrected')"
    patch = SimpleNamespace(
        tool_calls=[
            {
                "name": "fix_program",
                "args": {
                    "program": script,
                    "correction": "Use axes from the mounted arrays.",
                },
            }
        ]
    )
    agent = SimpleNamespace(
        s=state,
        base=tmp_path,
        event=lambda *a: None,
        invoke=lambda *a, **k: patch,
        client=SimpleNamespace(bind_tools=lambda *a, **k: None),
    )
    pair.repair(agent, failure)
    original, new = state["inquiry_log"]["comparisons"]
    assert original["status"] == "error" and original["repair"] == "Q2"
    assert new["repair_of"] == "Q1" and new["program"] == script
    assert all(
        new[k] == original[k] for k in pair.Contrast.model_fields if k != "program"
    )


def test_proxy_gap_closure_is_optional_and_does_not_select_a_target():
    s = {
        "project": {},
        "exploration_only": True,
        "minutes": 3,
        "elapsed": 20,
        "hypotheses": [{"id": "H1"}],
    }
    research_kernel.start(s)
    s["inquiry_log"]["stress_tests"] = [
        {"status": "no_violation_observed", "proxy_audit": {"risk": ["blind_strata"]}}
    ]
    note = research_kernel.check_completion(s)
    assert any("blind_strata" in x for x in note["gaps"])
    assert research_kernel.check_completion(s) is None
    assert not s.get("evidence") and not s.get("evaluations")


def test_coverage_mismatch_cannot_give_a_calibrated_reading():
    r = {"relation": "custom"}
    premise_lab.calibrated_reading(
        r, {"trial": [-0.1, 0, 1], "good": [0, 0], "broken": [0, -0.2]}
    )
    assert r["calibration"]["state"] == "incomplete_controls"
    assert r["status"] == "unmeasured"
    r = {"relation": "custom"}
    premise_lab.calibrated_reading(r, {"trial": [1]})
    assert r["status"] == "uncalibrated_reading"


def test_compare_with_declared_fit_holdout_and_missing_context(tmp_path):
    fixture(tmp_path)
    out = tmp_path / "private"
    out.mkdir()
    plan = {
        "id": "Q1",
        "group_folds": 3,
        "margin": 0.03,
        "readout": "absolute_error",
        "hypothesis": "H1",
        "rival": "H2",
        "primary_prediction": "lower",
        "rival_prediction": "higher",
    }
    r = np.flatnonzero(np.repeat(np.arange(6), 9) % 3 == 0)
    np.savez(out / "Q1.npz", row=r, left=r * 0.01, right=1 + r * 0.01)
    result = pair.read_comparison(tmp_path, plan)
    assert result["eligible"] == 54 and result["evaluated"] == 18
    plan["second_context"] = "second intervention"
    with pytest.raises(ValueError, match="alt_left"):
        pair.read_comparison(tmp_path, plan)
    assert plan["partial"]["rows"] == 18
    np.savez(out / "Q1.npz", row=np.arange(54), left=np.zeros(54), right=np.ones(54))
    with pytest.raises(ValueError, match="hold|held-out"):
        pair.read_comparison(tmp_path, plan)


def test_shared_measurement_arms_use_the_same_reduction(tmp_path, monkeypatch, capsys):
    def read(agent, record, folder, program):
        exec(compile(program, "local_test.py", "exec"), {})  # noqa: S102 - local fixture
        return json.loads(capsys.readouterr().out)

    monkeypatch.setattr(premise_lab, "sandbox_reading", read)
    r = {
        "relation": "equal",
        "tolerance": 0.01,
        "program": "def subject(x):return -x\ndef faulty(x):return x+1\ndef lawful(x):return x\ndef measure(fn):return [fn(0),fn(2)],[0,2]",
    }
    premise_lab.execute(None, r, tmp_path)
    assert r["calibration"]["state"] == "controls_passed"
    assert r["violations"] == 1 and r["calibration"]["broken_violations"] == 2
    assert r["status"] == "counterexample"


def test_invalid_diagnostic_cannot_rescue_a_padded_contrast(tmp_path):
    fixture(tmp_path)
    out = tmp_path / "private"
    out.mkdir()
    plan = {
        "id": "Q1",
        "margin": 0.03,
        "readout": "custom",
        "hypothesis": "H1",
        "rival": "H2",
        "primary_prediction": "lower",
        "rival_prediction": "higher",
    }
    r = np.arange(54)
    np.savez(out / "Q1.npz", row=r, left=r % 3, right=2 * (r % 3))
    result = pair.read_comparison(tmp_path, plan)
    assert result["joint_zeros"] == 18 and result["rows"] == 54
    assert result["numerical_match"] is None
    assert result["difference"] == pytest.approx(-1.0)


def test_natural_rank_reference_does_not_treat_displaced_zeros_as_truth(tmp_path):
    rows = []
    for name, cost, readings in [
        ("X1", 6, [1, 2, 3, 4]),
        ("X2", 3, [1, 2, 3, 4]),
        ("X3", 3, [3, 2, 1, 3]),
    ]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "proxy_vectors.json").write_text(json.dumps([[], readings]))
        rows.append(
            {
                "id": name,
                "path": "model.py",
                "proxy_audit": {"responsive": cost, "available": 6},
            }
        )
    out = proxy_audit.compare_revisions(tmp_path, rows, rows[-1])
    assert out["anchor"] == "X1" and out["comparator"] == "X2"
    assert out["current"]["reversed"] == 3
    assert out["current"]["ties_created"] == 1
    assert out["same_responsive_count"]["spearman"] == 1
    assert proxy_audit.compare_revisions(tmp_path, rows[1:], rows[-1]) is None
    with pytest.raises(ValueError):
        proxy_audit.rank_fidelity([1, 2], [3])
