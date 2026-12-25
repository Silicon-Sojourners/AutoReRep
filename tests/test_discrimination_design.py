"""Mechanism discrimination on controlled, development-only toy measurements."""

import runpy
from types import SimpleNamespace

import numpy as np
import pytest

from autorerep.openlab import discrimination as pair
from autorerep.openlab.direction import direction_audit


@pytest.fixture
def study(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    (tmp_path / "private").mkdir()
    (tmp_path / "explore").mkdir()
    x = np.arange(30)
    np.savez(
        tmp_path / "explore/fit.npz",
        X=x[:, None],
        y=x + 17,
        groups=x // 3,
    )
    state = {
        "active_hypothesis": "H1",
        "grounding": {"version": 2},
        "hypotheses": [{"id": "H1"}, {"id": "H2"}],
        "inquiry_log": {"comparisons": []},
    }
    return SimpleNamespace(
        s=state,
        base=tmp_path,
        root=root,
        save=lambda: None,
        event=lambda *_args: None,
        resources=dict,
    )


PROGRAM = """import numpy as np
def compare(X,y,groups,Q,context):
    assert X.shape == (24,1) and Q.shape == (6,1)
    assert not np.isin(groups, Q[:,0]//3).any()
    assert np.all(y == X[:,0]+17)
    assert not np.isin(Q[:,0]+17, y).any()
    X[:] = 0
    r = Q[:,0]+17
    return r,r+1+context
"""


def register(study, program=PROGRAM, **extra):
    design = {
        "question": "Is the shift additive?",
        "rival": "H2",
        "left": "correct for instrument gain",
        "right": "correct for environmental noise",
        "unit": "absolute error",
        "margin": 0.1,
        "readout": "absolute_error",
        "justification": "instrument resolution",
        "primary_prediction": "lower",
        "rival_prediction": "higher",
        "consequence": "Change the intervention site.",
        "second_context": "different sensor",
        "group_folds": 5,
        "program": program,
    }
    return pair.register(study.s, pair.Contrast(**{**design, **extra}))


def execute_local(monkeypatch):
    """Substitute only the container launch for controlled test programs."""

    def local(root, _cmd, _resources, readonly, prediction_file):
        fit = readonly["data"] / "fit.npz"
        assert [p.name for p in fit.parent.iterdir()] == ["fit.npz"]
        script = root / "fit_contrast.py"
        code = script.read_text(encoding="utf8")
        code = code.replace("/data/fit.npz", fit.as_posix())
        code = code.replace("predictions.npz", prediction_file.as_posix())
        script.write_text(code, encoding="utf8")
        runpy.run_path(str(script))
        return {"returncode": 0, "device": "cpu"}

    monkeypatch.setattr(pair.repoexec, "run", local)


def test_both_contexts_share_an_honest_query_and_consistent_arm_identity(
    study, monkeypatch
):
    execute_local(monkeypatch)
    q = register(study)
    assert q["interface"] == "paired_function"
    assert pair.repair_layout(q)["contexts"] == [0, 1]
    assert pair.layout(study.base)["available_split"] == {
        "group_folds": 5,
        "training_rows": 24,
        "query_rows": 6,
        "query_groups": 2,
    }
    pair.measure(study, q)
    assert q["status"] == "measured", q.get("error")
    with np.load(study.base / "private/Q1.npz", allow_pickle=False) as z:
        assert z.files == ["row", "left", "right", "alt_left", "alt_right"]
        assert z["row"].tolist() == [0, 1, 2, 15, 16, 17]
    result = q["result"]
    assert result["evaluated"] == result["different_rows"] == 6
    assert result["eligible"] == 30 and result["groups"] == 2
    assert result["difference"] == -1 and result["transfer"]["difference"] == -2
    assert result["consistent_with"] == "H1"
    assert result["discrimination"]["status"] == "held_groups"
    assert pair.read_comparison(study.base, q) == result


@pytest.mark.parametrize(
    ("arms", "second_context", "reason"),
    [
        ("return (r,r+1) if context == 0 else (r+1,r)", "sensor drift", "conditional"),
        ("return r,r+1", "sensor drift", "conditional"),
        ("return r+1,r-1", "sensor drift", "inactive"),
        ("return r,r+0.05", "", "neither"),
    ],
)
def test_mismatched_or_vacuous_readings_do_not_choose_an_explanation(
    study, monkeypatch, arms, second_context, reason
):
    execute_local(monkeypatch)
    q = register(
        study,
        PROGRAM.replace("return r,r+1+context", arms),
        second_context=second_context,
    )
    pair.measure(study, q)
    assert q["result"]["discrimination"]["status"] == reason
    assert q["result"]["consistent_with"] is None


def test_private_group_ids_never_enter_the_function_mount(study):
    np.savez(study.base / "explore/fit.npz", X=np.arange(30), y=np.arange(30))
    np.save(study.base / "private/fit_groups.npy", np.arange(30) // 3)
    mount = study.base / "mount.npz"
    pair._paired_input(study.base, mount, register(study))
    with np.load(mount, allow_pickle=False) as z:
        assert set(z.files) == {"row", "X", "y", "Q"}
        assert not np.isin(z["y"], z["Q"]).any()
    with pytest.raises(ValueError, match="at least two"):
        pair._paired_input(study.base, mount, {"group_folds": 11})


def test_paired_contexts_do_not_confer_target_evidence_on_an_unlabeled_proxy(
    study, monkeypatch
):
    execute_local(monkeypatch)
    x = np.arange(30)
    np.savez(
        study.base / "explore/fit.npz",
        X=x[:, None],
        y=np.empty((30, 0)),
        groups=x // 3,
        columns=["time"],
    )
    info = pair.layout(study.base)
    assert info["column_names"] == ["time"] and "No labels" in info["target"]
    q = register(
        study,
        """def compare(X,y,groups,Q,context):
    assert y.shape == (24,0)
    return Q[:,0], Q[:,0]+1+context
""",
        readout="custom",
    )
    pair.measure(study, q)
    result = q["result"]
    assert result["numerical_match"] == "H1"
    assert result["consistent_with"] is None
    assert result["discrimination"]["status"] == "proxy_only"


def test_nonfinite_output_never_enters_a_directional_claim(study, monkeypatch):
    execute_local(monkeypatch)
    q = register(study, PROGRAM.replace("return r,r+1+context", "return r,r*np.nan"))
    pair.measure(study, q)
    assert q["status"] == "error"
    assert "right must be finite" in q["error"]
    assert "result" not in q


def test_old_standalone_script_does_not_get_wrapped(study):
    q = register(study, "print('standalone probe')")
    assert "interface" not in q and "np.savez" in pair.repair_layout(q)["save"]


def test_adding_a_class_cannot_simulate_environment_change(study):
    q = register(study, readout="accuracy", group_folds=None)
    np.savez(
        study.base / "private/Q1.npz",
        row=np.arange(30),
        left=np.ones((30, 50)),
        right=np.zeros((30, 50)),
        alt_left=np.ones((30, 51)),
        alt_right=np.zeros((30, 51)),
    )
    with pytest.raises(ValueError, match="class vocabulary"):
        pair.read_comparison(study.base, q)


@pytest.mark.parametrize(
    "bad",
    [
        {"second_primary_prediction": "lower"},
        {
            "second_context": "",
            "second_primary_prediction": "higher",
            "second_rival_prediction": "lower",
        },
        {
            "rival_prediction": "lower",
            "second_primary_prediction": "higher",
            "second_rival_prediction": "higher",
        },
    ],
)
def test_alternate_predictions_are_complete_and_distinct(study, bad):
    with pytest.raises(ValueError):
        register(study, **bad)
    assert not study.s["inquiry_log"]["comparisons"]


def test_predicted_sign_change_distinguishes_a_mechanism_without_predicting_gain(
    study, monkeypatch
):
    execute_local(monkeypatch)
    # A stable mechanism would lower error even after the environmental shift.
    # A fragile mechanism would overshoot; both predict the same first direction.
    q = register(
        study,
        PROGRAM.replace("return r,r+1+context", "return r+3*context,r+1"),
        rival_prediction="lower",
        second_primary_prediction="higher",
        second_rival_prediction="lower",
    )
    pair.measure(study, q)
    result = q["result"]
    sig = result["fingerprint"]
    assert sig["separating_contexts"] == [2]
    assert sig["predictions"]["H1"] == sig["observed"] == ["lower", "higher"]
    assert sig["status"] == "matched" and sig["numerical_lead"] == "H1"
    assert result["transfer"]["status"] == "reversal"
    assert result["consistent_with"] is None
    assert result["discrimination"]["status"] == "mechanism_only"
    assert "aligned_gain" not in result["development_projection"]
    assert (
        direction_audit(study.s["inquiry_log"])[0]["next"] == "test_mechanism_not_gain"
    )


def test_second_context_can_distinguish_the_rival(study, monkeypatch):
    execute_local(monkeypatch)
    q = register(
        study,
        rival_prediction="lower",
        second_primary_prediction="higher",
        second_rival_prediction="lower",
    )
    pair.measure(study, q)
    result = q["result"]
    assert result["fingerprint"]["numerical_lead"] == "H2"
    assert result["transfer"]["status"] == "agreement_on_fit"
    assert result["consistent_with"] == "H2"
    assert result["discrimination"]["status"] == "held_groups"


def test_stationary_effect_can_falsify_both_predeclared_patterns(study, monkeypatch):
    execute_local(monkeypatch)
    q = register(
        study, second_primary_prediction="higher", second_rival_prediction="higher"
    )
    pair.measure(study, q)
    result = q["result"]
    assert result["fingerprint"]["status"] == "neither"
    assert result["transfer"]["status"] == "neither_predicted"
    assert result["numerical_match"] is None
    assert result["consistent_with"] is None
    assert "aligned_gain" not in result["development_projection"]


@pytest.mark.parametrize("alternate", ["(r,r+1)", "(r+1,r)", "(r-1,r+1)"])
def test_relabeling_an_arm_or_missing_a_readout_cannot_decide(
    study, monkeypatch, alternate
):
    execute_local(monkeypatch)
    q = register(
        study,
        PROGRAM.replace(
            "return r,r+1+context", "return (r,r+1) if context==0 else " + alternate
        ),
        second_primary_prediction="higher",
        second_rival_prediction="lower",
    )
    pair.measure(study, q)
    result = q["result"]
    assert result["fingerprint"]["status"] == "unresolved"
    assert result["fingerprint"]["numerical_lead"] is None
    assert result["consistent_with"] is None
    assert "aligned_gain" not in result["development_projection"]
