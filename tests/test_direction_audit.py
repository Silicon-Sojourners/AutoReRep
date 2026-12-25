import numpy as np
import pytest

from autorerep.openlab import direction, operator_rivals, proxy_audit


def test_matched_operators_detect_identity_and_rescaled_order():
    r = operator_rivals.inspect_readings(
        [[[0, 2, 1], [0, 1, 2], [0, 1, 2], [7, 8, 9]]]
    )[0]
    assert r["current"]["reversed"] == 1
    assert r["arms"][0]["equivalent_scores"]
    assert not r["arms"][1]["equivalent_scores"]
    assert all(x["same_order"] for x in r["arms"])
    assert not operator_rivals.inspect_readings(
        [[[0, 1, 2], [0, 1, 2], [2, 1, 0], "broken"]]
    )[0]["arms"][0]["same_order"]


def test_mean_completion_can_make_bad_ranking_look_exact():
    x = np.array([[v, 2 * v, 1 - v] for v in range(6)], float)
    gap = proxy_audit.completion_gap(x, x, [0])
    assert gap["mean_fill_mse"] > 0.9 and gap["linear_fill_mse"] < 1e-15
    obs = proxy_audit.restriction(
        [None, [0, 2, 1], None, None, 3, [[0, 1, 2], [0, 2, 1], [0, 2, 1]]]
    )
    assert obs["observed"]["reversed"] == 1 and obs["restricted"]["reversed"] == 0
    assert direction.natural_gap({"restriction": obs})["natural"]["reversed"] == 1


def test_forecast_requires_multiple_stable_groups_and_correct_loss_sign():
    readings = [[2.0, 1.0], [3.0, 2.0], [4.0, 3.0]]
    assert direction.estimate(readings, True)["working_gain"] == 1
    assert direction.estimate(readings, False)["working_gain"] == -1
    assert direction.estimate(readings[:2], True)["working_gain"] is None
    assert direction.estimate([[0, 1], [1, 0], [1, 1]], False)["working_gain"] is None
    with pytest.raises(ValueError):
        direction.estimate([[1, 0], [1, np.nan]], False)


def test_macro_f1_pools_before_averaging_and_excludes_no_classes():
    y = np.repeat(np.arange(4), [12, 8, 8, 7])
    a = np.eye(4)[np.zeros_like(y)]
    b = np.eye(4)[y]
    res = direction.pooled_classification(y, a, b)
    assert res["gain"]["macro_f1"] == pytest.approx(1 - 24 / (35 + 12) / 4)
    assert res["gain"]["accuracy"] == pytest.approx(23 / 35)
    singleton = direction.group_projection(
        {"readout": "accuracy"}, {"left": b, "right": a}, np.arange(35), y, {}
    )
    assert singleton["state"] == "only_singletons" and "aligned_gain" not in singleton
    with pytest.raises(ValueError):
        direction.pooled_classification(y, a, b[:, :2])


def test_host_projection_does_not_transfer_on_reversal():
    a = np.arange(8.0)
    v = {"left": a, "right": a + 1, "alt_left": a, "alt_right": a + 0.7}
    ctx = {
        "transfer": {"status": "agreement_on_fit"},
        "discrimination": {"status": "held_groups"},
    }
    plan = {"second_context": "shift", "readout": "absolute_error"}
    args = (plan, v, np.arange(8) // 2, a, ctx)
    assert direction.group_projection(*args)["aligned_gain"] == pytest.approx(0.7)
    ctx["transfer"]["status"] = "reversal"
    assert "aligned_gain" not in direction.group_projection(*args)


def test_failed_command_discloses_only_retained_parameters(tmp_path):
    from autorerep.openlab.repo_files import retained_state

    (tmp_path / "candidate.py").write_text("LAM=0.2\nAPI_KEY=123\n")
    retained = retained_state(tmp_path, "python run.py && echo LAM=0.18 >candidate.py")
    assert retained["candidate.py"]["retained_numeric_constants"] == {"LAM": 0.2}
    assert "absent" in str(retained["run.py"])


def test_formulas_and_literal_verdicts_are_not_measurements():
    from autorerep.openlab.premise_lab import calibrated_reading

    for record, calls in [({}, []), ({"program": "good = np.array([1])"}, ["f"])]:
        calibrated_reading(
            record, {"trial": [1], "good": [1], "broken": [-1], "calls": calls}
        )
        assert record["status"] == "unmeasured"


def test_nonadditive_scores_do_not_become_pooled_predictions():
    data = np.array([[0.0, 1.0], [0.0, 0.6], [0.0, 0.7]])
    assert (
        direction._summarize_scores(data, "macro-F1", False)["exploratory_gain"] is None
    )
    assert direction._summarize_scores(data, "accuracy", False)["exploratory_gain"] > 0


def test_operator_rivals_get_one_interface_repair_and_no_target(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from autorerep.openlab import premise_lab

    (tmp_path / "reference.py").write_text("a = 1")
    log = {}
    s = {
        "inquiry_log": log,
        "goal": "test",
        "project": {"data_note": "interface"},
        "exploration_only": True,
        "minutes": 3,
        "elapsed": 0,
    }
    calls = []

    def invoke(model, messages, role):
        calls.append(len(messages))
        code = "def score(X,y,groups,K,Q):return Q[:,0]"
        design = {
            "first": "def predict(x):pass" if len(calls) == 1 else code,
            "second": code,
            "assumption": "A",
            "disagreement": "B",
        }
        return SimpleNamespace(tool_calls=[{"args": design}])

    agent = SimpleNamespace(
        s=s,
        root=tmp_path,
        client=SimpleNamespace(bind_tools=lambda *a, **kw: None),
        event=lambda *a: None,
        invoke=invoke,
    )
    row = {
        "id": "X1",
        "path": "candidate.py",
        "restriction": {"observed": {"reversed": 1}},
        "proxy_audit": {"risk": []},
    }
    monkeypatch.setattr(
        premise_lab,
        "sandbox_reading",
        lambda *a: [[[0, 1, 2], [0, 2, 1], [0, 1, 2], [1, 2, 0]]],
    )
    operator_rivals.investigate(agent, row, tmp_path, "pass", [0])
    assert calls == [2, 3] and log["operator_rivals"]["status"] == "measured"
    assert "interface_error" in log["operator_rivals"]
    del log["operator_rivals"]
    s["project"]["holdout_used"] = True
    operator_rivals.investigate(agent, row, tmp_path, "pass", [0])
    assert calls == [2, 3]


def test_score_vector_contrast_uses_only_host_targets_and_rejects_zero_norm():
    from autorerep.openlab.discrimination import _readout

    target = np.eye(2)
    assert _readout(
        "cosine_distance", np.array([[1, 0], [0, -2]]), target
    ).tolist() == [0, 2]
    with pytest.raises(ValueError):
        _readout("cosine_distance", target * 0, target)
    with pytest.raises(ValueError):
        _readout("cosine_distance", target[:, :1], target)


def test_supervised_layout_and_gap_two_arm_design(tmp_path):
    from types import SimpleNamespace

    from autorerep.openlab import discrimination as d

    (tmp_path / "explore").mkdir()
    np.savez(
        tmp_path / "explore/fit.npz",
        X=np.eye(12),
        y=np.arange(12) % 3,
        groups=np.arange(12),
    )
    assert d.layout(tmp_path)["host_supervision"]["return_per_arm"] == [3, 3]
    plan = {
        "question": "Separate the effects?",
        "rival": "H2",
        "left": "First",
        "right": "Second",
        "unit": "score",
        "margin": 0.01,
        "justification": "Scale",
        "primary_prediction": "higher",
        "rival_prediction": "equivalent",
        "second_primary_prediction": "lower",
        "second_rival_prediction": "higher",
        "second_context": "shift",
        "consequence": "Reconsider",
        "program": "def compare(X,y,groups,Q,context): return Q[:,:3],Q[:,3:6]",
        "readout": "accuracy",
    }
    s = {
        "grounding": {"version": 1, "model": {}, "observations": []},
        "hypotheses": [{"id": "H1"}, {"id": "H2"}],
        "files": [],
        "minutes": 3,
        "elapsed": 0,
        "project": {},
        "goal": "test",
        "active_hypothesis": "H1",
        "inquiry_log": {"consulted": {}, "comparisons": []},
    }
    replies = iter(
        [
            ("identify_gap", {"reason": "Absent signal"}),
            ("compare_explanations", {"design": plan}),
        ]
    )

    def invoke(*args, **kwargs):
        name, params = next(replies)
        return SimpleNamespace(tool_calls=[{"name": name, "args": params}])

    agent = SimpleNamespace(
        s=s,
        base=tmp_path,
        client=SimpleNamespace(bind_tools=lambda *a, **kw: None),
        event=lambda *a: None,
        invoke=invoke,
    )
    d.prepare(agent)
    q = s["inquiry_log"]["comparisons"][0]
    assert q["indirect"] == "Absent signal"
    q.update(
        status="measured",
        result={
            "scope": "fit_implication",
            "numerical_match": "H1",
            "transfer": {"status": "agreement_on_fit"},
            "discrimination": {"status": "held_groups"},
        },
    )
    assert direction.direction_audit(s["inquiry_log"])[0]["next"] == "seek_target_link"


def test_nominal_readout_warns_without_inferring_a_metric():
    from autorerep.openlab.discrimination import category_diagnostic

    y = np.arange(3)
    raw = {"left": y, "right": y[::-1]}
    assert category_diagnostic(raw, y)["if_class_ids"][
        "right_accuracy"
    ] == pytest.approx(1 / 3)
    assert category_diagnostic(raw, y.astype(float)) is None
    assert category_diagnostic({**raw, "right": y + 0.1}, y) is None


def test_revisit_requires_an_instrument_fault_and_an_unopened_target(monkeypatch):
    from types import SimpleNamespace

    from autorerep.openlab import discrimination as d

    calls = []
    monkeypatch.setattr(d, "_design", lambda agent, prior: calls.append(prior["id"]))
    state = {
        "status": "running",
        "active_hypothesis": "H1",
        "project": {},
        "minutes": 2,
    }
    agent = SimpleNamespace(s=state)
    q = {
        "id": "Q1",
        "status": "measured",
        "hypothesis": "H1",
        "result": {"observed": "lower"},
    }
    d.revisit_instrument(agent, q)
    assert not calls
    q["result"]["transfer"] = {"status": "identical_contexts"}
    state["project"]["holdout_used"] = True
    d.revisit_instrument(agent, q)
    assert not calls
    state["project"]["holdout_used"] = False
    d.revisit_instrument(agent, q)
    d.revisit_instrument(agent, q)
    d.revisit_instrument(agent, {**q, "id": "Q2", "redesign_of": "Q1"})
    assert calls == ["Q1"]
