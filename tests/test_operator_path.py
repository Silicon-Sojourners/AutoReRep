"""Operator integration, including a Docker smoke test on explicit invocation."""

import json
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from test_original_benchmark import study  # noqa: F401

from autorerep.local import read_json
from autorerep.openlab import benchmark_score as score
from autorerep.openlab import cycle, repoagent, repoexec
from autorerep.openlab import fit_inquiry as iq

SPEC = {
    "title": "Conditional shift",
    "equation": "$h'=h+v$",
    "assumptions": "Linear readout, zero shift in the nullspace.",
    "transfers": ["Test the original direction."],
    "card_steps": ["query.return"],
    "expectation": "Correct one small negative margin.",
    "rival": "The scale alone explains it.",
    "min_fixes": 1,
    "max_harms": 0,
    "min_specificity": 0.1,
}
CODE = """
def fit_operator(h, p, y, buffers):
    return h.mean(0)

def displacement(state, h):
    return h - state
"""


def launch(ws):
    s = repoagent.create_study(
        ws,
        "native",
        repoagent.Start(goal="Optimize", gpu=False),
        workbench={"intent": "optimize"},
    )
    agent = repoagent.ProjectAgent(ws, None, s, Event())
    s.update(stage="Experiment", active_hypothesis="H1", current="H1")
    s["benchmark"]["design"] = {"cards": ["U/M"], "hypothesis": "H1"}
    s["cards"]["U/M"] = {
        "method_title": "Linear",
        "unit_title": "Signals",
        "operator": "Shift",
    }
    return agent


def tools(agent):
    return {t.name: t for t in cycle.available(agent, [])}


def test_only_shell_receives_the_current_training_capture(study, monkeypatch):  # noqa: F811
    agent = launch(study[0])
    q = agent.s["benchmark"]["inquiry"]
    root = agent.base / "fit_inquiry"
    for i in (1, 2):
        np.savez(root / f"layer{i}.npz", vectors=np.eye(2), original=np.eye(2))
    observed = []

    def run(tree, command, resources, readonly):
        observed.append(readonly)
        return {"output": "", "returncode": 0}

    monkeypatch.setattr(repoexec, "run", run)
    shell = next(tool for tool in agent.file_tools() if tool.name == "shell")
    shell.invoke({"command": "true"})
    assert set(observed[-1]) == {"data"}
    for i in (2, 1):
        q["profile"] = {"layer_id": i, "site": "hidden", "n": 6}
        shell.invoke({"command": "true"})
        assert observed[-1] == {
            "data": agent.base / "explore",
            "profile.npz": root / f"layer{i}.npz",
        }


def test_closed_notebook_does_not_close_or_reset_the_experiment(study):  # noqa: F811
    agent = launch(study[0])
    s = agent.s
    q = s["benchmark"]["inquiry"]
    s.update(stage="Exploration", revisiting="D1")
    s["frames"] = [
        {
            "noted_until": 1,
            "turns": [
                {
                    "calls": [
                        {"name": "plan", "args": {"status": "limited", "node": "stop"}}
                    ]
                }
            ],
        }
    ]
    prior = {"layer_id": 1, "site": "saved"}
    q.update(
        profiles=[prior],
        profile={"layer_id": 2, "site": "later"},
        trials=[
            {
                "id": "D1",
                "layer_id": 1,
                "hypothesis": "H1",
                "operator": {},
                "stats": {},
                "design": s["benchmark"]["design"],
                "interpretation": "No movement.",
            }
        ],
    )
    assert iq.notebook_choice(agent) is None
    s["route"].append({"id": "stop", "status": "limited"})
    assert iq.notebook_choice(agent)["contrast_required"]
    available = tools(agent)
    assert "plan" not in available
    assert "hypothesize" in available and "return_to_design" in available
    assert "select_candidate" not in available
    available["return_to_design"].invoke(
        {"reason": "Test a distinct strength as a counterexample."}
    )
    assert s["stage"] == "Experiment" and s["current"] == "H1" and "revisiting" not in s
    assert q["profile"] == prior and len(q["trials"]) == 1 and iq.needs_contrast(q)
    assert "selection" not in q and q["reconsiderations"][0]["trial"] == "D1"


def test_handoff_recalls_stability_after_repeated_probes_without_a_veto(study):  # noqa: F811
    agent = launch(study[0])
    s = agent.s
    q = s["benchmark"]["inquiry"]
    q.update(
        trials=[
            {
                "id": "D1",
                "stats": {},
                "operator": {},
                "interpretation": "Measured",
                "revision": "Contrast",
            }
        ],
        forecasts={"D1": {"generalization": {"fixes": 3, "stable_fixes": 1}}},
    )
    s["events"] = [{"tool": "shell"}, {"tool": "fit_diagnostic"}] + [
        {"tool": "shell"}
    ] * 14
    turns = [{"calls": [{"name": "shell"}]} for _ in range(14)]
    s["frames"] = [{"noted_until": 14, "turns": turns}]
    choice = iq.notebook_choice(agent)
    assert choice["exploration"]["shell_since_last_measurement"] == 14
    assert choice["exploration"]["all_shell_calls"] == 15
    assert choice["stability"] == {"fixes": 3, "stable_fixes": 1}
    assert "selection" not in q
    turns.append({"calls": [{"name": "plan"}]})
    assert iq.notebook_choice(agent) is None


@pytest.mark.parametrize("recheck", [False, True])
def test_counterexample_changes_context_without_editing_forecast(
    study,  # noqa: F811
    monkeypatch,
    recheck,
):
    agent = launch(study[0])
    q = agent.s["benchmark"]["inquiry"]
    base = agent.base / "fit_inquiry"
    assert q["operator_mode"] and (base / "operator_runtime.py").exists()
    assert "diagnose_candidate" not in tools(agent)
    calls = []

    def run(tree, command, resources, readonly, prediction_file):
        assert set(readonly) == {"data"}
        with np.load(readonly["data"] / "query.npz") as d:
            assert d.files == ["X"]
            ids = d["X"].ravel()
        truth = ids % 2
        p = 0.1 + np.eye(2)[truth] * 0.8
        files = ["pretrained.py"]
        if "vectors=" in command:
            np.savez(
                prediction_file,
                vectors=ids[:, None],
                original=p,
                site=np.frombuffer(b"layer", np.uint8),
            )
        elif "ARM='baseline'" in command:
            np.savez(prediction_file, baseline=p, reordered=p[::-1][1:])
        else:
            assert "SITE='layer'" in command
            with np.load(readonly["data"] / "fit.npz") as data:
                if len(ids) == 6:
                    np.testing.assert_array_equal(ids, data["X"].ravel())
                else:
                    assert not np.intersect1d(ids, data["X"]).size
            files.append("candidate.py")
            code = repoexec.read(tree, "candidate.py")
            a = p[:, ::-1] if code == CODE else p
            extra = {}
            if "PROBES=True" in command:
                calls.append(len(ids))
                extra.update(
                    plus=p, minus=p, reverse=p, null=p, geometry=np.ones((len(ids), 2))
                )
                if "ANCHORS=None" not in command:
                    extra.update(
                        inward_base=p, inward_edit=a, outward_base=p, outward_edit=a
                    )
            np.savez(prediction_file, candidate=a, reordered=a[::-1][1:], **extra)
        return {
            "returncode": 0,
            "checkpoint_loaded": True,
            "device": "cpu",
            "peak_mb": None,
            "loaded_parameters": 6,
            "executed_files": files,
            "seconds": 1,
            "output": "SHAPE 1",
        }

    monkeypatch.setattr(repoexec, "run", run)
    repoexec.write(agent.root, "candidate.py", CODE)
    first = tools(agent)["diagnose_operator"]
    with pytest.raises(ValueError, match="transfer"):
        first.invoke({**SPEC, "transfers": []})
    with pytest.raises(ValueError, match="card_steps"):
        first.invoke({**SPEC, "card_steps": []})
    assert not q["trials"]
    for band in ([-1, 1], [1, 0], [0.5], [0, float("inf")]):
        with pytest.raises(ValueError, match="shift_band"):
            first.invoke({**SPEC, "shift_band": band})
    with pytest.raises(ValueError, match="Expected 1 card_steps, received 2"):
        first.invoke({**SPEC, "card_steps": ["E1", "E2"]})
    with pytest.raises(ValueError, match="Map precisely"):
        first.invoke({**SPEC, "card_steps": {"U/no": "E2"}})
    if recheck:
        preview = first.invoke({**SPEC, "training_only": True})
        assert preview["id"] == "T1" and preview["full_training"]["mean"] == -1
        assert calls == [6] and not q["trials"]
        assert "select_candidate" not in tools(agent)
        assert "interpret_diagnostic" not in tools(agent)
        assert first.invoke({**SPEC, "training_only": True})["cached"]
        assert calls == [6] and len(q["training_probes"]) == 1
        repoexec.write(
            agent.root, "candidate.py", CODE.replace("h - state", "state - h")
        )
    d = first.invoke(
        {
            **SPEC,
            **({"draft": "T1"} if recheck else {}),
            "shift_band": [0.019, 0.021],
            "activity_rule": "confidence < 0.8",
            "active_scale": [0.99, 1.01],
            "card_steps": {"U/M": "query.return"},
        }
    )
    discrepancy = d["consistency"]["implementation"]
    assert d.get("training_probe") == ("T1" if recheck else None)
    assert discrepancy["checks"][0]["extra"] == 6
    assert discrepancy["checks"][1]["verdict"] == "observed"
    assert read_json(base / "D1/prediction.json")["operator"]["prediction"][
        "constraints"
    ] == {"activity_rule": ["confidence", "<", 0.8], "active_scale": [0.99, 1.01]}
    assert d["formal"]["bindings"] == {"U/M": "E2"}
    assert read_json(base / "D1/prediction.json")["operator"]["prediction"][
        "shift_band"
    ] == [0.019, 0.021]
    assert any("outside" in note for note in q["counterevidence"]["D1"])
    agent.s["files"] = ["candidate.py"]
    agent.event(
        "shell",
        "Failed simulation",
        "mat1 and mat2 shapes cannot be multiplied (4x9 and 2x9)",
    )
    status = iq.operator_status(agent)
    assert status["original_order_check"]["training_rows"] == q["profile"]["n"]
    assert status["raw_norm_min_median_max"] == [0, 2.5, 5]
    assert status["last_failed_contraction"]["inner_dimensions_disagree"] == [9, 2]
    # Promoting an older training probe leaves the new working draft untouched.
    assert status["same_source_at_site"] == ([] if recheck else ["D1"])
    assert repoexec.read(base / "D1", "candidate.py") == CODE
    assert status["last_measured_program"] == d["measurement_audit"]
    assert d["measurement_audit"]["baseline_rank_of_new_winner"] == {"2": 6}
    assert d["operator"]["checks"] == {
        "fixes": False,
        "harms": False,
        "specificity": False,
    }
    assert d["operator"]["effect"]["actual"]["harmed"] == 6
    assert "effect" not in read_json(base / "D1/prediction.json")["operator"]
    assert any("null matched" in x for x in q["counterevidence"]["D1"])
    assert set(tools(agent)) == {"interpret_diagnostic"}
    reading = {"interpretation": "Contradicted", "revision": "Check a sign."}
    tools(agent)["interpret_diagnostic"].invoke(reading)
    assert "select_candidate" not in tools(agent)
    info = json.loads(agent.context(actions=tools(agent)))
    assert info["unit_operations"][0]["operator"] == "Shift"
    assert (
        info["benchmark"]["inquiry"]["history"][0]["operator"]["response"]["actual"][
            "harmed"
        ]
        == 6
    )
    repoexec.write(agent.root, "candidate.py", CODE.replace("h - state", "state - h"))
    diagnose = tools(agent)["diagnose_operator"]
    with pytest.raises(ValueError, match="original assertion"):
        diagnose.invoke({**SPEC, "retest_of": "D1", "active_scale": [0.0, 9.0]})
    second = diagnose.invoke({**SPEC, "retest_of": "D1"} if recheck else SPEC)
    retest = second["consistency"]["implementation"]["retest"]["checks"][0]
    if recheck:
        assert retest["after"] == 6
        assert second["operator"]["prediction"] == d["operator"]["prediction"]
    else:
        assert retest["verdict"] == "changed_or_dropped"
        assert retest["original_replay"]["extra"] == 6
    assert second["id"] == "D2" and calls == [6, 2, 2, 2] * 2
    assert d["full_training"]["mean"] == -1
    assert second["full_training"]["mean"] == 0
    assert "support_contrast" not in second
    assert second["operator"]["effect"]["comparisons"]["D1"]["recovered_harms"] == 6
    difference = second["operator"]["effect"]["comparisons"]["D1"]
    assert difference["same_code"] is False and difference["changed_probabilities"] == 6
    assert difference["changed_decisions"] == 6 and difference[
        "max_probability_difference"
    ] == pytest.approx(0.8)
    tools(agent)["interpret_diagnostic"].invoke({**reading, "rethink_hypothesis": True})
    assert agent.s["stage"] == "Exploration"
    tools(agent)["select_candidate"].invoke(
        {"trial_id": "D2", "reason": "No harm.", "tradeoff": "No gain."}
    )
    assert agent.s["stage"] == "Experiment" and "revisiting" not in agent.s
    assert (
        q["selection"]["measured"]["implementation"]
        == second["consistency"]["implementation"]
    )
    code = repoexec.read(agent.root, "candidate.py")
    iq.validate_choice(agent, code)
    assert iq.operator_status(agent)["handoff"] == {
        "selected": "D2",
        "matches_selection": True,
        "interface_checked": False,
    }
    (agent.base / "F1").mkdir(exist_ok=True)
    repoexec.write(agent.base / "F1", "checked.py", code)
    path = agent.base / "F1" / "check.json"
    path.write_text(json.dumps({"site": "somewhere-else"}))
    assert "check_candidate" in tools(agent)
    path.write_text(json.dumps({"site": q["profile"]["site"]}))
    assert iq.operator_status(agent)["handoff"]["interface_checked"]
    assert set(tools(agent)) == {"reopen_design", "freeze_candidate"}
    repoexec.write(agent.root, "candidate.py", code + "\n# edited\n")
    assert not iq.operator_status(agent)["handoff"]["interface_checked"]
    assert not iq.operator_status(agent)["handoff"]["matches_selection"]
    allowed = tools(agent)
    assert "shell" not in allowed and "reopen_design" in allowed
    assert set(allowed) == {"reopen_design", "restore_selection"}
    assert allowed["restore_selection"].invoke({})["matches_selection"]
    assert repoexec.read(agent.root, "candidate.py") == code
    assert "# edited" in repoexec.read(base / "unmeasured", "draft1.py")
    from autorerep.openlab.derivation import freeze

    snapshot = freeze(base, q)
    assert snapshot["exploratory_training_ids"] == (["T1"] if recheck else [])
    assert snapshot["training_diagnostics"]["D2"]["full_training"]["mean"] == 0
    assert snapshot["choice"] == "D2" and snapshot["forecasts"]["D1"]["tried"] == 2
    assert q["trials"][0]["forecast"]["tried"] == 1
    assert "test_count" not in info["benchmark"]
    assert set(info["source_protocol"]["inputs"]) == {"train"}
    assert "prospective" not in agent.s["benchmark"]
    q["forecasts"]["D1"]["point"] = 42
    with pytest.raises(ValueError, match="forecast"):
        freeze(base, q)
    q["forecasts"]["D1"]["point"] = q["trials"][0]["forecast"]["point"]
    assert score.check(agent)["status"] == "passed" and calls == [6, 2, 2, 2] * 2
    q["profile"] = {**q["profile"], "site": "other"}
    with pytest.raises(ValueError, match="differs"):
        iq.validate_choice(agent, code)
    allowed["reopen_design"].invoke({"reason": "Another operator needs measurement."})
    assert "selection" not in q and q["reopened"][0]["selection"]["id"] == "D2"
    assert "diagnose_operator" in tools(agent) and len(q["trials"]) == 2


def test_returned_class_scores_cannot_be_added_to_a_hidden_representation():
    problem = {
        "tool": "diagnose_operator",
        "detail": "Execution of candidate failed. ValueError: displacement must return a floating tensor with h shape [1, 37] torch.float32. Received [1, 6] torch.float32.",
    }
    events = [problem, {"tool": "diagnose_operator", "detail": "missing card steps"}]
    status = iq.last_shape_problem(events, [37], 6)
    assert status["matches_class_shape"] and status["required_by_layer"] == [1, 37]
    assert not iq.last_shape_problem(events, [37], 8)["matches_class_shape"]
    assert iq.last_shape_problem(events, [6], 6) is None
    assert iq.last_shape_problem(events + [{"tool": "fit_diagnostic"}], [37], 6) is None


def test_counts_are_not_a_substitute_for_direction():
    prediction = {"min_fixes": 1, "max_harms": 1, "min_specificity": 0.10}
    effect = {
        "actual": {"improved": 3, "harmed": 1},
        "null": {"improved": 2, "harmed": 1},
        "n": 10,
    }
    r = iq.reconcile({"prediction": prediction}, effect)
    assert r["specificity"] == 0.1 and all(r["checks"].values())


def test_measurement_audit_uses_real_branches_and_ranks(tmp_path):
    (tmp_path / "candidate.py").write_text(
        "def displacement(state,h):\n    # claimed top-2 gate\n    return (h > 0.05) * h\n"
    )
    np.savez(
        tmp_path / "paired.npz",
        baseline=[[0.6, 0.3, 0.1], [0.8, 0.1, 0.1], [0.7, 0.2, 0.1]],
        candidate=[[0.1, 0.3, 0.6], [0.3, 0.6, 0.1], [0.6, 0.3, 0.1]],
    )
    np.savez(tmp_path / "operator.npz", geometry=[[2, 0.1], [0, 0], [3, 0]])
    result = iq.measurement_audit(tmp_path)
    assert result["source_comparisons"] == ["h > 0.05"]
    assert result["rank_ties"] == 1 and result["switches_beyond_runner_up"] == 1
    assert result["baseline_rank_of_new_winner"] == {"2": 1, "3": 1}
    assert result["median_relative_shift_if_active"] == pytest.approx(0.05)


def test_overprediction_survives_perfect_recall():
    effect = {
        "actual": {"changed": 2, "delta": 0.1},
        "reverse": {"delta": 0},
        "null": {"delta": 0},
        "observed": {"changed": 2, "delta": 0.1},
        "predicted": {"changed": 8, "delta": -0.1},
        "matched_changes": 2,
        "warnings": [],
    }
    cautions = iq.challenges({"checks": {}, "effect": effect})
    assert len(cautions) == 2
    assert "opposite" in cautions[1]


def test_repair_presents_host_error_and_keeps_code_editing(study):  # noqa: F811
    agent = launch(study[0])
    agent.active.update(turns=[{"calls": [{"name": "shell"}]}] * 14, noted_until=14)
    agent.s["benchmark"]["inquiry"]["profile"] = {"command_id": 9, "site": "hidden"}
    agent.event(
        "diagnose_operator", "Retry · diagnose_operator", "request\n\nbad shape"
    )
    assert iq.notebook_choice(agent)["repair"] == "bad shape"
    names = {
        t.name
        for t in cycle.available(agent, agent.file_tools() + agent.decision_tools())
    }
    assert {"write_file", "edit_file", "plan", "diagnose_operator"} <= names
    agent.active["turns"].append({"calls": [{"name": "plan"}]})
    assert iq.notebook_choice(agent) is None


def test_measured_grounding_handoff_still_allows_free_exploration(study):  # noqa: F811
    agent = launch(study[0])
    agent.s["stage"] = "Grounding"
    agent.active.update(turns=[{"calls": [{"name": "shell"}]}] * 14, noted_until=14)
    assert iq.notebook_choice(agent) is None
    agent.s["benchmark"]["inquiry"]["profile"] = {"command_id": 9, "site": "hidden"}
    assert iq.notebook_choice(agent)["observation"] == 9
    names = lambda: {
        t.name
        for t in cycle.available(agent, agent.file_tools() + agent.decision_tools())
    }
    assert {"plan", "ground"} <= names() and "shell" not in names()
    agent.active["turns"].append({"calls": [{"name": "plan"}]})
    assert "shell" in names()


def test_identical_in_sample_errors_can_have_opposite_hidden_explanations():
    from autorerep.openlab.fit_diagnostics import boundary_geometry

    x = np.array([[1.0], [-1.0], [1.0], [-1.0]])
    y = np.array([0, 1, 0, 1])
    p = np.array([[0.2, 0.8], [0.1, 0.9], [0.8, 0.2], [0.6, 0.4]])
    folds = np.array([0, 0, 1, 1])
    a = boundary_geometry(y, x, p, folds)["pairs"][0]
    assert a["axis_cosines"] == [1.0, 1.0] and a["correct_axis_on_errors"] == 2
    x[2:] *= -1
    b = boundary_geometry(y, x, p, folds)["pairs"][0]
    assert b["axis_cosines"] == [-1.0, -1.0] and b["correct_axis_on_errors"] == 0
    assert b["wrong_axis_on_correct"] == 2
    assert boundary_geometry(y, x, np.eye(2)[y], folds)["pairs"] == []


def test_geometry_comparison_is_not_inferred_from_the_mean_distance_sign():
    a = iq.geometry_contrasts(
        {
            "n": 12,
            "accuracy": 2 / 3,
            "neighbor_separation": -0.02,
            "neighbor_accuracy": 0.5,
            "permutation_mean": 0.25,
            "permutation_p": 0.01,
        }
    )
    assert a["label_agreement"]["relative_to_permutation"] == "above"
    assert a["label_agreement"]["excess"] == 0.25
    assert a["distance_gap"]["mean"] < 0 and a["errors"] == 4
    assert iq.geometry_contrasts({"n": 2, "neighbor_accuracy": 1.0}) == {}


def torch_smoke():
    """Run the actual hook implementation, including negative controls, inside PyTorch."""
    import subprocess

    from autorerep.openlab.derivation import program as compile_equations

    runtime = (
        Path(iq.__file__).with_name("operator_runtime.py").read_text(encoding="utf8")
    )
    script = (
        runtime
        + """
from types import SimpleNamespace
class Head(torch.nn.Module):
    def forward(self,h):
        return h[:, :2].softmax(1)
net=torch.nn.Sequential(torch.nn.Identity(),Head())
net.register_buffer('scale', torch.ones(1))
def predict(m,x):
    return m(torch.tensor(x)).numpy()
X=np.eye(4,dtype=np.float32)
calls=[]
def fit_operator(h,p,y,buffers):
    buffers['scale'].zero_()
    assert h.shape==(4,4) and p.shape==(4,2) and torch.equal(y,torch.arange(4)%2)
    return torch.tensor([0.,2.,0.,0.])
def displacement(state,h):
    calls.append(1)
    return state.expand_as(h)
program=SimpleNamespace(fit_operator=fit_operator,displacement=displacement)
for site in ('0','1 (input)'):
    op=intervention(net,predict,program,site,X,np.arange(4)%2,2,1)
    edits=[]
    calls.clear()
    for dose in (0.1,-0.1,-1,0,1):
        p,g=op(X,dose,False,edits)
        expected=X.copy()
        expected[:,1] += 2*dose
        np.testing.assert_allclose(p,predict(net,expected))
        np.testing.assert_allclose(g,[[1,2]]*4)
    assert len(calls)==len(X)
    null,g=op(X,1,True,edits)
    assert not np.array_equal(null,p)
    np.testing.assert_allclose(g,[[1,2]]*4)
    assert net.scale[0]==1
    assert not net[0]._forward_hooks and not net[1]._forward_pre_hooks
    np.testing.assert_allclose(op(X[::-1].copy())[0],p[::-1])
    program.displacement=lambda state,h: h[:,0]
    try: op(X)
    except ValueError: pass
    else: raise AssertionError('Shape check failed')
    assert not net[0]._forward_hooks and not net[1]._forward_pre_hooks
    program.displacement=displacement
print('Actual torch hook smoke passed')
"""
    )
    script += compile_equations(
        ["mu = h.mean(0)"], "mu", ["centered = h - state"], "-centered"
    )
    script += """
program=SimpleNamespace(fit_operator=fit_operator,displacement=displacement)
op=intervention(net,predict,program,'0',X,np.arange(4)%2,2,1)
for dose in (0,0.25,1,-1):
    result,geom=op(X,dose)
    np.testing.assert_allclose(result,predict(net,X+dose*(X.mean(0)-X)),rtol=1e-6)
    np.testing.assert_allclose(geom[:,1],np.linalg.norm(X-X.mean(0),axis=1),rtol=1e-6)
print('Named tensor equations match four doses')
op=intervention(net,predict,program,'0',X,np.arange(4)%2,2,1,local=True)
for slope in (-0.2,0.2):
    neighbors=[2,1,3,0]
    shifted=X+slope*(X-X[neighbors])
    for dose in (0.,1.):
        result,_=op(X,dose,neighbors=neighbors,shift=slope)
        np.testing.assert_allclose(result,predict(net,shifted+dose*(X.mean(0)-shifted)),rtol=1e-6)
print('Both neighborhood shifts rerun the predictor and recompute a nonlinear decision on the shifted activation')
"""
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network=none",
            "--read-only",
            "--entrypoint=python",
            repoexec.PROJECT_IMAGE,
            "-B",
            "-",
        ],
        input=script.encode(),
        check=True,
        timeout=90,
    )


if __name__ == "__main__":
    torch_smoke()
