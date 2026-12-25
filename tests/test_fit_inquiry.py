"""Offline host-side tests. Toy predictions only, no model or final data calls."""

import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.optimize import linprog
from test_original_benchmark import launch, study  # noqa: F401

from autorerep.local import read_json
from autorerep.openlab import cycle, repoexec, reporoutes
from autorerep.openlab import fit_inquiry as iq
from autorerep.openlab.fit_diagnostics import break_even, transport


def test_shift_radius_is_minimum_mass_to_tie():
    rng = np.random.default_rng(10)
    for k in range(2, 9):
        for _ in range(6):
            n = rng.integers(1, 32, k)
            gains = rng.random(k) - 0.42
            tv, w = break_even(n, gains)
            p = n / n.sum()
            # Minimize half the L1 displacement subject to gain=0.
            eye = np.eye(k)
            lp = linprog(
                np.r_[np.zeros(k), np.ones(k) / 2],
                A_ub=np.block([[eye, -eye], [-eye, -eye]]),
                b_ub=np.r_[p, -p],
                A_eq=np.c_[np.stack([np.ones(k), gains]), np.zeros((2, k))],
                b_eq=[1, 0],
            )
            assert lp.success == (tv is not None)
            if tv is not None:
                assert tv == pytest.approx(lp.fun, abs=1e-8)
                assert np.sum(w) == pytest.approx(1) and min(w) >= 0
                assert w @ gains == pytest.approx(0, abs=1e-10)
    assert break_even([1, 1], [0, 0]) == (0.0, [0.5, 0.5])
    assert break_even([1, 1], [0.5, 0.8]) == (None, None)


def test_notebook_offers_current_candidate_or_more_experiments(study):  # noqa: F811
    ws, _ = study
    agent = launch(ws)
    agent.s["stage"] = "Experiment"
    repoexec.write(agent.root, "candidate.py", "def fit(): pass\ndef predict(): pass")
    agent.s["files"] = ["candidate.py"]
    frame = agent.active
    frame.update(turns=[{"calls": [{"name": "shell"}]}] * 14, noted_until=14)

    def offered():
        return {
            t.name
            for t in cycle.available(agent, agent.file_tools() + agent.decision_tools())
        }

    assert "shell" not in offered()
    assert {"plan", "diagnose_candidate"} <= offered()
    assert "def fit" in iq.notebook_choice(agent)["draft"]
    agent.s["route"] = [{"id": "memo", "note": "Stale: diagnosis_left = 0"}]
    info = json.loads(agent.context(actions=sorted(offered())))
    assert "diagnose_candidate" in info["available_actions_this_turn"]
    assert info["notebook_ids"] == ["memo"] and "route" not in info
    assert agent.s["route"][0]["note"].startswith("Stale")
    assert "diagnosis_left" not in info and "budget_diagnoses" not in info
    assert info["benchmark_resources"]["measured_candidates"] == []
    frame["turns"].append(
        {"calls": [{"name": "shell"}], "results": ["This tool is unavailable"]}
    )
    assert "shell" in offered()
    frame["turns"].pop()
    frame["turns"].append({"calls": [{"name": "plan"}]})
    assert "shell" in offered()
    frame["turns"].pop()
    repoexec.write(agent.root, "candidate.py", "def fit(")
    assert "shell" in offered()
    agent.s["stage"] = "Exploration"
    assert "shell" in offered()
    agent.s["benchmark"]["inquiry"]["trials"] = [
        {"id": "D1", "interpretation": "Imbalanced errors", "revision": "Revisit H1"}
    ]
    assert {"plan", "hypothesize"} <= offered() and "shell" not in offered()
    agent.s["stage"] = "Method Router"
    assert "plan_comparison" in offered()
    frame["turns"].append({"calls": [{"name": "plan"}]})
    assert "shell" in offered()


def test_composition_reversal_is_post_score_only():
    from copy import deepcopy

    stats = {
        "classes": [0, 1],
        "class_support": [20, 20],
        "class_delta": [0.4, -0.2],
        "delta": 0.1,
    }
    b = {
        "status": "frozen",
        "metric": "accuracy",
        "test_count": 100,
        "train_count": 40,
        "result": {"n": 100, "per_class": [{"n": 10}, {"n": 90}], "delta": -0.12},
        "inquiry": {
            "trials": [{"id": "D1", "stats": stats}],
            "selection": {"id": "D1"},
        },
    }
    assert transport(b) is None
    b["status"] = "scored"
    before = deepcopy(b)
    a = transport(b)
    assert a["reversed"] and a["reweighted_delta"] == pytest.approx(-0.14)
    assert a["mix_effect"] == pytest.approx(-0.24)
    assert a["residual"] == pytest.approx(0.02)
    assert a["tv"] == pytest.approx(0.4)
    assert b == before
    b["result"]["n"] = 99
    assert transport(b) is None


def test_error_shift_does_not_extrapolate_an_unobserved_repair_rate():
    from autorerep.openlab.fit_diagnostics import error_shift

    fit = {"n": 100, "baseline": 0.9, "improved": 1, "harmed": 1}
    test = {
        "n": 100,
        "baseline": {"correct": 60},
        "improved": 2,
        "harmed": 5,
        "delta": -0.03,
    }
    shift = error_shift(fit, test)
    assert shift["fit"]["break_even_error"] == pytest.approx(0.1)
    assert shift["reweighted"] == pytest.approx((4 - 60 / 90) / 100)
    assert shift["reweighted"] + shift["remaining"] == pytest.approx(-0.03)
    ceiling = error_shift(dict(fit, baseline=1, improved=0), test)
    assert ceiling["fit"]["repair_rate"] is None and ceiling["reweighted"] is None
    assert ceiling["remaining"] is None


def test_group_folds_and_tiny_design():
    groups = np.repeat(np.arange(15), 2)
    y = np.tile([0, 1], 15)
    folds = iq.fold_plan(y, groups, 109)
    assert len(np.unique(folds)) == 4
    assert np.array_equal(folds, iq.fold_plan(y, groups, 109))
    assert (folds[::2] == folds[1::2]).all()
    assert iq.fold_plan([0, 1, 1], [1, 2, 3], 0) is None
    assert iq.fold_plan([0, 0, 1, 1], [1, 1, 2, 2], 0) is None


def test_contrast_and_reversible_selection(study, monkeypatch):  # noqa: F811
    ws, folder = study
    agent = launch(ws)
    state = agent.s
    b = state["benchmark"]
    q = b["inquiry"]
    assert q["folds"] == 3
    state["stage"] = "Experiment"
    b["design"] = {
        "cards": ["U1/M1"],
        "hypothesis": "H1",
        "rival": "null",
        "derivation": "test",
        "falsifier": "failure",
    }

    def tools():
        return {t.name: t for t in cycle.available(agent, [])}

    def base_p(i):
        return np.eye(2)[i % 2] * 0.8 + 0.1

    calls = []
    reference = []

    def container(tree, command, resources, readonly, prediction_file):
        mount = readonly["data"]
        with np.load(mount / "query.npz") as query:
            assert query.files == ["X"]
            x = query["X"].ravel()
        assert x.max() < 6
        if "vectors=" in command:
            assert not (mount / "fit.npz").exists()
            assert sorted(x.tolist()) == list(range(6))
            np.savez(
                prediction_file,
                original=base_p(x),
                vectors=x[:, None],
                site=np.frombuffer(b"latent", dtype=np.uint8),
            )
            files = ["pretrained.py"]
        elif "ARM='baseline'" in command:
            assert not (mount / "fit.npz").exists()
            reference.append(x.tolist())
            p = base_p(x)
            np.savez(prediction_file, baseline=p, reordered=p[::-1][1:])
            files = ["pretrained.py"]
        else:
            with np.load(mount / "fit.npz") as d:
                train = d["X"].ravel()
                assert sorted(np.r_[x, train].tolist()) == list(range(6))
                assert np.array_equal(d["y"], train % 2)
            assert not (tree / "memo.txt").exists()
            code = repoexec.read(tree, "candidate.py")
            calls.append((code, x.tolist()))
            p = base_p(x)
            if code == "first":
                p = p[:, ::-1]
            np.savez(prediction_file, candidate=p, reordered=p[::-1][1:])
            files = ["candidate.py", "pretrained.py"]
        return {
            "seconds": 1,
            "device": "cpu",
            "peak_mb": None,
            "loaded_parameters": 7,
            "executed_files": files,
            "checkpoint_loaded": True,
            "returncode": 0,
            "output": "",
        }

    monkeypatch.setattr(repoexec, "run", container)
    np.savez(
        agent.base / "fit_baseline.npz",
        baseline=base_p(np.arange(6)),
        truth=np.arange(6) % 2,
    )
    repoexec.write(agent.root, "memo.txt", "Development files may contain labels")
    repoexec.write(agent.root, "candidate.py", "first")
    spec = {
        "title": "Experiment",
        "diagnosis": "separability",
        "prediction": "improve",
        "rival": "constant",
        "metric": "delta",
        "threshold": 0,
        "direction": "increase",
    }
    d = tools()["diagnose_candidate"].invoke(spec)
    short = iq.brief(b)["inquiry"]["history"][0]
    assert short["n"] == 6 and short["correct"] == 0 and short["harmed"] == 6
    assert d["observed"] == -1 and d["supported"] is False and d["needs_contrast"]
    assert q["profile"]["site"] == "latent" and q["profile"]["rank"] == 1
    assert "diagnose_candidate" not in tools()
    assert json.loads(agent.context(actions=tools()))["executed_source"] == "first"
    assert not (folder / "holdout.json").exists()
    read = {"interpretation": "The score fell by one", "revision": "Remove the change"}
    tools()["interpret_diagnostic"].invoke(read)
    assert "select_candidate" not in tools()
    with pytest.raises(ValueError, match="already measured"):
        tools()["diagnose_candidate"].invoke(spec)
    repoexec.write(agent.root, "candidate.py", "# comment\nfirst\n")
    with pytest.raises(ValueError, match="already measured"):
        tools()["diagnose_candidate"].invoke(spec)
    state["active_hypothesis"] = "H2"
    b["design"] = dict(b["design"], hypothesis="H2")
    repoexec.write(agent.root, "candidate.py", "second")
    r = tools()["diagnose_candidate"].invoke({**spec, "threshold": -0.05})
    assert r["parent"] == "D1" and r["observed"] == 0 and r["supported"]
    assert "select_candidate" not in tools()
    tools()["interpret_diagnostic"].invoke(
        {"interpretation": "Matched", "revision": "Stop"}
    )
    assert calls[:3] == [("first", x) for _, x in calls[3:]]
    assert reference == [x for _, x in calls[:3]]
    assert sorted(i for _, rows in calls[:3] for i in rows) == list(range(6))
    assert q["frontier"] == ["D2"]
    assert "freeze_candidate" not in tools()
    first_path = agent.base / "fit_inquiry/D1/paired.npz"
    second_path = agent.base / "fit_inquiry/D2/paired.npz"
    backup = second_path.read_bytes()
    second_path.write_bytes(first_path.read_bytes())
    draft = "def fit(): pass\ndef predict(): pass"
    agent.active["turns"].append(
        {
            "calls": [
                {
                    "name": "write_file",
                    "args": {"path": "/work/candidate.py", "text": draft},
                }
            ],
            "results": ["Wrote /work/candidate.py"],
        }
    )
    records = iq.drafts(agent)
    assert list(records.values()) == [draft]
    assert "select_candidate" not in tools()
    assert json.loads(agent.context())["your_unmeasured_drafts"] == records
    with pytest.raises(ValueError, match="exactly the same probability"):
        iq.decision(agent, "D2", "Measured", "Check behavior")
    assert "selection" not in q and not (folder / "holdout.json").exists()
    second_path.write_bytes(backup)
    # Selecting a non-frontier option is permitted. The software does not choose for the model.
    tools()["select_candidate"].invoke(
        {
            "trial_id": "D1",
            "reason": "Test the initial alternative",
            "tradeoff": "Weaker",
        }
    )
    assert repoexec.read(agent.root, "candidate.py") == "first"
    assert "freeze_candidate" in tools()
    from fastapi import HTTPException

    # Prior D source stays readable even after an earlier program is restored.
    actual = reporoutes.diagnostic_record(agent.base, state, "D2")
    assert actual["source"] == "second" and actual["impact"]["near_identity"]
    assert actual["impact"]["changed_labels"] == 0
    assert "truth" not in actual and "predictions" not in actual
    assert not reporoutes.diagnostic_record(agent.base, state, "D1")["impact"][
        "near_identity"
    ]
    for did in ("D100", "D1/../D2", "F1"):
        with pytest.raises(HTTPException):
            reporoutes.diagnostic_record(agent.base, state, did)
    iq.validate_choice(agent, "first")
    assert state["current"] == state["active_hypothesis"] == "H1"
    q["trials"][0]["stats"]["delta"] = 42
    with pytest.raises(ValueError, match="measured design"):
        iq.validate_choice(agent, "first")
    q["trials"][0]["stats"]["delta"] = -1
    with pytest.raises(ValueError, match="new test"):
        iq.validate_choice(agent, "modified")
    assert (
        read_json(agent.base / "fit_inquiry/D2/prediction.json")["threshold"] == -0.05
    )
    assert not (folder / "holdout.json").exists()
    with ZipFile(BytesIO(reporoutes.archive(agent.base, state))) as z:
        assert z.read("fit/D1/candidate.py") == b"first"
        assert "fit/D2/reading.json" in z.namelist()
        assert "fit/reference/receipts.json" in z.namelist()
        assert not any(name.endswith((".npz", ".npy")) for name in z.namelist())
