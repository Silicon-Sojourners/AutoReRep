"""V2 bounded intervention. A known, fixed synthetic model, no network or user code."""

import shutil
import subprocess
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from autorerep.openlab import (
    cycle,
    decision_hub,
    hypothesis,
    repoagent,
    repoexec,
    repojudge,
    site_test,
)

# The original encoder is biased in one channel. Altering an orthogonal
# direction of equal length distinguishes the action from step size.
PROGRAM = """
import sys
import numpy as np
from pathlib import Path
data = Path(sys.argv[1])
sys.path.insert(0, str(data))
import arrsite
x = np.load(data / 'query.npz')['X']
z = x - np.array([1.,0.])
r = z[:,1]
def axis(x):
    return x[:,0]
def forward(arm, a, b):
    shifted = z + np.column_stack((a,b))
    return arrsite.apply(z, shifted, arm, axis)[:,0]
amp = 1.0 + .05 * np.tanh(r)
zero = r * 0
if sys.argv[2]=='probe':
    arrsite.save(specialist=forward("specialist",amp,zero),
                 confirmation=forward("confirmation",.72+.04*np.sin(r),zero),
                 baseline=axis(z)+.1*np.cos(r),
                 control=axis(z)+.003*np.sin(2*r),
                 control_reference=axis(z)-.003*np.sin(2*r))
else:
    arrsite.save(candidate=forward("candidate",amp,zero),
                 control=forward("control",.2*amp,np.sqrt(.96)*amp),
                 baseline=axis(z), reference=axis(z)+.4)
"""

PLAN = {
    "source": "encoder.py",
    "readout": "axis",
    "units": "channel 0",
    "sign": "higher",
    "minimum": 0.1,
    "max_step": 1.0,
    "split": {"feature": 1, "cutoff": 0.0, "meaning": "both signs of the nuisance"},
}


def agent_for(tmp_path, monkeypatch):
    root = tmp_path / "study"
    for name in ("work", "original", "source", "private", "explore"):
        (root / name).mkdir(parents=True)
    (root / "work" / "encoder.py").write_text(PROGRAM)
    n = 184
    x = np.random.default_rng(71).normal(size=(n, 2))
    x[::2, 1] = -np.abs(x[::2, 1])
    x[1::2, 1] = np.abs(x[1::2, 1])
    np.savez(
        root / "private/data.npz",
        X=x,
        y=x[:, 0],
        groups=np.arange(n),
        role=np.repeat(repojudge.ROLES, [48, 8, 96, 32]),
    )
    np.savez(root / "explore/fit.npz", X=x[:48], y=x[:48, 0])
    np.save(root / "private/fit_groups.npy", np.arange(48))
    for name, a, b in (("P1", 56, 104), ("E1", 104, 152), ("T1", 152, n)):
        np.save(root / f"private/{name}.npy", np.arange(a, b))

    card = {
        "version": 1,
        "observations": [
            {"id": "O1", "command": 1, "sites": ["hidden"], "output": "observed"}
        ],
        "model": {"modifiable": ["hidden"]},
    }
    h = {
        "id": "H1",
        "site": "hidden",
        "status": "active",
        "observations": ["O1"],
        "falsifier": "No shift.",
    }
    s = {
        "id": "v2",
        "kernel_version": 2,
        "project": {"metric": "mse", "holdout_used": False},
        "intent": "intervene",
        "stage": "Method Router",
        "hypothesis_panels": 1,
        "panels": 1,
        "validated": [],
        "directions": [],
        "evidence": [],
        "evaluations": [],
        "goal": "Improve MSE",
        "grounding": card,
        "task_cards": [card],
        "events": [],
        "hypotheses": [h],
        "active_hypothesis": "H1",
        "routes": [],
        "prerequisites": [],
        "cards": {
            f"U{i}/M{i}": {
                "index": i,
                "unit_id": f"U{i}",
                "method_id": f"M{i}",
                "relation": role,
                "relation_id": f"source{i}",
            }
            for i, role in enumerate(hypothesis.KEYS[:3])
        },
        "lab": {"kind": "autonomous"},
        "commands": [
            {
                "returncode": 0,
                "command": "model",
                "output": "observed",
                "executed_files": ["encoder.py"],
            }
        ],
    }
    decision_hub.start(s)

    def measure(p):
        e = repojudge.judge(root / "source", root, s, p, {})
        s["evaluations"].append(e)
        cycle.intervention_result(s, e)
        return e

    def guest(tree, command, resources, *, readonly, prediction_file):
        # Run only the constant fixture, isolated from the project code and host imports.
        assert (tree / "encoder.py").read_text() == PROGRAM
        data = readonly["data"]
        assert set(np.load(data / "query.npz").files) == {"X"}
        target = data.parent / "test"
        target.mkdir(exist_ok=True)
        (target / "encoder.py").write_text(PROGRAM)
        subprocess.run(
            [sys.executable, "-I", "encoder.py", str(data), command],
            cwd=target,
            check=True,
        )
        shutil.move(target / "predictions.npz", prediction_file)
        return {"executed_files": ["encoder.py"], "returncode": 0, "seconds": 0.1}

    monkeypatch.setattr(repoexec, "run", guest)
    return SimpleNamespace(
        base=root,
        root=root / "work",
        source=root / "source",
        s=s,
        resources=dict,
        measure=measure,
        save=lambda: None,
    )


def test_v2_real_operator_to_single_target(tmp_path, monkeypatch):
    a = agent_for(tmp_path, monkeypatch)
    s = a.s
    tools = {t.name: t.invoke for t in cycle._panel_tools(a)}
    roles = [
        {
            "unit": f"U{i}",
            "method": f"M{i}",
            "role": role,
            "level": "F",
            "status": "confirmed",
            "reason": role,
            "fit": 3,
            "cost": 1,
            "controls": 1,
            "diagnostics": 0,
            "support": "O1",
            "transfer": {
                "correspondence": "direct",
                "operation": op,
                "premise": "channel 0 visible",
                "failure_mode": failure,
                "prediction": "reduce bias",
                "required_controls": [1],
            },
        }
        for i, (role, op, failure) in enumerate(
            (
                ("specialist", "adaptive shift", "saturation"),
                ("confirmation", "periodic correction", "phase error"),
                ("baseline", "cosine adjustment", "frequency bias"),
            )
        )
    ]
    tools["route_methods"](
        {
            "methods": roles,
            "controls": [
                {
                    "arm_a": "positive residual",
                    "arm_b": "negative residual",
                    "mechanism": "matched_intensity",
                    "zero_under_claim": "symmetric nuisance",
                    "sensitivity": "nonzero phase drift",
                }
            ],
            "rationale": "paired",
        }
    )
    p = {
        "command": "probe",
        "measurement": "negative MSE",
        "level": "F",
        "manipulation": "channel shift",
        "scoring": "neg_mse",
        "specialist_min": -0.2,
        "confirmation_min": -0.3,
        "baseline_min": -1.5,
        "increment": 0.5,
        "control_tolerance": 0.03,
    }
    with pytest.raises(ValueError, match="site_test"):
        tools["test_hypothesis"](p)
    assert not (a.base / "P1").exists()
    p["site_test"] = PLAN
    preview = tools["test_hypothesis"](dict(p, rehearsal=True))
    assert preview["site_preview"]["bypass"]["specialist"] > 0 and not s["evidence"]
    first = tools["test_hypothesis"](p)
    assert first["gate"] and cycle.can_intervene(s, first)
    assert (
        len(first["scope_checks"]) == 2
        and first["mechanism_check"]["state"] == "confirmed"
    )
    assert not cycle.can_intervene(s, dict(first, mechanism_check={}))
    args = {
        "evidence_id": "P1",
        "target": "hidden",
        "operation": "channel shift",
        "scope": "same encoder",
        "predicted_change": "higher",
        "invariants": ["mae"],
        "control": "equal length",
        "stop": "once",
        "step": {
            "sign": "higher",
            "minimum": 0.1,
            "max_step": 1,
            "match_fraction": 0.01,
        },
    }
    tools["direction"](args)
    trial = {
        "command": "evaluate",
        "reference": "shrinkage",
        "prediction": "response",
        "sign": "higher",
        "rationale": "matched",
    }
    with pytest.raises(ValueError, match="direction"):
        tools["evaluate"](dict(trial, sign="lower"))
    assert not (a.base / "E1").exists()
    assert (
        tools["evaluate"](dict(trial, rehearsal=True))["site_preview"]["bypass"][
            "candidate"
        ]
        > 0
    )
    e = tools["evaluate"](trial)
    assert e["direction"] == 1 and not e["verification_blocked"]
    assert not s["validated"] and repoagent.best(s)["id"] == "E1"
    assert (
        repoagent.best(dict(s, evaluations=[dict(e, verification_blocked=True)]))
        is None
    )
    with pytest.raises(ValueError, match="eligible selected"):
        repojudge.judge(
            a.source, a.base, dict(s, intent="optimize"), {"id": "T1", "from": "E1"}, {}
        )
    assert not (a.source / "holdout.json").exists() and not (a.base / "T1").exists()
    final = a.measure({"id": "T1", "from": "E1"})
    assert s["validated"] == ["D1"] and s["evidence"][-1]["level"] == "A"
    assert (a.source / "holdout.json").is_file()
    other = deepcopy(s)
    other["validated"] = []
    cycle.intervention_result(other, dict(final, verification_blocked=True))
    assert not other["validated"] and other["evidence"][-1]["level"] is None
    monkeypatch.setattr(
        repoexec, "run", lambda *args, **kwargs: pytest.fail("no target re-execution")
    )
    assert repojudge.judge(a.source, a.base, s, {"id": "T1", "from": "E1"}, {}) == final
    with pytest.raises(ValueError, match="another frozen"):
        repojudge.judge(a.source, a.base, s, {"id": "T1", "from": "E2"}, {})


def test_target_marker_closes_p_and_e_even_before_session_save(tmp_path, monkeypatch):
    a = agent_for(tmp_path, monkeypatch)
    (a.source / "holdout.json").write_text("{}")
    assert not a.s["project"]["holdout_used"]
    with pytest.raises(ValueError, match="Target already opened"):
        hypothesis.execute(a, {})
    with pytest.raises(ValueError, match="Target already opened"):
        repojudge.judge(a.source, a.base, a.s, {"id": "E1"}, {})
    assert not (a.base / "P1").exists() and not (a.base / "E1").exists()


def test_two_scope_limits_and_trace_failures():
    n = 40
    groups = np.arange(n)
    j = groups.astype(float)
    raw = {
        "specialist": 3 + 0.1 * np.sin(j),
        "confirmation": 2 + 0.3 * np.cos(j),
        "baseline": 1 + 0.1 * np.sin(j / 3),
        "control": 0.001 * np.cos(j / 7),
        "site_trace": np.column_stack(
            (j, j + 1, np.ones(n), j, j, j + 1, np.ones(n), j, j * 0 + 8, j >= 20)
        ),
    }
    p = {
        "site_test": dict(PLAN, site="x"),
        "family": 1,
        "id": "P1",
        "level": "F",
        "specialist_min": 1.5,
        "confirmation_min": 1.0,
        "baseline_min": 0.5,
        "increment": 0.1,
        "control_tolerance": 0.01,
    }
    assert hypothesis.audit(raw, groups, p)["direction"] == 1
    raw["site_trace"][:20, 1] -= 1.05
    e = hypothesis.audit(raw, groups, p)
    assert e["scope_checks"][0]["mediator"] == "contradicted"
    assert e["mechanism_check"]["state"] == "confirmed" and e["validity"] == "U"
    raw["site_trace"][:, 2] = 1.1
    assert hypothesis.audit(raw, groups, p)["validity"] == "X"
    with pytest.raises(ValueError, match="divides"):
        hypothesis.audit(raw, groups % 20, p)
    with pytest.raises(ValueError, match="Bypassing"):
        site_test.bypass_check(raw, raw, site_test.P_ARMS)
    plan = dict(p["site_test"], max_step=2, match_fraction=0.01)
    test = site_test.assess(raw["site_trace"], groups, plan, 1)
    assert test["state"] == "invalid" and "unmatched" in test["summary"]
