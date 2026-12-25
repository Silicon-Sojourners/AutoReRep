"""Offline checks for research probes. These fixtures intentionally have no scored trial."""

import json
from copy import deepcopy

import pytest

from autorerep.openlab import measure
from autorerep.openlab._inner import split_indices
from tools.check_open_study import check, verify_inquiry


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), "utf8")


def base_study(root, dataset, reconstruct=False):
    seed = 83
    card, parts = measure.prepare(dataset, seed)
    parts["diagnosis-1"] = parts.pop("diagnosis")
    fit = parts["fit"]
    train, valid = split_indices(fit["y"], card["task"] == "classification")
    n = min(11, len(train))
    card.update(panels=1, initial_state="project", trainable=True, epochs=2, device="cpu")
    write(root / "task-v1.json", card)
    write(root / "roles.json", {k: v["index"].tolist() for k, v in parts.items()})
    bridge = {
        "native": True,
        "parameters": 11,
        "trainable": 11,
        "gradient_norm": 0.01,
        "checkpoint": False,
        "reconstruct_input": reconstruct,
        "batch_size": n,
        "probe_rows": n,
        "layers": [{"name": "layer", "shape": [3]}],
        "native_trace": {"fit_rows": len(train), "validation_rows": len(valid)},
    }
    write(root / "takeover.json", bridge)
    plan = {
        "unit_id": "U1",
        "method_id": "M1",
        "source": "first",
        "site": "layer",
        "mode": "activation",
        "metric": card["metrics"][0],
        "margin": 0.0,
        "design_review": {"approved": False},
    }
    source = {"unit": {"id": "U1", "methods": [{"id": "M1", "evidence": "first"}]}, "method": {"id": "M1"}}
    write(root / "E1.design.json", plan)
    write(root / "E1.source.json", source)
    audit = {
        "id": "E1",
        "validity": "X",
        "level": None,
        "direction": None,
        "scores": {},
        "eligible": False,
        "n": 0,
    }
    write(root / "E1.audit.json", audit)
    t = {"id": "E1", "plan": plan, "audit": audit, "attempts": [], "files": []}
    lab = {"trials": [t], "takeover": bridge, "selected": None, "target": None}
    run = {
        "engine": "openlab",
        "status": "completed",
        "seed": seed,
        "dataset": dataset,
        "card": card,
        "lab": lab,
        "rounds": 1,
        "goal": "intervention",
        "validated": [],
        "use_native": True,
        "use_project": True,
        "torch_project": {"checkpoint": None},
        "resources": {"location": "local", "torch": True},
    }
    write(root / "run.json", run)
    return run, source


def test_legacy_native_unscored_case(tmp_path):
    base_study(tmp_path, "diabetes")
    result = check(tmp_path)
    assert not result["ok"] and not result["recomputed"] and result["unscored"] == 1
    assert result["errors"] == ["没有可复算的实验输出"]


def observed(gain, halves):
    return {
        "loss": 2 - gain,
        "benefit": gain,
        "relative_shift": 0.6,
        "output_rms": 0.4,
        "first_order_benefit": -0.1,
        "half_benefits": list(halves),
    }


def probe_study(root, reconstruct=False):
    run, source = base_study(root, "digits_noise" if reconstruct else "iris", reconstruct)
    bridge = run["lab"]["takeover"]
    bridge["native_trace"]["steps"] = 80
    bridge["fit_signals"] = {
        "scope": "fit_train_prefix",
        "rows": 11,
        "target": "input" if reconstruct else "project",
        "loss": 2.0,
    }
    write(root / "takeover.json", bridge)
    contributions = []
    source.update(units={}, methods={})
    for uid, mid, quote in [("U1", "M1", "first"), ("U2", "M2", "second")]:
        unit, method = "Unit " + uid, "Method " + mid
        source["units"][uid] = {
            "id": uid,
            "title": unit,
            "methods": [{"id": mid, "title": method, "evidence": quote}],
        }
        source["methods"][mid] = {"id": mid, "title": method, "definition": quote}
        contributions.append(
            {"unit_id": uid, "method_id": mid, "unit_title": unit, "method_title": method, "role": quote}
        )
    source["unit"] = source["units"]["U1"]
    source["method"] = source["methods"]["M1"]
    write(root / "E1.source.json", source)
    proposal = {
        "diagnosis": "possible bottleneck",
        "alternative": "competing explanation",
        "evidence": ["gradient"],
        "falsifier": "testable outcome",
        "site": "layer",
        "contributions": contributions,
        "synthesis": "paired test",
        "control": "match energy",
        "prediction": "combined",
        "expected": "candidate",
        "action": "retain",
        "probe_code": 'raise AssertionError("do not run")',
        "revision": "after measurement",
    }
    failed = dict(
        proposal,
        measurements={},
        verdict="unavailable",
        action="revise",
        error="first attempt failed",
        predicted_at="2026-12-14T04:05:00+00:00",
        measured_at="2026-12-14T04:05:10+00:00",
    )
    measurements = {
        "site": "layer",
        "rows": 11,
        "target": "input" if reconstruct else "project",
        "baseline_loss": 2.0,
        "baseline_halves": [1.3, 3.5],
        "replay_steps": 80,
        "separation": {"control": 0.1, "a_only": 0.3, "b_only": 0.2},
        "arms": {
            "candidate": observed(0.25, (0.18, 0.33)),
            "control": observed(0.16, (0.12, 0.26)),
            "a_only": observed(0.1, (0, 0.15)),
            "b_only": observed(-0.15, (-0.08, -0.13)),
        },
    }
    observation = dict(
        proposal,
        measurements=measurements,
        verdict="consistent",
        history=[failed],
        predicted_at="2026-12-14T04:05:30+00:00",
        measured_at="2026-12-14T04:05:31+00:00",
    )
    trial = run["lab"]["trials"][0]
    trial["inquiry"] = observation
    trial["files"].append("E1.inquiry.json")
    write(root / "run.json", run)
    write(root / "E1.inquiry.json", observation)
    return run, observation


@pytest.mark.parametrize("reconstruct", [True, False])
def test_only_fit_probes_do_not_count_as_qualifying_scores(tmp_path, reconstruct):
    probe_study(tmp_path, reconstruct)
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    result = check(tmp_path)
    assert not result["ok"] and result["errors"] == ["没有可复算的实验输出"]
    assert result["selected"] is None and result["recomputed"] == 0 and result["unscored"] == 1
    assert len(result["inquiries"]) == 1
    fit = result["inquiries"][0]
    assert fit["id"] == "E1" and fit["role"] == "fit" and fit["scored"] is False
    assert [o["verdict"] for o in fit["observations"]] == ["unavailable", "consistent"]
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize(
    "expected,alternative,verdict",
    [
        ("candidate", (0.35, (0.29, 0.42)), "contradicted"),
        ("candidate", (0.35, (0.29, 0.28)), "mixed"),
        ("candidate", (0.25, (0.18, 0.33)), "mixed"),
        ("candidate", (0.25, (0.22, 0.54)), "mixed"),
        ("control", (0.35, (0.25, 0.42)), "consistent"),
        ("a_only", (0.35, (0.25, 0.42)), "contradicted"),
    ],
)
def test_dominance_is_strict_and_uses_full_and_both_halves(tmp_path, expected, alternative, verdict):
    run, p = probe_study(tmp_path)
    p.update(expected=expected, verdict=verdict)
    p["measurements"]["arms"]["control"] = observed(*alternative)
    write(tmp_path / "run.json", run)
    write(tmp_path / "E1.inquiry.json", p)
    result = check(tmp_path)
    assert result["errors"] == ["没有可复算的实验输出"]
    assert result["inquiries"][0]["observations"][-1]["verdict"] == verdict


def test_an_inferior_prediction_must_also_beat_the_unchanged_model(tmp_path):
    run, p = probe_study(tmp_path)
    gains = p["measurements"]["arms"]
    for i, name in enumerate(gains, 1):
        gains[name] = observed(-i, (-i, -i))
    p["verdict"] = "contradicted"
    write(tmp_path / "run.json", run)
    write(tmp_path / "E1.inquiry.json", p)
    assert check(tmp_path)["errors"] == ["没有可复算的实验输出"]
    # A tie with the original model on one half precludes strict dominance.
    gains["candidate"]["half_benefits"][0] = 0.0
    p["verdict"] = "mixed"
    write(tmp_path / "run.json", run)
    write(tmp_path / "E1.inquiry.json", p)
    assert check(tmp_path)["errors"] == ["没有可复算的实验输出"]


def test_holdout_carries_selected_observation_without_rerunning_it(tmp_path):
    run, p = probe_study(tmp_path)
    target = {"id": "T1", "from": "E1", "inquiry": deepcopy(p)}
    assert verify_inquiry(tmp_path, "T1", target, run["lab"]) is None
    assert not (tmp_path / "T1.inquiry.json").exists()
    target["inquiry"]["verdict"] = "mixed"
    with pytest.raises(ValueError, match="留出"):
        verify_inquiry(tmp_path, "T1", target, run["lab"])


def test_distinct_competitors_winning_different_halves_do_not_contradict(tmp_path):
    run, p = probe_study(tmp_path)
    arms = p["measurements"]["arms"]
    arms["a_only"] = observed(0.4, (0.6, 0.2))
    arms["b_only"] = observed(0.5, (0.1, 0.9))
    p["verdict"] = "mixed"
    write(tmp_path / "run.json", run)
    write(tmp_path / "E1.inquiry.json", p)
    assert check(tmp_path)["errors"] == ["没有可复算的实验输出"]


@pytest.mark.parametrize(
    "scope,field,bad",
    [
        ("measurements", "rows", 12),
        ("measurements", "target", "input"),
        ("measurements", "site", "unknown"),
        ("measurements", "baseline_halves", [1.0]),
        ("measurements", "role", "diagnosis"),
        ("measurements", "replay_steps", 79),
        ("measurements", "separation", {"control": 0.3, "a_only": 0.4, "b_only": -0.1}),
        ("proposal", "role", "target"),
        ("proposal", "eligible", True),
        ("proposal", "expected", "baseline"),
        ("proposal", "verdict", "mixed"),
        ("proposal", "probe_code", ""),
        ("proposal", "contributions", []),
        ("proposal", "measured_at", "2026-12-14T04:05:10+00:00"),
        ("arm", "loss", 1.1),
        ("arm", "benefit", 0.14),
        ("arm", "half_benefits", [0.2, -0.1]),
        ("arm", "relative_shift", -1),
        ("arm", "output_rms", -1),
        ("arm", "first_order_benefit", True),
        ("old", "verdict", "consistent"),
        ("old", "action", "retain"),
        ("old", "error", ""),
        ("old", "history", [{}]),
        ("old", "measured_at", "2026-12-14T04:05:35+00:00"),
        ("contribution", "unit_id", "U3"),
        ("contribution", "method_id", "M1"),
        ("contribution", "method_title", "wrong attribution"),
    ],
)
def test_corrupt_probe_is_detected_even_if_both_records_change(tmp_path, scope, field, bad):
    run, p = probe_study(tmp_path)
    observations = {
        "measurements": p["measurements"],
        "arm": p["measurements"]["arms"]["candidate"],
        "proposal": p,
        "old": p["history"][0],
        "contribution": p["contributions"][1],
    }
    observations[scope][field] = bad
    write(tmp_path / "run.json", run)
    write(tmp_path / "E1.inquiry.json", p)
    result = check(tmp_path)
    assert not result["ok"] and result["selected"] is None and not result["recomputed"]
    assert "E1 · 拟合区探查" in result["errors"][0]


@pytest.mark.parametrize(
    "fault",
    [
        "missing_arm",
        "extra_arm",
        "apparent_gain",
        "relation",
        "old_source",
        "missing",
        "dangling",
        "mismatch",
        "promotion",
        "replace_baseline",
    ],
)
def test_archive_lineage_and_promotion(tmp_path, fault):
    run, p = probe_study(tmp_path)
    arms = p["measurements"]["arms"]
    if fault == "missing_arm":
        del arms["a_only"]
    elif fault == "extra_arm":
        arms["extra"] = arms["control"].copy()
    elif fault == "apparent_gain":
        # Tiny round-off may not turn an exact tie into a win.
        arms["candidate"]["loss"] = 2.0
        arms["candidate"]["benefit"] = 1e-14
        arms["a_only"] = arms["control"] = arms["b_only"]
    elif fault == "relation":
        src_path = tmp_path / "E1.source.json"
        src = json.loads(src_path.read_text("utf8"))
        src["units"]["U2"]["methods"][0]["evidence"] = "  "
        write(src_path, src)
    elif fault == "old_source":
        p["history"][0]["contributions"] = [
            dict(p["contributions"][1], method_id="M1", method_title="Method M1")
        ]
    elif fault == "dangling":
        del run["lab"]["trials"][0]["inquiry"]
    elif fault == "promotion":
        run["lab"]["trials"][0]["audit"].update(eligible=True, validity="V", direction=1, n=11)
        write(tmp_path / "E1.audit.json", run["lab"]["trials"][0]["audit"])
    elif fault == "replace_baseline":
        p["measurements"]["baseline_loss"] += 1
        for arm in arms.values():
            arm["loss"] += 1
    path = tmp_path / "E1.inquiry.json"
    if fault == "missing":
        path.unlink()
    elif fault == "mismatch":
        p["diagnosis"] = "changed"
    else:
        write(path, p)
    write(tmp_path / "run.json", run)
    result = check(tmp_path)
    assert not result["ok"] and not result["recomputed"] and result["selected"] is None
    assert result["errors"] and "E1" in result["errors"][0]
