"""Controlled score fixtures for the offline reader. No prediction code is executed."""

import json

import numpy as np
import pytest

from autorerep.openlab import measure
from autorerep.openlab.workflow import frozen
from tools.check_open_study import check


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")


def fixture(root, upload=None):
    seed = 79
    dataset = "npz" if upload else "diabetes"
    card, parts = measure.prepare(dataset, seed, upload)
    parts["diagnosis-1"] = parts.pop("diagnosis")
    card["panels"] = 1
    save(root / "task-v1.json", card)
    save(root / "roles.json", {k: v["index"].tolist() for k, v in parts.items()})
    plan = dict(
        unit_id="example",
        method_id="M",
        source="example",
        metric="mse",
        margin=0.0,
        operator=">=",
        threshold=0.0,
    )
    source = dict(unit=dict(id="example", methods=[dict(id="M", evidence="example")]), method=dict(id="M"))
    save(root / "E1.design.json", plan)
    save(root / "E1.source.json", source)
    code = 'raise AssertionError("Reading a record must never execute this file.")\n'
    (root / "E1.v1.py").write_text(code, encoding="utf8")
    save(root / "E1.v1.review.json", dict(approved=True))
    save(
        root / "E1.v1.pilot.json", dict(type="Prerequisite", role="pilot", seed=seed, plan=plan, code=code)
    )
    save(root / "E1.v1.pilot.result.json", dict(passed=True, batch_check=True, diagnostics=dict(probe=1.0)))
    lab = dict(trials=[], selected="E1")
    for key, role in (("E1", "diagnosis-1"), ("T1", "target")):
        trial = dict(
            id=key, plan=plan, attempts=[dict(version=1, code=code)], diagnostics=dict(probe=1.0), files=[]
        )
        target = key == "T1"
        if target:
            trial["from"] = "E1"
            lab["target"] = trial
            save(root / "target.started.json", dict(protocol=key))
        else:
            lab["trials"].append(trial)
        y = parts[role]["y"]
        frozen(root, trial, dataset, seed, role, parts[role]["index"].tolist(), 1)
        raw = dict(candidate=y + 1, baseline=y + 2, control=y + 3, probe=np.array(1.0))
        np.savez(root / f"{key}.outputs.npz", **raw)
        result = measure.audit(raw, y, card, "mse", 0.0, seed, target=target)
        result["checks"][:0] = [dict(passed=True), dict(passed=True)]
        result["id"] = key
        trial["audit"] = result
        save(root / f"{key}.audit.json", result)
    run = dict(
        engine="openlab",
        status="completed",
        seed=seed,
        dataset=dataset,
        card=card,
        lab=lab,
        rounds=1,
        goal="intervention",
        validated=["D1"],
    )
    save(root / "run.json", run)
    return run


def test_recompute_keeps_existing_artifacts_read_only(tmp_path):
    fixture(tmp_path)
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    report = check(tmp_path)
    assert report["ok"], report["errors"]
    assert report["recomputed"] == 2 and report["selected"] == "E1"
    assert [row["level"] for row in report["trials"]] == ["F", "A"]
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == before


def test_duplicate_count_can_be_missing_only_in_legacy_cards(tmp_path):
    run = fixture(tmp_path)
    run["card"]["duplicate_rows"] = 12
    for expected in (False, True):
        save(tmp_path / "run.json", run)
        save(tmp_path / "task-v1.json", run["card"])
        assert check(tmp_path)["ok"] is expected
        run["card"].pop("duplicate_rows", None)


def test_npz_requires_original_input(tmp_path):
    upload = tmp_path / "raw.npz"
    role = np.repeat(["fit", "pilot", "diagnosis", "target"], [100, 20, 40, 40])
    np.savez(upload, X=np.arange(600).reshape(200, 3), y=np.arange(200), task="regression", role=role)
    fixture(tmp_path, upload)
    missing = check(tmp_path)
    assert not missing["ok"] and "--input" in missing["errors"][0]
    assert check(tmp_path, upload)["ok"]
    np.savez(upload, X=np.arange(600).reshape(200, 3), y=np.arange(200) + 50, task="regression", role=role)
    assert not check(tmp_path, upload)["ok"]


@pytest.mark.parametrize("fault", ["raw", "role", "family", "code", "paired", "selection", "missing"])
def test_reader_reports_mismatched_artifacts(tmp_path, fault):
    run = fixture(tmp_path)
    if fault == "raw":
        path = tmp_path / "T1.outputs.npz"
        with np.load(path, allow_pickle=False) as z:
            raw = dict(z)
        raw["candidate"] += 0.4
        np.savez(path, **raw)
    elif fault == "role":
        path = tmp_path / "roles.json"
        roles = json.loads(path.read_text("utf8"))
        roles["target"][0] = roles["fit"][0]
        save(path, roles)
    elif fault == "family":
        path = tmp_path / "E1.protocol.json"
        p = json.loads(path.read_text("utf8"))
        p["family_size"] = 2
        save(path, p)
    elif fault == "code":
        (tmp_path / "E1.v1.py").write_text("pass\n", encoding="utf8")
    elif fault == "paired":
        review = run["lab"]["target"]["audit"]
        review["comparisons"][1]["low"] += 1
        save(tmp_path / "T1.audit.json", review)
        save(tmp_path / "run.json", run)
    elif fault == "selection":
        run["lab"]["selected"] = None
        save(tmp_path / "run.json", run)
    else:
        (tmp_path / "T1.outputs.npz").unlink()
    result = check(tmp_path)
    assert not result["ok"] and result["errors"]


def test_no_scores_does_not_pass(tmp_path):
    run = fixture(tmp_path)
    unscored = dict(id="E1", validity="X", direction=None, scores={}, eligible=False, n=0)
    run["lab"].update(target=None, selected=None)
    run["lab"]["trials"][0]["audit"] = unscored
    run["validated"] = []
    (tmp_path / "E1.outputs.npz").unlink()
    save(tmp_path / "E1.audit.json", unscored)
    save(tmp_path / "run.json", run)
    result = check(tmp_path)
    assert not result["ok"] and result["unscored"] == 1 and result["recomputed"] == 0


def test_invalid_target_reproduced_without_admitting_result(tmp_path):
    run = fixture(tmp_path)
    out = tmp_path / "T1.outputs.npz"
    with np.load(out) as f:
        raw = dict(f)
    raw["control"] = raw["candidate"].copy()
    np.savez(out, **raw)
    card, parts = measure.prepare(run["dataset"], run["seed"])
    bad = measure.audit(raw, parts["target"]["y"], card, "mse", 0.0, run["seed"], target=True)
    bad["id"] = "T1"
    bad["checks"][:0] = [dict(passed=True), dict(passed=True)]
    run["lab"]["target"]["audit"] = bad
    run["validated"] = []
    save(tmp_path / "T1.audit.json", bad)
    save(tmp_path / "run.json", run)
    result = check(tmp_path)
    assert result["ok"] and result["invalid_reproduced"] == 1 and result["recomputed"] == 1
    bad["summary"] = "override"
    save(tmp_path / "T1.audit.json", bad)
    save(tmp_path / "run.json", run)
    assert not check(tmp_path)["ok"]
