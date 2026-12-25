"""Recompute editorial facts without invoking study code or opening a target panel."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autorerep.local import save_json
from autorerep.openlab import registered
from autorerep.openlab.score_audit import score_facts, score_inputs


def panel(folder, metric, y, before, after):
    private = folder / "private"
    raw = private / "predictions"
    raw.mkdir(parents=True)
    (folder / "explore").mkdir()
    x, g = np.zeros((len(y), 1)), np.arange(len(y))
    np.savez(folder / "explore/fit.npz", X=x, y=y, groups=g)
    np.save(raw / "reference-fit.npy", before)
    np.save(raw / "D1.npy", after)
    result = registered.metric_module(metric).compare(
        metric, x, y, before, after, g, final=False
    )
    result.update(n=len(y), n_groups=len(y), partitions=3, scope="cross_fit")
    trial = {
        "id": "D1",
        "result": result,
        "code": "raise RuntimeError('never execute')",
    }
    save_json(private / "D1.json", trial)
    return {
        "study_results": {
            "metric": metric,
            "higher": metric != "mae",
            "unit": "°C" if metric == "mae" else "%",
            "trials": [trial],
            "train_count": len(y),
        },
        "evidence": [{"id": "E1", "direction_id": "D1", "stage": "fit"}],
        "hub": {
            "decisions": [{"id": "J1", "trial": "D1", "evidence": "E1", "audit": {}}]
        },
    }


@pytest.fixture
def fit(tmp_path):
    y = np.tile([5.0, 4.0, 3.0, 2.0], (12, 1))
    return panel(tmp_path, "mae", y, y + 2, y + [3.0, 0.0, 0.0, 0.0])


def test_fit_replay_separates_gain_guard_and_relative_change(tmp_path, fit):
    original = deepcopy(fit)
    facts = score_facts(tmp_path, fit)["E1"]
    assert facts["basis_key"] == "recomputed" and not facts["issues"]
    assert facts["gain"] == 1.25 and facts["gain_unit"] == "°C"
    assert facts["relative_reduction_percent"] == 62.5
    assert facts["fold_gains"] == [1.25] * 3
    assert not facts["guard_ok"] and facts["details"]["peak_mae"] == [2, 3]
    assert facts["interval"] == [1.25, 1.25]
    assert "never execute" not in json.dumps(facts)
    assert fit == original


def test_bad_journal_and_audit_cannot_replace_the_scored_pair(tmp_path, fit):
    fit["study_results"]["trials"][0]["result"]["candidate"] = 0.0
    fit["hub"]["decisions"][0]["audit"] = {
        "gain": -1.25,
        "guard_ok": True,
        "fold_gains": [2.0],
    }
    fit["evidence"][0].update(n=6, direction=1)
    facts = score_facts(tmp_path, fit)["E1"]
    assert facts["candidate"] == 0.75 and facts["conflict"]
    for key in ("receipt", "gain", "guard_ok", "fold_gains", "sample", "direction"):
        assert key in str(facts["issues"])


def test_prediction_changes_then_removed_artifacts_degrade_coverage(tmp_path, fit):
    stamp = score_inputs(tmp_path, fit)
    path = tmp_path / "private/predictions/D1.npy"
    np.save(path, np.zeros((1,)))
    assert score_inputs(tmp_path, fit) != stamp
    facts = score_facts(tmp_path, fit)["E1"]
    assert facts["conflict"] and facts["basis_key"] == "receipt"
    path.unlink()
    assert score_facts(tmp_path, fit)["E1"]["basis_key"] == "receipt"
    (tmp_path / "private/D1.json").unlink()
    assert score_facts(tmp_path, fit)["E1"]["basis_key"] == "record"
    del fit["study_results"]["trials"][0]["result"]
    assert score_facts(tmp_path, fit)["E1"]["basis_key"] == "unavailable"


def test_target_only_receipt_no_numpy_or_target_panel_access(
    tmp_path, fit, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("Attempted to load data in a target receipt check")

    monkeypatch.setattr(np, "load", forbidden)
    fit["evidence"] = [{"id": "I1", "stage": "target", "direction_id": "D1"}]
    assert not score_inputs(tmp_path, fit) and not score_facts(tmp_path, fit)
    final = {
        "baseline": 60.0,
        "candidate": 61.5,
        "n": 12,
        "scope": "target",
        "interval": [1, 2],
    }
    fit["study_results"].update(
        selected="D1", final=final, metric="top1", higher=True, unit="%"
    )
    save_json(tmp_path / "private/I1.json", {"selected": "D1", "result": final})
    assert [r[0] for r in score_inputs(tmp_path, fit)] == ["private/I1.json"]
    facts = score_facts(tmp_path, fit)["I1"]
    assert facts["basis_key"] == "receipt" and not facts["conflict"]
    assert facts["gain_unit"] == "percentage points" and facts["gain"] == 1.5
    fit["study_results"]["selected"] = "D2"
    assert score_facts(tmp_path, fit)["I1"]["conflict"]


def test_pooled_iou_distinct_from_diagnostic_mean_and_area(tmp_path):
    y = np.zeros((12, 2, 2), dtype=int)
    y[:, 0, 0] = 1
    before = y.astype(float)
    before[3] = 0.5
    after = before.copy()
    after[3, 1] = 0.0
    s = panel(tmp_path, "miou", y, before, after)
    facts = score_facts(tmp_path, s)["E1"]
    info = facts["segmentation"]
    by_image = info["diagnostic_only_mean_per_image_mIoU_percent"]
    assert by_image[0] != pytest.approx(facts["baseline"])
    assert "Pool" in info["official"]
    area = info["largest_baseline_foreground_excess"]
    assert area["fit_row_zero_based"] == 3 and area["truth_fraction"] == 0.25
    assert area["baseline_fraction"] == 1 and area["candidate_fraction"] == 0.5


def test_invalid_ids_cannot_select_paths(tmp_path, fit):
    fit["evidence"][0]["direction_id"] = "../I1"
    fit["study_results"]["trials"][0]["id"] = "../I1"
    assert not score_inputs(tmp_path, fit) and not score_facts(tmp_path, fit)
