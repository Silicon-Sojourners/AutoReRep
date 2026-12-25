"""Only saved arrays and public counts cross the replay boundary."""

import json

import numpy as np
import pytest

from autorerep.local import save_json
from autorerep.openlab import (
    discrimination,
    hub_probes,
    hub_synthesis,
    registered,
    research_kernel,
    research_record,
)
from tools.replay_inquiry import replay


def fit(root):
    (root / "explore").mkdir()
    (root / "private/predictions").mkdir(parents=True)
    x = np.arange(36)[:, None]
    y = np.tile([5.0, 4.0, 3.0, 2.0], (len(x), 1))
    groups = np.arange(len(x))
    np.savez(root / "explore/fit.npz", X=x, y=y, groups=groups)
    return x, y, groups


def test_read_only_v1_recomputes_fit_and_detects_changed_output(tmp_path, monkeypatch):
    x, y, groups = fit(tmp_path)
    raw = tmp_path / "private/predictions"
    np.save(raw / "reference-fit.npy", y + 2)
    np.save(raw / "D1.npy", y + 1)
    result = registered.metric_module("mae").compare(
        "mae", x, y, y + 2, y + 1, groups, final=False
    )
    result.update(n=len(x), n_groups=len(x), scope="cross_fit")
    row = {"id": "D1", "code": "NEVER RUN OR EXPOSE THIS"}
    save_json(tmp_path / "private/D1-protocol.json", row)
    row.update(result=result)
    save_json(tmp_path / "private/D1.json", row)
    save_json(
        tmp_path / "run.json",
        {
            "id": tmp_path.name,
            "study_results": {"metric": "mae", "higher": False, "trials": [row]},
            "cards": {"a/b": {"relation_id": "link", "relation": "p2"}},
        },
    )
    load = np.load

    def fit_only(file, **kwargs):
        assert file.name in {"fit.npz", "D1.npy", "reference-fit.npy"}
        return load(file, **kwargs)

    monkeypatch.setattr(np, "load", fit_only)
    before = {f: f.stat().st_mtime_ns for f in tmp_path.rglob("*")}
    report = replay(tmp_path)
    assert before == {f: f.stat().st_mtime_ns for f in tmp_path.rglob("*")}
    assert (
        report["counts"]["fit_recomputed"]
        == report["counts"]["recorded_unspecified"]
        == 1
    )
    assert "NEVER" not in json.dumps(report) and tmp_path.name not in json.dumps(report)
    np.save(raw / "D1.npy", y + 3)
    assert replay(tmp_path)["failed_runs_by_first_issue"] == {"fit": 1}


@pytest.mark.parametrize(
    "changed", [None, "trace", "premise", "comparison", "synthesis"]
)
def test_v2_replay_uses_saved_arms_and_typed_steps(tmp_path, changed):
    _, _, groups = fit(tmp_path)
    s = {
        "id": tmp_path.name,
        "grounding": {"version": 1},
        "commands": [{"returncode": 0}],
        "events": [],
        "updated_at": "start",
        "hub": {"decisions": [{"id": "J1"}]},
    }
    research_kernel.start(s)
    research_record.checkpoint(s)
    save_json(
        tmp_path / "K1/protocol.json",
        {
            "id": "K1",
            "readout": {},
            "status": "unresolved",
            "minimum": 0,
            "maximum": 2,
        },
    )
    receipt = {"command_id": 1, "output": "1", "returncode": 0}
    save_json(tmp_path / "K1/receipt.json", receipt)
    k = hub_probes.assess_premise(tmp_path / "K1")
    save_json(tmp_path / "K1/audit.json", k)
    s["prerequisites"] = [k]
    q = {
        "id": "Q1",
        "version": 1,
        "hypothesis": "H1",
        "rival": "H2",
        "margin": 0.1,
        "primary_prediction": "higher",
        "rival_prediction": "lower",
        "program": "NEVER EXPOSE",
    }
    save_json(tmp_path / "private/Q1.json", q)
    probe = tmp_path / "private/Q1.npz"
    np.savez(probe, left=groups + 1, right=groups, row=groups)
    q.update(result=discrimination.read_comparison(tmp_path, q), status="measured")
    s["inquiry_log"]["comparisons"].append(q)
    j = {
        "id": "J1",
        "synthesis": {
            "arms": ["ref", "a", "b", "both"],
            "scope": "fit",
            "metric": "units",
            "minimum": 0.1,
            "direction": "positive",
            "reduction": "mean",
        },
    }
    folder = tmp_path / "J1"
    save_json(folder / "protocol.json", j)
    save_json(folder / "receipt.json", receipt)
    rows = np.repeat(groups[:, None], 4, axis=1)
    np.savez(folder / "reading.npz", rows=rows, values=rows + [1, 2, 3, 5])
    j.update(source=1, measurement=hub_synthesis.assess(folder))
    save_json(folder / "audit.json", j)
    s["hub"]["syntheses"] = [j]
    research_record.checkpoint(s)
    if changed == "trace":
        s["inquiry_log"]["timeline"][0]["event"] = 10
    elif changed == "premise":
        save_json(tmp_path / "K1/receipt.json", dict(receipt, output="9"))
    elif changed == "comparison":
        np.savez(probe, left=groups - 1, right=groups, row=groups)
    elif changed == "synthesis":
        np.savez(folder / "reading.npz", rows=rows, values=rows)
    save_json(tmp_path / "run.json", s)
    summary = replay(tmp_path)
    if changed:
        assert summary["failed_runs_by_first_issue"] == {changed: 1}
    else:
        assert not summary["failed_runs_by_first_issue"]
        counts = summary["counts"]
        assert counts["as_of_steps"] == 2 and counts["typed_nodes"] == 3
        assert (
            counts["premises_recomputed"]
            == counts["comparisons_recomputed"]
            == counts["syntheses_recomputed"]
            == 1
        )
