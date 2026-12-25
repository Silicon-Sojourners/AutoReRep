"""Identity of the split, rather than incidental files, determines the available tests."""

import numpy as np
import pytest

from autorerep.local import Workspace, save_json
from autorerep.openlab import registered, cycle, decision_hub
from autorerep.openlab.repoagent import Start, create_study


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREREP_KB", "")
    ws = Workspace(tmp_path)
    root = ws.home / "projects" / "fixture"
    (root / "source").mkdir(parents=True)
    (root / "source" / "pretrained.py").write_text("def baseline(X,y,Q): return Q")
    description = dict(
        title="Series",
        model="model",
        dataset="paired",
        metric="mae",
        higher=False,
        unit="days",
        data_note="Original forecast",
        goal="Lower MAE",
    )
    save_json(root / "descriptor.json", description)
    n = 260
    roles = np.repeat(["fit", "pilot", "diagnosis", "target"], [60, 10, 140, 50])
    X = np.arange(2 * n, dtype=float).reshape(n, 2)
    groups = np.arange(n)
    data = dict(X=X, y=X + 0.5, groups=groups)
    for role in ["fit", "target"]:
        np.savez(root / f"{role}.npz", **{k: v[roles == role] for k, v in data.items()})
    np.savez(root / "data.npz", role=roles, **data)
    return ws, root, description


def create(ws):
    return create_study(
        ws,
        "fixture",
        Start(goal="Lower MAE", rounds=4, gpu=False),
        workbench={"intent": "intervene"},
    )


def test_extra_archive_does_not_register_more_labels(inputs):
    ws, root, desc = inputs
    registered.register(root)
    s = create(ws)
    base = ws.folder(s["id"])
    assert s["study_results"]["train_count"] == 60 and not s["panels"]
    assert not (base / "private/data.npz").exists()
    assert not (base / "explore/pilot.npz").exists()


def test_explicit_independent_contract_reuses_formal_engine(inputs):
    ws, root, desc = inputs
    save_json(root / "descriptor.json", dict(desc, panel_contract="original-four-way"))
    registered.register(root)
    s = create(ws)
    base = ws.folder(s["id"])
    assert s["hub"]["protocol"] == "original-four-way"
    assert not s.get("study_results") and s["hypothesis_panels"] > 0 and s["panels"] > 0
    p = np.load(base / "private/P1.npy")
    e = np.load(base / "private/E1.npy")
    t = np.load(base / "private/T1.npy")
    assert not set(p).intersection(e) and not set(t).intersection(np.r_[p, e])
    assert len(t) == 50 and np.all(t >= 210)
    assert not (base / "explore/target.npz").exists()
    with np.load(base / "explore/fit.npz") as f:
        assert len(f["y"]) == 60


def test_relabelled_or_reordered_fit_cannot_enter_formal_mode(inputs):
    _, root, desc = inputs
    save_json(root / "descriptor.json", dict(desc, panel_contract="original-four-way"))
    with np.load(root / "fit.npz") as d:
        swapped = {k: d[k][::-1] for k in d.files}
    np.savez(root / "fit.npz", **swapped)
    with pytest.raises(ValueError, match="Original fit"):
        registered.register(root)


def test_legacy_benchmark_and_formal_receipts_have_distinct_meanings():
    s = {"active_hypothesis": "H1", "validated": []}
    decision_hub.start(s)
    t = {"id": "D1", "hypothesis": "H1", "direction_check": {"mismatch": 3}}
    decision_hub.benchmark(s, t)
    rows = s["hub"]["decisions"]
    assert rows[-1]["action"] == "repair" and "freeze" not in rows[-1]["allowed"]
    decision_hub.benchmark(
        s, dict(groups=23, delta=0.1, low=0.03, high=0.2), final=True
    )
    assert rows[-1]["level"] == "D" and not rows[-1]["gate"] and not s["validated"]


def test_formal_evidence_rechecks_prior_parent_on_conflict():
    h = dict(id="H1", site="output", observations=["O1"])
    s = dict(
        hypotheses=[h],
        commands=[dict(returncode=0, output="x", executed_files=["src.py"])],
        grounding={"observations": [dict(id="O1", sites=["output"], command=1)]},
        validated=[],
        evidence=[],
    )
    decision_hub.start(s)
    p = dict(
        id="P1",
        kind="hypothesis",
        validity="V",
        level="F",
        direction=1,
        gate=True,
        site="output",
        hypothesis="H1",
        summary="registered",
        telemetry=[dict(stage="diagnosis", executed_files=["src.py"])],
    )
    s["evidence"].append(p)
    decision_hub.panel(s, p)
    assert s["hub"]["decisions"][0]["gate"] and cycle.can_intervene(s, p)
    assert "validate" not in s["hub"]["decisions"][0]["allowed"]
    s["evidence"].append(dict(p, id="P2", direction=-1))
    assert not cycle.can_intervene(s, p)


@pytest.mark.parametrize(
    "low,high,mean,positive,direction",
    [
        (-0.05, -0.02, -0.03, 0, -1),
        (0.01, 0.08, 0.04, 1, None),
        (0.01, 0.08, 0.04, 2, 1),
    ],
)
def test_primary_is_never_the_development_seed(low, high, mean, positive, direction):
    rep = dict(
        n=2,
        mean=mean,
        low=low,
        high=high,
        positive=positive,
        all_supported=positive == 2,
    )
    s = dict(active_hypothesis="H1", benchmark={"seed_review": {"replication": rep}})
    decision_hub.start(s)
    row = decision_hub.benchmark(
        s, dict(groups=45, delta=0.6, low=0.3, high=0.8), final=True
    )
    assert row["audit"]["delta"] == mean and row["direction"] == direction
    assert row["audit"]["scope"] == "replication" and row["gate"] is False


def test_defect_cannot_be_overridden_by_an_interval():
    s = dict(active_hypothesis="H1")
    decision_hub.start(s)
    row = decision_hub.benchmark(
        s,
        dict(
            groups=30, delta=0.1, low=0.02, high=0.2, direction_check={"mismatch": True}
        ),
        final=True,
    )
    assert row["validity"] == "X" and row["direction"] is None


def test_revisit_keeps_previous_decision_and_unrelated_branch_intact():
    s = {
        "hub": {
            "status": "exploring",
            "decisions": [
                {"id": "J1", "evidence": "P1", "choice": "revise"},
                {"id": "J2", "evidence": "P2"},
            ],
        }
    }
    decision_hub.follow(
        s, "validate", "earlier eligible result", "H1", parent="P1", selected="D1"
    )
    first, last = s["hub"]["decisions"]
    assert first["choice"] == "revise" and first["revisits"][0]["selected"] == "D1"
    assert first["revisits"][0]["after"] == "J2" and "choice" not in last


@pytest.mark.parametrize("edit", ["code", "modules", "result", "protocol", "forecast"])
def test_refuse_selection_drift_before_any_target_access(tmp_path, edit):
    from types import SimpleNamespace
    from autorerep.openlab.registered_agent import _verify_selection

    chosen = dict(
        id="D2",
        code="first",
        hypothesis="H1",
        units=["m"],
        modules={},
        result={"n": 5},
        protocol={"stage": "fit"},
    )
    s = {
        "study_results": {"higher": True, "forecast": "improvement"},
        "project": {"metric": "top1"},
    }
    agent = SimpleNamespace(s=s, base=tmp_path)
    s["study_results"]["target_protocol"] = decision_hub.seal(s, chosen, True)
    save_json(
        tmp_path / "private" / "D2-protocol.json",
        {k: v for k, v in chosen.items() if k != "result"},
    )
    save_json(tmp_path / "private" / "D2.json", chosen)
    _verify_selection(agent, chosen)
    if edit == "forecast":
        s["study_results"]["forecast"] = "post hoc"
    else:
        chosen[edit] = "changed"
    with pytest.raises(ValueError, match="original measured"):
        _verify_selection(agent, chosen)
