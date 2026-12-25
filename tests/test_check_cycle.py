"""Read-only workbench log checks. No network, model clients or project imports."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autorerep.local import save_json, timestamp
from autorerep.openlab import cycle as workbench
from autorerep.openlab import extension, findings, repoexec, repojudge
from tools import check_cycle as check


@pytest.fixture
def cycle(tmp_path):
    rid = "c" * 32
    p = tmp_path / "runs" / rid
    (p / "original").mkdir(parents=True)
    (p / "original" / "model.py").write_text(
        "raise AssertionError('Do not execute')", encoding="utf8"
    )
    source = {
        "id": "fixture",
        "title": "Source",
        "metric": "mse",
        "holdout_used": False,
    }
    cmd = "python probe.py"
    out = {
        "returncode": 0,
        "device": "NVIDIA GeForce RTX 3060",
        "peak_mb": 0.0,
        "cuda_peaks_mb": [0.0],
        "output": "norm 0.31\n",
        "executed_files": ["model.py"],
    }
    detail = (
        json.dumps({"command": cmd}) + "\n\n" + json.dumps({**out, "command_id": 1})
    )
    obs = {
        "id": "O1",
        "source": cmd,
        "output": out["output"],
        "command": 1,
        "device": out["device"],
    }
    card = {
        "version": 1,
        "task": {"objective": "Target"},
        "metric": "mse",
        "observations": [obs],
    }
    state = {
        "id": rid,
        "status": "running",
        "stage": "Exploration",
        "usage": {"requests": 3, "tokens": 120},
        "goal": "Target",
        "project": source,
        "grounding": card,
        "task_cards": [card],
        "prerequisites": [],
        "hypothesis_panels": 1,
        "panels": 1,
        "calls": [
            {"model": "fixture", "role": "Grounding", "tools": ["shell"], "tokens": 40},
            {
                "model": "fixture",
                "role": "Exploration",
                "tools": ["hypothesize"],
                "tokens": 80,
            },
        ],
        "events": [
            {"role": "Grounding", "tool": "shell", "summary": "Shell", "detail": detail}
        ],
        "commands": [dict(command=cmd, **out)],
        "evidence": [],
        "hypotheses": [],
        "routes": [],
        "evaluations": [],
        "review_pending": "",
    }
    save_json(p / "brief.json", {"goal": "Target", "source": source})
    save_json(p / "task-v1.json", card)
    return p, state


def test_pending_counts_recorded_commands_but_not_visible_gpu_as_use(
    cycle, monkeypatch
):
    root, study = cycle
    save_json(root / "run.json", study)
    original = Path.open

    def guard(path, *a, **kw):
        if {"T1", "private", "projects"} & set(path.parts):
            pytest.fail("No unused target access")
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, "open", guard)
    result = check.verify(root)
    assert result["calls"]["requests_without_reply"] == 1
    assert result["calls"]["stages"] == ["Grounding", "Exploration"]
    assert result["observations"][0]["command_id"] == 1
    assert result["shell"]["linked"] == 1
    assert result["shell"]["cuda_commands"] == []
    assert result["shell"]["author_paths"] == ["model.py"]
    assert result["tests"] == result["trials"] == []


@pytest.mark.parametrize(
    "field", ["receipt", "role", "source", "usage", "peaks", "holdout", "observation"]
)
def test_changed_receipt_or_unregistered_target_is_rejected(cycle, field):
    root, s = cycle
    if field == "receipt":
        s["commands"][0]["output"] = "changed"
    if field == "role":
        s["events"][0]["role"] = "Exploration"
    if field == "source":
        s["project"]["title"] = "Different"
    if field == "usage":
        s["usage"]["tokens"] += 1
    if field == "peaks":
        c = s["commands"][0]
        c["peak_mb"] = 128.0
        s["events"][0]["detail"] = (
            json.dumps({"command": c["command"]})
            + "\n\n"
            + json.dumps(
                {**{k: v for k, v in c.items() if k != "command"}, "command_id": 1}
            )
        )
    if field == "holdout":
        s["evaluations"].append({"id": "T1"})
    if field == "observation":
        s["grounding"]["observations"][0]["command"] = 99
        save_json(root / "task-v1.json", s["grounding"])
    save_json(root / "run.json", s)
    with pytest.raises(ValueError):
        check.verify(root)


def test_unresolved_prerequisite_does_not_masquerade_as_observation(cycle):
    root, s = cycle
    s["calls"][1]["tools"] = ["prerequisite"]
    s["commands"].append(
        {"command": "python probe.py", "returncode": 1, "output": "failure"}
    )
    k = {
        "id": "K1",
        "status": "unresolved",
        "condition": "check",
        "minimum": 0.0,
        "maximum": 1.0,
        "command": "python probe.py",
    }
    save_json(root / "K1" / "protocol.json", k)
    k["source"] = 2
    save_json(root / "K1" / "audit.json", k)
    s["prerequisites"].append(k)
    s["status"] = "error"
    save_json(root / "run.json", s)
    result = check.verify(root)
    assert result["shell"]["failed"] == 1
    assert result["shell"]["linked"] == 2
    assert len(result["observations"]) == 1


def test_pretrained_files_must_match_the_study_brief(cycle):
    root, s = cycle
    (root / "weights").mkdir()
    model = root / "weights" / "example.safetensors"
    model.write_bytes(b"fake-bytes")
    info = {
        "weights": [model.name],
        "bytes": model.stat().st_size,
        "baseline": {"metric": "mse", "value": 2.3, "n": 12, "parameters": 128},
    }
    s["project"]["pretrained"] = info
    save_json(root / "baseline.json", info["baseline"])
    save_json(root / "brief.json", {"goal": s["goal"], "source": s["project"]})
    save_json(root / "run.json", s)
    assert check.verify(root)["pretrained"]["baseline"] == info["baseline"]
    model.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Pretrained bytes"):
        check.verify(root)


def test_matching_load_receipt_is_separate_from_gpu_use():
    item = {
        "stage": "target",
        "returncode": 0,
        "device": "cpu",
        "peak_mb": None,
        "checkpoint_loaded": True,
        "loaded_parameters": 128,
    }
    result = check.telemetry([item], {}, {}, ["target"])
    assert result["checkpoint_loaded"] and result["peak_mb"] is None
    item["loaded_parameters"] = 0
    with pytest.raises(ValueError, match="Checkpoint receipt"):
        check.telemetry([item], {}, {}, ["target"])


@pytest.mark.parametrize("explicit_axis", [True, False])
def test_control_exposure_surfaces_collapsed_intervention_without_classifying_it(
    tmp_path, explicit_axis
):
    specialist = np.array([[0.0, 1.0], [1.0, 2.0]])
    a = specialist[:, None] if explicit_axis else specialist
    b = a.copy()
    b[1] += 1e-5
    path = tmp_path / "recorded.npz"
    np.savez(
        path,
        specialist=specialist,
        confirmation=specialist + 2,
        baseline=specialist + 3,
        control=a,
        control_reference=b,
    )
    [result] = check.control_exposure(path, 1)
    assert result["exact_matches"] == {"A": "specialist"}
    assert result["changed_rows"] == 1
    assert result["mean_abs_change"] == pytest.approx(5e-6)
    assert result["max_abs_change"] == pytest.approx(1e-5)
    assert "validity" not in result


def test_new_control_and_task_preview_arithmetic(cycle):
    _, s = cycle
    report = {
        "control_review": {
            "pairs": [
                {
                    "name": "control_1",
                    "difference": 0.25,
                    "tolerance": 0.01,
                    "noise_scale": None,
                }
            ]
        },
        "readings": {"control_1": {"mean": 0.25, "tolerance": 0.01}},
        "task_preview": {
            "metric": "mse",
            "scores": {
                "specialist": {"mse": 3.0, "mae": 1.5},
                "baseline": {"mse": 4.0, "mae": 1.4},
            },
            "gains": {"mse": 1.0, "mae": -0.1},
            "guard_declines": ["mae"],
        },
    }
    feedback = check.fit_diagnostics(s, {}, report)
    assert feedback["task_preview"]["guard_declines"] == ["mae"]
    report["task_preview"]["guard_declines"] = []
    with pytest.raises(ValueError, match="guard declines"):
        check.fit_diagnostics(s, {}, report)
    report["control_review"]["pairs"][0]["difference"] = 0.0
    with pytest.raises(ValueError, match="control review difference"):
        check.fit_diagnostics(s, {}, report)


def test_extension_metadata_does_not_load_labels_or_inputs(
    cycle, tmp_path, monkeypatch
):
    root, s = cycle
    source = tmp_path / "projects" / "fixture"
    source.mkdir(parents=True)
    x = np.arange(60)
    np.savez(
        source / "data.npz",
        X=x,
        y=x,
        role=np.repeat(repojudge.ROLES, [12, 4, 28, 16]),
        groups=x,
    )
    repojudge.setup(source, root, 2, "mse")
    private = root / "private"
    (private / "E2.npy").rename(private / "P1.npy")
    stage = tmp_path / "supplemental-panels" / "fixture"
    save_json(
        stage / "manifest.json",
        {
            "project": "fixture",
            "source": "demo",
            "panels": [{"id": "P2", "groups": 12}],
        },
    )
    extra = np.arange(60, 72)
    np.savez(
        stage / "P2.npz", X=extra, y=extra, role=np.full(12, "diagnosis"), groups=extra
    )
    s.update(status="paused", rounds=2, current="H1")
    extension.attach(root, s, stage)
    save_json(root / "run.json", s)
    assert check.panel_family(s, "2020-01-01T00:00:00+00:00", 1) == 1
    assert check.panel_family(s, s["panel_extension"]["at"], 1) == 2
    with pytest.raises(ValueError, match="before reservation"):
        check.panel_family(s, "2020-01-01T00:00:00+00:00", 2)
    getter = np.lib.npyio.NpzFile.__getitem__

    def guard(file, key):
        assert key in {"groups", "role"}
        return getter(file, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", guard)
    assert check.verify(root)["allocation_groups"] is None
    assert check.verify(root, check_allocations=True)["allocation_groups"] == {
        "P1": 14,
        "E1": 14,
        "T1": 16,
        "P2": 12,
    }
    np.save(private / "T1.npy", np.arange(16, 32))
    with pytest.raises(ValueError, match="T1"):
        check.verify(root, check_allocations=True)
    np.save(private / "T1.npy", np.arange(44, 60))
    np.save(private / "extension" / "P2.npy", extra - 1)
    with pytest.raises(ValueError, match="Extension row"):
        check.verify(root, check_allocations=True)
    s["hypothesis_panels"] = 5
    with pytest.raises(ValueError, match="Extension family"):
        check.reservation(s)


@pytest.mark.parametrize(
    "predicted,extended", [(True, False), (False, False), (True, True)]
)
def test_replay_full_intervention_with_separate_signal_and_receipts(
    cycle, monkeypatch, tmp_path, predicted, extended
):
    """Test transport only. Avoid private partitions during replay, even when checking a T result."""
    root, s = cycle
    source = tmp_path / "projects" / "fixture"
    save_json(source / "meta.json", {})
    x = np.arange(108)
    np.savez(
        source / "data.npz",
        X=x,
        y=x,
        groups=x // 2,
        role=np.repeat(repojudge.ROLES, [32, 8, 44, 24]),
    )
    repojudge.setup(source, root, 2, "mse")
    (root / "private" / "E1.npy").rename(root / "private" / "P1.npy")
    (root / "private" / "E2.npy").rename(root / "private" / "E1.npy")
    repoexec.prepare(root / "original", root / "work")
    s["project"]["dataset"] = "fixture"
    (root / "weights").mkdir()
    (root / "weights" / "model.pth").write_bytes(b"mock")
    s["project"]["pretrained"] = {
        "weights": ["model.pth"],
        "bytes": 4,
        "baseline": {"metric": "mse", "value": 9.0, "n": 32, "parameters": 128},
    }
    save_json(root / "baseline.json", s["project"]["pretrained"]["baseline"])
    save_json(root / "brief.json", {"goal": s["goal"], "source": s["project"]})
    card = s["grounding"]
    card["observations"][0]["sites"] = ["encoder"]
    card["model"] = {"modifiable": ["encoder"]}
    save_json(root / "task-v1.json", card)
    methods = [
        {
            "method": role,
            "unit": role,
            "role": role,
            "level": "F",
            "status": "confirmed",
        }
        for role in ("specialist", "baseline", "confirmation")
    ]
    route = {
        "id": "R1",
        "hypothesis": "H1",
        "controls": ["null"],
        "methods": methods,
        **{m["role"]: m["method"] for m in methods},
    }
    resources = {"gpu": False, "cpus": 1, "memory_mb": 2048}
    s.update(
        stage="Experiment",
        intent="intervene",
        lab={"kind": "autonomous"},
        round=1,
        directions=[],
        validated=[],
        routes=[route],
        cards={m["unit"] + "/" + m["method"]: {} for m in methods},
        hypotheses=[
            {
                "id": "H1",
                "site": "encoder",
                "status": "active",
                "observations": ["O1"],
                "falsifier": "Opposite",
            }
        ],
        **resources,
    )

    def guest(tree, command, resources, *, readonly, prediction_file):
        with np.load(readonly["data"] / "query.npz") as d:
            q = d["X"]
        if tree == root / "original":
            assert not (readonly["data"] / "fit.npz").exists()
            np.savez(prediction_file, baseline=q + 3)
        elif command == "test":
            np.savez(
                prediction_file,
                specialist=3 + np.sin(q) * 0.1,
                confirmation=2 + np.cos(q) * 0.2,
                baseline=1 + np.sin(q / 3) * 0.1,
                control=0.005 * np.cos(q / 5),
            )
        else:
            sign = 1 if predicted or q.min() < 84 else -1
            np.savez(
                prediction_file,
                candidate=q,
                control=q + 2,
                baseline=q + 3,
                reference=q + 1,
                candidate_signal=q + sign,
                control_signal=q,
            )
        return {
            "returncode": 0,
            "executed_files": ["model.py"],
            "device": "cpu",
            "peak_mb": None,
            "checkpoint_loaded": True,
            "loaded_parameters": 128,
        }

    monkeypatch.setattr(repoexec, "run", guest)

    def measure(proposal):
        event = repojudge.judge(source, root, s, proposal, resources)
        s["evaluations"].append(event)
        workbench.intervention_result(s, event)
        return event

    agent = SimpleNamespace(
        base=root,
        root=root / "work",
        source=source,
        s=s,
        save=lambda: None,
        resources=lambda: resources,
        measure=measure,
    )

    def call(name, **args):
        stage = s["stage"]
        result = next(
            t for t in workbench.available(agent, []) if t.name == name
        ).invoke(args)
        s["calls"].append(
            {"model": "fixture", "role": stage, "tools": [name], "tokens": 0}
        )
        s["usage"]["requests"] += 1
        s["events"].append(
            {
                "at": timestamp(),
                "tool": name,
                "role": stage,
                "summary": name,
                "detail": json.dumps(args) + "\n\n" + json.dumps(result),
            }
        )
        return result

    plan = {
        "command": "test",
        "measurement": "effect",
        "manipulation": "encoder",
        "level": "F",
        "increment": 0.2,
        "specialist_min": 1.0,
        "confirmation_min": 1.0,
        "baseline_min": 0.5,
        "control_tolerance": 0.02,
    }
    call("test_hypothesis", rehearsal=True, **plan)
    assert call("test_hypothesis", **plan)["gate"]
    if extended:
        stage = tmp_path / "supplemental-panels" / "fixture"
        save_json(
            stage / "manifest.json",
            {
                "project": "fixture",
                "source": "fixture",
                "panels": [{"id": "P2", "groups": 12}],
            },
        )
        extra = np.arange(108, 132)
        np.savez(
            stage / "P2.npz",
            X=extra,
            y=extra,
            groups=extra // 2,
            role=np.full(24, "diagnosis"),
        )
        s.update(status="paused", rounds=2, notes=[])
        extension.attach(root, s, stage)
        s.update(status="running")
        call(
            "revisit",
            mode="retest",
            hypothesis_id="H1",
            reason="Replicate the registered effect on new groups.",
        )
        assert call("test_hypothesis", **plan)["gate"]
    call(
        "direction",
        evidence_id="P2" if extended else "P1",
        target="encoder",
        operation="shift",
        scope="site",
        predicted_change="gain",
        invariants=["mae"],
        control="paired",
        stop="drift",
    )
    proposal = {
        "command": "predict",
        "reference": "reference",
        "prediction": "positive",
        "sign": "higher",
        "rationale": "paired",
    }
    call("evaluate", rehearsal=True, **proposal)
    assert call("evaluate", **proposal)["eligible"]
    assert measure({"id": "T1", "from": "E1"})["verdict"] == "supported"
    s["project"]["holdout_used"] = True
    # Match ProjectAgent.measure's post-target refresh, including unverified T1.
    findings.update(s)
    save_json(root / "run.json", s)
    if extended:
        refreshed = check.verify(root, check_allocations=True)
        assert [v["family"] for v in refreshed["tests"]] == [1, 2]
        assert refreshed["allocation_groups"] == {
            "P1": 11,
            "P2": 12,
            "E1": 11,
            "T1": 12,
        }
    (root / "private").rename(root / "sealed")
    result = check.report(tmp_path, [s["id"]])["summary"]
    assert result["fit_rehearsals_checked"] == 2 and result["replayed"] == 3 + extended
    assert result["validated_interventions"] == int(predicted)
    assert result["scored_checkpoint_loads"] == 3 + extended
    assert result["validated_with_checkpoint_receipts"] == int(predicted)
    s["performance"]["target"] = "untested"
    save_json(root / "run.json", s)
    with pytest.raises(ValueError, match="Study performance and final target"):
        check.verify(root)
    findings.update(s)
    s["validated"] = [] if predicted else ["D1"]
    save_json(root / "run.json", s)
    with pytest.raises(ValueError, match="Validated directions"):
        check.verify(root)
    request, response = s["events"][1]["detail"].split("\n\n")
    changed = json.loads(response)
    changed["readings"]["control_1"]["upper_margin"] += 1
    s["events"][1]["detail"] = request + "\n\n" + json.dumps(changed)
    with pytest.raises(ValueError, match="Fit upper margin"):
        check.rehearsals(s)
