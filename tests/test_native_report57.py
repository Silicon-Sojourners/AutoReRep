"""Portable native reports keep evidence and omit local-only visualizations."""

import json
from copy import deepcopy
from io import BytesIO
from zipfile import ZipFile

from autorerep.report import bundle, report


def _run():
    trace = {
        "calls": ["train.main", "loader.make_batch"],
        "fit_rows": 40,
        "validation_rows": 8,
        "epochs": 2,
        "batches": 8,
        "backward": 8,
        "steps": 4,
        "interventions": 0,
        "learning_rates": [0.08, 0.08, 0.04, 0.04],
        "scheduler": "StepLR",
        "amp": False,
        "loaders": ["PairedWindows · RandomSampler · collate_windows · 10"],
        "workers": 0,
        "checkpoint_restores": 1,
        "best_epoch": 1,
        "loss_target": "input",
    }
    project = {
        "model": "Reader",
        "entry": "train.main",
        "parameters": 32,
        "trainable": 32,
        "checkpoint": False,
        "recipe": "原工程配方",
        "reason": "沿用入口",
        "review": "已复核",
        "optimizer": "SGD",
        "probe_rows": 10,
        "loss": 0.56,
        "gradient_norm": 1.23,
        "layers": [],
        "projection": {"layer": "private_layer", "labels": [1, 2], "points": [[0.1, 0.2, 0.3]]},
        "native": True,
        "native_trace": trace,
    }
    plan = dict.fromkeys(
        [
            "title",
            "unit_id",
            "unit_title",
            "method_id",
            "method_title",
            "source",
            "reason",
            "claim",
            "alternative",
            "prediction",
            "math",
            "adaptation",
            "prerequisite",
            "baseline",
            "control",
            "limit",
            "probe",
            "operator",
            "threshold",
            "metric",
            "margin",
        ],
        "registered",
    )
    trial = {
        "id": "E1",
        "plan": plan,
        "pilot": "done",
        "attempts": [],
        "audit": None,
        "analysis": None,
        "files": ["E1.training.json"],
    }
    training = {
        "device": "cpu",
        "parameters": 32,
        "epochs_budget": 5,
        "update_norm": 0.04,
        "objective": "MSE",
        "curves": {
            "candidate": [0.56, 0.45],
            "baseline": [0.56, 0.42, 0.41],
            "control": [0.56, 0.47, 0.39],
        },
        "native": {
            "candidate": dict(trace, interventions=4, steps=2, batches=4, backward=4, epochs=1),
            "baseline": trace,
            "control": dict(trace, interventions=8),
        },
        "gradient_error": 1e-9,
        "min_gradient": 0.2,
    }
    return {
        "engine": "openlab",
        "use_native": True,
        "native_entry": "local_only_hint",
        "resources": {"host": "local_only_host"},
        "title": "Test",
        "question": "Question",
        "conclusion": "Conclusion",
        "dataset": "npz",
        "seed": 1,
        "model": "test",
        "usage": {"requests": 1, "tokens": 2},
        "budget": {"used": 1, "limit": 1, "eligible": 0, "holdout_used": False},
        "card": {
            "description": "test",
            "splits": {"fit": 48, "pilot": 10, "diagnosis": 10, "target": 10},
            "panels": 1,
        },
        "lab": {
            "runtime": "cpu",
            "takeover": project,
            "trials": [trial],
            "target": None,
            "training": {"E1": training},
        },
        "hypotheses": [],
        "experiments": [],
    }


def test_native_report_separates_probe_and_three_training_histories():
    run = _run()
    text = report(run)
    assert "未施加干预，不计入诊断评分" in text
    assert "训练 40 例、内部验证 8 例" in text
    assert "训练覆盖未核实" in text
    assert "反向 8 次，优化器更新 4 次" in text
    assert "Agent 绑定说明" in text and "collate_windows" in text
    assert "训练损失目标与输入相同" in text and "对应第 1 轮" in text
    assert "每臂预算 5 轮" in text and "试步" not in text
    assert "| 候选 | 1 | 4 | 4 | 2 | 4 | 1 | 0.56 | 0.45 |" in text
    assert "| 原工程 | 2 | 8 | 8 | 4 | 0 | 1 | 0.56 | 0.41 |" in text
    assert "| 机制对照 | 2 | 8 | 8 | 4 | 8 | 1 | 0.56 | 0.39 |" in text
    trace = run["lab"]["takeover"]["native_trace"]
    trace.update(loaders=[], scheduler=None)
    del trace["loss_target"], trace["best_epoch"], trace["checkpoint_restores"]
    text = report(run)
    assert "未观测到 PyTorch DataLoader" in text and "损失目标未单独观测" in text
    assert "对应第 1 轮" not in text


def test_report_distinguishes_forward_coverage_from_supplied_rows():
    run = _run()
    trace = run["lab"]["takeover"]["native_trace"]
    del trace["validation_rows"]
    trace.update(fit_input_rows=40, validation_input_rows=8,
                 fit_rows=20, fit_coverage="partial", forward_rows=80)
    text = report(run)
    assert "传入训练 40 例、内部验证 8 例。训练前向累计去重 20/40 例" in text
    assert "训练前向含重复共 80 行" in text
    assert "原工程　传入训练 40 例" in text


def test_native_bundle_preserves_audit_without_projection_or_hint(tmp_path):
    run = _run()
    before = deepcopy(run)
    bridge = run["lab"]["takeover"]
    (tmp_path / "takeover.json").write_text(json.dumps(bridge), encoding="utf8")
    (tmp_path / "E1.training.json").write_text(json.dumps(run["lab"]["training"]["E1"]), encoding="utf8")
    with ZipFile(BytesIO(bundle(tmp_path, run))) as z:
        for name in z.namelist():
            blob = z.read(name)
            assert b"local_only_hint" not in blob and b"local_only_host" not in blob
            assert b"private_layer" not in blob
        snapshot = json.loads(z.read("run.json"))
        portable = json.loads(z.read("takeover.json"))
        assert "native_entry" not in snapshot
        assert "projection" not in portable
        assert snapshot["lab"]["takeover"] == portable
        assert portable["native_trace"] == bridge["native_trace"]
        assert json.loads(z.read("E1.training.json")) == run["lab"]["training"]["E1"]
    assert run == before
    assert json.loads((tmp_path / "takeover.json").read_text(encoding="utf8")) == bridge
