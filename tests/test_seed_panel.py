"""Training/replication separation and conditional inference. Small simulated measurements only."""

from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from test_original_benchmark import study as original_study  # noqa: F401

from autorerep.local import read_json, save_json
from autorerep.openlab import benchmark_score as score
from autorerep.openlab import repoagent, repoexec, seed_panel
from autorerep.openlab.equation_checks import numeric_examples
from autorerep.openlab.fit_inquiry import fold_plan

PLAN = {"development": [1, 3], "replication": [5, 7, 9]}


@pytest.fixture
def study(original_study):  # noqa: F811
    return original_study


def test_shift_and_row_fidelity_are_separate_from_improved_true_margin(tmp_path):
    a = np.array([[0.7, 0.2, 0.1], [0.7, 0.2, 0.1], [0.1, 0.2, 0.7], [0, 1, 0]])
    plus = np.array([[0.6, 0.3, 0.1], [0.6, 0.3, 0.1], [0.1, 0.2, 0.7], [0, 1, 0]])
    for i, seed in enumerate([1, 3]):
        path = tmp_path / f"seed-{seed}" if i else tmp_path
        path.mkdir(exist_ok=True)
        c = plus.copy()
        c[1] = [0.1, 0.2, 0.7] if i else [0.8, 0.15, 0.05]
        # A rival change is not a correction. One row is unresolved due to a zero.
        np.savez(path / "paired.npz", candidate=c, baseline=a, truth=[1, 1, 2, 2])
        np.savez(
            path / "operator.npz",
            plus=plus,
            minus=a,
            geometry=[[1, 0.5 if i else 0.1]] * 4,
        )
    info = seed_panel.diagnosis(
        tmp_path,
        [1, 3],
        {"constraints": {"active_scale": [0, 0.25]}, "shift_band": [0, 0.2]},
    )
    assert info["common_errors"] == 3 and info["consistently_closer"] == 1
    first, last = info["rows"]
    assert first["resolved"] == 2 and first["locally_closing"] == 2
    assert first["local_sign_reversed"] == 1 and first["median_in_band"]
    assert not last["median_in_band"] and last["row_violations"] == {"active_scale": 4}
    assert not last["local_sign_reversed"] and last["toward_truth"] == 1


def test_seed_dominance_respects_every_seed_and_controls():
    def trial(key, deltas, null=0.0):
        rows = [
            {
                "seed": i,
                "delta": d,
                "improved": int(d > 0),
                "harmed": 0,
                "reverse": 0.0,
                "null": null,
                "loss_delta": 0.0,
            }
            for i, d in enumerate(deltas)
        ]
        return {
            "id": key,
            "seed_evidence": {
                "rows": rows,
                "mean": np.mean(deltas),
                "worst": min(deltas),
                "shared_harms": 0,
                "shared_fixes": 0,
                "conflicting": 0,
                "positive": sum(d > 0 for d in deltas),
                "beats_controls": sum(d > null for d in deltas),
            },
        }

    results = seed_panel.compare_trials(
        [
            trial("a", [0.2, 0.1]),
            trial("b", [0.1, 0.1]),
            trial("c", [0.3, 0.01]),
            trial("d", [0.2, 0.2], 0.3),
        ]
    )
    assert [v["dominated_by"] for v in results] == [[], ["a"], [], []]
    assert results[-1]["worst_control_gap"] == pytest.approx(-0.1)


def test_localized_readout_preserves_analysis_and_never_mixes_folds():
    rows = [{"role": "development", "seed": 17, "improved": 999}]
    rows.extend(
        {
            "role": "replication",
            "seed": seed,
            "improved": i,
            "harmed": 1,
            "loss_delta": -0.05,
        }
        for i, seed in enumerate([73, 101, 137])
    )
    s = {
        "status": "completed",
        "executive_summary": {"en": "original 999"},
        "benchmark": {
            "status": "scored",
            "seed_review": {
                "rows": rows,
                "same_program": True,
                "replication": {"n": 3, "mean": 0, "low": -0.0001, "high": 0.0001},
            },
        },
    }
    result = repoagent.display_summary(s)
    assert "完整测试集" in result["zh"] and "full-test" in result["en"]
    for v in result.values():
        assert "-1 / 0 / 1" in v and "999" not in v and "73 / 101 / 137" in v
    assert s["executive_summary"] == {"en": "original 999"}


def test_empty_error_region_is_not_an_effect():
    p = np.array([[0.75, 0.25]])
    row, wrong, closer = seed_panel._error_path(np.array([0]), p, p, p, p)
    assert not wrong.any() and not closer.any()
    assert row["median_gap_change"] is None and row["resolved"] == 0


def panel(study, bad=False):
    ws, source = study
    p = read_json(source / "source_protocol.json")
    save_json(source / "source_protocol.json", {**p, "seed_panel": PLAN})
    rows = np.arange(6)
    folds = fold_plan(rows % 2, rows, 1)
    for seed in PLAN["development"] + PLAN["replication"]:
        for i in [-1, 0, 1, 2] if seed < 5 else [-1]:
            slot = source / "replicas" / f"{seed}-{i}"
            slot.mkdir(parents=True)
            np.save(
                slot / "rows.npy",
                rows if bad and i == 0 else np.flatnonzero(folds != i),
            )
            (slot / "original.pt").write_bytes(
                b"test" if (seed, i) == (1, -1) else f"{seed}-{i}".encode()
            )
    s = repoagent.create_study(
        ws,
        "native",
        repoagent.Start(goal="Improve Top-1.", gpu=False),
        workbench={"intent": "optimize"},
    )
    return repoagent.ProjectAgent(ws, None, s, Event())


def test_panel_distinguishes_full_fit_from_held_out_weights(study):
    agent = panel(study)
    q = agent.s["benchmark"]["inquiry"]
    assert q["development_seeds"] == [1, 3]
    assert seed_panel.weights(agent, 3, 2).name == "3-2"
    assert seed_panel.weights(agent, 3, -1).name == "3--1"
    with pytest.raises(ValueError, match="development"):
        seed_panel.weights(agent, 5, -1)
    with pytest.raises(ValueError, match="reserved"):
        seed_panel.weights(agent, 3, None)
    with pytest.raises(ValueError, match="training probes"):
        score._run(agent, None, None, "baseline", replica=3, fold=-1)
    assert not (agent.root / "replicas").exists()
    with pytest.raises(ValueError, match="development"):
        seed_panel.weights(agent, 5, 0)
    with pytest.raises(ValueError, match="reserved"):
        seed_panel.weights(agent, 5, None)
    agent.s["benchmark"]["status"] = "frozen"
    assert seed_panel.weights(agent, 5, None).name == "5--1"
    with pytest.raises(ValueError):
        seed_panel.weights(agent, 72, None)
    assert score.verify_inputs(agent)[2].tolist() == list(range(8, 16))
    (seed_panel.weights(agent, 7, None) / "original.pt").write_bytes(b"replacement")
    with pytest.raises(ValueError, match="weights"):
        score.verify_inputs(agent)


def test_panel_rejects_full_train_weight_manifest_during_crossfit(study):
    with pytest.raises(ValueError, match="fold complement"):
        panel(study, bad=True)


@pytest.mark.parametrize(
    "dev,rep",
    [
        ([1, 2], [2, 3]),
        ([1], [2, 3]),
        ([1, 2], [3]),
        ([2, 1], [3, 4]),
        ([1, 2], [-1, 3]),
    ],
)
def test_no_reused_or_fake_replications(tmp_path, dev, rep):
    with pytest.raises(ValueError, match="separate"):
        seed_panel.initialize(
            {
                "seed": 1,
                "source_protocol": {
                    "seed_panel": {"development": dev, "replication": rep}
                },
            },
            tmp_path,
            tmp_path,
        )


def test_fold_mount_uses_only_its_own_checkpoint(study, tmp_path, monkeypatch):
    agent = panel(study)
    seen = []

    def run(tree, cmd, resources, readonly, prediction_file):
        seen.append(readonly["weights"].name)
        assert "SEED=3" in cmd
        arr = np.array([[0.8, 0.2], [0.4, 0.6]])
        np.savez(prediction_file, baseline=arr, reordered=arr[:1])
        return {
            "returncode": 0,
            "checkpoint_loaded": True,
            "peak_mb": 10,
            "seconds": 0.2,
            "device": "cpu",
            "loaded_parameters": 2,
            "executed_files": [],
        }

    monkeypatch.setattr(repoexec, "run", run)
    _, receipt = score._run(
        agent, agent.root, tmp_path, "baseline", probe=True, replica=3, fold=1
    )
    assert seen == ["3-1"] and receipt["withheld_fold"] == 1 and receipt["replica"] == 3


def test_training_shared_failures_not_counted_twice(tmp_path):
    arr = np.eye(2)
    for i, original in enumerate(([1, 0, 0, 1], [1, 1, 0, 0])):
        folder = tmp_path / "seed-3" if i else tmp_path
        folder.mkdir(exist_ok=True)
        a = arr[original]
        c = arr[([0, 1, 1, 1] if not i else [0, 0, 1, 0])]
        np.savez(
            folder / "paired.npz",
            truth=np.zeros(4, int),
            groups=np.arange(4),
            folds=[0, 0, 1, 1],
            baseline=a,
            candidate=c,
        )
        np.savez(folder / "operator.npz", reverse=a, null=a)
    result = seed_panel.training_record(tmp_path, [1, 3])
    assert (
        result["shared_fixes"] == result["shared_harms"] == result["conflicting"] == 1
    )
    assert result["mean"] == 0 and result["worst"] == -0.25
    assert result["positive"] == 1
    changed = tmp_path / "seed-3" / "paired.npz"
    with np.load(changed) as p:
        wrong = dict(p)
    wrong.update(groups=np.arange(4)[::-1])
    np.savez(changed, **wrong)
    with pytest.raises(ValueError, match="identical"):
        seed_panel.training_record(tmp_path, [1, 3])


def test_development_positive_does_not_count_as_replication():
    n = 20
    groups = np.repeat(np.arange(10), 2)
    records = {}
    diffs = {}
    for k in PLAN["development"] + PLAN["replication"]:
        value = 1 if k in [1, 3] else 0 if k in [5, 7] else -1
        diffs[k] = np.full(n, value)
        a = np.eye(2)[np.full(n, int(value > 0))]
        b = np.eye(2)[np.full(n, int(value < 0))]
        records[k] = score.paired(np.zeros(n, int), a, b, groups, ["a", "b"])
    review = seed_panel.summarize(PLAN, records, diffs, groups)
    r = review["replication"]
    assert r["n"] == 3 and r["mean"] == pytest.approx(-1 / 3)
    assert r["positive"] == 0 and r["high"] == pytest.approx(-1 / 3)
    assert r["intersection_p"] is None and not r["all_supported"]


def test_paired_interval_resamples_subjects_not_rows():
    changes = np.array([[1, 1, -1]] * 3)
    assert seed_panel.average_interval(changes, np.array([0, 0, 1])) == [-1.0, 1.0]
    assert seed_panel.average_interval(changes, np.array([0, 0, 0])) == pytest.approx(
        [1 / 3, 1 / 3]
    )


def test_expected_vectors_never_mounted_and_old_examples_cannot_be_edited(
    tmp_path, monkeypatch
):
    work = tmp_path / "work"
    work.mkdir()
    agent = SimpleNamespace(base=tmp_path, root=work, resources=dict)
    seen = []

    def run(tree, cmd, resources, readonly, prediction_file):
        assert sorted(readonly) == ["inputs"]
        assert repoexec.tree(tree) == ["candidate.py"]
        with np.load(readonly["inputs"] / "rows.npz") as d:
            assert "expected_delta" not in d.files
        seen.append((tree / "candidate.py").read_text(encoding="utf8"))
        np.savez(prediction_file, delta=np.array([[0, 1 if len(seen) == 1 else 0]]))
        return {"returncode": 0}

    monkeypatch.setattr(repoexec, "run", run)
    ex = {
        "support": [[1, 0]],
        "probabilities": [[0.7, 0.3]],
        "labels": [0],
        "query": [[0, 0]],
        "expected_delta": [[0, 0]],
    }
    (work / "candidate.py").write_text("original")
    assert numeric_examples(agent, "tiny", ex)["violations"] == 1
    (work / "candidate.py").write_text("revision")
    with pytest.raises(ValueError, match="fixed"):
        numeric_examples(agent, "tiny", {**ex, "expected_delta": [[0, 1]]})
    assert numeric_examples(agent, "tiny")["violations"] == 0
    assert seen == ["original", "revision"]
    with pytest.raises(ValueError):
        numeric_examples(agent, "../bad", ex)
