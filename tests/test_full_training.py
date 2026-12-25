"""Offline train-only replays with a simulated measurement process."""

import json

import numpy as np
import pytest
from test_backbone_directions import setup_panel

from autorerep.openlab import fit_measurement, full_training, repoexec


@pytest.fixture
def study(tmp_path, monkeypatch):
    agent, oof = setup_panel(tmp_path)
    q = agent.s["benchmark"]["inquiry"]
    agent.s["benchmark"]["train_count"] = 24
    agent.s["source_protocol"]["seed_panel"] = {
        "development": [17, 41],
        "replication": [73, 101],
    }
    q.update(full_training=True, operator_mode=True, direction_validation=True)
    q["profile"]["site"] = "entry"
    agent.s.update(seed=17, gpu=False, current="grounding", commands=[])
    agent.resources = lambda: {}
    root = agent.base / "fit_inquiry"
    (agent.base / "original").mkdir()
    (root / "operator_runtime.py").write_text("pass")
    for seed in [17, 41]:
        slot = agent.base / f"private/replicas/{seed}--1"
        slot.mkdir(parents=True)
        np.save(slot / "rows.npy", np.arange(24))
        cached = root / ("reference" if seed == 17 else f"reference-{seed}")
        (cached / "receipts.json").write_text(
            json.dumps([dict(seed=seed, batch=32)] * 4)
        )
    x, y, _ = fit_measurement._fit(agent)
    calls = []

    def simulate(tree, cmd, resources, *, readonly, prediction_file):
        # The worker exporter uses create-only mode even for the second seed.
        assert not prediction_file.exists()
        if "vectors=" in cmd:
            base = 0.1 + 0.8 * np.eye(2)[y]
            base[1] = base[1, ::-1]
            np.savez(
                prediction_file,
                vectors=x,
                original=base,
                site=np.frombuffer(b"entry", dtype=np.uint8),
            )
            return dict(returncode=0, checkpoint_loaded=True, output="SHAPE 2")
        panel = "seed_panel" in agent.s["source_protocol"]
        assert set(readonly) == ({"data", "weights"} if panel else {"data"})
        if panel:
            assert readonly["weights"].name in {"17--1", "41--1"}
        mount = readonly["data"]
        with np.load(mount / "query.npz") as d:
            assert d.files == ["X"]
            np.testing.assert_array_equal(d["X"], x)
        base = 0.1 + 0.8 * np.eye(2)[y]
        base[1] = base[1, ::-1]
        if "SEED=41" in cmd:
            base[3] = base[3, ::-1]
        if "ARM='baseline'" in cmd:
            calls.append("baseline")
            assert not (mount / "fit.npz").exists()
            pred = dict(baseline=base, reordered=base[::-1][1:])
        else:
            calls.append("candidate")
            assert "SITE='entry'" in cmd
            assert ("VERIFY_DIRECTION=True" in cmd) == panel
            assert (tree / "math_witness.py").exists() == panel
            with np.load(mount / "fit.npz") as d:
                np.testing.assert_array_equal(d["X"], x)
                np.testing.assert_array_equal(d["y"], y)
            # An exact-match candidate can be perfect with self-inclusion.
            after = np.eye(2)[y]
            pred = dict(
                candidate=after,
                reordered=after[::-1][1:],
                plus=after,
                minus=base,
                reverse=base,
                null=base,
                geometry=np.ones((24, 2)),
            )
            if panel:
                witness = np.tile([1.0, 1.0, 1.0, 0.0, 2.0], (24, 1))
                witness[7, 3:] = [2, 0]
                pred.update(witness=witness, half=after, opposite_half=base)
        np.savez(prediction_file, **pred)
        return dict(
            returncode=0,
            checkpoint_loaded=True,
            device="cpu",
            seconds=1,
            peak_mb=None,
            loaded_parameters=42,
            executed_files=[],
        )

    monkeypatch.setattr(repoexec, "run", simulate)
    return agent, calls, oof


def draft(agent, label="D1", witness=True):
    folder = agent.base / "fit_inquiry" / label
    folder.mkdir()
    repoexec.write(folder, "candidate.py", "pass")
    if witness:
        repoexec.write(folder, "math_witness.py", "pass")
    return folder


def test_complete_population_and_fold_probes_occupy_different_channels(study):
    agent, calls, oof = study
    seeds = [17, 41]
    p = fit_measurement.profile_site(agent, "entry")["full_training"]
    assert p["shared_errors"] == 1
    assert [s["errors_before"] for s in p["rows"]] == [1, 2]
    assert p["error_overlap"]["shared"] == dict(
        both_wrong=0,
        both_correct=17,
        full_only=1,
        fold_only=4,
        same_rival=0,
        unstable=2,
    )
    data, panel = fit_measurement.development_observation(agent)
    assert panel["full_training"] == p
    with np.load(data) as z:
        np.testing.assert_array_equal(z["probabilities"], oof)
        assert z["full_probabilities"].shape == oof.shape
        assert not np.array_equal(z["full_probabilities"], oof)
    folder = draft(agent)
    result = full_training.measure(agent, folder, seeds)
    assert calls == ["baseline", "baseline", "candidate", "candidate"]
    assert result["n"] == 24
    assert sorted(f.name for f in (folder / "full_train").glob("*.npz")) == [
        "seed-17.npz",
        "seed-41.npz",
    ]
    assert result["checked"] == 48 and result["mismatch"] == 2
    assert result["mean"] == pytest.approx(1.5 / 24)
    assert result["shared_fixes"] == result["shared_errors"] == 1
    assert result["shared_harms"] == 0
    for row in result["rows"]:
        assert row["candidate"] == 1
        assert row["witness"]["reversed"] == 1
        assert row["loss_after"] == 0
        assert row["margin_after"] == 1
        assert row["error_margin_delta"] == pytest.approx(1.8)
        assert row["correct_margin_delta"] == pytest.approx(0.2)
        assert row["curve"]["opposite_half"]["delta"] == 0
    assert "memorization" in result["scope"]
    assert json.loads(json.dumps(result, allow_nan=False)) == full_training.validate(
        folder, seeds
    )
    # The baseline is shared across candidates, never the edited probabilities.
    full_training.measure(agent, draft(agent, "D2"), seeds)
    assert calls.count("baseline") == 2 and calls.count("candidate") == 4


def test_full_single_checkpoint_without_direction_witness(study):
    agent, calls, _ = study
    agent.s["source_protocol"].pop("seed_panel")
    q = agent.s["benchmark"]["inquiry"]
    q.pop("development_seeds")
    q.pop("direction_validation")
    assert (
        "error_overlap"
        not in fit_measurement.profile_site(agent, "entry")["full_training"]
    )
    result = full_training.measure(agent, draft(agent, witness=False), [17])
    assert calls == ["baseline", "candidate"]
    assert result["checked"] == 0
    assert result["rows"][0]["witness"] is None
    assert set(result["rows"][0]["curve"]) == {
        "minus",
        "plus",
        "candidate",
        "reverse",
        "null",
    }


def test_replication_checkpoints_never_enter_training(study):
    agent, calls, _ = study
    folder = draft(agent)
    for seeds in ([17, 73], [41, 17], [17, 17], []):
        with pytest.raises(ValueError, match="development seeds"):
            full_training.measure(agent, folder, seeds)
    assert not calls


def test_common_error_is_not_necessarily_a_common_rival():
    y = np.zeros(4, dtype=int)
    full = np.eye(3)[[[1, 1, 1, 0], [1, 2, 1, 0]]]
    controls = np.eye(3)[[[1, 1, 2, 0], [1, 2, 2, 1]]]
    overlap = full_training.error_overlap(y, [3, 4], full, controls)
    assert [r["same_rival"] for r in overlap["rows"]] == [2, 2]
    assert overlap["shared"]["both_wrong"] == 3
    assert overlap["shared"]["same_rival"] == 1
    assert overlap["shared"]["unstable"] == 1
    controls[0, 0] = [0.0, 0.5, 0.5]
    overlap = full_training.error_overlap(y, [3, 4], full, controls)
    assert overlap["shared"]["both_wrong"] == 3
    assert overlap["shared"]["same_rival"] == 0
    assert overlap["rows"][0]["same_rival"] == 1


def test_replay_checks_identity_and_cached_alignment(study):
    agent, calls, _ = study
    folder = draft(agent)
    full_training.measure(agent, folder, [17, 41])
    path = folder / "full_train/seed-41.npz"
    with np.load(path) as z:
        record = dict(z)
    record["groups"] = record["groups"][::-1]
    np.savez(path, **record)
    with pytest.raises(ValueError, match="identities"):
        full_training.validate(folder, [17, 41])
    np.save(agent.base / "private/fit_groups.npy", record["groups"])
    with pytest.raises(ValueError, match="reference"):
        full_training.measure(agent, draft(agent, "D2"), [17, 41])
    assert len(calls) == 4


def test_no_error_or_no_correct_margin_is_undefined():
    y = np.array([0, 1, 1])
    correct = np.eye(2)[y]
    for base, missing in (
        (correct, "error_margin_delta"),
        (1 - correct, "correct_margin_delta"),
    ):
        inputs = {
            k: base
            for k in ("baseline", "candidate", "minus", "plus", "reverse", "null")
        }
        result, *_ = full_training._trial(y, inputs, 17, False)
        assert result[missing] is None
        assert result["margin_delta"] == result["loss_delta"] == 0.0
        json.dumps(result, allow_nan=False)
