"""Imported training data, author entry points and explicit schedules survive takeover."""

import gzip
import struct
from types import SimpleNamespace

import numpy as np
import pytest
from test_native57 import BINDING, PROJECT, samples, setup

from autorerep.experiments import data
from autorerep.experiments.partitions import source_seed
from autorerep.openlab import measure, native, project, sandbox, takeover, training
from tools.check_open_study import verify_native_training


def test_original_partitions_preserve_order_across_seeds(tmp_path):
    file = tmp_path / "source.npz"
    x = np.arange(160).reshape(80, 2)
    indices = {
        "train_idx": np.arange(39, -1, -1),
        "val_idx": np.arange(40, 48),
        "pilot_idx": np.arange(48, 54),
        "diagnostic_idx": np.arange(54, 66),
        "test_idx": np.arange(66, 80),
    }
    np.savez(file, X=x, y=np.arange(80) % 2, task="classification", **indices)
    for seed in (1, 7):
        card, parts = measure.prepare("npz", seed, file)
        assert card["split_source"] == "supplied"
        for name, ids in zip(
            ("fit", "validation", "pilot", "diagnosis", "target"), indices.values()
        ):
            np.testing.assert_array_equal(parts[name]["index"], ids)
            np.testing.assert_array_equal(parts[name]["X"], x[ids])
        assert card["fit_stats"]["maximum"] == 79


def test_validation_cannot_replace_an_independent_panel(tmp_path):
    file = tmp_path / "source.npz"
    x = np.arange(160).reshape(80, 2)
    np.savez(
        file,
        X=x,
        y=np.arange(80) % 2,
        task="classification",
        split=np.repeat(["train", "val", "test"], [60, 8, 12]),
    )
    with pytest.raises(ValueError, match="独立分区"):
        measure.prepare("npz", 17, file)
    with pytest.raises(ValueError, match="独立分区"):
        data.prepare(tmp_path, "npz", npz_path=file)


@pytest.mark.parametrize(
    "change", ["overlap", "missing", "negative", "duplicate", "ambiguous"]
)
def test_invalid_partitions_never_fall_back_to_random_split(tmp_path, change):
    file = tmp_path / "source.npz"
    index = {
        "train_idx": np.arange(40),
        "pilot_idx": np.arange(40, 50),
        "diagnosis_idx": np.arange(50, 65),
        "test_idx": np.arange(65, 80),
    }
    if change == "overlap":
        index["train_idx"][1] = 41
    elif change == "missing":
        index["train_idx"] = index["train_idx"][1:]
    elif change == "negative":
        index["test_idx"][-1] = -1
    elif change == "duplicate":
        index["train_idx"][1] = 2
    else:
        index["split"] = np.repeat("fit", 80)
    np.savez(
        file,
        X=np.arange(160).reshape(80, 2),
        y=np.arange(80) % 2,
        task="classification",
        **index,
    )
    with pytest.raises(ValueError):
        measure.prepare("npz", 17, file)


def test_fixed_readout_keeps_supplied_training_and_target_rows(tmp_path):
    file = tmp_path / "source.npz"
    z = np.arange(160).reshape(80, 2) / 100
    np.savez(
        file,
        Z=z,
        W=np.eye(2),
        b=np.zeros(2),
        y=np.arange(80) % 2,
        role=np.repeat(["test", "fit", "diagnosis"], [15, 40, 25]),
    )
    card = data.prepare(tmp_path, "npz", seed=23, npz_path=file)
    assert card["split_source"] == "supplied"
    with (
        np.load(tmp_path / "model.npz") as model,
        np.load(tmp_path / "target.npz") as target,
    ):
        np.testing.assert_array_equal(model["train_ids"], np.arange(15, 55))
        np.testing.assert_array_equal(model["diag_ids"], np.arange(55, 80))
        np.testing.assert_array_equal(target["ids"], np.arange(15))


def test_builtin_kmnist_has_no_hidden_row_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREREP_KMNIST_DIR", str(tmp_path))
    n = 8201
    with gzip.open(tmp_path / data._KM_FILES[0], "wb") as f:
        f.write(struct.pack(">IIII", 2051, n, 28, 28) + bytes(n * 784))
    with gzip.open(tmp_path / data._KM_FILES[1], "wb") as f:
        f.write(struct.pack(">II", 2049, n) + bytes(n))
    x, y, ids = data._kmnist(31)
    assert len(x) == len(y) == n
    np.testing.assert_array_equal(ids, np.arange(n))


def test_unknown_schedule_is_never_replaced_by_a_guess():
    assert project.Resources(torch=True).epochs is None
    assert project.Resources(torch=True, epochs=73).epochs == 73
    with pytest.raises(ValueError, match="训练轮次"):
        training.assemble({"epochs": None})
    with pytest.raises(ValueError, match="训练轮次"):
        takeover._cfg({"card": {}}, {})
    with pytest.raises(ValueError, match="原始数据划分"):
        native.bind_native(
            None, {"dataset": "npz", "card": {"split_source": "generated"}}
        )


def test_real_upload_requires_its_own_seed_splits_task_and_parameters(tmp_path):
    path = tmp_path / "source.npz"
    raw = {"Z": np.arange(160).reshape(80, 2), "y": np.arange(80) % 2}
    np.savez(path, **raw)
    with pytest.raises(ValueError, match="seed"):
        source_seed(path)
    with pytest.raises(ValueError, match="task"):
        measure.prepare("npz", 0, path)
    np.savez(path, **raw, task="classification")
    with pytest.raises(ValueError, match="分区"):
        measure.prepare("npz", 0, path)
    with pytest.raises(ValueError, match="分区"):
        data.prepare(tmp_path, "npz", seed=0, npz_path=path)
    role = np.repeat(["fit", "diagnosis", "target"], [40, 20, 20])
    np.savez(path, **raw, seed=0, role=role)
    assert source_seed(path) == 0
    with pytest.raises(ValueError, match="不一致"):
        source_seed(path, 17)
    with pytest.raises(ValueError, match="已训练权重"):
        data.prepare(tmp_path, "npz", npz_path=path)
    assert not (tmp_path / "model.npz").exists()


def test_old_archive_replays_its_recorded_recipe_only_by_explicit_request(tmp_path):
    path = tmp_path / "archive.npz"
    np.savez(path, X=np.arange(160).reshape(80, 2), y=np.arange(80) % 2)
    card, parts = measure.prepare("npz", 71, path, historical=True)
    assert card["split_source"] == "generated" and len(parts["fit"]["X"]) == 40
    with pytest.raises(ValueError):
        measure.prepare("npz", 71, path)


@pytest.mark.parametrize(
    "edit",
    [
        "x=d.x[:16]",
        "x=d.x[::2]",
        "x=d.x[torch.randperm(10)]",
        "x=d.x,lr=0.1",
        "x=d.x,batch_size=16",
        "x=d.x,shuffle=True",
        "x=d.x,extras={'num_workers': 0}",
    ],
)
def test_generated_glue_cannot_impose_a_new_subset_or_recipe(edit):
    binding = SimpleNamespace(
        entry="project.main", source=BINDING.replace("x=d.x", edit)
    )
    assert native.check(binding, {"project": ["main"]})


def test_author_loader_runs_with_original_fit_and_separate_validation(tmp_path):
    program = PROJECT.replace(
        "shuffle=True, collate_fn=collate_windows",
        "shuffle=True, collate_fn=collate_windows, num_workers=1, prefetch_factor=1",
    ).replace(
        "model=Reader()",
        "assert train.num_workers == 1 and train.prefetch_factor == 1\n    model=Reader()",
    )
    run, bridge = setup(tmp_path, program)
    run["card"]["splits"] = {"fit": 40, "validation": 8, "pilot": 7}
    bridge.update(preserve_fit=True, inner=8)
    d = samples()
    np.savez(
        tmp_path / "private/validation.npz", X=d["X_train"][:8], y=d["y_train"][:8]
    )
    fit = {k: d[k][8:] for k in ("X_train", "y_train")}
    code = takeover._program(bridge, {**takeover._cfg(run, bridge), "inspect": True})
    observed = takeover._read_json(takeover.execute(tmp_path, run, code, fit)["trace"])[
        "native_trace"
    ]
    assert observed["fit_input_rows"] == 40 and observed["validation_input_rows"] == 8
    assert observed["fit_coverage"] == "complete" and observed["fit_rows"] == 40
    assert observed["forward_rows"] == 80
    assert observed["workers"] == 1
    assert observed["epochs"] == 2 and observed["steps"] == 4


@pytest.mark.parametrize(
    "original,updated,distinct,forwards",
    [
        ("PairedWindows(arrays['x'],arrays['y'])",
         "PairedWindows(arrays['x'][:20],arrays['y'][:20])", 20, 40),
        ("shuffle=True,", "sampler=list(range(25)), drop_last=True,", 20, 40),
        ("shuffle=True,", "sampler=list(range(10))*4,", 10, 80),
        ("logits=model(sequence=x)", "logits=model(sequence=x+100)", None, 80),
    ],
    ids=["internal-subset", "restricted-sampler-drop-last", "repeats", "transformed"],
)
def test_native_coverage_counts_matching_rows_only(tmp_path, original, updated, distinct, forwards):
    run, bridge = setup(tmp_path, PROJECT.replace(original, updated))
    run["card"]["splits"] = {"fit": 40, "validation": 8, "pilot": 7}
    bridge.update(preserve_fit=True, inner=8)
    d = samples()
    np.savez(
        tmp_path / "private/validation.npz", X=d["X_train"][:8], y=d["y_train"][:8]
    )
    fit = {k: d[k][8:] for k in ("X_train", "y_train")}
    code = takeover._program(bridge, {**takeover._cfg(run, bridge), "inspect": True})
    trace = takeover._read_json(takeover.execute(tmp_path, run, code, fit)["trace"])
    observed = trace["native_trace"]
    assert observed["fit_input_rows"] == 40 and observed["validation_input_rows"] == 8
    assert observed["fit_rows"] == distinct and observed["forward_rows"] == forwards
    assert observed["fit_coverage"] == ("partial" if distinct else "unverified")
    assert training.valid_coverage(observed)
    if "drop_last=True" in updated:
        assert any("drop_last=True" in name for name in observed["loaders"])
    from autorerep.openlab.scientist import _calibration_rows, visible_card
    run["lab"]["takeover"] = {**bridge, **trace}
    assert _calibration_rows(run, "fit") == 40
    exported = visible_card(run)["project"]["native_trace"]
    for field in ("fit_input_rows", "validation_input_rows", "fit_coverage", "fit_rows", "forward_rows"):
        assert exported[field] == observed[field]


def test_validation_is_never_drawn_from_the_training_set(tmp_path):
    if not sandbox.status({"torch": True})["available"]:
        pytest.skip("requires local torch guest")
    from test_signals58 import BINDING as LINEAR_BINDING
    from test_signals58 import PROJECT as LINEAR

    run, bridge = setup(tmp_path, LINEAR)
    run["card"].update(task="regression", n_features=1, n_classes=0, splits={"fit": 11})
    bridge.update(
        preserve_fit=True,
        inner=0,
        batch_size=11,
        entry="project.train",
        model_class="Mapper",
        source=LINEAR_BINDING,
        objective="mse",
        shuffle=False,
    )
    x = (np.arange(11) % 2 * 2.0 - 1)[:, None]
    code = takeover._program(bridge, {**takeover._cfg(run, bridge), "inspect": True})
    raw = takeover.execute(
        tmp_path, run, code, {"X_train": x, "y_train": x.flatten() * 0.5}
    )
    trace = takeover._read_json(raw["trace"])
    observed = trace["native_trace"]
    assert observed["fit_input_rows"] == 11 and observed["validation_input_rows"] == 0
    # Values repeat. The training input size cannot establish who was seen.
    assert observed["fit_rows"] is None and observed["fit_coverage"] == "unverified"
    assert observed["forward_rows"] == 11
    assert trace["fit_signals"]["rows"] == 11


@pytest.mark.parametrize("validation_count", [0, 7])
def test_recomputation_checks_fit_and_validation_counts_independently(validation_count):
    ref = {
        "fit_input_rows": 40, "validation_input_rows": validation_count,
        "fit_rows": 20, "fit_coverage": "partial", "forward_rows": 20,
    }
    bridge = {
        "native": True,
        "preserve_fit": True,
        "native_trace": ref,
        "entry": "project.train",
    }
    records = {
        arm: {
            **ref,
            "epochs": 1,
            "steps": 1,
            "backward": 1,
            "batches": 1,
            "calls": ["project.train"],
            "learning_rates": [0.1],
            "interventions": int(arm != "baseline"),
        }
        for arm in measure.ARMS
    }
    report = {
        "epochs_budget": 3,
        "epochs": 1,
        "native": records,
        "component_parameters": 0,
        "curves": {k: [1, 0.8] for k in records},
    }
    verify_native_training(bridge, report, 3, 40, validation_count)
    with pytest.raises(ValueError):
        verify_native_training(bridge, report, 3, 39, validation_count + 1)
    for changes in [
        {"fit_rows": 40, "fit_coverage": "complete"},
        {"fit_rows": 20, "fit_coverage": "complete"},
        {"fit_rows": 20, "fit_coverage": "unverified"},
        {"validation_input_rows": validation_count + 1},
    ]:
        records["candidate"].update(changes)
        with pytest.raises(ValueError):
            verify_native_training(bridge, report, 3, 40, validation_count)
        records["candidate"].update(ref)
    records["candidate"].update(fit_rows=None, fit_coverage="unverified")
    verify_native_training(bridge, report, 3, 40, validation_count)
