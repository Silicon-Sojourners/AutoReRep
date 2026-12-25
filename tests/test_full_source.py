"""The source determines membership and settings, never a filename or the local host."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from autorerep.local import save_json
from autorerep.openlab import repojudge, source_coverage as cov, source_protocol as sp
from autorerep.openlab.distance_blocks import by_class, distinct_top


@pytest.fixture
def project(tmp_path):
    folder = tmp_path
    src = folder / "source"
    src.mkdir()
    (src / "cfg.yaml").write_text(
        "seed: 0\nbatch_size: 13\nepochs: 57\nmetric: accuracy\nshots: 16\n"
    )
    (src / "README.md").write_text("Our old toy example used 16-shot. epochs: 10")
    (src / "main.py").write_text("# epochs = 10")
    data = dict(
        X=np.arange(24).reshape(12, 2),
        y=np.arange(12) % 2,
        role=np.repeat(["fit", "diagnosis", "target"], [8, 2, 2]),
        groups=np.arange(12),
    )
    rows = [
        dict(path=f"{i:03d}.png", role=str(role), label=int(i % 2))
        for i, role in enumerate(data["role"])
    ]
    save_json(folder / "manifest.json", rows)
    return folder, data, rows


def confirm(p, **values):
    request = sp.Confirmation(
        confirmed=True,
        revision=p["revision"],
        reasons={"samples": "This dataset is the paper benchmark."},
        values={f["key"]: f["value"] or "See attached source." for f in p["fields"]},
        constraints=values,
    )
    return sp.confirm(p, request)


def test_config_restored_never_inferred_from_counts_or_filename(project):
    folder, data, rows = project
    p = sp.discover(folder, sp.inputs(folder, data, "accuracy"))
    assert p["constraints"] == dict(seed=0, batch_size=13, epochs=57, metric="accuracy")
    assert cov.check(folder, confirm(p), data, launch=True)["status"] == "unverified"
    for name in ("epochs", "batch_size", "seed", "metric", "shots"):
        with pytest.raises(ValueError):
            confirm(p, **{name: "mae" if name == "metric" else 16})
    with pytest.raises(ValueError, match="seed"):
        sp.discover(folder, sp.inputs(folder, data, "accuracy", seed=42))
    save_json(folder / cov.POPULATION, rows[::-1])
    p = confirm(sp.discover(folder, sp.inputs(folder, data, "accuracy")))
    assert cov.check(folder, p, data, launch=True)["status"] == "full"
    (folder / cov.POPULATION).unlink()
    with pytest.raises(ValueError, match="removed"):
        cov.check(folder, p, data, launch=True)


@pytest.mark.parametrize("change", ["label", "name", "role", "omit", "more", "repeat"])
def test_reject_population_drift_even_at_equal_count(project, change):
    folder, data, rows = project
    pop = deepcopy(rows)
    if change == "label":
        pop[0]["label"] = 1
    if change == "name":
        pop[0]["path"] = "hidden.png"
    if change == "role":
        pop[0]["role"] = "target"
    if change == "omit":
        pop.pop()
    if change == "more":
        pop.append(dict(path="missing.png", role="test", label=1))
    if change == "repeat":
        pop.append(pop[0])
    save_json(folder / cov.POPULATION, pop)
    with pytest.raises(ValueError):
        cov.verify(folder, data, pending=True)


@pytest.mark.parametrize(
    "line",
    [
        "Do not use the 4-shot protocol.",
        "Unlike the 4-shot baseline, use all data.",
        "We use 4-shot or 8-shot.",
        "We use 4-shot for comparison.",
        "We train the auxiliary task on Dataset A in a 4-shot setting.",
        "We use 4-shot evaluation.",
    ],
)
def test_subset_only_when_source_paper_requires_it(project, line):
    folder, data, rows = project
    save_json(
        folder / cov.POPULATION, rows + [dict(path="extra.png", role="train", label=1)]
    )
    (folder / "paper.txt").write_text(line)
    p = sp.discover(folder, sp.inputs(folder, data, "accuracy"))
    assert p["coverage"]["status"] == "unverified"
    if line != "We use 4-shot evaluation.":
        with pytest.raises(ValueError):
            cov.check(folder, confirm(p), data)
        with pytest.raises(ValueError):
            confirm(p, shots=4)
        return
    assert p["choices"]["shots"] == [4] and "shots" not in p["constraints"]
    with pytest.raises(ValueError):
        cov.check(folder, confirm(p), data)
    p = confirm(p, shots=4)
    assert cov.check(folder, p, data)["status"] == "paper_few_shot"
    assert p["coverage"]["train_rows"] == 8 and p["coverage"]["source_rows"] == 9
    with pytest.raises(ValueError):
        cov.verify(folder, data, shots=2)


def test_named_splits_preserve_order_labels_groups_seed(tmp_path):
    p = tmp_path / "data.npz"
    x = np.arange(104).reshape(52, 2)
    y = np.arange(52) % 2
    np.savez(p, X_train=x[:42], y_train=y[:42], X_test=x[42:], y_test=y[42:], seed=0)
    with pytest.raises(ValueError):
        repojudge.normalize_archive(p, metadata={"seed": 17})
    meta = {}
    assert repojudge.normalize_archive(p, metadata=meta)
    assert meta == dict(seed=0)
    actual = repojudge.validate(p, "accuracy")
    np.testing.assert_array_equal(actual["X"], x)
    np.testing.assert_array_equal(actual["y"], y)
    np.testing.assert_array_equal(
        actual["role"], np.repeat(["fit", "target"], [42, 10])
    )
    assert (tmp_path / "source-partitions.npz").is_file()


@pytest.mark.parametrize("offset", [0, 1.0e8])
def test_exhaustive_block_search_matches_direct_distances(offset):
    rng = np.random.default_rng(13)
    x = rng.normal(size=(120, 11)) + offset
    x[10:27] = x[1]
    x[5] = x[6]
    y = np.arange(len(x)) % 4
    group = np.arange(len(x)) // 2
    group[9:27] = group[9]
    order = rng.permutation(len(y))
    d = cdist(x, x[order])
    for j, ids, cost in distinct_top(x, x[order], group[order]):
        expected = {}
        for k in np.argsort(d[j], kind="stable"):
            expected.setdefault(group[order[k]], k)
        np.testing.assert_array_equal(ids, list(expected.values())[:5])
        np.testing.assert_allclose(cost, d[j, ids] ** 2, atol=1e-12)
    nearest, sep, ties = by_class(x, x[order], y, group, order)
    d[group[:, None] == group[order]] = np.inf
    a = y[:, None] == y[order]
    pos, neg = [d.min(axis=1, where=s, initial=np.inf) for s in (a, ~a)]
    valid = pos + neg > 0
    np.testing.assert_array_equal(nearest, order[d.argmin(axis=1)])
    np.testing.assert_allclose(sep, (pos - neg)[valid] * -1 / (pos + neg)[valid])
    assert ties == int(((d == d.min(axis=1, keepdims=True)).sum(1) > 1).sum())


def test_extract_real_recipe_and_reject_changes(project):
    folder, data, _ = project
    (folder / "source/optimizer.yaml").write_text(
        "optimizer: AdamW\nlr: 6e-4\nweight_decay: .01\nlr_scheduler: cosine\n"
    )
    p = sp.discover(folder, sp.inputs(folder, data, "accuracy"))
    c = confirm(p)["constraints"]
    assert c["optimizer"] == "AdamW" and c["scheduler"] == "cosine"
    assert c["learning_rate"] == 0.0006 and c["weight_decay"] == 0.01
    with pytest.raises(ValueError):
        confirm(p, learning_rate=0.03)
    for line in (
        "epochs=3.5",
        "shots=-1",
        "batch_size=64 * world_size",
        "lr=1e-4*2",
        "optimizer=cfg.optim",
    ):
        assert list(sp._scalars(line)) == []


def test_large_folds_agree_with_independent_exhaustive_replay():
    from autorerep.openlab.transfer_risk import neighborhood
    from tools.audit_transfer import anchors

    rng = np.random.default_rng(43)
    x = rng.normal(size=(2840, 11)).astype(np.float32)
    x[0:24] = x[-1]
    y = rng.integers(0, 10, len(x))
    g = np.arange(len(x))
    g[:19] = 0
    folds = g % 4
    actual = neighborhood(x, y, g, folds)
    for key, values in zip(
        ("anchor", "vote", "distance"), anchors(x, y, g, folds), strict=True
    ):
        np.testing.assert_array_equal(actual[key], values)


def test_unresolved_configs_do_not_guess_a_training_recipe(project):
    folder, data, _ = project
    (folder / "source/extra.yaml").write_text(
        "seed: 71\noptimizer: AdamW\nlearning_rate: .0003"
    )
    (folder / "source/config2.yaml").write_text("optimizer: SGD\nlearning_rate: 2e-3")
    p = sp.discover(folder, sp.inputs(folder, data, "accuracy", seed=0))
    assert set(p["choices"]["optimizer"]) == {"AdamW", "SGD"}
    assert set(p["choices"]["learning_rate"]) == {0.0003, 0.002}
    assert p["constraints"]["seed"] == 0 and "learning_rate" not in p["constraints"]
    with pytest.raises(ValueError):
        sp.discover(folder, sp.inputs(folder, data, "accuracy", seed=29))
