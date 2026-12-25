import json

import numpy as np
import pytest
from scipy.special import logsumexp

from autorerep.experiments import audit, execute, prepare, prerequisite, protocol
from autorerep.knowledge.cards import CKA, MEANS, MI, NORM, PCA


def bundle(specialist=PCA, confirmation=MEANS):
    return dict(specialist=specialist, baseline=NORM, confirmation=confirmation)


def arrays(path):
    with np.load(path) as data:
        return dict(data)


@pytest.fixture
def digits(tmp_path):
    card = prepare(tmp_path, "digits", seed=17)
    return card, protocol(card, "hypothesis", bundle()), protocol(card, "intervention", bundle())


def test_diagnostic_and_heldout_are_disjoint_and_recomputable(tmp_path, digits):
    card, plan, trial = digits
    hidden = (tmp_path / "target.npz").rename(tmp_path / "hidden.npz")
    pilot = prerequisite(tmp_path, card)
    assert pilot["nonconstant_features"] >= pilot["effective_rank"] >= plan["rank"]
    with pytest.raises(ValueError, match="功能审阅"):
        execute(tmp_path, trial)
    execute(tmp_path, plan)
    diagnosis = audit(tmp_path, plan)
    assert (diagnosis["validity"], diagnosis["direction"], diagnosis["level"]) == ("V", 1, "F")
    assert diagnosis["eligible"]
    hidden.rename(tmp_path / "target.npz")
    execute(tmp_path, trial)
    result = audit(tmp_path, trial)
    assert (result["validity"], result["direction"], result["level"]) == ("V", 1, "A")
    assert not result["eligible"]
    model = arrays(tmp_path / "model.npz")
    target = arrays(tmp_path / "target.npz")
    raw = arrays(tmp_path / "intervention-1.npz")
    diagnostic = arrays(tmp_path / "hypothesis-1.npz")
    assert np.array_equal(target["ids"], raw["ids"])
    assert not np.intersect1d(raw["ids"], np.r_[model["train_ids"], diagnostic["ids"]]).size
    z = np.maximum(target["x"] @ model["input_weights"] + model["input_bias"], 0.)
    center = model["z"].mean(0)
    for role in ("specialist", "confirmation", "baseline"):
        a = raw[role + "_axes"]
        assert np.array_equal(a, diagnostic[role + "_axes"])
        np.testing.assert_allclose(a.T @ a, np.eye(plan["rank"]), atol=1e-12)
        projected = (z - center) @ (a @ a.T) + center
        np.testing.assert_allclose(projected @ model["W"] + model["b"], raw[role])

    def cross_entropy(logits):
        return (logsumexp(logits, axis=1) - logits[np.arange(len(z)), target["y"]]).mean()

    effect = cross_entropy(raw["baseline"]) - cross_entropy(raw["specialist"])
    assert result["comparisons"][0]["delta"] == pytest.approx(effect)
    assert result["metrics"][2]["value"] == pytest.approx(
        (raw["specialist"].argmax(1) == target["y"]).mean() * 100)
    assert raw["random"].shape == (16, len(z), card["n_classes"])
    assert np.unique(raw["permuted"], axis=0).shape[0] == 16
    with pytest.raises(ValueError, match="已使用"):
        execute(tmp_path, dict(trial, round_id=2))


def test_channel_is_a_real_alternative_and_can_limit_a_claim(tmp_path, digits):
    card, _, _ = digits
    plan = protocol(card, "hypothesis", bundle(MI, CKA))
    execute(tmp_path, plan)
    result = audit(tmp_path, plan)
    assert (result["validity"], result["direction"], result["level"]) == ("V", -1, "F")
    assert result["comparisons"][-1]["high"] < -plan["margin_pp"]
    assert not result["eligible"]
    with pytest.raises(ValueError, match="功能审阅"):
        execute(tmp_path, protocol(card, "intervention", bundle(MI, CKA)))
    swapped = protocol(card, "hypothesis", bundle(CKA, MI), round_id=2)
    execute(tmp_path, swapped)
    first, second = [arrays(tmp_path / f"hypothesis-{i}.npz") for i in (1, 2)]
    assert np.array_equal(first["confirmation"], second["specialist"])
    assert not np.array_equal(first["specialist"], second["specialist"])
    assert np.array_equal(first["baseline"], second["baseline"])
    assert not np.array_equal(first["permuted"], first["permuted_confirmation"])


def test_protocol_resume_and_completed_trial_does_not_rerun(tmp_path, digits, monkeypatch):
    _, plan, trial = digits
    execute(tmp_path, plan)
    assert audit(tmp_path, plan)["eligible"]
    review = tmp_path / "hypothesis-1.audit.json"
    record = json.loads(review.read_text(encoding="utf-8"))
    record["checks"].append({"name": "来源复核", "passed": True})
    review.write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "intervention-1.json").write_text(json.dumps(trial), encoding="utf-8")
    (tmp_path / "intervention-1.tmp.npz").write_bytes(b"incomplete")
    record = execute(tmp_path, trial)
    assert "来源复核" == json.loads(review.read_text(encoding="utf-8"))["checks"][-1]["name"]
    assert not (tmp_path / "intervention-1.tmp.npz").exists()
    assert audit(tmp_path, trial)["level"] == "A"
    monkeypatch.setattr("autorerep.experiments.execution._raw", lambda *_: pytest.fail("rerun"))
    assert execute(tmp_path, trial) == record
    with pytest.raises(ValueError, match="不同"):
        execute(tmp_path, dict(trial, methods=bundle(MEANS, PCA)))


@pytest.mark.parametrize("change", ["remove_control", "alter_logits", "shuffle_ids"])
def test_stale_positive_review_cannot_override_invalid_raw_evidence(tmp_path, digits, change):
    _, plan, trial = digits
    execute(tmp_path, plan)
    assert audit(tmp_path, plan)["eligible"]
    path = tmp_path / "hypothesis-1.npz"
    raw = arrays(path)
    if change == "remove_control":
        del raw["permuted"]
    elif change == "alter_logits":
        raw["specialist"][0, 0] += 1
    else:
        raw["ids"] = raw["ids"][::-1]
    np.savez(path, **raw)
    with pytest.raises(ValueError, match="功能审阅"):
        execute(tmp_path, trial)
    assert not (tmp_path / "intervention-1.json").exists()
    result = audit(tmp_path, plan)
    assert (result["validity"], result["direction"], result["level"]) == ("X", None, None)


def test_review_cannot_approve_changed_protocol_or_unresolved_target(tmp_path, digits):
    _, plan, trial = digits
    execute(tmp_path, plan)
    assert audit(tmp_path, dict(plan, margin_pp=10.))["validity"] == "X"
    assert audit(tmp_path, plan)["eligible"]
    target = arrays(tmp_path / "target.npz")
    target["x"][:] = 0.  # Synthetic shift: no feature variation in held-out inputs.
    np.savez(tmp_path / "target.npz", **target)
    execute(tmp_path, trial)
    result = audit(tmp_path, trial)
    assert (result["validity"], result["direction"], result["level"]) == ("U", None, None)


@pytest.mark.parametrize("mode", ["X", "Z", "head"])
def test_npz_binary_inputs_original_linear_readout(tmp_path, mode):
    x = np.random.default_rng(2).normal(size=(400, 6))
    x[:, 0] += .8 * np.sign(x[:, 0])
    y = np.where(x[:, 0] > 0, "pos", "neg")
    source = {"X" if mode == "X" else "Z": x, "y": y, "seed": 17,
              "role": np.repeat(["fit", "diagnosis", "target"], [240, 80, 80])}
    w, b = np.outer([1, 0, 0, 0, 0, 0], [-1., 1.]), np.zeros(2)
    if mode == "head":
        source.update(W=w, b=b)
    path = tmp_path / "input.npz"
    np.savez(path, **source)
    card = prepare(tmp_path, "npz", npz_path=path, weights=None if mode == "head" else [(w, b)])
    model = arrays(tmp_path / "model.npz")
    assert model["W"].shape == (card["n_features"], 2)
    assert model["label_order"].tolist() == ["neg", "pos"]
    if mode == "head":
        assert np.array_equal(source["W"], model["W"])
    plan = protocol(card, "hypothesis", bundle(MEANS, PCA))
    execute(tmp_path, plan)
    assert audit(tmp_path, plan)["validity"] != "X"


def test_npz_rejects_misaligned_labels_and_reports_degenerate_features(tmp_path):
    path = tmp_path / "data.npz"
    x = np.ones((100, 4))
    np.savez(path, Z=x, y=np.ones(99))
    with pytest.raises(ValueError, match="配对"):
        prepare(tmp_path, "npz", npz_path=path)
    np.savez(path, Z=x, y=np.arange(100) % 2, W=np.eye(4, 2), b=np.zeros(2), seed=17,
             role=np.repeat(["fit", "diagnosis", "target"], [60, 20, 20]))
    card = prepare(tmp_path, "npz", npz_path=path)
    diagnostic = prerequisite(tmp_path, card)
    assert not diagnostic["nondegenerate"]
    assert diagnostic["effective_rank"] == diagnostic["nonconstant_features"] == 0


def test_indistinguishable_channel_selections_are_valid_but_inconclusive(tmp_path):
    z = np.random.default_rng(2).normal(size=(400, 6))
    y = np.arange(len(z)) % 2
    z[:, 0] = 2 * y - 1
    w = np.outer([1., 0, 0, 0, 0, 0], [-1., 1.])
    path = tmp_path / "data.npz"
    np.savez(path, Z=z, y=y, W=w, b=np.zeros(2), seed=17,
             role=np.repeat(["fit", "diagnosis", "target"], [240, 80, 80]))
    card = prepare(tmp_path, "npz", npz_path=path)
    plan = protocol(card, "hypothesis", bundle(MI, CKA), fraction=1/6)
    execute(tmp_path, plan)
    result = audit(tmp_path, plan)
    assert result["comparisons"][0]["delta"] == 0.
    assert (result["validity"], result["direction"], result["level"]) == ("V", 0, "F")
    assert not result["eligible"]


def test_mutual_information_reuses_train_bins_but_review_refits_independently(tmp_path, digits, monkeypatch):
    from autorerep.experiments import engine
    card = digits[0]
    calls = []
    original = engine._quantile_bins
    def track(z):
        calls.append(z.shape)
        return original(z)
    monkeypatch.setattr(engine, "_quantile_bins", track)
    plan = protocol(card, "hypothesis", bundle(MI, CKA))
    execute(tmp_path, plan)
    shape = (card["splits"]["train"], card["n_features"])
    assert calls == [shape]
    checked = audit(tmp_path, plan)
    assert calls == [shape, shape]
    assert checked["direction"] == -1
    # Independently fit fresh bins for each label permutation and compare every row.
    with np.load(tmp_path/"model.npz") as model:
        z, y, w = model["z"], model["y"], model["W"]
        z = z - z.mean(0)
        bins = original(z)
        for seed in range(4):
            shuffled = np.random.default_rng(seed).permutation(y)
            params = MI, z, shuffled, w, plan["rank"], seed
            np.testing.assert_array_equal(engine._basis(*params, bins=bins), engine._basis(*params))
