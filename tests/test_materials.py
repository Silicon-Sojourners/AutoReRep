import json
from zipfile import ZipFile

import numpy as np
import pytest
from safetensors.numpy import save_file
from scipy.special import softmax
from sklearn.neural_network import MLPClassifier

from autorerep.experiments import audit, execute, protocol
from autorerep.knowledge.cards import CKA, MEANS, MI, NORM, PCA
from autorerep.materials import initialize, visual_data


@pytest.fixture
def fitted(tmp_path):
    root = tmp_path / "fit"
    initialize(root, "digits")
    return root


def trial(root, card, channel=False, intervention=False):
    methods = dict(specialist=MI if channel else PCA, baseline=NORM, confirmation=CKA if channel else MEANS)
    kind = "intervention" if intervention else "hypothesis"
    p = protocol(card, kind, methods)
    return dict(kind=kind, id="E1A" if intervention else "E1", protocol=p,
                result=execute(root, p), audit=audit(root, p))


@pytest.mark.parametrize("extension", [".safetensors", ".npz"])
def test_imported_model_reproduces_logits_with_static_code(tmp_path, fitted, monkeypatch, extension):
    model = tmp_path / ("model" + extension)
    with np.load(fitted / "model.npz") as m:
        u, a, w, b = (m[k] for k in ("input_weights", "input_bias", "W", "b"))
        x = m["x_diag"]
    if extension == ".safetensors":
        # Lexicographic order differs from the network order.
        save_file({"encoder.weight": u.T.copy(), "encoder.bias": a, "classifier.weight": w.T.copy(),
                   "classifier.bias": b}, str(model))
    else:
        np.savez(model, input_weights=u, input_bias=a, W=w, b=b)
    code = tmp_path / "source.zip"
    marker = tmp_path / "executed"
    with ZipFile(code, "w") as z:
        z.writestr("src/net.py", "from torch import nn\n"
                  "def make():\n"
                  "    return nn.Sequential(nn.Flatten(), nn.Linear(64, 48), nn.ReLU(),"
                  " nn.Linear(in_features=48,out_features=10))\n"
                  f"open({str(marker)!r}, 'w').close()\n")
        z.writestr("unused.txt", "not a source")
    monkeypatch.setattr(MLPClassifier, "fit", lambda *_: pytest.fail("imported checkpoint was retrained"))
    root = tmp_path / "new"
    card = initialize(root, "digits", model_path=model, code_path=code)
    assert card["model_source"] == "imported" and card["parameters"] == sum(t.size for t in (w, b, u, a))
    assert card["code"]["matched"] and card["code"]["layers"] == ["Linear", "ReLU", "Linear"]
    assert card["code"]["files"] == ["src/net.py"] and card["code"]["symbols"] == ["make"]
    assert not marker.exists() and "open(" not in (root / "card.json").read_text(encoding="utf8")
    viz = visual_data(root)
    assert [(layer["id"], layer["dim"]) for layer in viz["layers"]] == [
        ("X", 64), ("hidden.linear", 48), ("hidden.relu", 48), ("logits", 10), ("probabilities", 10)]
    prob = softmax(np.maximum(x @ u + a, 0) @ w + b, axis=1)
    np.testing.assert_allclose([s["probabilities"] for s in viz["probabilities"]["samples"]], prob)
    assert not viz["loss"] and viz["method"] is None
    assert trial(root, card)["audit"]["eligible"]
    target = trial(root, card, intervention=True)
    assert target["audit"]["level"] == "A"
    assert visual_data(root, target)["method"] is None


def test_code_only_sets_training_width_and_uses_no_imports(tmp_path):
    code = tmp_path / "network.py"
    code.write_text("from missing import nn\nmodel = nn.Sequential(nn.Linear(64, 24), nn.ReLU(), nn.Linear(24, 10))\n")
    card = initialize(tmp_path, "digits", code_path=code)
    assert card["n_features"] == 24 and card["model_source"] == "trained" and card["code"]["matched"]
    assert visual_data(tmp_path)["loss"]


def test_code_only_without_declarative_network_is_explicit(tmp_path):
    code = tmp_path / "analysis.py"
    code.write_text("def analyze():\n    return 2\nraise Exception('never executed')")
    card = initialize(tmp_path, "digits", code_path=code)
    assert card["n_features"] == 48 and not card["code"]["matched"]
    assert card["code"]["symbols"] == ["analyze"]


def test_wrong_dimensions_and_missing_layers_fail_before_checkpoint(tmp_path):
    model = tmp_path / "model.npz"
    code = tmp_path / "network.py"
    np.savez(model, W=np.ones((64, 10)), b=np.ones(10))
    code.write_text("net = nn.Sequential(nn.Linear(2, 10))")
    with pytest.raises(ValueError, match="不匹配"):
        initialize(tmp_path, "digits", code_path=code, model_path=model)
    code.write_text("net = nn.Sequential(nn.Conv2d(1,2,3))")
    with pytest.raises(ValueError, match="Sequential"):
        initialize(tmp_path, "digits", code_path=code, model_path=model)
    code.write_text("def invalid(")
    with pytest.raises(ValueError, match="语法"):
        initialize(tmp_path, "digits", code_path=code)
    np.savez(model, W=np.ones((64, 10)))
    with pytest.raises(ValueError, match="W 和 b"):
        initialize(tmp_path, "digits", model_path=model)
    np.savez(model, W=np.full((64, 10), np.nan), b=np.zeros(10))
    with pytest.raises(ValueError, match="有限"):
        initialize(tmp_path, "digits", model_path=model)
    assert not (tmp_path / "card.json").exists()


def test_direct_readout_constant_input_preserves_probabilities(tmp_path):
    path, weights = tmp_path / "xy.npz", tmp_path / "head.npz"
    np.savez(path, Z=np.ones((600, 3)), y=np.arange(600) % 2, seed=17,
             role=np.repeat(["fit", "diagnosis", "target"], [360, 120, 120]))
    np.savez(weights, **{"fc.weight": np.zeros((2, 3)), "fc.bias": np.array([1., 0.])})
    card = initialize(tmp_path, "npz", npz_path=path, model_path=weights)
    assert card["model_source"] == "imported" and card["site"] == "Z"
    vis = visual_data(tmp_path)
    assert [l["id"] for l in vis["layers"]] == ["Z", "logits", "probabilities"]
    assert all(l["variance"] == [0, 0] for l in vis["layers"])
    assert vis["probabilities"]["confidence"] == pytest.approx(softmax([1., 0.])[0])
    assert vis["probabilities"]["accuracy"] == .5
    json.dumps(vis, allow_nan=False)


@pytest.mark.parametrize("channel", [True, False])
def test_views_use_matched_diagnostic_rows_and_saved_axes(fitted, channel):
    card = json.loads((fitted / "card.json").read_text(encoding="utf-8"))
    holdout = (fitted / "target.npz").rename(fitted / "heldout.npz")
    exp = trial(fitted, card, channel=channel)
    view = visual_data(fitted, exp)
    method = view["method"]
    assert method["experiment_id"] == exp["id"]
    assert method["id"] == exp["protocol"]["methods"]["specialist"]
    assert [row["id"] for row in view["probabilities"]["samples"]] == [p[-1] for p in method["before"]]
    assert [p[-1] for p in method["after"]] == [p[-1] for p in method["before"]]
    with np.load(fitted / "hypothesis-1.npz") as raw, np.load(holdout) as hidden:
        assert not np.intersect1d([p[-1] for p in method["before"]], hidden["ids"]).size
        assert sum(b["count"] for b in view["probabilities"]["bins"]) == len(raw["ids"])
        np.testing.assert_allclose(method["axes"], raw["specialist_axes"])
        np.testing.assert_allclose([x["after"] for x in view["probabilities"]["samples"]],
                                   softmax(raw["specialist"], axis=1))
        assert method["changed"] == int((raw["original"].argmax(1) != raw["specialist"].argmax(1)).sum())
    if channel:
        assert method["changed"] > 0
    else:
        np.testing.assert_allclose(np.array(method["before"])[:, :2], np.array(method["after"])[:, :2], atol=1e-10)
    assert 0 <= method["energy"] <= 1
    assert visual_data(fitted, {**exp, "audit": {"validity": "X"}})["method"] is None
    json.dumps(view, allow_nan=False)


def test_legacy_checkpoint_does_not_fabricate_input_rows(fitted):
    with np.load(fitted / "model.npz") as m:
        items = {key: m[key] for key in m if key not in ("x_train", "x_diag")}
    np.savez(fitted / "model.npz", **items)
    assert visual_data(fitted)["layers"][0]["id"] == "hidden.relu"


def test_visual_comparison_rejects_mismatched_logits(fitted):
    card = json.loads((fitted / "card.json").read_text(encoding="utf-8"))
    exp = trial(fitted, card)
    path = fitted / "hypothesis-1.npz"
    with np.load(path) as f:
        results = dict(f)
    results["specialist"][0, 0] += 1.
    np.savez(path, **results)
    with pytest.raises(ValueError, match="投影和读出"):
        visual_data(fitted, exp)


def test_layer_neighbors_use_full_vectors_and_keep_panel_ids(fitted):
    viz = visual_data(fitted)
    with np.load(fitted / "model.npz") as f:
        x, y = f["x_diag"], f["y_diag"]
    n = min(400,len(x))
    near = viz["layers"][0]["neighborhood"]
    direct = np.linalg.norm(x[:n] - x[12], axis=1)
    direct[12] = np.inf
    expected = np.argsort(direct, kind="stable")[:5]
    np.testing.assert_array_equal(near["indices"][12], expected)
    assert near["overlap"] is None
    assert near["count"] == n
    assert near["agreement"] == pytest.approx((y[near["indices"]] == y[:n, None]).mean())
    same = y[:n,None] == y[None,:n]
    np.fill_diagonal(same, False)
    assert near["chance"] == pytest.approx(same.sum() / (n*(n-1)))
    last = None
    for layer in viz["layers"]:
        nb = layer["neighborhood"]
        assert all(i not in row for i,row in enumerate(nb["indices"]))
        if last is not None:
            count = sum(len(set(a) & set(b)) for a,b in zip(nb["indices"],last))
            assert nb["overlap"] == pytest.approx(count/(n*5))
        last = nb["indices"]


@pytest.mark.parametrize("channel",[False,True])
def test_full_space_error_and_probability_drift_use_same_rows(fitted, channel):
    card = json.loads((fitted / "card.json").read_text(encoding="utf-8"))
    exp = trial(fitted, card, channel=channel)
    method = visual_data(fitted, exp)["method"]
    impact = method["impact"]
    with np.load(fitted / "model.npz") as m, np.load(fitted / "hypothesis-1.npz") as raw:
        x = m["z_diag"] - m["z"].mean(axis=0)
        a = raw["specialist_axes"]
        residual = np.linalg.norm(x @ (np.eye(a.shape[0])-a @ a.T),axis=1) / np.linalg.norm(x,axis=1)
        tv = abs(softmax(raw["specialist"],axis=1)-softmax(raw["original"],axis=1)).sum(1)*.5
        np.testing.assert_allclose(residual[:400], impact["residual"])
        np.testing.assert_allclose(tv[:400], impact["tv"])
        assert impact["tv_mean"] == pytest.approx(tv.mean())
        assert impact["tv_p95"] == pytest.approx(np.quantile(tv,.95))
        assert impact["residual_mean"] == pytest.approx(residual.mean())
        assert impact["repaired"]-impact["new_errors"] == (
            (raw["specialist"].argmax(1)==m["y_diag"]).sum()-(raw["original"].argmax(1)==m["y_diag"]).sum())
        if not channel:
            # The original two PCA coordinates are invariant, but neither the vector nor the softmax is.
            np.testing.assert_allclose(np.array(method["before"])[:,:2], np.array(method["after"])[:,:2], atol=1e-10)
            assert impact["residual_mean"] > 0 and impact["tv_mean"] > 0
