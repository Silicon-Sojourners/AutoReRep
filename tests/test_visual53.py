"""Verify the forward trace, 3D frame and linked high-dimensional preview."""
import json

import numpy as np
import pytest
from sklearn.decomposition import PCA

from autorerep.experiments import audit, execute, protocol
from autorerep.knowledge.cards import CKA, MI, NORM
from autorerep.materials import initialize, visual_data
from autorerep.materials.views import _layer
from autorerep.studio import summaries, visual_facts


def layer(x, d):
    return _layer("Z", "", "", x, d, np.zeros(len(d)), np.arange(len(d)), 17)[0]


def test_training_axes_and_features_stay_fixed_when_diagnostic_data_change():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(430, 27)) * np.arange(1, 28)
    d = rng.normal(size=(710, 27))
    d[:, 0] *= 1e5
    v = layer(x, d)
    space = v["space"]
    pc = PCA(n_components=3, svd_solver="full").fit(x)
    expected = pc.transform(d[:400])
    np.testing.assert_allclose(np.array(v["points"])[:, :2], expected[:, :2], atol=1e-9)
    np.testing.assert_allclose(space["depth"], expected[:, 2], atol=1e-9)
    np.testing.assert_allclose(v["variance"] + [space["pc3"]], pc.explained_variance_ratio_)
    columns = np.argsort(-x.var(0))[:16]
    assert 0 not in columns
    assert space["channels"] == columns.tolist()
    np.testing.assert_array_equal(space["values"], d[:400, columns])
    # A later diagnostic row must not move the existing projected coordinates.
    assert v["space"] == layer(x, d[:400])["space"]


@pytest.mark.parametrize("mode", ["two", "flat", "dependent"])
def test_no_spurious_z_axis(mode):
    x = np.random.default_rng(7).normal(size=(64, 2))
    if mode == "flat":
        x = np.ones((64, 6))
    if mode == "dependent":
        x = np.column_stack([x, 5*x[:, 1]-3*x[:, 0]])
    v = layer(x, x)
    assert "depth" not in v["space"] and "pc3" not in v["space"]
    assert v["space"]["channels"] == list(range(x.shape[1]))
    assert len(v["variance"]) == 2
    json.dumps(v, allow_nan=False)


def test_reconstruction_and_activation_panels_match_the_saved_trial_without_holdout(tmp_path):
    root = tmp_path / "trial"
    card = initialize(root, "digits")
    (root / "target.npz").rename(root / "untouched.npz")
    p = protocol(card, "hypothesis", dict(specialist=MI, baseline=NORM, confirmation=CKA))
    exp = dict(kind="hypothesis", id="E1", protocol=p, result=execute(root, p), audit=audit(root, p))
    view = visual_data(root, exp)
    with np.load(root / "model.npz") as fit, np.load(root / "hypothesis-1.npz") as trial:
        site = next(l for l in view["layers"] if l["id"] == card["site"])
        cols = site["space"]["channels"]
        a = trial["specialist_axes"]
        z = fit["z"]
        observed = fit["z_diag"]
        np.testing.assert_allclose(site["space"]["values"], observed[:, cols])
        result = view["method"]["after_space"]
        rec = (observed - z.mean(0)) @ a @ a.T + z.mean(0)
        np.testing.assert_allclose(result["values"], rec[:, cols], atol=1e-10)
        pc = PCA(n_components=3, svd_solver="full").fit(z)
        np.testing.assert_allclose(result["depth"], pc.transform(rec)[:, 2], atol=1e-9)
        for item in view["layers"]:
            assert [p[-1] for p in item["points"]] == fit["diag_ids"].tolist()
            assert len(item["space"]["values"]) == len(fit["diag_ids"])
    # Only aggregated statistics may be visible to the external explanation model.
    text = json.dumps([summaries(view), visual_facts(view)])
    assert all(k not in text for k in ('"depth"', '"values"', '"space"', '"after_space"'))
    json.dumps(view, allow_nan=False)
