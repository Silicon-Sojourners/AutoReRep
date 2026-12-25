"""Frozen-checkpoint experiments and truthful readout exhibits."""

import io

import numpy as np
import pytest
from PIL import Image
from scipy.special import softmax

from autorerep.local import save_json
from autorerep.openlab import readout
from autorerep.openlab import vision_exhibit as visual
from tools.check_open_study import check


def test_scores_invariant_to_joint_offset_and_reversing_views():
    x = np.random.default_rng(5).normal(size=(50, 2, 7))
    z, u = readout.features(x)
    np.testing.assert_allclose(z.max(1), 0)
    altered = readout.features(x[:, ::-1] + 2)
    for actual, expected in zip(altered, (z, u)):
        np.testing.assert_allclose(actual, expected, atol=1e-12)
    with pytest.raises(ValueError):
        readout.features(x[:, 0])
    x[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        readout.features(x)


def test_scale_alone_preserves_top1_and_skips_generated_basis(monkeypatch):
    v = np.random.default_rng(4).normal(size=(200, 2, 8))
    monkeypatch.setattr(readout, "basis", lambda *args: pytest.fail("unused basis"))
    scores = readout.predict(v, "not called", [0.8])
    np.testing.assert_array_equal(
        scores["candidate"].argmax(1), scores["control"].argmax(1)
    )
    assert not np.array_equal(scores["candidate"], scores["control"])
    np.testing.assert_allclose(scores["baseline"], softmax(v[:, 0], axis=1), rtol=1e-6)
    np.testing.assert_allclose(scores["control"], softmax(v.mean(1), axis=1), rtol=1e-6)


def test_fit_can_reject_complexity_and_keeps_counterexamples():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(800, 2, 5))
    z, _ = readout.features(x)
    y = np.array([rng.choice(5, p=p) for p in softmax(z * 2, axis=1)])
    result = readout.fit_candidate(x, y, np.zeros_like(z), 6)
    assert (
        result["passed"]
        and result["choice"] == "scale"
        and 1.3 < result["weights"][0] < 3
    )
    assert result["failed_examples"] > 0 and result["worst_loss_difference"] > 0


def test_disagreeing_and_degenerate_implementations_are_not_evidence(monkeypatch):
    x = np.random.default_rng(2).normal(size=(130, 2, 4))
    monkeypatch.setattr(readout, "basis", lambda sign, z, u: sign * z)
    with pytest.raises(ValueError, match="不一致"):
        readout.pilot(1, -1, x)
    with pytest.raises(ValueError, match="常数"):
        readout.pilot(0, 0, x)
    assert readout.pilot(1, 1, x) == 0


def test_candidate_feature_cannot_read_other_rows(monkeypatch):
    monkeypatch.setattr(readout, "basis", lambda source, z, u: z - z.mean(0))
    with pytest.raises(ValueError, match="逐张"):
        readout.pilot("same", "same", np.random.default_rng(3).normal(size=(50, 2, 5)))


def test_docker_feature_only_receives_unlabelled_scores():
    if not readout.sandbox.status()["available"]:
        pytest.skip("requires local Docker")
    z = np.random.default_rng(8).normal(size=(43, 12))
    u = abs(z)
    d = readout.basis("def basis(z,u):\n    return np.sign(z)*u", z, u)
    np.testing.assert_array_equal(z, d)


def test_selection_includes_both_corrected_and_broken_samples_and_extremes():
    y = np.zeros(100, int)
    before = np.tile([1.0, 0.0], (100, 1))
    after = before.copy()
    before[4] = [0.0, 1.0]
    after[24] = [0.0, 1.0]
    take = visual.select(y, {"baseline": before, "candidate": after}, np.arange(100))
    assert {0, 99, 4, 24} <= set(take) and len(set(take)) == len(take)


def test_image_offset_and_flat_response_have_no_invented_hotspot(tmp_path):
    raw = io.BytesIO()
    Image.new("RGB", (277, 320), (71, 90, 113)).save(raw, "PNG")
    (tmp_path / "data.tar.gz").write_bytes(b"prefix" + raw.getvalue())
    im = visual.crop(tmp_path, ["x", 6, len(raw.getvalue()), 0], 235)
    assert im.size == (224, 224)
    assert visual.activation(im, np.ones((4, 4))).tobytes() == im.tobytes()
    assert visual.activation(im, np.eye(7)).tobytes() != im.tobytes()
    assert visual.jpeg(im).startswith("data:image/jpeg;base64,")


def test_unverified_new_record_does_not_pass_bundle_checks(tmp_path):
    save_json(
        tmp_path / "run.json",
        {"engine": "openlab", "lab": {"kind": "pretrained"}, "card": {}},
    )
    assert check(tmp_path)["ok"] is False
