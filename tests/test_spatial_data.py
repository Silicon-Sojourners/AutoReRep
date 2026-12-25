"""Synthetic contract fixtures; no real research runs or internet access."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from autorerep.local import read_json, save_json
from autorerep.openlab import spatial_data as data
from autorerep.openlab import spatial_metric as metric


def _wbc(home):
    package = home / "pilots25/medseg/package/multiverseg"
    cache = home / "opencases/studio27/spatial"
    cache.mkdir(parents=True)
    save_json(package / "provenance.json", {"support_ids": ["A", "B", "C", "D"]})
    rows = np.arange(285, dtype=np.float32)[:, None, None, None]
    X = np.broadcast_to(rows / 285, (285, 1, 128, 128))
    y = (X[:, 0] > 0.3).astype(np.uint8)
    role = ["fit"] * 32 + ["pilot"] * 8 + ["diagnosis"] * 157 + ["target"] * 88
    np.savez(
        package / "data.npz",
        X=X,
        y=y,
        groups=[f"img-{i}" for i in range(285)],
        role=role,
    )
    np.savez(cache / "development.npz", baseline=X[:197, 0])
    np.savez(cache / "test.npz", baseline=X[197:, 0])
    return cache


def test_raw_pairs_only_and_split_alignment(tmp_path):
    cache = _wbc(tmp_path)
    out = tmp_path / "inputs"
    desc = data.prepare("wbc", tmp_path, out)
    assert desc == read_json(out / "descriptor.json")
    assert desc["metric"] == "miou"
    assert sorted(p.name for p in (out / "source").iterdir()) == ["pretrained.py"]
    for name, start, end in (
        ("fit", 0, 32),
        ("pilot", 32, 40),
        ("diagnosis", 40, 197),
        ("target", 197, 285),
    ):
        with np.load(out / f"{name}.npz", allow_pickle=False) as split:
            assert set(split.files) == {"X", "y", "groups"}
            x = split["X"]
            assert x.shape == (end - start, 2, 128, 128)
            np.testing.assert_array_equal(split["groups"], np.arange(start, end))
            np.testing.assert_allclose(x[:, 1, 0, 0], np.arange(start, end) / 285)
    np.savez(cache / "test.npz", baseline=np.zeros(1), unrelated=np.zeros(1))
    with pytest.raises(ValueError, match="baseline-only"):
        data.prepare("wbc", tmp_path, out)


def test_wbc_pooled_not_image_mean_and_foreground_guard():
    y = np.array([[[0, 0, 0]], [[0, 1, 1]]])
    p = np.array([[[0.5, 0, 0]], [[0, 1, 1]]])
    x = np.stack((p, p), axis=1)
    groups = np.arange(2)
    result = metric.compare("miou", x, y, p, y, groups, final=True)
    assert result["baseline"] == pytest.approx((3 / 4 + 2 / 3) * 50)
    assert result["candidate"] == pytest.approx(100)
    assert result["wins"] == 1 and result["losses"] == 0
    assert result["details"]["foreground_preserved"]
    assert len(result["interval"]) == 2
    with pytest.raises(ValueError, match="finite"):
        metric.compare("miou", x, y, p, p * np.nan, groups, final=False)
    assert (
        Image.open(BytesIO(metric.sample("wbc", None, x, y, p, y, groups, 0))).format
        == "PNG"
    )


def test_vggt_calibration_and_primary_scene_are_fixed():
    x = np.zeros(2, dtype=[("world_to_camera", "f4", (5, 3, 4))])
    x["world_to_camera"][:, :, :3, :3] = np.eye(3)
    y = np.ones((2, 5, 2, 3, 4))
    y[..., 3] = 2
    y[0, 1, 0, :, 3] = 0
    p = np.full(y[..., :3].shape, 0.5)
    q = p.copy()
    q[:, 0] = 500
    q[0, 1, :, :, 0] += 0.5
    q[1, 1:] += 5
    groups = np.arange(2)
    result = metric.compare("point_error", x, y, p, q, groups, final=True)
    assert result["candidate"] == pytest.approx(1000 * 3 / 21)
    assert result["baseline"] == 0 and result["interval"] is None
    assert result["details"]["scenes"]["tum"]["valid_points"] == 21
    assert result["details"]["scenes"]["redwood"]["candidate"] > result["candidate"]
    assert (
        Image.open(BytesIO(metric.sample("vggt", None, x, y, p, q, groups, 0))).format
        == "PNG"
    )


def test_icp_geometry_and_rigid_contract():
    y = np.eye(4)[None, :3]
    z = np.full((2, 480, 640), 5000, dtype=np.uint16)
    np.testing.assert_allclose(data._icp_reference(z), y[0], atol=1e-8)
    x = np.empty(1, dtype=[("depth", "u2", (2, 480, 640))])
    x["depth"] = z
    q = y.copy()
    q[:, 0, 3] = 0.020
    groups = np.array([0])
    result = metric.compare("pose_rms", x, y, y, q, groups, final=False)
    assert result["baseline"] == 0 and result["candidate"] == pytest.approx(20)
    assert result["losses"] == 1 and result["interval"] is None
    assert (
        Image.open(BytesIO(metric.sample("icp", None, x, y, y, q, groups, 0))).format
        == "PNG"
    )
    q[0, 0, 0] = -1
    with pytest.raises(ValueError, match="rigid"):
        metric.compare("pose_rms", x, y, y, q, groups, final=False)
    with pytest.raises(ValueError, match="797"):
        metric.compare("pose_rms", x, y, y, y, groups, final=True)


def test_source_moments_use_every_positive_pixel():
    u = np.arange(7)
    v = np.arange(4)
    z = np.arange(28).reshape(4, 7) * 250
    h = np.stack(np.meshgrid(u, v), -1)
    xyz = np.dstack(((h - [319.5, 239.5]) / 525, np.ones_like(z))) * (
        z[..., None] / 5000
    )
    points = np.dstack((xyz, np.ones_like(z)))[z > 0]
    np.testing.assert_allclose(data._K[0, :], [525, 0, 319.5])
    np.testing.assert_allclose(metric._source_gram(z), points.T @ points / len(points))


def test_block_interval_uses_adjacent_pairs_and_wraps_at_the_boundary():
    # Deliberately not divisible by the block length.
    values = np.arange(797, dtype=float) % 43
    rng = np.random.default_rng(2701)
    starts = rng.integers(0, len(values), (10000, 27))
    sums = np.zeros(10000)
    for column in range(27):
        size = min(30, len(values) - column * 30)
        indices = (starts[:, column, None] + np.arange(size)) % len(values)
        sums += values[indices].sum(1)
    np.testing.assert_allclose(
        metric._blocks(values, 30),
        np.percentile(sums / len(values), [2.5, 97.5]),
    )


def test_raw_tum_timestamps_use_interpolated_camera_to_world():
    track = np.array([[0, 0, 0, 0, 0, 0, 0, 1], [2, 1, 0, 0, 0, 0, 1, 0]], float)
    frames = data._poses(track, [0, 1])
    np.testing.assert_allclose(frames[0], np.eye(4), atol=1e-12)
    np.testing.assert_allclose(frames[1, :3, 3], [0.5, 0, 0])
    np.testing.assert_allclose(
        frames[1, :3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12
    )
