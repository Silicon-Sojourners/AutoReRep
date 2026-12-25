"""Exercise packed RGB rows, quantization and paired photograph inference."""

import math
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from autorerep.openlab import restoration_data as data
from autorerep.openlab.restoration_metric import compare, quantize


def test_quantization_matches_unsigned_image_rounding():
    x = np.array([-1, 0, 0.5 / 255, 1.5 / 255, 2.5 / 255, 0.5, 1, 1.5], np.float32)
    assert quantize(x).tolist() == [0, 0, 0, 2, 2, 128, 255, 255]


def test_native_shape_and_noise_survive_packing(tmp_path):
    original = np.arange(24, dtype=np.uint8).reshape(4, 2, 3)
    noisy = original.astype(np.float32) / 255 - 0.25
    native = noisy + 0.31
    np.savez(tmp_path / "record.npz", x=noisy, y=original, output=native)
    output = tmp_path / "output.npz"
    data._pack(tmp_path, [(19, "record.npz")], output, 9)
    with np.load(output, allow_pickle=False) as arrays:
        assert set(arrays.files) == {"X", "y", "groups"}
        x, y = arrays["X"], arrays["y"]
        assert x.dtype == np.float32 and y.dtype == np.uint8
        assert x[0, 0, :2].tolist() == [4, 2]
        np.testing.assert_array_equal(x[0, 1:9, :3], noisy.reshape(-1, 3))
        np.testing.assert_array_equal(x[0, 1:9, 3:], native.reshape(-1, 3))
        np.testing.assert_array_equal(y[0, :8], original.reshape(-1, 3))
        assert np.all(x[0, 9:] == 0)
        assert arrays["groups"].tolist() == [19]


def test_clustered_psnr_four_noise_instances_two_images():
    x = np.zeros((4, 21, 6), np.float32)
    x[:, 0, :2] = [3, 4]
    y = np.zeros((4, 20, 3), np.uint8)
    a = np.ones_like(y, dtype=np.float32) * 10 / 255
    b = a.copy()
    b[:2] /= 2
    b[:, 12:] = 1
    groups = np.asarray([1, 1, 2, 2])
    result = compare("psnr", x, y, a, b, groups, final=True)
    delta = 20 * math.log10(2)
    assert result["baseline"] == pytest.approx(20 * math.log10(255 / 10))
    assert result["candidate"] - result["baseline"] == pytest.approx(0.5 * delta)
    assert result["interval"] == pytest.approx([0, delta])
    assert result["wins"] == 1 and result["losses"] == 0
    assert result["details"]["improved_pairs"] == 2
    assert compare("psnr", x, y, a, b, groups, final=False)["interval"] is None


def test_reject_bad_shape_missing_groups_and_nonfinite():
    x = np.zeros((2, 11, 6), np.float32)
    x[:, 0, :2] = [2, 6]
    y = np.ones((2, 10, 3), np.uint8)
    p = np.asarray(y, dtype=np.float32)
    with pytest.raises(ValueError):
        compare("psnr", x, y, p, p, [1, 2], final=True)
    x[:, 0, :2] = [2, 5]
    with pytest.raises(ValueError):
        compare("psnr", x, y, p, p, [1], final=True)
    p[0, 1, 2] = np.inf
    with pytest.raises(ValueError):
        compare("psnr", x, y, p, p, [1, 2], final=True)


def test_sample_draws_exact_baseline_candidate_and_truth_pixels():
    x = np.zeros((1, 20001, 6), np.float32)
    x[0, 0, :2] = [100, 200]
    truth = np.full((1, 20000, 3), 157, np.uint8)
    a = np.full_like(truth, 35 / 255, dtype=np.float32)
    b = np.full_like(a, 105 / 255)
    raw = data.sample("restormer", None, x, truth, a, b, [7], 0)
    with Image.open(BytesIO(raw)) as image:
        for i, level in enumerate((35, 105, 157)):
            assert image.getpixel((260 + 510 * i, 492)) == (level,) * 3
