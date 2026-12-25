"""Author RGB PSNR with the original 8-bit output quantization and source groups."""

import math

import numpy as np


def quantize(image):
    """Reproduce the floating-to-uint8 saturation and ties-to-even conversion."""
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)


def _score(image, reference):
    if not np.isfinite(image).all():
        raise ValueError("Non-finite RGB output.")
    error = reference.astype(np.float64) - quantize(image)
    mse = float(np.mean(error * error))
    if mse == 0:
        raise ValueError("Zero MSE implies an infinite, non-reportable PSNR.")
    return 20 * math.log10(255 / math.sqrt(mse))


def compare(metric, X, y, baseline, candidate, groups, *, final: bool):
    """Average per-image PSNR; bootstrap matched original photograph identities."""
    if metric != "psnr":
        raise ValueError("Expected the RGB PSNR benchmark.")
    n = len(y)
    if not (
        n
        and X.ndim == 3
        and X.shape == (n, y.shape[1] + 1, 6)
        and y.ndim == 3
        and y.shape[2] == 3
        and baseline.shape == candidate.shape == y.shape
        and y.dtype == np.uint8
        and np.shape(groups) == (n,)
    ):
        raise ValueError(
            "Expected packed native images, 8-bit RGB targets and aligned group IDs."
        )
    scores = np.empty((n, 2))
    for i in range(n):
        h, w = X[i, 0, :2]
        if not (
            0 < h <= y.shape[1]
            and 0 < w <= y.shape[1]
            and int(h) == h
            and int(w) == w
            and int(h) * int(w) <= y.shape[1]
        ):
            raise ValueError("Missing or inconsistent original image shape.")
        size = int(h) * int(w)
        for k, output in enumerate((baseline, candidate)):
            scores[i, k] = _score(output[i, :size], y[i, :size])
    delta = scores[:, 1] - scores[:, 0]
    ids, inverse = np.unique(groups, return_inverse=True)
    totals = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    interval = None
    if final and len(ids) > 1:
        idx = np.random.default_rng(2727).integers(0, len(ids), size=(20000, len(ids)))
        gains = totals[idx].sum(1) / counts[idx].sum(1)
        interval = np.quantile(gains, [0.025, 0.975]).tolist()
    return {
        "baseline": float(scores[:, 0].mean()),
        "candidate": float(scores[:, 1].mean()),
        "interval": interval,
        "wins": int((totals > 0).sum()),
        "losses": int((totals < 0).sum()),
        "details": {
            "win_unit": "photographs",
            "images": len(ids),
            "rows": n,
            "improved_pairs": int((delta > 0).sum()),
            "worsened_pairs": int((delta < 0).sum()),
            "uncertainty": "95% paired photograph bootstrap, 20000 draws"
            if interval is not None
            else None,
        },
    }
