"""Independent unweighted task scores from raw predictions and held-out truth.

No guest code, taskmetrics internals, saved contrasts or bootstrap weights are
used. This is a check of every reported point estimate, not of its interval.
"""

from __future__ import annotations

import math
from collections import Counter
from statistics import fmean

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_ARMS = ("candidate", "baseline", "control", "reference")


def _categorical(p, y):
    counts, hits = Counter(), Counter()
    logs, errors = [], []
    if p.ndim != 2 or y.ndim != 1 or y.dtype.kind not in "iu" or p.shape[1] < 2:
        raise ValueError("The class dimension is invalid")
    for raw, target in zip(p, y, strict=True):
        total = math.fsum(raw)
        if (
            not 0 <= target < len(raw)
            or min(raw) < 0
            or max(raw) > 1
            or abs(total - 1) > 1e-6
        ):
            raise ValueError("Class probabilities or labels are invalid")
        values = [v / total for v in raw.tolist()]
        assigned = values[target]
        counts[target] += 1
        if values.index(max(values)) == target:
            hits[target] += 1
        logs.append(-math.log(max(assigned, 1e-15)))
        # ||p - e_y||² = ||p||² + 1 - 2 p_y.
        errors.append(math.fsum(v * v for v in values) + 1 - 2 * assigned)
    return {
        "accuracy": hits.total() / len(y),
        "balanced_accuracy": fmean(hits[k] / n for k, n in counts.items()),
        "log_loss": fmean(logs),
        "brier": fmean(errors),
    }


def _retrieval(p, y):
    n = len(y)
    if (
        p.shape != (n, n)
        or y.shape != (n,)
        or y.dtype.kind not in "iu"
        or sorted(y.tolist()) != list(range(n))
    ):
        raise ValueError("The retrieval column mapping is incomplete")

    # A tie occupies the last position in its equal-score block. Rank the
    # gallery and its inverse separately (they have different correct keys).
    def rank(matrix, keys):
        positions = []
        for row, key in zip(matrix, keys, strict=True):
            scores = np.sort(row)
            positions.append(n - int(scores.searchsorted(row[key], side="left")))
        return positions

    forward = rank(p, y)
    reverse = rank(p.T, np.argsort(y))
    return {
        "image_to_text_r1": forward.count(1) / n,
        "text_to_image_r1": reverse.count(1) / n,
        "recall1": (forward + reverse).count(1) / (2 * n),
        "recall5": fmean(r <= 5 for r in forward + reverse),
    }


def _segments(p, y):
    if y.ndim != 3 or not np.isin(y, [0, 1]).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Segmentation values are out of range")
    # Recompute the whole foreground/background confusion matrix from pixels.
    pairs = 2 * y.astype(np.int64) + (p >= 0.5)
    tn, fp, fn, tp = np.bincount(pairs.ravel(), minlength=4).tolist()
    iou = [correct / (correct + fp + fn) for correct in (tp, tn) if correct + fp + fn]
    return {
        "pixel_accuracy": (tp + tn) / pairs.size,
        "foreground_iou": tp / max(1, tp + fp + fn),
        "miou": fmean(iou),
    }


def _restoration(p, y):
    if (
        y.ndim not in (3, 4)
        or min(y.shape[-2:]) < 11
        or min(y.min(), p.min()) < 0
        or max(y.max(), p.max()) > 1
    ):
        raise ValueError("Image values are out of range")
    # Valid, separable convolution using only explicit windows. There is no
    # border extension, shared filter implementation or dependence on SciPy.
    kernel = np.exp(-0.5 * (np.arange(-5, 6) / 1.5) ** 2)
    kernel /= kernel.sum()

    def local(a):
        for axis in (-1, -2):
            windows = sliding_window_view(a, 11, axis=axis)
            a = np.einsum("...k,k->...", windows, kernel)
        return a

    a, b = local(p), local(y)
    luma = (2 * a * b + 0.0001) / (a * a + b * b + 0.0001)
    # Compute covariance by polarization of the two second moments.
    spread = local(p * p + y * y) - a * a - b * b
    twice_cov = spread - (local((p - y) ** 2) - (a - b) ** 2)
    structure = (twice_cov + 0.0009) / (np.maximum(spread, 0) + 0.0009)
    return {
        "mae": float(abs(p - y).mean()),
        "ssim": float((luma * structure).mean()),
        "psnr": fmean(
            -20 * math.log10(max(1e-6, math.sqrt(np.mean(diff * diff))))
            for diff in p - y
        ),
    }


def _regression(p, y):
    errors = abs(p - y).ravel()
    mse = fmean(e * e for e in errors)
    return {"mae": fmean(errors), "mse": mse, "rmse": math.sqrt(mse)}


def _forecasting(p, y):
    if y.ndim < 2 or y.shape[1] < 2:
        raise ValueError("The forecast horizon is invalid")
    count = math.ceil(y.shape[1] / 10)
    # Recompute each channel timeline separately before averaging errors.
    p, y = (np.moveaxis(a, 1, -1).reshape(-1, y.shape[1]) for a in (p, y))
    errors = abs(p - y)
    peaks = []
    for err, actual in zip(errors, y, strict=True):
        # For a tie at the cutoff choose the earliest hour.
        top = sorted(range(len(actual)), key=lambda i: (-actual[i], i))
        peaks.extend(err[i] for i in top[:count])
    return {
        "mae": fmean(errors.ravel()),
        "rmse": math.sqrt(fmean(e * e for e in errors.ravel())),
        "peak_mae": fmean(peaks),
    }


def _iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def _detection(p, y):
    if any(
        a.ndim != 3 or a.shape[-1] != 5 or a.min(initial=0) < 0 or a.max(initial=0) > 1
        for a in (p, y)
    ):
        raise ValueError("Detection boxes are invalid")
    if not np.isin(y[..., 4], [0, 1]).all():
        raise ValueError("The ground-truth validity mask is invalid")

    def boxes(rows):
        valid = [b for b in rows.tolist() if b[4] > 0]
        if any(b[0] >= b[2] or b[1] >= b[3] for b in valid):
            raise ValueError("Box dimensions are invalid")
        return valid

    # Stream detections globally in descending confidence. For each threshold,
    # accept the closest available target from the same image at most once.
    ranked = []
    total = 0
    for image, (pred, truth) in enumerate(zip(p, y, strict=True)):
        objects = boxes(truth)
        total += len(objects)
        for row in sorted(boxes(pred), key=lambda b: -b[4])[:100]:
            overlaps = [(_iou(row, b), i) for i, b in enumerate(objects)]
            ranked.append((row[4], image, sorted(overlaps, key=lambda pair: -pair[0])))
    if not total:
        raise ValueError("There are no annotated objects")
    ranked.sort(key=lambda row: -row[0])
    ap, recalls = [], []
    for percent in range(50, 100, 5):
        threshold = percent / 100
        matched = set()
        # False positives never improve precision. Only a new match can
        # improve the upper envelope at reachable integral recall levels.
        best = np.zeros(101)
        for rank, (_, image, options) in enumerate(ranked, 1):
            for overlap, index in options:
                if overlap < threshold:
                    break
                if (image, index) not in matched:
                    matched.add((image, index))
                    tp = len(matched)
                    eligible = best[: 1 + 100 * tp // total]
                    np.maximum(eligible, tp / rank, out=eligible)
                    break
        ap.append(fmean(best))
        recalls.append(len(matched) / total)
    return {"ap": fmean(ap), "ap50": ap[0], "ap75": ap[5], "ar100": fmean(recalls)}


def _scores(task, pred, truth):
    p, y = np.asarray(pred, dtype=np.float64), np.asarray(truth)
    if (
        len(p) != len(y)
        or not y.size
        or not np.isfinite(p).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Values are nonfinite or the row counts differ")
    if task in ("classification", "graph", "pointcloud"):
        return _categorical(p, y)
    if task == "retrieval":
        return _retrieval(p, y)
    if task == "detection":
        return _detection(p, y)
    if p.shape != y.shape:
        raise ValueError("Prediction and ground-truth shapes differ")
    return {
        "regression": _regression,
        "forecasting": _forecasting,
        "restoration": _restoration,
        "segmentation": _segments,
    }[task](p, y.astype(float))


def review(task, outputs, y, by_arm):
    """Recompute each arm independently, failing on absent or nonfinite metrics."""
    discrepancies, computed = [], {}
    count, largest = 0, 0.0
    try:
        if set(by_arm) != set(_ARMS):
            raise ValueError("The result contains missing or extra experiment arms")
        for arm in _ARMS:
            scores = _scores(task, outputs[arm], y)
            if set(scores) != set(by_arm[arm]):
                raise ValueError("The metric sets differ")
            computed[arm] = {}
            for key, result in scores.items():
                value = float(by_arm[arm][key])
                if not math.isfinite(value) or not math.isfinite(result):
                    raise ValueError("A metric value is nonfinite")
                discrepancy = abs(value - result)
                largest = max(largest, discrepancy)
                computed[arm][key] = float(result)
                count += 1
                if not math.isclose(value, result, abs_tol=1e-10, rel_tol=1e-10):
                    discrepancies.append(f"{arm}.{key}")
    except (KeyError, TypeError, IndexError, ArithmeticError, ValueError) as exc:
        return {
            "passed": False,
            "summary": f"Independent recomputation failed. {exc}.",
            "by_arm": {},
            "max_abs_error": None,
            "comparisons": count,
            "mismatches": [],
        }
    detail = ", ".join(discrepancies)
    return {
        "passed": not discrepancies,
        "summary": f"Independently recomputed {count} metric values across four arms. Maximum absolute difference was {largest:.3g}."
        if not discrepancies
        else f"The independently recomputed scores differ from the record for {detail}.",
        "by_arm": computed,
        "max_abs_error": largest,
        "comparisons": count,
        "mismatches": discrepancies,
    }
