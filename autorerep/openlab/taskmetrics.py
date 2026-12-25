"""Host-side outcome measures for structured tasks. No prediction code is imported.

Scores are in native units. Contrasts always point towards improvement. Estimates
resample independent groups jointly across arms, preserving all outputs per group.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits

from .measure import replicates

_ARMS = ("candidate", "baseline", "control", "reference")
_LOWER = {"mae", "mse", "rmse", "peak_mae", "log_loss", "brier"}
_CLASS = ("accuracy", "balanced_accuracy", "log_loss", "brier")
_TASKS = {
    "classification": (
        "Image classification",
        "Improve classification accuracy on unseen clothing images. Aim for 3 percentage points above the strongest equal-budget comparator while controlling probability error.",
        ["Fashion-MNIST"],
        _CLASS,
        "Single-channel images and class labels",
    ),
    "detection": (
        "Object localization",
        "Improve localization across object sizes. Aim for a 5 percentage point increase in AP while maintaining recall.",
        ["COCO128-seg"],
        ("ap", "ap50", "ap75", "ar100"),
        "Images and class-agnostic bounding boxes",
    ),
    "segmentation": (
        "Semantic segmentation",
        "Improve foreground segmentation in unseen scenes. Aim for a 5 percentage point increase in mIoU while preserving performance on both foreground and background.",
        ["COCO128-seg"],
        ("miou", "foreground_iou", "pixel_accuracy"),
        "Images and binary masks",
    ),
    "restoration": (
        "Image restoration",
        "Improve reconstruction fidelity using the same inputs and inference budget. Aim for a 1 dB increase in PSNR while preserving structural similarity.",
        ["COCO128-seg"],
        ("psnr", "ssim", "mae"),
        "Paired degraded and reference images",
    ),
    "retrieval": (
        "Image-text retrieval",
        "Improve retrieval in both directions. Aim for a 5 percentage point increase in mean R@1 and verify each direction separately.",
        ["COCO128-seg", "Karpathy COCO"],
        ("recall1", "recall5", "image_to_text_r1", "text_to_image_r1"),
        "Images and a shuffled collection of original captions",
    ),
    "pointcloud": (
        "3D point clouds",
        "Improve classification accuracy on unseen 3D examples by 5 percentage points while raising balanced accuracy.",
        ["ModelNet40"],
        _CLASS,
        "256 three-dimensional points and one class label per example",
    ),
    "forecasting": (
        "Time series forecasting",
        "Reduce mean absolute error for the next 24 hours by 15% while maintaining performance during extremes and stability over time.",
        ["ETTh1"],
        ("mae", "rmse", "peak_mae"),
        "72 consecutive hours of observations and oil temperatures over the next 24 hours",
    ),
    "graph": (
        "Graph classification",
        "Aim for a 5 percentage point gain in classification accuracy on unseen graphs and improve mean recall across classes.",
        ["MUTAG"],
        _CLASS,
        "Molecular graph adjacency, node types and graph labels",
    ),
}


def catalog():
    """Only goals and data contracts belong in an intake template."""
    return [
        {
            "id": task,
            "title": title,
            "goal": goal,
            "datasets": list(datasets),
            "primary": metrics[0],
            "metrics": list(metrics),
            "input": kind,
            "controls": ["Original baseline", "Equal-budget competitive control", "Independent reference"],
            "resources": "Local resources. The candidate and all three comparators use the same data split.",
        }
        for task, (title, goal, datasets, metrics, kind) in _TASKS.items()
    ]


def _mean_rows(values):
    return np.asarray(values).reshape(len(values), -1).mean(1)


def _metrics(task):
    # A repository can supply arbitrary regression outputs. No new intake template.
    return ("mse", "mae", "rmse") if task == "regression" else _TASKS[task][3]


def _compile(task, p, y):
    """Return sufficient statistics for recomputing each task on a weighted panel."""
    y, p = np.asarray(y), np.asarray(p)
    if task not in _TASKS and task != "regression":
        raise ValueError("Unknown evaluation task.")
    if y.ndim < 1 or not len(y) or p.ndim < 1 or len(p) != len(y):
        raise ValueError("Predictions and ground truth must align by example.")
    if any(v.dtype.kind not in "biuf" or not np.isfinite(v).all() for v in (p, y)):
        raise ValueError("Predictions and ground truth must be finite.")
    p = p.astype(float, copy=False)
    n, rows = len(y), np.arange(len(y))
    if task in ("classification", "graph", "pointcloud"):
        if (
            y.ndim != 1
            or y.dtype.kind not in "ui"
            or p.ndim != 2
            or p.shape[1] < 2
            or y.min() < 0
            or y.max() >= p.shape[1]
            or p.min() < 0
            or p.max() > 1
            or np.max(abs(p.sum(1) - 1)) > 1e-6
        ):
            raise ValueError("Class labels must be zero-based integers. Each prediction row must be a normalized probability distribution over classes.")
        p = p / p.sum(1, keepdims=True)
        correct = p.argmax(1) == y
        err = p.copy()
        err[rows, y] -= 1
        parts = {
            "accuracy": correct,
            "log_loss": -np.log(np.maximum(p[rows, y], 1e-15)),
            "brier": np.square(err).sum(1),
        }
        # Missing classes in a bootstrap draw are excluded, not treated as mistakes.
        classes = (y[:, None] == np.unique(y)[None, :]).astype(float)

        def balanced(w):
            return _ratio_mean(w @ (classes * correct[:, None]), w @ classes)

        return _average(parts, {"balanced_accuracy": balanced})
    if task == "detection":
        return _boxes(p, y.astype(float))
    if task == "retrieval":
        if (
            p.shape != (n, n)
            or y.shape != (n,)
            or y.dtype.kind not in "iu"
            or not np.array_equal(np.sort(y), rows)
        ):
            raise ValueError("Retrieval requires a complete similarity matrix and a one-to-one mapping to the correct column for each row.")
        # Evaluate each independent pair in both directions using the same
        # fixed gallery. No made-up duplicate negatives in bootstrap replicates.
        expected = p[rows, y]
        i2t = (p >= expected[:, None]).sum(1)
        t2i = (p[:, y] >= expected[None, :]).sum(0)
        return _average(
            {
                "recall1": ((i2t <= 1).astype(float) + (t2i <= 1)) * 0.5,
                "recall5": ((i2t <= 5).astype(float) + (t2i <= 5)) * 0.5,
                "image_to_text_r1": i2t == 1,
                "text_to_image_r1": t2i == 1,
            }
        )
    if p.shape != y.shape or not y.size:
        raise ValueError("Predictions and references must have matching shapes.")
    if task == "segmentation":
        if y.ndim != 3 or not np.isin(y, [0, 1]).all() or p.min() < 0 or p.max() > 1:
            raise ValueError("Segmentation requires binary ground truth and foreground probabilities of shape [N,H,W].")
        positive = p >= 0.5
        actual = y.astype(bool)
        tp = np.stack(
            [_mean_rows(positive & actual), _mean_rows(~positive & ~actual)], axis=1
        )
        union = 1 - tp[:, ::-1]

        def iou(w):
            return _ratio_mean(w @ tp, w @ union)

        def foreground(w):
            return _ratio_mean(w @ tp[:, :1], w @ union[:, :1])

        return _average(
            {"pixel_accuracy": tp.sum(1)}, {"miou": iou, "foreground_iou": foreground}
        )
    error = p - y
    if task == "restoration":
        if (
            y.ndim not in (3, 4)
            or min(y.shape[-2:]) < 11
            or y.min() < 0
            or y.max() > 1
            or p.min() < 0
            or p.max() > 1
        ):
            raise ValueError(
                "Restoration requires images in [0,1] with height and width in the last two dimensions, each at least 11 pixels."
            )
        # Normalized RGB, channel mean, no border crop for PSNR; 120 dB ceiling
        # on exact reconstructions to retain finite scores for interval estimates.
        return _average(
            {
                "psnr": -10 * np.log10(np.maximum(_mean_rows(error**2), 1e-12)),
                "ssim": _ssim(p, y.astype(float)),
                "mae": _mean_rows(abs(error)),
            }
        )
    if task == "regression":
        squared = _mean_rows(error**2)
        return _average(
            {"mse": squared, "mae": _mean_rows(abs(error))},
            {"rmse": lambda w: np.sqrt((w @ squared) / w.sum(1))},
        )
    if y.ndim < 2 or y.shape[1] < 2:
        raise ValueError("Forecast targets must have shape [forecast origins, horizon, optional variables...].")
    # For multivariate forecasts, select peaks independently per variable.
    # Earlier timestamp wins a tie at the top-decile boundary.
    peak = np.argsort(-y.astype(float), axis=1, kind="stable")[
        :, : (y.shape[1] + 9) // 10
    ]
    return _average(
        {
            "mae": _mean_rows(abs(error)),
            "peak_mae": _mean_rows(np.take_along_axis(abs(error), peak, axis=1)),
        },
        {"rmse": lambda w: np.sqrt((w @ _mean_rows(error**2)) / w.sum(1))},
    )


def _ssim(x, y):
    def smooth(z):
        return gaussian_filter(z, sigma=1.5, radius=5, axes=(-2, -1))[..., 5:-5, 5:-5]

    a, b = smooth(x), smooth(y)
    cross = smooth(x * y) - a * b
    variance = np.maximum(smooth(x * x) - a * a, 0) + np.maximum(
        smooth(y * y) - b * b, 0
    )
    return _mean_rows(
        (2 * a * b + 0.01**2)
        * (2 * cross + 0.03**2)
        / ((a * a + b * b + 0.01**2) * (variance + 0.03**2))
    )


def _average(parts, extras=None):
    def compute(w, keys):
        total = w.sum(1)
        return {
            key: (w @ parts[key]) / total if key in parts else extras[key](w)
            for key in keys
        }

    return compute


def _ratio_mean(numerator, denominator):
    valid = denominator > 0
    values = np.divide(
        numerator, denominator, where=valid, out=np.zeros_like(numerator, dtype=float)
    )
    return values.sum(1) / np.maximum(valid.sum(1), 1)


def _boxes(p, y):
    """Class-agnostic AP, 10 IoU cutoffs, 101 recall bins, at most 100 detections.

    No COCO crowd/area/category annotations are available in these fixtures;
    these scores are deliberately not identified as official COCO scores.
    """
    if any(
        a.ndim != 3 or a.shape[2] != 5 or a.min(initial=0) < 0 or a.max(initial=0) > 1
        for a in (p, y)
    ):
        raise ValueError("Localization requires [N,K,5] arrays of normalized xyxy coordinates and confidence scores.")
    if not np.isin(y[:, :, 4], [0, 1]).all():
        raise ValueError("The last column of the ground truth must be a binary validity flag.")
    for a in (p, y):
        if ((a[:, :, 2:4] <= a[:, :, :2]).any(2) & (a[:, :, 4] > 0)).any():
            raise ValueError("Valid boxes must have positive width and height.")
    counts = y[:, :, 4].sum(1)
    if not counts.sum():
        raise ValueError("There are no ground-truth objects to evaluate.")
    thresholds = np.arange(50, 100, 5) / 100
    scores, owners, matches = [], [], []
    for i, (pred, truth) in enumerate(zip(p, y)):
        pred = pred[pred[:, 4] > 0]
        pred = pred[np.argsort(-pred[:, 4], kind="stable")[:100]]
        truth = truth[truth[:, 4] > 0]
        if not len(pred):
            continue
        a, b = pred[:, None, :4], truth[None, :, :4]
        overlap = np.maximum(
            np.minimum(a[:, :, 2:], b[:, :, 2:]) - np.maximum(a[:, :, :2], b[:, :, :2]),
            0,
        ).prod(2)
        iou = overlap / (
            (a[:, :, 2:] - a[:, :, :2]).prod(2)
            + (b[:, :, 2:] - b[:, :, :2]).prod(2)
            - overlap
        )
        used = np.zeros((len(thresholds), len(truth)), dtype=bool)
        for row, confidence in zip(iou, pred[:, 4]):
            match = np.zeros(len(thresholds), dtype=bool)
            if len(truth):
                best = np.where(used, -1, row[None, :]).argmax(1)
                match = row[best] >= thresholds
                match &= ~used[np.arange(len(match)), best]
                used[np.flatnonzero(match), best[match]] = True
            owners.append(i)
            scores.append(confidence)
            matches.append(match)
    order = np.argsort(-np.asarray(scores), kind="stable")
    sample = np.asarray(owners, dtype=int)[order]
    tp = np.asarray(matches).reshape(-1, 10)[order].T
    cuts = np.arange(101)

    def compute(w, keys):
        # Group weights multiply both the total objects and the detections for
        # each image. Accumulate across the entire panel before interpolating.
        if not len(sample):
            return {k: np.zeros(len(w)) for k in keys}
        totals = w @ counts
        instances = w[:, sample]
        trials = np.cumsum(instances, axis=1)
        result = np.zeros((len(w), 10))
        recalls = np.zeros_like(result)
        for idx, positives in enumerate(tp):
            cumulative = np.cumsum(instances * positives[None, :], axis=1)
            precision = cumulative / np.maximum(trials, 1)
            precision = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
            recalls[:, idx] = cumulative[:, -1] / np.maximum(totals, 1)
            # Interpolate at 101 recall levels for every complete resample.
            offsets = np.arange(len(w))[:, None] * (totals.max() + 1)
            ranks = np.searchsorted(
                100 * (cumulative + offsets).ravel(),
                100 * offsets + cuts * totals[:, None],
            )
            local = ranks - np.arange(len(w))[:, None] * len(sample)
            precision = np.pad(precision, ((0, 0), (0, 1)))
            result[:, idx] = np.take_along_axis(precision, local, axis=1).mean(1)
        values = {
            "ap": result.mean(1),
            "ap50": result[:, 0],
            "ap75": result[:, 5],
            "ar100": recalls.mean(1),
        }
        return {k: values[k] for k in keys}

    return compute


def evaluate(task, prediction, truth):
    panel = _compile(task, prediction, truth)
    scores = panel(np.ones((1, len(truth))), _metrics(task))
    return {name: float(value[0]) for name, value in scores.items()}


def audit(
    task,
    outputs,
    truth,
    *,
    groups=None,
    primary=None,
    guards=None,
    margin=0.0,
    seed=17,
    family_size=1,
    target=False,
):
    """Independent, simultaneous paired comparisons against all three controls.

    Optional guards map each secondary metric to its maximum tolerated decline
    relative to the original baseline, in native units (not a percentage).
    """
    try:
        with (
            np.errstate(over="raise", invalid="raise", divide="raise"),
            threadpool_limits(1),
        ):
            return _paired(
                task,
                outputs,
                truth,
                groups,
                primary,
                guards or {},
                margin,
                seed,
                family_size,
                target,
            )
    except (KeyError, IndexError, ValueError, TypeError, FloatingPointError) as exc:
        return invalid(primary, truth, family_size, str(exc))


def invalid(metric, truth, family_size, detail):
    return {
        "validity": "X",
        "direction": None,
        "level": None,
        "eligible": False,
        "scores": {},
        "by_arm": {},
        "guards": [],
        "comparisons": [],
        "checks": [{"name": "Evaluation contract", "passed": False, "detail": detail}],
        "n": len(truth) if np.ndim(truth) else 0,
        "metric": metric or "",
        "family_size": family_size,
        "summary": f"The evaluation data failed validation. {detail}",
    }


def _paired(task, outputs, y, groups, metric, guards, margin, seed, family, target):
    metrics = _metrics(task)
    metric = metric or metrics[0]
    if metric not in metrics or not set(guards).issubset(metrics) or metric in guards:
        raise ValueError("The primary metric or a secondary constraint is incompatible with the task.")
    if any(not np.isfinite(v) or v < 0 for v in [margin, *guards.values()]):
        raise ValueError("The advantage margin and tolerances must be finite and nonnegative.")
    n = len(y)
    groups = np.arange(n) if groups is None else np.asarray(groups)
    if groups.shape != (n,) or groups.dtype.kind not in "iuUS":
        raise ValueError("Provide an independent group identifier for every observation.")
    _, group = np.unique(groups, return_inverse=True)
    size = int(group.max(initial=-1) + 1)
    panels = {arm: _compile(task, outputs[arm], y) for arm in _ARMS}
    if task != "detection" and any(
        np.shape(outputs[k]) != np.shape(outputs["candidate"]) for k in _ARMS
    ):
        raise ValueError("Prediction shapes must match across arms.")
    by_arm = {
        arm: {k: float(v[0]) for k, v in panel(np.ones((1, n)), metrics).items()}
        for arm, panel in panels.items()
    }
    scores = {k: v[metric] for k, v in by_arm.items()}
    claims = [(metric, k) for k in _ARMS[1:]] + [(k, "baseline") for k in guards]
    draws = np.empty((replicates(family), len(claims)))
    rng = np.random.default_rng([seed, 29])
    width = max(1, min(512, 150_000 // n))
    if task == "detection":
        width = min(width, max(1, 300_000 // (n * 100)))
    for start in range(0, len(draws), width):
        chunk = draws[start : start + width]
        weights = rng.multinomial(size, np.full(size, 1 / size), size=len(chunk))[
            :, group
        ].astype(float)
        sample = {
            arm: panel(
                weights,
                [metric, *guards] if arm in ("candidate", "baseline") else [metric],
            )
            for arm, panel in panels.items()
        }
        chunk[:] = np.stack([_gain(sample, k, other) for k, other in claims], axis=1)
    tail = 0.025 / (len(claims) * family)
    bounds = np.quantile(draws, [tail, 1 - tail, 0.025, 0.975], axis=0)
    comparisons, conditions, checks = [], [], []
    covered = size > 1
    if task in ("classification", "graph", "pointcloud"):
        covered &= len(np.unique(y)) == np.shape(outputs["candidate"])[1]
    if task == "segmentation":
        covered &= len(np.unique(y)) == 2
    checks.append(
        {
            "name": "Sample and class coverage",
            "passed": bool(covered),
            "detail": f"{n} examples across {size} independent groups.",
        }
    )
    for idx, (k, arm) in enumerate(claims):
        low, high, raw_low, raw_high = map(float, bounds[:, idx])
        delta = float(_gain(by_arm, k, arm))
        item = {
            "against": arm,
            "delta": delta,
            "low": low,
            "high": high,
            "raw_low": raw_low,
            "raw_high": raw_high,
        }
        if idx < 3:
            comparisons.append(item)
            passed = low > margin
        else:
            passed = low >= -guards[k]
            conditions.append(dict(metric=k, max_drop=guards[k], passed=passed, **item))
        checks.append(
            {
                "name": f"{k} · {arm}",
                "passed": passed,
                "detail": f"Advantage {delta:+.5g}, simultaneous interval [{low:+.5g}, {high:+.5g}].",
            }
        )
    direction = None
    if covered:
        if all(c["passed"] for c in checks):
            direction = 1
        elif any(c["high"] < margin for c in comparisons) or any(
            c["high"] < -c["max_drop"] for c in conditions
        ):
            direction = -1
    level = None if direction is None else "A" if target else "F"
    verdict = {
        1: "The evidence supports the performance claim.",
        -1: "The evidence limits the performance claim.",
        None: "The evidence is inconclusive.",
    }[direction]
    return {
        "validity": "U" if direction is None else "V",
        "direction": direction,
        "level": level,
        "eligible": direction == 1 and not target,
        "scores": scores,
        "by_arm": by_arm,
        "checks": checks,
        "n": n,
        "n_groups": size,
        "metric": metric,
        "higher_is_better": metric not in _LOWER,
        "comparisons": comparisons,
        "guards": conditions,
        "reference": "Independent reference",
        "family_size": family,
        "bootstrap": len(draws),
        "summary": (
            f"{'Holdout' if target else 'Diagnostic'} evaluation on {n} examples. "
            f"Candidate {metric} was {scores['candidate']:.5g}. "
            f"Advantage over the original baseline was {comparisons[0]['delta']:+.5g}. {verdict}"
        ),
    }


def _gain(data, metric, arm):
    delta = data["candidate"][metric] - data[arm][metric]
    return -delta if metric in _LOWER else delta


def guard_readings(e):
    """Attach raw units and direction to the signed gains seen by research roles."""
    values = e.get("by_arm") or {}
    result = []
    for check in e.get("guard_checks") or []:
        metric, arm = check.get("metric"), check.get("against")
        original = values.get(arm, {}).get(metric)
        candidate = values.get("candidate", {}).get(metric)
        if original is None or candidate is None:
            result.append(check)
            continue
        raw_gain = _gain(values, metric, arm)
        result.append(
            {
                **check,
                "comparator_value": original,
                "candidate_value": candidate,
                "better": "lower" if metric in _LOWER else "higher",
                "point_estimate": "improved" if raw_gain > 0 else "worsened" if raw_gain < 0 else "unchanged",
            }
        )
    return result


def goal_progress(task, by_arm):
    """Describe default template ambition using means, independently of inference."""
    if task not in _TASKS or not by_arm:
        return None
    metric = _TASKS[task][3][0]
    if any(arm not in by_arm or metric not in by_arm[arm] for arm in _ARMS):
        return None
    values = {arm: float(by_arm[arm][metric]) for arm in _ARMS}
    if not all(np.isfinite(v) for v in values.values()):
        return None
    strongest = min if metric in _LOWER else max
    against = strongest(_ARMS[1:], key=values.get)
    name = {"baseline": "original baseline", "control": "competitive control", "reference": "independent reference"}[
        against
    ]
    other = values[against]
    gain = _gain(by_arm, metric, against)
    if task == "forecasting":
        estimate, target, unit = (100 * gain / other if other > 0 else None), 15.0, "%"
    elif task == "restoration":
        estimate, target, unit = gain, 1.0, "dB"
    else:
        estimate, target, unit = (
            100 * gain,
            3.0 if task == "classification" else 5.0,
            "percentage points",
        )
    met = None
    detail = f"The strongest comparator, {name}, has zero MAE. Relative reduction is undefined."
    if estimate is not None:
        estimate = float(estimate)
        met = estimate >= target or abs(estimate - target) < 1e-12
        detail = (
            f"Mean improvement over the strongest comparator ({name}) was {estimate:+.4g} {unit}. "
            f"The template goal of {target:g} {unit} was {'met' if met else 'not met'}. Statistical conclusions are reported separately."
        )
    return {
        "metric": metric,
        "against": against,
        "estimate": estimate,
        "target": target,
        "unit": unit,
        "met": met,
        "detail": detail,
    }
