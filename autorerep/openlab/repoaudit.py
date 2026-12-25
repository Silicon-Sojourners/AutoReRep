"""Host evaluation of numeric predictions from a research repository.

No imports or callbacks from the workspace. Point scores have two implementations.
Intervals use the same grouped, paired bootstrap as structured tasks.
"""

import re
from functools import lru_cache
from zipfile import BadZipFile

import numpy as np

from . import taskmetrics, taskreview

GUARDS = {
    "accuracy": {"log_loss": 0.0},
    "mae": {"peak_mae": 0.0},
    "mse": {"mae": 0.0},
    "psnr": {"ssim": 0.0},
    "miou": {"foreground_iou": 0.0},
}
_TASK = {
    "accuracy": "classification",
    "mae": "forecasting",
    "mse": "regression",
    "psnr": "restoration",
    "miou": "segmentation",
}


def guards(metric, truth):
    """Register the secondary outcome before results are available."""
    if metric == "mae" and (truth.ndim < 2 or truth.shape[1] < 2):
        return {"rmse": 0.0}
    return GUARDS[metric].copy()


def audit(
    metric: str,
    outputs: dict[str, np.ndarray],
    truth: np.ndarray,
    groups: np.ndarray,
    family: int,
    target: bool,
) -> dict:
    y = np.asarray(truth)
    try:
        if metric not in GUARDS:
            raise ValueError("Unknown primary metric.")
        if set(outputs) != {"candidate", "control", "baseline", "reference"}:
            raise ValueError("Provide exactly four sets of predictions for the original baseline, candidate, competitive control and independent reference.")
        if groups is None or not y.ndim or not y.size:
            raise ValueError("Independent group identifiers or valid ground truth are missing.")
        arrays = {k: np.asarray(v) for k, v in outputs.items()}
        if metric == "miou" and y.ndim == 4 and y.shape[1] == 1:
            if any(p.shape != y.shape for p in arrays.values()):
                raise ValueError("Single-channel segmentation predictions must match the ground-truth shape.")
            y = y[:, 0]
            arrays = {k: p[:, 0] for k, p in arrays.items()}
        secondary = guards(metric, y)
        task = "regression" if "rmse" in secondary else _TASK[metric]
        result = taskmetrics.audit(
            task,
            arrays,
            y,
            groups=groups,
            primary=metric,
            guards=secondary,
            family_size=family,
            target=target,
        )
    except (ValueError, TypeError) as exc:
        result = taskmetrics.invalid(metric, y, family, str(exc))
    if result["validity"] == "X":
        result.update(
            verdict="invalid",
            reviewed=False,
            review="The data failed validation.",
            reason=result["summary"],
        )
        return result

    verify = taskreview.review(task, arrays, y, result["by_arm"])
    result.update(
        reviewed=verify["passed"], review=verify["summary"], review_detail=verify
    )
    result["checks"].append(
        {
            "name": "Independent metric check",
            "passed": verify["passed"],
            "detail": verify["summary"],
        }
    )
    reason = ""
    if not verify["passed"]:
        reason = verify["summary"]
    elif np.allclose(arrays["candidate"], arrays["control"], rtol=1.0e-6, atol=1e-7):
        # Match the preflight equivalence check used in taskstudy.
        reason = "Candidate and control predictions agree within numerical tolerance. The measurements cannot distinguish their effects."
        result["checks"].append(
            {"name": "Distinct intervention effects", "passed": False, "detail": reason}
        )
    if reason:
        result.update(
            validity="X",
            level=None,
            eligible=False,
            direction=None,
            summary=reason,
            verdict="invalid",
        )
    else:
        result["verdict"] = {1: "supported", -1: "limited", None: "unresolved"}[
            result["direction"]
        ]
    result["reason"] = result["summary"]
    return result


ETT = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")


def breakdown(metric, outputs, y, groups, dataset):
    """Descriptive paired changes only. Group means are not new acceptance tests."""
    _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)

    def average(rows):
        return np.bincount(idx, weights=rows) / counts

    def group_value(pred):
        p = np.asarray(pred, dtype=float)
        if metric == "accuracy":
            return average(p.argmax(axis=1) == y)
        if metric == "miou":
            pixel = (y.astype(int) * 2 + (p >= 0.5)).reshape(len(y), -1)
            tn, fp, fn, tp = (average((pixel == k).sum(axis=1)) for k in range(4))
            errors = fp + fn
            total = np.zeros(len(counts))
            used = np.zeros(len(counts))
            for hit in (tn, tp):
                total += np.divide(
                    hit, hit + errors, out=np.zeros_like(hit), where=hit + errors > 0
                )
                used += hit + errors > 0
            return total / used
        residual = (p - y).reshape(len(y), -1)
        if metric == "mae":
            return -average(np.abs(residual).mean(axis=1))
        mse = np.square(residual).mean(axis=1)
        if metric == "psnr":
            return average(-10 * np.log10(np.maximum(mse, 1e-12)))
        return -average(mse)

    candidate = outputs["candidate"]
    baseline = group_value(candidate)
    report = {}
    for arm in ("baseline", "control", "reference"):
        other = outputs[arm]
        gain = baseline - group_value(other)
        row = {
            "benefited": int((gain > 0).sum()),
            "tied": int((gain == 0).sum()),
            "worsened": int((gain < 0).sum()),
            "group_mean_gain": float(gain.mean()),
            "group_median_gain": float(np.median(gain)),
        }
        if metric == "accuracy":
            c, r = candidate.argmax(1), other.argmax(1)
            row.update(
                rescued=int(((c == y) & (r != y)).sum()),
                lost=int(((c != y) & (r == y)).sum()),
                prediction_changed=int((c != r).sum()),
            )
        if (
            metric == "mae"
            and dataset.upper().startswith("ETT")
            and y.ndim == 3
            and y.shape[-1] == 7
        ):
            residual = abs(other.astype(float) - y) - abs(candidate.astype(float) - y)
            row["mae_reduction"] = dict(
                zip(ETT, residual.mean(axis=(0, 1)).tolist(), strict=True)
            )
        report[arm] = row
    return report


@lru_cache(maxsize=128)
def _distribution(path, metric, dataset, modified_ns):
    # Cache only aggregates. The matrix stays on disk, local to this study.
    with np.load(path, allow_pickle=False) as matrix:
        output = {
            arm: matrix[arm]
            for arm in ("candidate", "baseline", "control", "reference")
        }
        return breakdown(metric, output, matrix["truth"], matrix["groups"], dataset)


@lru_cache(maxsize=96)
def _task_scores(path, metric, count, modified_ns):
    """Descriptive task scores on the two already scored P arms, never another query."""
    from .rehearsal import _pair, _reuse, task_preview

    with np.load(path, allow_pickle=False) as saved:
        y = saved["truth"]
        if len(y) != count:
            raise ValueError("Unexpected panel length")
        outputs = {k: saved[k] for k in ("specialist", "baseline")}
        controls = []
        if {"confirmation", "control", "control_reference"} <= set(saved.files):
            outputs.update({k: saved[k] for k in ("confirmation", "control", "control_reference")})
            a = outputs["control"]
            pairs = a.shape[1] if a.ndim == outputs["specialist"].ndim + 1 else 1
            for j in range(pairs):
                left, right = _pair(outputs, j)
                delta = np.abs(left.astype(float) - right)
                controls.append({
                    "name": f"control_{j + 1}",
                    "mean_abs_change": float(delta.mean()),
                    "max_abs_change": float(delta.max()),
                    "exact_matches": {side: name for side, arm in (("A", left), ("B", right))
                                      if (name := _reuse(outputs, arm))},
                })
    scores = task_preview(outputs, y, metric)
    if controls:
        scores["control_exposure"] = controls
    scores["scope"] = ("Post-hoc task metrics on the scored P rows, weighted per example. "
                       "The comparison is against the scientific rival. It does not test the original "
                       "checkpoint, alter registration, or confer intervention eligibility.")
    return scores


def describe_probes(base, study):
    from .findings import panel

    if study.get("retired"):
        return
    for e in study.get("evidence", []):
        if "performance" not in panel(e) or not re.fullmatch(r"P[1-9][0-9]*", e.get("id","")):
            continue
        path = base / e["id"] / "raw.npz"
        try:
            e["task_scores"] = _task_scores(path, study["project"]["metric"], e["n"], path.stat().st_mtime_ns)
        except (OSError, ValueError, IndexError, KeyError, BadZipFile):
            # A custom P output need not use the dimensions of the downstream task.
            continue


def describe(base, study):
    """Enrich reviewed results without touching the decision, registration or raw data."""
    if study.get("retired"):
        return
    describe_probes(base, study)
    for e in study["evaluations"]:
        if (
            not e.get("reviewed")
            or e.get("verdict") == "invalid"
            or "descriptive" in e
            or not re.fullmatch(r"E[1-9][0-9]*|T1", e["id"])
        ):
            continue
        path = base / e["id"] / "matrix.npz"
        try:
            e["descriptive"] = _distribution(
                path,
                e["metric"],
                study["project"].get("dataset", ""),
                path.stat().st_mtime_ns,
            )
        except (OSError, ValueError, IndexError, KeyError, BadZipFile):
            # Older studies or archived runs can lack the optional matrix.
            continue
