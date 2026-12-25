"""Read-only paired evidence for an already measured program.

Only the host's prediction files are replayed. A directional measurement can
support a descriptive claim, never the proposed mechanism on its own.
"""

import re
from zipfile import BadZipFile

import numpy as np

from ..local import read_json
from . import registered


def _check_rows(metric, predictions, folds, n):
    if len(predictions) != n or predictions.dtype.kind not in "ufib":
        raise ValueError("Misaligned or non-numeric predictions.")
    if metric == "retrieval_map" and folds:
        # Cross-fit retrieval stores NaNs exactly at excluded gallery entries.
        for train, test in folds:
            expected = np.zeros(n, dtype=bool)
            expected[train] = True
            if not (np.isfinite(predictions[test]) == expected).all():
                raise ValueError(
                    "Retrieval scores do not match the registered gallery."
                )
    elif not np.isfinite(predictions).all():
        raise ValueError("Invalid prediction values.")


def _matches(measured, recorded):
    return bool(np.isclose(measured, recorded, rtol=1e-9, atol=1e-10))


def _replay(agent, trial, other, final):
    b = agent.s["study_results"]
    metric = b["metric"]
    private = agent.base / "private"
    fit = agent.base / "explore/fit.npz"
    for item in (trial, other):
        if item is not None and not re.fullmatch(r"D[1-9][0-9]*", item["id"]):
            raise ValueError("Only measured fit trial IDs are accepted.")
    if final:
        if not b.get("final") or trial["id"] != b.get("selected"):
            raise ValueError("No completed target measurement for this selection.")
        receipt = read_json(private / "I1.json")
        report = b["final"]
        if receipt["selected"] != trial["id"] or receipt["result"] != report:
            raise ValueError("The target receipt differs from the frozen selection.")
    else:
        report = trial["result"]
    x, y, groups = registered.load_arrays(private / "target.npz" if final else fit)
    folds = [] if final else list(registered.folds(metric, y, groups))
    scope = "target" if final else "cross_fit" if len(folds) > 1 else "in_sample"
    n_groups = len(np.unique(groups))
    if (report["n"], report["n_groups"], report["scope"]) != (len(y), n_groups, scope):
        raise ValueError("Panel size, grouping or scope differs from the measurement.")

    def predictions(key):
        p = np.load(
            private / "predictions" / f"{key}.npy", mmap_mode="r", allow_pickle=False
        )
        _check_rows(metric, p, folds, len(y))
        return p

    original = "reference-target" if final else "reference-fit"
    left = predictions(other["id"] if other else original)
    right = predictions("I1" if final else trial["id"])
    if left.shape != right.shape:
        raise ValueError("Unpaired output shapes.")
    equal = np.array_equal(left, right, equal_nan=metric == "retrieval_map")
    if other and equal:
        raise ValueError("The control and candidate have identical outputs.")

    kwargs = {}
    if metric == "retrieval_map":
        with np.load(fit, allow_pickle=False) as data:
            kwargs["gallery"] = data["y"]
    if metric == "top1":
        # Temperatures come from fit even when scoring a completely new panel.
        scales = trial["result"]["details"]["scales"]
        scale = other["result"]["details"]["scales"][1] if other else scales[0]
        kwargs["scales"] = [scale, scales[1]]
    compare = registered.metric_module(metric).compare
    # On already loaded arrays the scorer's 'final' flag requests native paired
    # resampling. Geometry additionally requires a particular target sequence.
    resample = final or metric not in {"pose_rms", "point_error"}
    scores = compare(metric, x, y, left, right, groups, final=resample, **kwargs)
    ref = other["result"]["candidate"] if other else report["baseline"]
    if not (
        _matches(scores["baseline"], ref)
        and _matches(scores["candidate"], report["candidate"])
    ):
        raise ValueError("Raw predictions do not reproduce the recorded scores.")
    if final and scores["interval"] != report["interval"]:
        raise ValueError("Paired target interval differs from the receipt.")
    if not other and any(scores[k] != report[k] for k in ("wins", "losses")):
        raise ValueError("Paired win/loss counts differ from the receipt.")
    guard = scores["details"].get(
        "guard_ok", scores["details"].get("foreground_preserved")
    )
    if not other and guard != report["details"].get(
        "guard_ok", report["details"].get("foreground_preserved")
    ):
        raise ValueError("The recorded guard decision differs from the predictions.")
    sign = 1 if b["higher"] else -1
    fold_gains = []
    if len(folds) > 1 and scores["interval"] is not None:
        for _, rows in folds:
            fold = compare(
                metric,
                x[rows],
                y[rows],
                left[rows],
                right[rows],
                groups[rows],
                final=False,
                **kwargs,
            )
            fold_gains.append(sign * (fold["candidate"] - fold["baseline"]))
    return dict(
        **{
            k: scores[k]
            for k in ("baseline", "candidate", "wins", "losses", "interval")
        },
        gain=sign * (scores["candidate"] - scores["baseline"]),
        n=len(y),
        n_groups=n_groups,
        scope=scope,
        guard_ok=guard,
        identical=equal,
        fold_gains=fold_gains,
        details=scores["details"],
    )


def _decision(r):
    """Resolve performance direction only. No thresholds are fitted from outcomes."""
    if r["scope"] == "in_sample" or r["n_groups"] < 10 or r["interval"] is None:
        return None, "Insufficient independent support or no registered interval."
    if r["identical"]:
        return 0, "The program leaves the measured outputs unchanged."
    lo, hi = r["interval"]
    if hi < 0 and r["gain"] < 0:
        return -1, "The paired interval limits the predicted improvement."
    if r["guard_ok"] is False:
        return (
            None,
            "The protected metric worsened. A primary gain cannot authorize promotion.",
        )
    if lo > 0 and r["gain"] > 0:
        return 1, "The observed performance gain has a positive paired interval."
    return None, "The paired interval does not resolve the direction."


def _audit(agent, trial, *, final=False, other_id=None):
    b = agent.s["study_results"]
    result = {
        "metric": b.get("metric"),
        "reference": other_id or "baseline",
        "scope": "target" if final else trial.get("result", {}).get("scope", "fit"),
        "validity": "X",
        "direction": None,
        "level": None,
        "guard_ok": None,
        "stable": False,
        "gain": None,
        "interval": None,
        "wins": None,
        "losses": None,
        "n": None,
        "n_groups": None,
    }
    try:
        other = None
        if other_id is not None:
            other = next((t for t in b["trials"] if t["id"] == other_id), None)
            if not other or other_id == trial["id"]:
                raise ValueError(
                    "Specify a different measured fit trial for comparison."
                )
        result.update(_replay(agent, trial, other, final))
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        BadZipFile,
        EOFError,
    ) as exc:
        result["reason"] = (
            str(exc)
            if isinstance(exc, ValueError)
            else "Incomplete paired measurement."
        )
        return result
    direction, reason = _decision(result)
    if direction in (-1, 1):
        stable = (
            direction * (result["wins"] - result["losses"]) > 0
            if final
            else all(direction * gain > 0 for gain in result["fold_gains"])
        )
        result["stable"] = stable
        if not stable:
            reason += " The direction is not consistent across folds or win units."
    result.update(
        validity="V" if direction is not None else "U",
        direction=direction,
        level="D" if direction is not None else None,
        reason=reason,
    )
    return result


def assess(agent, trial, final=False):
    """Independently recompute the fit or already-opened target comparison."""
    return _audit(agent, trial, final=final)


def contrast(agent, trial, other_id):
    """Re-score two measured programs on identical fit rows and query groups."""
    return _audit(agent, trial, other_id=other_id or "")
