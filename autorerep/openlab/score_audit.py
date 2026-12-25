"""Independent editorial checks on measured arms. Never load a target panel."""

import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..local import read_json
from . import hub_measure, taskmetrics
from .story_evidence import _reading


def _arms(s):
    study = s.get("study_results") or {}
    trials = {t["id"]: t for t in study.get("trials", [])}
    for e in s.get("evidence", []):
        key = e.get("direction_id")
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"D[1-9]\d*", key)
            or key not in trials
        ):
            continue
        if e.get("stage") == "fit":
            yield e, trials[key], False
        elif e.get("stage") == "target" and study.get("final"):
            yield e, trials[key], True


def _files(key, target):
    if target:
        # The target receipt already exists only after scoring. Never access
        # target features, predictions or labels, even on a completed run.
        return ["private/I1.json"]
    return [
        f"private/{key}.json",
        "explore/fit.npz",
        "private/predictions/reference-fit.npy",
        f"private/predictions/{key}.npy",
    ]


def _stat(folder, name):
    path = folder / name
    try:
        for p in (path.parent.parent, path.parent, path):
            if p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction()):
                return None
        return path.stat() if path.is_file() else None
    except OSError:
        return None


def score_inputs(folder: Path, s: dict) -> list:
    """Local cache dependencies, including absent files. Not model inputs."""
    names = {n for _, t, final in _arms(s) for n in _files(t["id"], final)}
    rows = []
    for name in sorted(names):
        st = _stat(folder, name)
        rows.append([name, st.st_size if st else None, st.st_mtime_ns if st else None])
    return rows


def _segmentation(folder, trial):
    path = folder / "private/predictions"
    with np.load(folder / "explore/fit.npz", allow_pickle=False) as fit:
        y = fit["y"]
    truth = y.mean((1, 2))
    means, areas = [], []
    for key in ("reference-fit", trial):
        p = np.load(path / f"{key}.npy", mmap_mode="r", allow_pickle=False)
        values = [
            taskmetrics.evaluate("segmentation", a[None], b[None])["miou"]
            for a, b in zip(p, y)
        ]
        means.append(round(float(np.mean(values)) * 100, 6))
        areas.append((p >= 0.5).mean((1, 2)))
    out = {
        "official": "Pool class intersections/unions over all pixels before averaging classes, cutoff >= 0.5.",
        "diagnostic_only_mean_per_image_mIoU_percent": means,
    }
    i = int(np.argmax(areas[0] - truth))
    if areas[0][i] > truth[i]:
        out["largest_baseline_foreground_excess"] = {
            "fit_row_zero_based": i,
            "truth_fraction": float(truth[i]),
            "baseline_fraction": float(areas[0][i]),
            "candidate_fraction": float(areas[1][i]),
            "scope": "Post hoc area only; one row does not establish repair or generalization.",
        }
    return out


def _same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and not _diff(a, b)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if type(a) in (float, int) and type(b) in (float, int):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10)
    return a == b


def _diff(actual, expected):
    return sorted(
        k for k in actual.keys() & expected.keys() if not _same(actual[k], expected[k])
    )


def _check(folder, s, e, trial, target):
    b = s["study_results"]
    key = trial["id"]
    report = b["final"] if target else trial.get("result") or {}
    issues = []
    data = {
        "trial": key,
        "basis_key": "record",
        "issues": issues,
        "conflict": False,
        "basis": "Run record only. No independent score verification.",
    }

    def conflict(message):
        issues.append(message)
        data["conflict"] = True

    receipt, *arrays = _files(key, target)
    measured = report
    if _stat(folder, receipt):
        saved = read_json(folder / receipt)
        if saved.get("selected" if target else "id") != key:
            conflict("Receipt identifies a different arm.")
        else:
            measured = saved["result"]
            data.update(
                basis_key="receipt",
                basis="Host receipt arithmetic only. No target data opened.",
            )
            if not _same(_reading(report), _reading(measured)):
                conflict("Run scores or counts differ from the host receipt.")
    if target and key != b.get("selected"):
        conflict("Target evidence names a different arm than the frozen selection.")
    if not target and all(_stat(folder, n) for n in arrays):
        replay = hub_measure.assess(
            SimpleNamespace(base=folder, s=s), {**trial, "result": measured}
        )
        if replay["validity"] == "X":
            conflict("Stored fit predictions could not reproduce this measurement.")
        else:
            if _diff(
                _reading(replay).get("details", {}),
                _reading(measured).get("details", {}),
            ):
                conflict("Recomputed secondary scores differ from the measured result.")
            measured = replay
            data.update(
                basis_key="recomputed",
                basis="Host replay of paired fit predictions and labels; no target data.",
                fold_gains=replay["fold_gains"],
                stable=replay["stable"],
            )
            if b["metric"] == "miou":
                data["segmentation"] = _segmentation(folder, key)

    if not all(
        isinstance(measured.get(k), (int, float)) and math.isfinite(measured[k])
        for k in ("baseline", "candidate")
    ):
        data.update(basis_key="unavailable", basis="No finite measured pair.")
        return data
    data.update(_reading(measured))
    metric, unit = b.get("metric"), b.get("unit")
    if fields := _diff(
        {k: b[k] for k in ("metric", "unit", "higher") if k in b},
        s.get("project") or {},
    ):
        conflict("Registered protocol differs on " + ", ".join(fields))
    count = b.get("test_count" if target else "train_count")
    if count is not None and measured.get("n") != count:
        conflict("Sample count differs from the registered split.")
    if target != (measured.get("scope") == "target"):
        conflict("Fit/target scope mismatch.")
    if type(b.get("higher")) is bool:
        gain = (measured["candidate"] - measured["baseline"]) * (
            1 if b["higher"] else -1
        )
        data.update(gain=gain, gain_unit="percentage points" if unit == "%" else unit)
        if (
            not b["higher"]
            and measured["baseline"] > 0
            and metric in {"mse", "rmse", "mae", "log_loss"}
        ):
            data["relative_reduction_percent"] = round(
                100 * gain / measured["baseline"], 5
            )
    details = measured.get("details") or {}
    data.update(
        metric=metric,
        unit=unit,
        guard_ok=details.get("guard_ok", details.get("foreground_preserved")),
    )
    if _diff({k: data[k] for k in ("n", "n_groups") if k in data}, e):
        conflict("Hub evidence sample counts disagree.")
    if data["basis_key"] == "recomputed":
        # The Hub downgrades an otherwise directional interval with inconsistent folds.
        direction = measured["direction"]
        if direction and not measured["stable"]:
            direction = None
        if "direction" in e and direction != e["direction"]:
            conflict("Hub evidence direction differs from the fold-aware decision.")
    if (
        e.get("direction") in (-1, 1)
        and "gain" in data
        and e["direction"] * data["gain"] <= 0
    ):
        conflict("Hub evidence direction contradicts measured gain.")
    for j in (s.get("hub") or {}).get("decisions", []):
        if j.get("evidence") != e["id"]:
            continue
        audit = j.get("audit") or {}
        expected = {
            k: data[k]
            for k in ("scope", "metric", "gain", "guard_ok", "fold_gains", "stable")
            if k in data
        }
        expected.update(_reading(measured))
        if data["basis_key"] == "recomputed":
            expected.update(
                {k: measured[k] for k in ("direction", "validity", "level")}
            )
        if "trial" in j and j["trial"] != ("I1" if target else key):
            conflict(f"{j['id']} links to a different measured arm.")
        if audit.get("reference", "baseline") == "baseline" and (
            fields := _diff(expected, {**audit, **_reading(audit)})
        ):
            conflict(f"{j['id']} audit disagrees on " + ", ".join(fields))
    return data


def score_facts(folder: Path, s: dict) -> dict:
    """Return aggregate comparisons only; disagreements never alter the source journal."""
    output = {}
    for e, trial, target in _arms(s):
        try:
            output[e["id"]] = _check(folder, s, e, trial, target)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            EOFError,
            AttributeError,
        ):
            output[e["id"]] = {
                "basis_key": "unavailable",
                "basis": "Incomplete measurement.",
                "issues": ["Could not check the stored pair."],
                "conflict": False,
            }
    return output
