"""Host-only data contracts, isolated inference, and paired scoring for workbench projects."""

import shutil
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np

from ..local import read_json, save_json
from . import repoexec


def register(source):
    meta = read_json(source / "descriptor.json")
    panel_contract = meta.get("panel_contract")
    keys = [
        "title",
        "model",
        "dataset",
        "metric",
        "higher",
        "unit",
        "data_note",
        "goal",
    ]
    meta = {
        **{k: meta[k] for k in keys},
        "reused_benchmark": bool(meta.get("reused_benchmark", True)),
    }
    if repoexec.tree(source / "source") != ["pretrained.py"]:
        raise ValueError("Only the original baseline source can be registered.")
    groups = []
    for name in ("fit", "target"):
        with np.load(source / f"{name}.npz", allow_pickle=False) as data:
            if set(data.files) != {"X", "y", "groups"}:
                raise ValueError(f"Unexpected fields in {name}.")
            g = data["groups"]
            if not len(g) or g.ndim != 1:
                raise ValueError("Missing group identifiers.")
            groups.append(g)
    if np.intersect1d(*groups).size:
        raise ValueError("Overlapping fit and target group IDs.")
    meta.update(registered=True, train_count=len(groups[0]), test_count=len(groups[1]))
    if panel_contract is not None:
        if panel_contract != "original-four-way":
            raise ValueError("Unknown independent panel declaration.")
        meta["panel_contract"] = panel_contract
        original_panels(source, meta)
    save_json(source / "meta.json", meta)
    return meta["train_count"], meta["test_count"]


def original_panels(source, meta):
    """Route declared independent data to the existing P/E/T engine, never manufacture a split."""
    from . import repojudge

    metric = "accuracy" if meta["metric"] == "top1" else meta["metric"]
    if metric not in {"accuracy", "miou", "mae", "mse", "psnr"}:
        raise ValueError("The four-arm scorer cannot preserve this metric.")
    if meta["higher"] != (metric not in {"mae", "mse"}):
        raise ValueError(
            "The original metric direction differs from the four-arm protocol."
        )
    path = source / "data.npz"
    if (
        not path.is_file()
        or path.is_symlink()
        or path.stat().st_size > repojudge.MAX_BYTES
    ):
        raise ValueError("Provide a single original four-way data.npz.")
    data = repojudge.validate(path, metric)
    if set(data["role"]) != set(repojudge.ROLES):
        raise ValueError(
            "Separate original pilot, diagnosis, fit and target groups are required."
        )
    for role in ("fit", "target"):
        rows = data["role"] == role
        with np.load(source / f"{role}.npz", allow_pickle=False) as original:
            for key in ("X", "y", "groups"):
                if not np.array_equal(data[key][rows], original[key]):
                    raise ValueError(f"Original {role} {key} or order was changed.")
    return metric


def initialize_study(s, base, source):
    (base / "private").mkdir(exist_ok=True)
    for split, folder in (("fit", "explore"), ("target", "private")):
        shutil.copyfile(source / f"{split}.npz", base / folder / f"{split}.npz")
    s["study_results"] = {
        k: s["project"][k]
        for k in ["metric", "higher", "unit", "model", "train_count", "test_count"]
    }
    s["study_results"].update(
        status="exploring",
        trials=[],
        sample_count=0,
        reused_benchmark=read_json(source / "meta.json").get("reused_benchmark", True),
    )
    s["split_note"] = s["project"]["data_note"]


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        X, y, g = (data[k] for k in ("X", "y", "groups"))
    if not len(X) == len(y) == len(g):
        raise ValueError("Incomplete split.")
    return X, y, g


def selected_trial(study):
    """Resolve code, calibration and provenance from the same frozen trial."""
    selected = study.get("selected")
    for trial in study["trials"]:
        if trial["id"] == selected:
            return trial
    raise ValueError("The selected candidate is missing from the trial record.")


def folds(metric, y, groups):
    from sklearn.model_selection import GroupKFold, StratifiedKFold

    n = len(np.unique(groups))
    rows = np.arange(len(y))
    if n == 1:
        yield rows, rows
    elif metric in {"top1", "retrieval_map"} and n == len(y):
        yield from StratifiedKFold(3, shuffle=True, random_state=27).split(rows, y)
    elif metric == "pose_rms":
        for q in np.array_split(rows, 3):
            yield rows[(rows < q[0] - 1) | (rows > q[-1] + 1)], q
    else:
        yield from GroupKFold(min(3, n)).split(rows, groups=groups)


_GUEST = """
import numpy as np
import random
random.seed(2701)
np.random.seed(2701)
from {module} import {function} as predictor
with np.load('/fit.npz',allow_pickle=False) as data,np.load('/query.npz',allow_pickle=False) as query:
    X,y,Q = data['X'],data['y'],query['X']
    prediction = np.asarray(predictor(X,y,Q))
    if {check} and len(Q) > 1:
        selected=np.linspace(len(Q)-1,0,min(4,len(Q)-1),dtype=int)
        small = np.asarray(predictor(X,y,Q[selected]))
        expected = prediction[selected]
        if small.shape != expected.shape or not np.allclose(expected,small,atol=1e-6,rtol=1e-5):
            raise ValueError("Query batch dependence or nondeterminism: predict each query independently.")
np.savez('predictions.npz',prediction=prediction)
"""


def _predict(agent, folder, fit, query, n, code, final, modules=None):
    with TemporaryDirectory(dir=folder) as tmp:
        root = Path(tmp) / "source"
        root.mkdir()
        shutil.copyfile(agent.base / "original/pretrained.py", root / "pretrained.py")
        if code is not None:
            (root / "candidate.py").write_text(code, encoding="utf8")
            for name, text in (modules or {}).items():
                repoexec.write(root, name, text)
        (root / "evaluate.py").write_text(
            _GUEST.format(
                module="candidate" if code is not None else "pretrained",
                function="predict" if code is not None else "baseline",
                check=code is not None,
            ),
            encoding="utf8",
        )
        out = Path(tmp) / "predictions.npz"
        log = repoexec.run(
            root,
            "python evaluate.py",
            agent.resources(),
            readonly={"fit.npz": fit, "query.npz": query},
            prediction_file=out,
        )
        if log["returncode"]:
            code = log["returncode"]
            if final:
                raise ValueError(f"Frozen inference failed (exit {code}).")
            hint = {
                137: "Process killed. Check peak memory against the sandbox limit. Avoid materializing an entire sample-by-feature tensor if the statistics can be accumulated in batches.",
                124: "Time budget exhausted. Profile an individual fit example and reduce redundant computation.",
            }.get(code, "")
            raise ValueError(
                f"Fit evaluation exited with code {code}. {hint}\n{log['output'][-2200:]}"
            )
        with np.load(out, allow_pickle=False) as bundle:
            pred = bundle["prediction"]
        if (
            pred.ndim < 1
            or len(pred) != n
            or pred.dtype.kind not in "fubi"
            or not np.isfinite(pred).all()
        ):
            raise ValueError("Expected one finite real prediction per query.")
        return pred, {
            k: log.get(k) for k in ("device", "peak_mb", "seconds", "returncode")
        }


def metric_module(metric):
    if metric in ("miou", "point_error", "pose_rms"):
        from . import spatial_metric as module
    elif metric in ("coco_ap", "voc_ap"):
        from . import detection_metric as module
    elif metric in ("mae", "retrieval_map", "top1"):
        from . import registered_data as module
    elif metric == "psnr":
        from . import restoration_metric as module
    else:
        raise ValueError(f"Unknown scoring contract {metric}")
    return module


def _save_prediction(path, array):
    """Never expose a partially written prediction as a reusable baseline."""
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        np.save(staged, array, allow_pickle=False)
        staged.replace(path)


def measure(agent, identity, code, *, final=False, modules=None):
    """Only training labels and query inputs enter each disposable container."""
    base = agent.base
    metric = agent.s["project"]["metric"]
    fit = base / "explore/fit.npz"
    folder = base / "private/predictions"
    folder.mkdir(exist_ok=True)
    X, y, groups = load_arrays(base / "private/target.npz" if final else fit)
    partitions = (
        [(None, np.arange(len(y)))] if final else list(folds(metric, y, groups))
    )
    cache = folder / ("reference-target.npy" if final else "reference-fit.npy")
    cached = cache.is_file()
    reference = np.load(cache, mmap_mode="r", allow_pickle=False) if cached else None
    candidate = None
    logs = []
    gallery = metric == "retrieval_map" and not final
    for train, test in partitions:
        with TemporaryDirectory(dir=folder) as tmp:
            data, query = Path(tmp) / "fit.npz", Path(tmp) / "query.npz"
            if final:
                data = fit
                np.savez(query, X=X)
            else:
                np.savez(data, X=X[train], y=y[train])
                np.savez(query, X=X[test])
            if not cached:
                original, _ = _predict(
                    agent, folder, data, query, len(test), None, final
                )
                if reference is None:
                    reference = (
                        np.full((len(y), len(y)), np.nan)
                        if gallery
                        else np.empty((len(y), *original.shape[1:]), original.dtype)
                    )
                reference[np.ix_(test, train) if gallery else test] = original
                del original
            changed, log = _predict(
                agent, folder, data, query, len(test), code, final, modules
            )
            expected = (
                (len(test), len(train))
                if gallery
                else (len(test), *reference.shape[1:])
            )
            if changed.shape != expected:
                raise ValueError(f"Expected {expected}, received {changed.shape}.")
            if candidate is None:
                candidate = (
                    np.full_like(reference, np.nan)
                    if gallery
                    else np.empty((len(y), *changed.shape[1:]), changed.dtype)
                )
            candidate[np.ix_(test, train) if gallery else test] = changed
            del changed
            logs.append(log)
    report = _report(
        agent,
        metric,
        fit,
        (X, y, groups),
        reference,
        candidate,
        final,
        len(partitions),
        logs,
    )
    if not cached:
        _save_prediction(cache, reference)
    _save_prediction(folder / f"{identity}.npy", candidate)
    return report


def resume_target(agent):
    """Recompute from a fully stored pair, never re-enter the participant's code."""
    private = agent.base / "private"
    folder = private / "predictions"
    prefix = folder / "reference-target.npy"
    output = folder / "I1.npy"
    if not (prefix.is_file() and output.is_file()):
        return None
    reference = np.load(prefix, mmap_mode="r", allow_pickle=False)
    candidate = np.load(output, mmap_mode="r", allow_pickle=False)
    arrays = load_arrays(private / "target.npz")
    if candidate.shape != reference.shape or len(candidate) != len(arrays[1]):
        raise ValueError("Incomplete stored target pair.")
    return _report(
        agent,
        agent.s["project"]["metric"],
        agent.base / "explore/fit.npz",
        arrays,
        reference,
        candidate,
        True,
        1,
        [],
    )


def _report(agent, metric, fit, arrays, reference, candidate, final, partitions, logs):
    X, y, groups = arrays
    kwargs = {}
    if metric == "retrieval_map":
        with np.load(fit, allow_pickle=False) as data:
            kwargs["gallery"] = data["y"]
    if metric == "top1" and final:
        chosen = selected_trial(agent.s["study_results"])
        kwargs["scales"] = chosen["result"]["details"]["scales"]
    report = metric_module(metric).compare(
        metric, X, y, reference, candidate, groups, final=final, **kwargs
    )
    report.update(
        n=len(y),
        n_groups=len(np.unique(groups)),
        partitions=partitions,
        executions=logs,
        scope="target" if final else "cross_fit" if partitions > 1 else "in_sample",
    )
    return report


_sample_lock = Lock()


@lru_cache(maxsize=1)
def _gallery_arrays(path):
    # Each study has a unique directory and a frozen evaluation panel. Keep
    # only the most recently visited panel to avoid decompressing it per click.
    return load_arrays(path)


def render_sample(base, s, index):
    b = s.get("study_results") or {}
    if not b.get("final") or not 0 <= index < b["sample_count"]:
        raise IndexError("No such sample")
    slug = s["project"]["id"]
    if b["metric"] in ("coco_ap", "voc_ap"):
        from .detection_data import sample
    elif slug == "restormer":
        from .restoration_data import sample
    else:
        sample = metric_module(b["metric"]).sample
    folder = base / "private/predictions"
    with _sample_lock:
        X, y, g = _gallery_arrays(base / "private/target.npz")
    return sample(
        slug,
        Path.home() / ".autorerep-studio",
        X,
        y,
        np.load(folder / "reference-target.npy", mmap_mode="r"),
        np.load(folder / "I1.npy", mmap_mode="r"),
        g,
        index,
    )
