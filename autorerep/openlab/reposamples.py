"""Read one registered example from a frozen assessment without running project code."""

import re
from math import prod
from zipfile import ZipFile

import numpy as np
from fastapi import HTTPException

from ..local import read_json
from . import findings, hypothesis, repoaudit, repojudge
from .extension import panel_files
from .repoagent import scrub

MAX_VALUES = 2_000_000


def _row(archive, key, index, count):
    """Seek within a numeric NPY member instead of materializing other inputs."""
    entry = archive.getinfo(key + ".npy")
    with archive.open(entry) as f:
        fmt = np.lib.format
        header = {
            (1, 0): fmt.read_array_header_1_0,
            (2, 0): fmt.read_array_header_2_0,
        }[fmt.read_magic(f)]
        shape, fortran, dtype = header(f)
        if (
            not shape
            or shape[0] != count
            or not 0 <= index < count
            or min(shape) < 1
            or dtype.kind not in "biuf"
            or dtype.itemsize > 8
            or prod(shape) * dtype.itemsize != entry.file_size - f.tell()
        ):
            raise ValueError("Invalid sample array")
        width = prod(shape[1:])
        if width > MAX_VALUES:
            raise HTTPException(413, "单条样本过大，请在本地查看评分矩阵。")
        size = dtype.itemsize
        if fortran:
            # In column-major files, adjacent values for a row are N elements apart.
            start = f.tell() + index * size
            buf = bytearray()
            for j in range(width):
                f.seek(start + j * count * size)
                buf.extend(f.read(size))
        else:
            f.seek(index * width * size, 1)
            buf = f.read(width * size)
    return np.frombuffer(buf, dtype).reshape(shape[1:], order="F" if fortran else "C")


def _names(root, dataset):
    classes = root / "original" / "class_names.json"
    if classes.is_file() and not classes.is_symlink():
        names = read_json(classes)
        if isinstance(names, list) and all(isinstance(n, str) for n in names):
            return [scrub(n) for n in names]
    if dataset in ("ETTm1", "ETTm2"):
        return repoaudit.ETT
    if dataset == "NOAA GHCN-Daily · TMAX 2025":
        return ["TMAX (°C)"]
    if dataset == "UCI Dry Bean":
        return ["BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA"]
    if dataset == "CIFAR-100 · fine labels":
        path = root / "original" / "prompts.json"
        if path.is_file() and not path.is_symlink():
            names = read_json(path)["classes"]
            if isinstance(names, list) and len(names) == 100:
                return [scrub(n) for n in names]
    return []


def _check_scores(truth, arms, metric, count, matrix, index, total):
    """A P matrix stores scores and signed control contrasts, not predictions."""

    def score(pred):
        return hypothesis.row_scores(truth[None], pred[None], metric)[0]

    def check(name, value):
        scores = matrix[name]
        if scores.shape != (total, *np.shape(value)) or not np.allclose(
            scores[index], value, rtol=1e-10, atol=1e-12
        ):
            raise ValueError("Prediction does not match its frozen score")

    shape = arms["specialist"].shape
    for name in hypothesis.KEYS[:3]:
        if arms[name].shape != shape:
            raise ValueError("Mismatched predictions")
        check(name, score(arms[name]))
    left, right = arms["control"], arms["control_reference"]
    if count == 1 and left.shape == right.shape == shape:
        left, right = left[None], right[None]
    if left.shape != right.shape or left.shape != (count, *shape):
        raise ValueError("Mismatched control pairs")
    effects = [score(a) - score(b) for a, b in zip(left, right, strict=True)]
    check("control", effects[0] if count == 1 else effects)


def _thumbnails(saved, x, rows, start, total):
    """Show only neighboring registered inputs, in their original order."""
    if x.ndim != 3 or x.shape[0] not in (1, 3) or max(x.shape) > 256:
        return []
    stride = max(1, max(x.shape[1:]) // 40)
    images = []
    for i, row in enumerate(rows, start):
        image = _row(saved, "X", int(row), total)[:, ::stride, ::stride]
        if image.dtype != np.uint8:
            if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                return []
            image = np.rint(255 * image).astype(np.uint8)
        images.append(
            {"index": i, "shape": image.shape, "pixels": image.ravel().tolist()}
        )
    return images


def _fit_row(root, study, index):
    project = study["project"]
    result = project.get("pretrained", {}).get("baseline", {})
    if not result.get("samples") or not 0 <= index < result["n"]:
        raise HTTPException(404, "没有可回看的拟合样本。")
    count = result["n"]
    if (
        result != read_json(root / "baseline.json")
        or result["metric"] != project["metric"]
    ):
        raise ValueError("Baseline report does not match the study")
    with ZipFile(root / "fit_baseline.npz") as saved:
        prediction = _row(saved, "baseline", index, count)
        truth = _row(saved, "truth", index, count)
    with ZipFile(root / "explore" / "fit.npz") as fit:
        x = _row(fit, "X", index, count)
        if not np.array_equal(truth, _row(fit, "y", index, count).reshape(truth.shape)):
            raise ValueError("Wrong fit row")
        start = index // 10 * 10
        previews = _thumbnails(
            fit, x, range(start, min(start + 10, count)), start, count
        )
    return {
        "index": index,
        "total": count,
        "metric": result["metric"],
        "shape": truth.shape,
        "truth": truth.ravel().tolist(),
        "arms": {"baseline": prediction.ravel().tolist()},
        "input_shape": x.shape,
        "input_dtype": str(x.dtype),
        "input": x.ravel().tolist(),
        "names": _names(root, project["dataset"]),
        "thumbnails": previews,
    }


def _benchmark_row(root, study, index):
    benchmark = study.get("benchmark", {})
    metrics = benchmark.get("result", {})
    count = metrics.get("n", 0)
    if benchmark.get("status") != "scored" or not 0 <= index < count:
        raise HTTPException(404, "尚无可回看的原测试集评分。")
    folder = root / "F1"
    if metrics != read_json(folder / "audit.json"):
        raise ValueError("Benchmark readout changed")
    data = root / "private" / "data.npz"
    with (
        np.load(folder / "raw.npz", allow_pickle=False) as raw,
        np.load(data, allow_pickle=False) as dataset,
    ):
        ids = raw["ids"]
        roles = dataset["role"].astype(str)
        target = np.flatnonzero(np.isin(roles, ["target", "test"]))
        if len(ids) != count or not np.array_equal(ids, target):
            raise ValueError("Original test order changed")
        row = int(ids[index])
        truth = raw["truth"][index]
        arms = {k: raw[k][index].ravel().tolist() for k in ("baseline", "candidate")}
        start = index // 10 * 10
        preview = root / "private/preview.npz"
        with ZipFile(data) as saved:
            x = _row(saved, "X", row, len(roles))
            previews = _thumbnails(saved, x, ids[start : start + 10], start, len(roles))
        if not previews and preview.is_file():
            with ZipFile(preview) as saved:
                image = _row(saved, "X", row, len(roles))
                previews = _thumbnails(saved, image, ids[start : start + 10], start, len(roles))
    return {
        "index": index,
        "total": count,
        "metric": metrics["metric"],
        "shape": truth.shape,
        "truth": truth.ravel().tolist(),
        "arms": arms,
        "input_shape": x.shape,
        "input_dtype": str(x.dtype),
        "input": x.ravel().tolist(),
        "names": _names(root, study["project"]["dataset"]),
        "thumbnails": previews,
    }


def replay(root, study, eid, index):
    if eid == "F1" and not study.get("retired"):
        return _benchmark_row(root, study, index)
    if eid == "B0" and not study.get("retired"):
        return _fit_row(root, study, index)
    probe = re.fullmatch(r"P[1-9][0-9]*", eid)
    if study.get("retired") or not (probe or re.fullmatch(r"E[1-9][0-9]*|T1", eid)):
        raise HTTPException(404, "尚无可回看的复算结果。")
    results = study.get("evidence" if probe else "evaluations", [])
    result = next((e for e in results if e["id"] == eid), {})
    if probe:
        # Failed controls can still have scored predictions. Sealed failures,
        # unscored reservations and label-free measurements have no replay.
        if "performance" not in findings.panel(result):
            raise HTTPException(404, "尚无可回看的假设评分。")
    elif not result.get("reviewed") or result.get("verdict") == "invalid":
        raise HTTPException(404, "尚无可回看的复算结果。")

    folder = root / eid
    protocol = read_json(folder / "protocol.json")
    stage = "target" if eid == "T1" else "diagnosis"
    metric = result["scoring" if probe else "metric"]
    data_file = root / "private" / "data.npz"
    raw_file = folder / ("raw.npz" if probe else "matrix.npz")
    extra = {}
    with np.load(folder / "matrix.npz", allow_pickle=False) as matrix:
        ids = matrix["index"]
        if (
            protocol["study_id"] != root.name
            or ids.dtype.kind not in "iu"
            or ids.shape != (result["n"],)
            or not np.array_equal(ids, protocol["ids"])
        ):
            raise ValueError("Mismatched registration")
        if not 0 <= index < len(ids):
            raise HTTPException(404, "样本序号超出已评分范围。")
        if probe:
            number = int(eid[1:])
            allocation, data_file = panel_files(root, study, number)
            audit = read_json(folder / "audit.json")
            if (
                number > study["hypothesis_panels"]
                or result["protocol"] != eid
                or result["route"] != protocol["bundle"]["id"]
                or result["hypothesis"] != protocol["hypothesis"]["id"]
                or protocol["scoring"] != metric
                or any(
                    audit[k] != result[k] for k in ("n", "validity", "checks", "means")
                )
                or not np.array_equal(ids, np.load(allocation, allow_pickle=False))
            ):
                raise ValueError("Mismatched hypothesis panel")
            hypothesis.binding(study, protocol, eid, ids)
        elif (
            protocol["proposal"]["id"] != eid
            or protocol["stage"] != stage
            or protocol["metric"] != metric
        ):
            raise ValueError("Mismatched evaluation")
        row = int(ids[index])
        start = index // 10 * 10
        nearby = ids[start : start + 10]
        with np.load(data_file, allow_pickle=False) as data:
            roles = data["role"]
            if (
                np.any(nearby < 0)
                or np.any(nearby >= len(roles))
                or not np.all(roles[nearby].astype(str) == stage)
                or not np.array_equal(
                    matrix["groups"][start : start + 10], data["groups"][nearby]
                )
            ):
                raise ValueError("Unscored sample")
        keys = hypothesis.PREDICTIONS if probe else repojudge.ARMS
        with ZipFile(raw_file) as saved:
            truth = _row(saved, "truth", index, len(ids))
            arms = {k: _row(saved, k, index, len(ids)) for k in keys}
        if probe:
            count = len(protocol["bundle"]["controls"])
            _check_scores(truth, arms, metric, count, matrix, index, len(ids))
            extra = {"control_count": count, "arm_shape": arms["specialist"].shape}
    with ZipFile(data_file) as saved:
        x = _row(saved, "X", row, len(roles))
        if metric in ("psnr", "accuracy", "neg_log_loss", "miou"):
            extra["thumbnails"] = _thumbnails(saved, x, nearby, start, len(roles))
    if sum(a.size for a in (x, truth, *arms.values())) > MAX_VALUES:
        raise HTTPException(413, "单条样本过大，请在本地查看评分矩阵。")
    return {
        "index": index,
        "total": len(ids),
        "metric": metric,
        "shape": truth.shape,
        "truth": truth.ravel().tolist(),
        "arms": {k: v.ravel().tolist() for k, v in arms.items()},
        "input_shape": x.shape,
        "input_dtype": str(x.dtype),
        "input": x.ravel().tolist(),
        "names": _names(root, study["project"]["dataset"]),
        **extra,
    }
