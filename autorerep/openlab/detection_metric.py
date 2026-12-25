"""Host-side paired AP on complete detection panels. Never imported by a candidate."""

from __future__ import annotations

import numpy as np
from scipy.stats import t


def _inputs(x, y, p, groups, classes):
    n = len(y)
    if not (
        x.ndim == 3
        and x.shape[0] == n
        and x.shape[2] >= 8
        and y.ndim == 3
        and y.shape[2] == 7
        and p.shape == (n, x.shape[1], 6)
        and p.shape[1] <= 300
        and groups.shape == (n,)
        and n
        and len(np.unique(groups)) == n
    ):
        raise ValueError(
            "Expected aligned detection arrays, one original image per group."
        )
    if (
        p.dtype.kind not in "fiu"
        or not np.isfinite(p).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Detection records must contain finite numbers.")
    if np.any((p[:, :, 4] < 0) | (p[:, :, 4] > 1)):
        raise ValueError("Detection scores must be in [0,1].")
    height_width = x[:, 0, 6:8]
    if not np.isfinite(height_width).all() or np.any(height_width <= 0):
        raise ValueError("Missing original image dimensions.")
    which, slot = np.nonzero(p[:, :, 4] > 0)
    rows = p[which, slot]
    if (
        np.any(rows[:, :2] < 0)
        or np.any(rows[:, 2:4] > height_width[which] + 1e-4)
        or np.any(rows[:, 2:4] < rows[:, :2])
    ):
        raise ValueError("Invalid original-pixel box coordinates.")
    valid = y[:, :, 4] != -1
    objects = y[valid]
    if (
        not len(objects)
        or not np.isin(objects[:, 5], (0, 1)).all()
        or not np.any(objects[:, 5] == 0)
    ):
        raise ValueError("No evaluable ground truth or invalid ignore flags.")
    for labels in (rows[:, 5], objects[:, 4]):
        if np.any((labels < 0) | (labels >= classes) | (labels != np.floor(labels))):
            raise ValueError("Invalid zero-based detection class.")


def _coco_records(y, p, ids):
    # Preserve pycocotools' separate handling of crowd overlap and image area.
    from pycocotools.coco import COCO

    images = [{"id": int(i)} for i in ids]
    categories = [{"id": k} for k in range(80)]
    gt = []
    for image, rows in zip(ids, y, strict=True):
        for x, y0, r, b, c, ignore, area in rows[rows[:, 4] >= 0]:
            gt.append(
                {
                    "id": len(gt) + 1,
                    "image_id": int(image),
                    "category_id": int(c),
                    "bbox": [x, y0, r - x, b - y0],
                    "area": float(area),
                    "iscrowd": int(ignore),
                }
            )
    # Match the author's xyxy -> center-size -> top-left-size export, including
    # the float32 center calculation, 3 decimal box and 5 decimal score rounding.
    detections = []
    for image, rows in zip(ids, p, strict=True):
        boxes = rows[rows[:, 4] > 0].copy()
        size = boxes[:, 2:4] - boxes[:, :2]
        origin = (boxes[:, 2:4] + boxes[:, :2]) * 0.5 - size * 0.5
        for box, row in zip(np.column_stack([origin, size]).tolist(), boxes.tolist()):
            box = [round(v, 3) for v in box]
            detections.append(
                {
                    "id": len(detections) + 1,
                    "image_id": int(image),
                    "category_id": int(row[5]),
                    "bbox": box,
                    "area": box[2] * box[3],
                    "score": round(row[4], 5),
                    "iscrowd": 0,
                }
            )

    def indexed(records):
        dataset = COCO()
        dataset.dataset = {
            "images": images,
            "categories": categories,
            "annotations": records,
        }
        dataset.createIndex()
        return dataset

    return indexed(gt), indexed(detections)


def _coco_jackknife(run, assignment):
    """Re-aggregate immutable COCO matches; no on-disk rescoring or refitting."""
    params = run.params
    n = len(params.imgIds)
    blocks = int(assignment.max()) + 1
    per_class = []
    for k in range(len(params.catIds)):
        slice_k = run.evalImgs[k * n : (k + 1) * n]
        entries = [
            (g, e) for g, e in zip(assignment, slice_k, strict=True) if e is not None
        ]
        counts = np.zeros(blocks)
        owners = []
        for group, entry in entries:
            counts[group] += np.sum(entry["gtIgnore"] == 0)
            owners.extend([group] * len(entry["dtScores"]))
        if not counts.sum():
            continue
        order = np.argsort(
            -np.concatenate([e["dtScores"] for _, e in entries]), kind="stable"
        )
        valid = ~np.concatenate([e["dtIgnore"] for _, e in entries], axis=1)[:, order]
        tp = valid & (
            np.concatenate([e["dtMatches"] for _, e in entries], axis=1)[:, order] > 0
        )
        owners = np.asarray(owners)[order]
        values = []
        for omit in range(-1, blocks):
            total = counts.sum() - (counts[omit] if omit >= 0 else 0)
            if not total:
                values.append(np.nan)
                continue
            keep = owners != omit
            hits = np.cumsum(tp & keep, axis=1)
            precision = hits / (np.cumsum(valid & keep, axis=1) + np.spacing(1))
            envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
            envelope = np.pad(envelope, ((0, 0), (0, 1)))
            values.append(
                np.mean(
                    [
                        q[np.searchsorted(r, params.recThrs)]
                        for q, r in zip(envelope, hits / total)
                    ]
                )
            )
        per_class.append(values)
    value = np.asarray(per_class)
    return np.nansum(value, axis=0) / np.maximum(1, np.isfinite(value).sum(0))


def _coco(p, y, ids, assignment):
    try:
        from pycocotools.cocoeval import COCOeval
    except ImportError as e:
        raise RuntimeError("COCO bounding-box AP requires pycocotools.") from e
    run = COCOeval(*_coco_records(y, p, ids), "bbox")
    # Only the standard primary slice, same IoU thresholds and category matching.
    run.params.areaRng = run.params.areaRng[:1]
    run.params.areaRngLbl = ["all"]
    run.params.maxDets = [100]
    run.evaluate()
    run.accumulate()
    scores = run.eval["precision"][:, :, :, 0, 0]
    eligible = scores[0, 0, :] >= 0
    scores = scores[:, :, eligible]
    per_class = scores.mean(axis=(0, 1))
    samples = None
    if assignment is not None:
        offsets = _coco_jackknife(run, assignment)
        if abs(offsets[0] - per_class.mean()) > 1e-10:
            raise ValueError("COCO resampling disagrees with official AP.")
        samples = offsets[1:]
    return (
        per_class,
        samples,
        {"ap50": float(100 * scores[0].mean()), "ap75": float(100 * scores[5].mean())},
    )


def _voc_matches(pred, truth):
    # VOC annotation coordinates have already been converted from inclusive
    # one-based bounds to half-open zero-based bounds by the loader.
    status = np.zeros(len(pred), dtype=np.int8)
    if not (len(truth) and len(pred)):
        return status
    lo = np.maximum(pred[:, None, :2], truth[None, :, :2])
    hi = np.minimum(pred[:, None, 2:4], truth[None, :, 2:4])
    intersection = np.maximum(hi - lo, 0).prod(2)
    area = (pred[:, 2:4] - pred[:, :2]).prod(1)
    overlap = intersection / (area[:, None] + truth[None, :, 6] - intersection)
    overlap *= pred[:, 5, None] == truth[None, :, 4]
    nearest = overlap.argmax(axis=1)
    keep = np.argsort(-pred[:, 4], kind="stable")
    keep = keep[overlap.max(axis=1)[keep] > 0.5]
    difficult = truth[nearest[keep], 5] == 1
    status[keep[difficult]] = -1
    keep = keep[~difficult]
    _, first = np.unique(nearest[keep], return_index=True)
    status[keep[first]] = 1
    return status


def _voc_ap(tp, fp, count):
    hits = np.cumsum(tp, dtype=float)
    precision = hits / np.maximum(1, hits + np.cumsum(fp))
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return np.append(envelope, 0.0)[
        np.searchsorted(hits / count, np.arange(11) / 10)
    ].mean()


def _voc(p, y, bootstrap):
    detected = [v[v[:, 4] > 0] for v in p]
    truth = [v[v[:, 4] >= 0] for v in y]
    status = np.concatenate([_voc_matches(a, b) for a, b in zip(detected, truth)])
    predictions = np.concatenate(detected)
    owner = np.repeat(np.arange(len(y)), list(map(len, detected)))
    totals = np.stack(
        [np.bincount(g[g[:, 5] == 0, 4].astype(int), minlength=20) for g in truth]
    )
    scores = []
    draws = []
    for k in range(20):
        count = totals[:, k]
        if not count.sum():
            continue
        selector = (predictions[:, 5] == k) & (status >= 0)
        order = np.argsort(-predictions[selector, 4], kind="stable")
        tp = status[selector][order].astype(bool)
        scores.append(_voc_ap(tp, ~tp, count.sum()))
        if bootstrap is not None:
            groups = owner[selector][order]
            values = []
            for w, n in zip(bootstrap, bootstrap @ count):
                weight = w[groups]
                values.append(_voc_ap(weight * tp, weight * (~tp), n) if n else np.nan)
            draws.append(values)
    samples = None
    if draws:
        values = np.asarray(draws)
        samples = np.nansum(values, axis=0) / np.maximum(1, np.isfinite(values).sum(0))
    return np.asarray(scores), samples, {}


def compare(metric, X, y, baseline, candidate, groups, *, final: bool):
    """Return percent-scale paired AP. Wins and losses count categories, not objects."""
    if metric not in ("coco_ap", "voc_ap"):
        raise ValueError("Unknown detection metric.")
    x, y, a, b, ids = map(np.asarray, (X, y, baseline, candidate, groups))
    coco = metric == "coco_ap"
    for p in (a, b):
        _inputs(x, y, p, ids, 80 if coco else 20)
    samples = None
    n = len(y)
    if final and n >= 2:
        rng = np.random.default_rng(2727)
        if coco:
            samples = rng.permutation(n) % min(n, 20)
        else:
            samples = np.array(
                [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(1000)],
                dtype=np.int16,
            )
    left, right = [
        _coco(p, y, ids, samples) if coco else _voc(p, y, samples) for p in (a, b)
    ]
    scores = [float(row[0].mean() * 100) for row in (left, right)]
    interval = None
    if samples is not None:
        delta = 100 * (right[1] - left[1])
        if coco:
            k = len(delta)
            se = np.sqrt((k - 1) / k * np.sum((delta - delta.mean()) ** 2))
            radius = float(t.ppf(0.975, k - 1) * se)
            gain = scores[1] - scores[0]
            interval = [gain - radius, gain + radius]
        else:
            interval = np.quantile(delta, [0.025, 0.975]).tolist()
    return {
        "baseline": scores[0],
        "candidate": scores[1],
        "interval": interval,
        "wins": int((right[0] > left[0]).sum()),
        "losses": int((right[0] < left[0]).sum()),
        "details": {
            "win_unit": "classes",
            "categories": len(left[0]),
            "images": n,
            "baseline": left[2],
            "candidate": right[2],
            "uncertainty": (
                "Paired image-group jackknife" if coco else "Paired image bootstrap"
            )
            if interval is not None
            else None,
        },
    }
