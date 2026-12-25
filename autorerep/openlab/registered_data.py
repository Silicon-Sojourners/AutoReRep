"""Frozen feature and forecast inputs. Only original arrays and unmodified references are imported."""

import json
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax

from ..local import save_json

_IMAGES = {
    "pets": (
        "宠物品种识别",
        "ImageNet ResNet-18",
        "Oxford-IIIT Pet · trainval → test",
        37,
    ),
    "flowers": (
        "细粒度花卉识别",
        "I-JEPA ViT-H/14",
        "Oxford Flowers 102 · train → test",
        102,
    ),
    "dtd": ("材质纹理检索", "I-JEPA ViT-H/14", "DTD · split 1 · train → test", 47),
}

_NORMALIZE = """
import numpy as np

def normalize(a):
    a = a.astype(float)
    return a / np.maximum(1e-10, np.linalg.norm(a, axis=1, keepdims=True))

def baseline(X,y,Q):
    X,Q = normalize(X),normalize(Q)
"""


def prepare(slug, home, dest):
    data = home / "opencases/studio27/representation" / slug
    (dest / "source").mkdir(parents=True, exist_ok=True)
    if slug == "time":
        title, model, dataset = "跨地域气温预测", "Time-MoE 50M", "NOAA GHCN-Daily 2025"
        metric, unit = "mae", "°C"
        goal = "Reduce the next-eight-day Tmax MAE by at least 5% while preserving accuracy on the warmest day."
        note = "X and Q are [cells,136] in degrees Celsius. Columns 0:128 are chronological daily Tmax, 128:136 are the unmodified eight-day forecasts of a frozen Time-MoE. y and the return value have shape [cells,8]. Evaluate mean absolute error across all cells and horizons, also at each cell's true warmest future day. Cells are disjoint but dates overlap. Geographic transfer only."
        reference = "def baseline(X, y, Q):\n    return Q[:, -8:].copy()\n"
        with np.load(
            home / "pretrained-assets/time-moe/data.npz", allow_pickle=False
        ) as f:
            observations = np.column_stack(
                [f["X"], np.load(data / "forecast.npy", allow_pickle=False)]
            )
            for name in ("fit", "target"):
                idx = f["role"] == name
                np.savez(
                    dest / f"{name}.npz",
                    X=observations[idx],
                    y=f["y"][idx],
                    groups=f["groups"][idx],
                )
    else:
        title, model, dataset, count = _IMAGES[slug]
        for source, split in (("train", "fit"), ("test", "target")):
            features = np.load(data / f"{source}-features.npy", allow_pickle=False)
            labels = np.load(data / f"{source}-y.npy", allow_pickle=False)
            groups = np.asarray(
                json.loads((data / f"{source}.json").read_text(encoding="utf8"))
            )
            if (
                len(features) != len(groups)
                or len(labels) != len(groups)
                or len(np.unique(labels)) != count
            ):
                raise ValueError("Incomplete original representation split.")
            np.savez(dest / f"{split}.npz", X=features, y=labels, groups=groups)
        metric, unit = "top1", "%"
        goal = f"Improve held-out {count}-class top-1 accuracy without increasing cross-entropy."
        note = f"X and Q are frozen {model} pooled features [images,{features.shape[1]}]. y is a length-N vector of zero-based class IDs, {count} classes. Full registered splits. Gallery or fit labels only. No query labels and no cross-query adaptation. "
        if slug == "dtd":
            metric = "retrieval_map"
            goal = "Improve full-gallery texture retrieval mAP while preserving precision at rank 1."
            note += "Return similarity scores [len(Q),len(X)] for each query against every training image, larger is better. All gallery entries with the query class are relevant. Stable ranking over all gallery positions. Original cosine uses no gallery labels; disclose any new supervision."
            reference = _NORMALIZE + "    return Q @ X.T\n"
        else:
            note += f"Return logits [len(Q),{count}]. The host calibrates each arm's temperature with out-of-fold fit logits only, and freezes the scales before target inference."
            reference = (
                _NORMALIZE
                + "    centers=normalize(np.stack([X[y==i].mean(0) for i in range(y.max()+1)]))\n    return Q @ centers.T\n"
            )
    (dest / "source/pretrained.py").write_text(
        '"""' + note + '"""\n\n' + reference, encoding="utf8"
    )
    save_json(
        dest / "descriptor.json",
        {
            "title": title,
            "model": model,
            "dataset": dataset,
            "metric": metric,
            "goal": goal,
            "data_note": note,
            "higher": metric != "mae",
            "unit": unit,
        },
    )


def _ranking(values, y, gallery):
    present = np.isfinite(values)
    ranking = np.argsort(-np.where(present, values, -np.inf), axis=1, kind="stable")
    relevant = (gallery[ranking] == y[:, None]) & np.take_along_axis(
        present, ranking, axis=1
    )
    if not relevant.any(1).all():
        raise ValueError("No matching gallery class.")
    precision = np.cumsum(relevant, axis=1) / np.arange(1, len(gallery) + 1)
    return 100 * (precision * relevant).sum(1) / relevant.sum(1), 100 * relevant[
        :, 0
    ].mean()


def _temperature(z, y):
    def nll(t):
        return -log_softmax(z * np.exp(t), axis=1)[np.arange(len(y)), y].mean()

    return float(np.exp(minimize_scalar(nll, bounds=(-12, 13), method="bounded").x))


def compare(
    metric, X, y, baseline, candidate, groups, *, final, gallery=None, scales=None
):
    if (
        baseline.shape != candidate.shape
        or len(y) != len(baseline)
        or len(np.unique(groups)) != len(y)
    ):
        raise ValueError("Expected an aligned pair for each independent query.")
    values = [a.astype(float) for a in (baseline, candidate)]
    details = {}
    if metric == "mae":
        errors = [np.abs(a - y) for a in values]
        points = [e.mean(1) for e in errors]
        guard = [float(e[np.arange(len(e)), y.argmax(1)].mean()) for e in errors]
        details["peak_mae"] = guard
    elif metric == "retrieval_map":
        if not np.array_equal(np.isfinite(values[0]), np.isfinite(values[1])):
            raise ValueError("Gallery membership differs between arms.")
        points, guard = zip(*[_ranking(v, y, gallery) for v in values])
        guard = list(map(float, guard))
        details["precision_at_1"] = guard
    elif metric == "top1":
        if final and not scales:
            raise ValueError("Missing cross-fit calibration.")
        scales = scales or [_temperature(z, y) for z in values]
        points = [100.0 * (z.argmax(1) == y) for z in values]
        guard = [
            float(-log_softmax(z * t, axis=1)[np.arange(len(y)), y].mean())
            for z, t in zip(values, scales)
        ]
        labels = np.unique(y)
        details.update(
            scales=scales,
            cross_entropy=guard,
            classes=len(labels),
            accuracy=[float(x.mean()) for x in points],
            balanced_accuracy=[
                float(np.mean([x[y == c].mean() for c in labels])) for x in points
            ],
            changed=int(np.sum(values[0].argmax(1) != values[1].argmax(1))),
        )
    else:
        raise ValueError("Unknown metric.")
    details["guard_ok"] = (
        guard[1] >= guard[0] if metric == "retrieval_map" else guard[1] <= guard[0]
    )
    delta = (points[1] - points[0]) * (-1 if metric == "mae" else 1)
    interval = None
    if final:
        rng = np.random.default_rng(2701)
        means = np.concatenate(
            [rng.choice(delta, size=(100, len(delta))).mean(1) for _ in range(100)]
        )
        interval = np.percentile(means, [2.5, 97.5]).tolist()
    return {
        "baseline": float(points[0].mean()),
        "candidate": float(points[1].mean()),
        "interval": interval,
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
        "details": details,
    }


def sample(slug, home, X, y, baseline, candidate, groups, index):
    data = home / "opencases/studio27/representation" / slug
    pic = Image.new("RGB", (768, 282), "#f4f7fc")
    pen = ImageDraw.Draw(pic)
    if slug == "time":
        series = [X[index, 108:128], y[index], baseline[index], candidate[index]]
        lo, hi = min(map(np.min, series)), max(map(np.max, series))
        for seq, tag, color, x in zip(
            series,
            ["Observed", "Target", "Baseline", "Candidate"],
            ["#627489", "#11314e", "#7474cd", "#008f8b"],
            range(4),
        ):
            pen.text((26 + x * 181, 10), tag, fill=color, font_size=16)
            pen.line(
                [
                    (
                        38 + 25 * (i + (20 if x else 0)),
                        240 - 180 * (float(v) - lo) / max(0.01, hi - lo),
                    )
                    for i, v in enumerate(seq)
                ],
                fill=color,
                width=3,
            )
        pen.text(
            (36, 253),
            f"Daily Tmax   /   {lo:.1f} to {hi:.1f} C",
            fill="#294966",
            font_size=15,
        )
    else:
        query = np.load(data / "test.npy", mmap_mode="r")[index]
        images = np.load(data / "train.npy", mmap_mode="r")
        labels = np.load(data / "train-y.npy", mmap_mode="r")
        columns = [("Query", query, y[index])]
        for label, p in (("Baseline", baseline), ("Candidate", candidate)):
            idx = p[index].argmax()
            if slug != "dtd":
                idx = np.flatnonzero(labels == idx)[0]
                label += " class example"
            columns.append((label, images[idx], labels[idx]))
        for i, (label, im, c) in enumerate(columns):
            x = 16 + 256 * i
            pen.text((x, 8), f"{label}  /  {int(c) + 1}", fill="#244261", font_size=15)
            pic.paste(Image.fromarray(im.astype(np.uint8)), (x, 38))
    buffer = BytesIO()
    pic.save(buffer, format="PNG")
    return buffer.getvalue()
