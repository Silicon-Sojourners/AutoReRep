"""Reconstruct scored center crops and activation maps. No checkpoint inference here."""

import base64
from io import BytesIO

import numpy as np
from PIL import Image

from ..local import read_json, save_json
from . import measure


def crop(root, row, side):
    # Match torchvision's shorter-edge Resize and CenterCrop, including ties.
    _, offset, length, _ = row
    with (root / "data.tar.gz").open("rb") as stream:
        stream.seek(offset)
        src = Image.open(BytesIO(stream.read(length))).convert("RGB")
    w, h = src.size
    new = (side, int(h * side / w)) if w <= h else (int(w * side / h), side)
    src = src.resize(new, Image.Resampling.BICUBIC)
    x, y = [round((n - 224) / 2) for n in new]
    return src.crop((x, y, x + 224, y + 224))


def jpeg(im):
    stream = BytesIO()
    im.save(stream, "JPEG", quality=92, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode(
        "ascii"
    )


def activation(im, response):
    scale = float(np.ptp(response))
    if not scale:
        return im.copy()
    values = (response - response.min()) / scale
    field = np.asarray(
        Image.fromarray(values.astype("f")).resize(im.size, Image.Resampling.BILINEAR)
    )
    colors = np.array(
        [[26, 34, 78], [49, 109, 181], [39, 192, 183], [255, 218, 72], [250, 76, 30]],
        float,
    )
    colors = np.stack(
        [np.interp(field, np.linspace(0, 1, len(colors)), v) for v in colors.T], axis=-1
    )
    return Image.fromarray(np.uint8(0.46 * np.asarray(im) + 0.54 * colors))


def select(y, predictions, diff):
    order = np.argsort(diff, kind="stable")
    orig = predictions["baseline"].argmax(1) == y
    now = predictions["candidate"].argmax(1) == y
    subset = []
    for mask in (~orig & now, orig & ~now):
        group = order[mask[order]]
        if len(group):
            subset.extend(
                group[np.linspace(0, len(group) - 1, min(4, len(group)), dtype=int)]
            )
    subset.extend(order[np.linspace(0, len(order) - 1, min(12, len(order)), dtype=int)])
    return list(dict.fromkeys(map(int, subset)))


def build(root, key, folder, run):
    r = run["lab"]
    t = r.get("target") or r["trials"][-1]
    if not (t.get("audit") or {}).get("scores"):
        return
    phase = "target" if t["id"] == "T1" else "diagnosis-1"
    if phase == "target" and not run["budget"]["holdout_used"]:
        raise ValueError("未启用留出")
    with np.load(folder / "private" / (phase + ".npz")) as f:
        y, ids = f["y"], f["ids"]
    with np.load(folder / (t["id"] + ".outputs.npz")) as f:
        predictions = {k: f[k] for k in measure.ARMS}
    losses, _ = measure.paired_losses(predictions, y, run["card"], "log_loss", None)
    rows = read_json(root / "index.json")
    classes = read_json(root / "names.json")
    with np.load(root / key / "inputs.npz") as f:
        side = int(f["side"])
        maps = f["response"]
    samples = []
    for j in select(y, predictions, losses["candidate"] - losses["baseline"]):
        source = int(ids[j])
        if y[j] != rows[source][3]:
            raise ValueError("图像序号与分区真值不符。")
        im = crop(root, rows[source], side)
        field = maps[source]
        label = int(y[j])
        sample = {
            "id": str(source),
            "row": j,
            "truth_index": label,
            "truth": classes[label],
            "before": float(losses["baseline"][j]),
            "after": float(losses["candidate"][j]),
            "views": {
                "input": {"url": jpeg(im)},
                "response": {
                    "url": jpeg(activation(im, field)),
                    "caption": f"RMS · {field.shape[0]} × {field.shape[1]} · {field.min():.3g}–{field.max():.3g}",
                },
            },
        }
        for role in ("baseline", "candidate"):
            p = predictions[role][j].astype(float)
            top = np.argsort(-p, kind="stable")[:3]
            sample[role + "_index"] = int(top[0])
            sample[role] = classes[top[0]]
            sample["views"][role] = {
                "labels": [classes[i] for i in top],
                "values": (p[top] / p.sum()).tolist(),
            }
        samples.append(sample)
    meta = run["presentation"]
    components = [
        {
            "id": "input",
            "kind": "image",
            "title": "模型输入",
            "description": "标准中心裁剪 · 224 × 224",
        },
        {
            "id": "response",
            "kind": "heatmap",
            "title": "特征响应",
            "description": "末层通道均方根，逐图归一化。暖色响应高，不代表注意力或因果贡献。",
        },
        {"id": "baseline", "kind": "bars", "title": "原模型", "domain": [0, 1]},
        {"id": "candidate", "kind": "bars", "title": "干预结果", "domain": [0, 1]},
    ]
    save_json(
        folder / "gallery.source.json",
        {
            "title": meta["title"] + " · 逐图对照",
            "split": "holdout" if phase == "target" else "diagnostic",
            "n": len(y),
            "source": meta["scope"]
            + " · "
            + meta["title"]
            + " · ImageNetV2 Matched Frequency",
            "summary": t["audit"]["summary"] + " " + t["analysis"],
            "selection": "先从改对、改错两组按损失变化各等距取至多 4 张，再从全体等距取 12 张并去重。样例比例不能用来估计总体表现。响应为末层特征能量，仅比较同一图内的强弱。",
            "components": components,
            "samples": samples,
        },
    )
