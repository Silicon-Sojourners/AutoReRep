"""Host-only spatial evaluation. Intervals use the original independent unit."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from . import taskmetrics
from .spatial_data import _K


def _interval(delta):
    return np.percentile(delta, [2.5, 97.5]).tolist()


def _report(before, after, changes, interval, **details):
    return {
        "baseline": float(before),
        "candidate": float(after),
        "wins": int(np.count_nonzero(changes > 0)),
        "losses": int(np.count_nonzero(changes < 0)),
        "interval": interval,
        "details": details,
    }


def _segmentation(y, p, q, groups, final):
    # Use the product metric, including its fixed threshold and empty-class policy.
    scores = [taskmetrics.evaluate("segmentation", a, y) for a in (p, q)]
    truth = y.astype(bool)

    def pixels(a):
        m = a >= 0.5
        return np.stack(((truth & m).sum((1, 2)), (~truth & ~m).sum((1, 2))), 1)

    def miou(hits, total):
        unions = total - hits[:, ::-1]
        included = unions > 0
        ratios = hits / np.maximum(unions, 1)
        return 100 * ratios.sum(1) / included.sum(1)

    n_pixels = truth.shape[1] * truth.shape[2]
    b, c = pixels(p), pixels(q)
    pairs = miou(c, n_pixels) - miou(b, n_pixels)
    ci = None
    if final:
        if len(np.unique(groups)) != len(y):
            raise ValueError("Expected one distinct group per WBC image.")
        rows = np.random.default_rng(2701).integers(0, len(y), (10000, len(y)))
        total = n_pixels * len(y)
        ci = _interval(miou(c[rows].sum(1), total) - miou(b[rows].sum(1), total))
    fg = [100 * s["foreground_iou"] for s in scores]
    changed = (p >= 0.5) != (q >= 0.5)
    return _report(
        100 * scores[0]["miou"],
        100 * scores[1]["miou"],
        pairs,
        ci,
        foreground_iou=fg,
        foreground_preserved=bool(fg[1] >= fg[0]),
        corrected_pixels=int(np.count_nonzero(changed & ((q >= 0.5) == truth))),
        spoiled_pixels=int(np.count_nonzero(changed & ((p >= 0.5) == truth))),
        images=len(y),
    )


def _scene_error(row, truth, points):
    """Fixed calibration uses frame zero from the original baseline, never a new fit."""
    scale = truth[..., 3]
    mask = scale > 0
    factor = float(scale[0][mask[0]][0])
    if not np.all(scale[mask] == factor):
        raise ValueError("Scene must use a single locked reference scale.")
    camera = row["world_to_camera"][0].astype(float)
    xyz = (factor * (points.astype(float) @ camera[:, :3].T + camera[:, 3])).astype(
        np.float32
    )
    return 1000 * np.linalg.norm(xyz.astype(float) - truth[..., :3], axis=-1)


def _clouds(X, y, p, q, groups, final):
    if p.shape != y.shape[:-1] + (3,) or y.shape[1] != 5 or y.shape[-1] != 4:
        raise ValueError("Expected five dense world point maps per query.")
    if final and sorted(groups.tolist()) != [0, 1]:
        raise ValueError("Both TUM and Redwood must be present at evaluation.")
    report = {}
    gains = []
    for i, group in enumerate(groups):
        label = {0: "tum", 1: "redwood", 2: "plant"}[int(group)]
        valid = y[i, 1:, ..., 3] > 0
        sizes = valid.sum((1, 2))
        if not sizes.all():
            raise ValueError("Every scored view requires positive reference support.")
        before, after = [_scene_error(X[i], y[i], a[i])[1:] for a in (p, q)]
        diff = before - after
        totals = np.where(valid, diff, 0).sum((1, 2))
        report[label] = {
            "baseline": float(before[valid].mean()),
            "candidate": float(after[valid].mean()),
            "valid_points": int(sizes.sum()),
            "view_gains": (totals / sizes).tolist(),
            "leave_one_view_out": (
                (totals.sum() - totals) / (sizes.sum() - sizes)
            ).tolist(),
        }
        gains.append(float(diff[valid].mean()))
    primary = "tum" if "tum" in report else "plant"
    selected = report[primary]
    return _report(
        selected["baseline"],
        selected["candidate"],
        np.array(gains),
        None,
        primary=primary,
        scenes=report,
        count_unit="scene",
    )


def _source_gram(depth):
    """Mean outer product of [x,y,z,1] over every valid source point, no sampling."""
    height, width = depth.shape
    u = (np.arange(width) - _K[0, 2]) / _K[0, 0]
    v = (np.arange(height) - _K[1, 2]) / _K[1, 1]
    n = np.count_nonzero(depth)
    if not n:
        raise ValueError("Cannot score an empty depth map.")
    z = depth / 5000
    zz = z * z
    col = zz.sum(0)
    row = zz.sum(1)
    xy = np.einsum("i,ij,j->", v, zz, u)
    xz, yz = col @ u, row @ v
    x, y, zsum = z.sum(0) @ u, z.sum(1) @ v, z.sum()
    return (
        np.array(
            [
                [col @ (u * u), xy, xz, x],
                [xy, row @ (v * v), yz, y],
                [xz, yz, col.sum(), zsum],
                [x, y, zsum, n],
            ]
        )
        / n
    )


def _blocks(values, size):
    n = len(values)
    starts = np.random.default_rng(2701).integers(0, n, (10000, (n + size - 1) // size))
    totals = np.r_[0, np.cumsum(np.tile(values, 2))]
    ends = starts + size
    ends[:, -1] -= starts.shape[1] * size - n
    return _interval((totals[ends] - totals[starts]).sum(1) / n)


def _poses(X, y, p, q, groups, final):
    if p.shape != (len(X), 3, 4) or y.shape != p.shape:
        raise ValueError(
            "Each registration requires one source-to-next [R|t] transform."
        )
    rotations = q[:, :, :3].astype(float)
    if not np.allclose(
        rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-4
    ) or np.any(np.linalg.det(rotations) <= 0):
        raise ValueError("Expected proper rigid rotations.")
    if final and (len(y) != 797 or not np.all(np.diff(groups) == 1)):
        raise ValueError("Expected all 797 original pairs in sequence order.")
    gram = np.stack([_source_gram(z) for z in X["depth"][:, 0]])
    diff = np.stack((p, q), axis=1).astype(float) - y[:, None]
    mean_sq = np.einsum("nbik,nkl,nbil->nb", diff, gram, diff)
    before, after = 1000 * np.sqrt(np.maximum(0, mean_sq)).T
    gain = before - after
    interval = _blocks(gain, 30) if final else None
    return _report(
        before.mean(),
        after.mean(),
        gain,
        interval,
        pairs=len(y),
        block60=_blocks(gain, 60) if final else None,
        median_mm=[float(np.median(before)), float(np.median(after))],
        mean_translation_mm=(
            1000 * np.linalg.norm(diff[..., 3], axis=-1).mean(0)
        ).tolist(),
    )


def compare(metric, X, y, baseline, candidate, groups, *, final: bool):
    p, q = np.asarray(baseline), np.asarray(candidate)
    if (
        p.shape != q.shape
        or len(X) != len(y)
        or len(y) != len(p)
        or len(p) != len(groups)
        or not len(p)
    ):
        raise ValueError("Predictions must cover every input in the registered split.")
    if any(a.dtype.kind not in "uifb" or not np.isfinite(a).all() for a in (p, q)):
        raise ValueError("Expected finite real spatial predictions.")
    if metric == "miou":
        return _segmentation(y, p, q, groups, final)
    if metric == "point_error":
        return _clouds(X, y, p, q, np.asarray(groups), final)
    if metric == "pose_rms":
        return _poses(X, y, p, q, groups, final)
    raise ValueError(f"Unknown spatial metric {metric!r}")


def _mask_views(image, truth, baseline, candidate):
    gray = np.repeat((image[..., None] * 255).round(), 3, axis=2)
    panels = []
    for label, a, color in (
        ("Expert mask", truth, [0, 176, 165]),
        ("Baseline", baseline, [60, 124, 239]),
        ("Candidate", candidate, [60, 124, 239]),
    ):
        mask = a >= 0.5
        pix = gray.copy()
        pix[mask] = 0.4 * pix[mask] + 0.6 * np.array(color)
        panels.append((label, pix))
    before = (baseline >= 0.5) != truth
    after = (candidate >= 0.5) != truth
    changes = 0.65 * gray
    changes[before & ~after] = [0, 198, 184]
    changes[~before & after] = [146, 88, 230]
    return [*panels, ("Corrected / new errors", changes)]


def _png(panels):
    side, gap = 288, 10
    out = Image.new("RGB", ((side + gap) * len(panels) + gap, side + 54), "#f4f8fc")
    pen = ImageDraw.Draw(out)
    for column, (label, pix) in enumerate(panels):
        x = gap + column * (side + gap)
        pen.text((x, 10), label, fill="#1e3858", font_size=18)
        view = Image.fromarray(np.clip(pix, 0, 255).astype(np.uint8))
        factor = side / max(view.size)
        view = view.resize(
            tuple(round(v * factor) for v in view.size), Image.Resampling.NEAREST
        )
        out.paste(view, (x + (side - view.width) // 2, 42 + (side - view.height) // 2))
    buffer = BytesIO()
    out.save(buffer, "PNG")
    return buffer.getvalue()


def _map(values, valid, limits, diverging=False):
    colors = (
        [[121, 74, 198], [226, 236, 245], [0, 153, 143]]
        if diverging
        else [[220, 243, 247], [112, 188, 222], [46, 105, 188], [51, 47, 119]]
    )
    scale = np.linspace(*limits, len(colors))
    rgb = np.stack(
        [np.interp(values, scale, channel) for channel in np.array(colors).T], -1
    )
    rgb[~valid] = [20, 35, 54]
    return rgb


def _depth_views(z, valid, before, after, reference_title):
    bound = max(
        1, int(np.ceil(np.percentile(np.stack((before[valid], after[valid])), 95)))
    )
    delta = before - after
    gain = max(1, int(np.ceil(np.percentile(np.abs(delta[valid]), 95))))
    return [
        (reference_title, _map(z, valid, (0, max(1, z[valid].max())))),
        (f"Baseline  0–{bound} mm", _map(before, valid, (0, bound))),
        (f"Candidate  0–{bound} mm", _map(after, valid, (0, bound))),
        (f"Error reduction  ±{gain} mm", _map(delta, valid, (-gain, gain), True)),
    ]


def sample(slug, home, X, y, baseline, candidate, groups, index):
    if slug == "wbc":
        return _png(
            _mask_views(X[index, 0], y[index], baseline[index], candidate[index])
        )
    if slug == "vggt":
        row, truth = X[index], y[index]
        errors = [_scene_error(row, truth, arm[index]) for arm in (baseline, candidate)]
        scenes = []
        for i in range(1, 5):
            valid = truth[i, ..., 3] > 0
            panels = _depth_views(
                truth[i, ..., 2],
                valid,
                errors[0][i],
                errors[1][i],
                f"Reference Z  ·  view {i}",
            )
            scenes.append(Image.open(BytesIO(_png(panels))))
        montage = Image.new("RGB", (scenes[0].width, sum(im.height for im in scenes)))
        for i, im in enumerate(scenes):
            montage.paste(im, (0, i * im.height))
        out = BytesIO()
        montage.save(out, "PNG")
        return out.getvalue()
    if slug == "icp":
        depth = X["depth"][index, 0]
        ypix, xpix = np.indices(depth.shape)
        points = np.stack(
            (
                (xpix - _K[0, 2]) / _K[0, 0],
                (ypix - _K[1, 2]) / _K[1, 1],
                np.ones_like(depth),
            ),
            -1,
        )
        points *= depth[..., None] / 5000

        def transform(pose):
            return points @ pose[:, :3].T + pose[:, 3]

        ref = transform(y[index])
        p, q = [
            1000 * np.linalg.norm(transform(arm[index]) - ref, axis=-1)
            for arm in (baseline, candidate)
        ]
        return _png(_depth_views(ref[..., 2], depth > 0, p, q, "Reference pose depth"))
    raise ValueError(f"Unknown spatial project {slug!r}")
