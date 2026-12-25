"""Prepare a point-cloud scene from previously scored correspondences."""

from pathlib import Path
from shutil import copyfile

import numpy as np

from autorerep.local import read_json


def pack_scene(folder: Path, dest: Path, name: str):
    """Replay the exact scored correspondences, with no confidence filtering."""
    dest.mkdir()
    for file in ("scene.npz", "metrics.json", "inference.json"):
        copyfile(folder / file, dest / file)
    stats = read_json(dest / "metrics.json")["pooled"]
    with np.load(dest / "scene.npz", allow_pickle=False) as data:
        valid = data["valid"][1:]
        xyz = data["xyz"][1:][valid]
        target = data["reference_xyz"][1:][valid]
        color = data["rgb"][1:][valid]
    distances = np.linalg.norm(xyz.astype(float) - target, axis=-1)
    if color.dtype != np.uint8 or not np.isclose(
        distances.mean(), stats["point_mean_m"]
    ):
        raise ValueError("Scene and score do not agree.")
    buf = np.empty(
        len(xyz),
        dtype=[
            ("pred", "<f4", 3),
            ("ref", "<f4", 3),
            ("rgb", "u1", 3),
            ("error", "u1"),
        ],
    )
    buf["pred"], buf["ref"], buf["rgb"] = xyz, target, color
    buf["error"] = np.rint(np.clip(distances / 0.2, 0, 1) * 255)
    buf.tofile(dest / "points.bin")
    lo, hi = np.percentile(target, [1, 99], axis=0)
    return {
        "name": name,
        "n": len(xyz),
        "frames": len(valid) + 1,
        "total": int(valid[0].size * (len(valid) + 1)),
        "center": ((lo + hi) / 2).tolist(),
        "extent": float(max(hi - lo)),
        "point": stats["point_mean_m"],
        "rmse": stats["depth_rmse_m"],
        "rel": stats["depth_abs_rel"],
    }
