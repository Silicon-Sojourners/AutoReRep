"""Register original spatial inputs and frozen baselines, without research code."""

import tarfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from ..local import read_json, save_json


def _save(dest, split, X, y, groups):
    if len(X) != len(y) or len(y) != len(groups) or not len(groups):
        raise ValueError("Unaligned spatial data.")
    if X.dtype.hasobject or y.dtype.hasobject or groups.dtype.hasobject:
        raise ValueError("Spatial inputs must not require pickle.")
    if X.nbytes + y.nbytes + groups.nbytes >= 1_999_990_000:
        raise ValueError("Spatial split exceeds the local 2 GB archive limit.")
    np.savez(dest / f"{split}.npz", X=X, y=y, groups=groups)


def _wbc(home, dest):
    package = home / "pilots25/medseg/package/multiverseg"
    cache = home / "opencases/studio27/spatial"
    with np.load(package / "data.npz", allow_pickle=False) as source:
        x, y, ids, roles = (source[k] for k in ("X", "y", "groups", "role"))
    splits = {"fit": 32, "pilot": 8, "diagnosis": 157, "target": 88}
    supports = read_json(package / "provenance.json")["support_ids"]
    if (
        x.shape != (285, 1, 128, 128)
        or y.shape != (285, 128, 128)
        or len(set(ids)) != 285
        or len(set(supports)) != 4
        or set(ids).intersection(supports)
        or roles.tolist() != [role for role, n in splits.items() for _ in range(n)]
        or not np.isin(y, (0, 1)).all()
    ):
        raise ValueError(
            "Expected the original disjoint WBC split and four fixed supports."
        )
    # Only these two archives contain the untouched model probabilities, in source order.
    # Do not copy the cache directory, any experiment code or any historical scores.
    for filename, rows in (("development", slice(0, 197)), ("test", slice(197, 285))):
        with np.load(cache / f"{filename}.npz", allow_pickle=False) as archive:
            if archive.files != ["baseline"]:
                raise ValueError("Expected a baseline-only probability archive.")
            probs = archive["baseline"]
        if probs.shape != y[rows].shape:
            raise ValueError(
                "MultiverSeg probability layout does not match the original split."
            )
        packed = np.stack((x[rows, 0], probs), axis=1)
        if not np.isfinite(packed).all() or packed.min() < 0 or packed.max() > 1:
            raise ValueError("Invalid image intensity or foreground probability.")
        for split in np.unique(roles[rows]):
            selected = roles[rows] == split
            groups = np.array(
                [int(name.rsplit("-", 1)[1]) for name in ids[rows][selected]]
            )
            _save(dest, str(split), packed[selected], y[rows][selected], groups)
    return {
        "title": "白细胞胞质分割",
        "model": "MultiverSeg v1",
        "dataset": "JTSC WBC · Dataset 1",
        "goal": "Improve held-out binary mIoU without reducing cytoplasm IoU.",
        "metric": "miou",
        "higher": True,
        "unit": "%",
        "data_note": (
            "X and Q are float32 [N,2,128,128]. Channel 0 is grayscale in [0,1], "
            "channel 1 is the frozen MultiverSeg foreground probability with four fixed "
            "context images and no query prompts. y is uint8 [N,128,128], 1 for cytoplasm "
            "and 0 for both nuclei and background. Return probabilities [N,128,128] in [0,1]. "
            "Threshold >=0.5. Pool pixels before averaging foreground and background IoUs. "
            "32 fit images, 8 pilot, 157 diagnostic, 88 held out. Groups are images, not donors."
        ),
    }, "return Q[:, 1].copy()"


_PLANT = "rgbd_dataset_freiburg1_plant.tgz"
_XYZ = "freiburg1_xyz.tgz"
_K = np.array([[525.0, 0.0, 319.5], [0.0, 525.0, 239.5], [0.0, 0.0, 1.0]])


def _sequence(archive, cache):
    """Extract sensor data only. Never execute or extract arbitrary archive members."""
    index = cache / "sensor-rows.json"
    if not index.exists():
        cache.mkdir(parents=True, exist_ok=True)
        frames = []
        poses = None
        with tarfile.open(archive, "r|gz") as stream:
            for member in stream:
                if not member.isfile():
                    continue
                path = Path(member.name)
                if path.name == "groundtruth.txt":
                    poses = np.loadtxt(BytesIO(stream.extractfile(member).read()))
                if path.parent.name in {"rgb", "depth"} and path.suffix == ".png":
                    stamp = float(path.stem)
                    if not np.isfinite(stamp):
                        raise ValueError("Invalid TUM frame timestamp.")
                    frame = cache / path.parent.name / path.name
                    frame.parent.mkdir(exist_ok=True)
                    frame.write_bytes(stream.extractfile(member).read())
                    frames.append((path.parent.name, stamp, path.name))
        if poses is None or not frames or np.any(np.diff(poses[:, 0]) <= 0):
            raise ValueError("Incomplete RGB-D archive.")
        save_json(index, {"frames": sorted(frames), "poses": poses.tolist()})
    meta = read_json(index)
    return {
        channel: {
            t: cache / channel / name for c, t, name in meta["frames"] if c == channel
        }
        for channel in ("rgb", "depth")
    }, np.array(meta["poses"])


def _poses(tracks, times):
    """TUM camera-to-world poses, interpolated at the sensor timestamps."""
    stamps = tracks[:, 0]
    out = np.tile(np.eye(4), (len(times), 1, 1))
    out[:, :3, :3] = Slerp(stamps, Rotation.from_quat(tracks[:, 4:]))(times).as_matrix()
    out[:, :3, 3] = np.stack(
        [np.interp(times, stamps, v) for v in tracks[:, 1:4].T], axis=1
    )
    return out


def plant_views(home: Path):
    """Stage the five RGB inputs for an unmodified VGGT forward pass on the fitting scene."""
    assets = home / "opencases/native28/assets"
    frames, tracks = _sequence(assets / _PLANT, assets / "plant")
    pairs = []
    depth = np.array(list(frames["depth"]))
    for t in frames["rgb"]:
        nearest = depth[np.argmin(np.abs(t - depth))]
        if tracks[0, 0] <= t <= tracks[-1, 0] and abs(t - nearest) <= 0.020:
            pairs.append((t, nearest))
    times = min(frames["rgb"]) + np.arange(1, 3.01, 0.5)
    chosen = [min(pairs, key=lambda pair: abs(pair[0] - t)) for t in times]
    if len(set(chosen)) != 5:
        raise ValueError("Insufficient synchronized RGB-D pairs.")
    folder = assets / "plant-views/tum"
    rgb = [frames["rgb"][t] for t, _ in chosen]
    z = [frames["depth"][d] for _, d in chosen]
    for f in rgb + z:
        output = folder / f.parent.name / f.name
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(f.read_bytes())
    save_json(
        folder / "selection.json",
        {
            "color": ["rgb/" + f.name for f in rgb],
            "depth": ["depth/" + f.name for f in z],
            "camera_to_world": _poses(tracks, [t for t, _ in chosen]).tolist(),
            "K": _K.tolist(),
            "units_per_metre": 5000,
        },
    )
    return folder.parent


_VGGT_DTYPE = np.dtype(
    [
        ("rgb", "u1", (5, 392, 518, 3)),
        ("depth", "f4", (5, 392, 518)),
        ("depth_conf", "f4", (5, 392, 518)),
        ("world_points", "f8", (5, 392, 518, 3)),
        ("point_head", "f4", (5, 392, 518, 3)),
        ("point_conf", "f4", (5, 392, 518)),
        ("intrinsics", "f4", (5, 3, 3)),
        ("world_to_camera", "f4", (5, 3, 4)),
    ]
)


def _scene(folder, name, x):
    source = folder / name
    outputs = folder / "output" / name
    meta = read_json(source / "selection.json")
    load = read_json(outputs / "inference.json")
    if (
        not load["strict"]
        or load["parameters"] != 1256537516
        or load["source_rgb"] != meta["color"]
    ):
        raise ValueError(
            "VGGT baseline weights or view ordering do not match the scene."
        )
    with np.load(outputs / "raw.npz", allow_pickle=False) as raw:
        for k in _VGGT_DTYPE.names:
            values = raw[k]
            if x[k].shape != values.shape or not np.isfinite(values).all():
                raise ValueError(f"Unexpected VGGT output {k}.")
            x[k] = values
    depth = []
    for frame in meta["depth"]:
        with Image.open(source / frame) as im:
            if im.size != (640, 480):
                raise ValueError("Unexpected sensor resolution.")
            depth.append(np.asarray(im.resize((518, 392), Image.Resampling.NEAREST)))
    depth = np.stack(depth).astype(np.float32) / meta["units_per_metre"]
    valid = depth > 0
    if not np.all(valid.any(axis=(1, 2))) or np.any(x["depth"] <= 0):
        raise ValueError("Invalid VGGT depth field.")
    scale = np.median(depth[0][valid[0]] / x["depth"][0][valid[0]])
    poses = np.array(meta["camera_to_world"])
    poses = np.linalg.inv(poses[0]) @ poses
    sx, sy = 518 / 640, 392 / 480
    resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    v, u = np.mgrid[:392, :518]
    rays = np.stack((u, v, np.ones_like(u)), -1) @ np.linalg.inv(resize @ meta["K"]).T
    y = np.zeros((5, 392, 518, 4), np.float32)
    for i, pose in enumerate(poses):
        y[i, ..., :3] = (rays * depth[i, ..., None]) @ pose[:3, :3].T + pose[:3, 3]
    y[..., 3] = scale
    y[~valid] = 0
    return y


def _vggt(home, dest):
    sensor = home / "pilots25/dense3d"
    plant = home / "opencases/native28/assets/plant-views"
    for split, sources, groups in (
        ("fit", [(plant, "tum")], [2]),
        ("target", [(sensor, "tum"), (sensor, "redwood")], [0, 1]),
    ):
        x = np.empty(len(sources), _VGGT_DTYPE)
        y = np.stack(
            [_scene(folder, name, x[i]) for i, (folder, name) in enumerate(sources)]
        )
        _save(dest, split, x, y, np.array(groups))
    return {
        "title": "稠密三维重建",
        "model": "VGGT-1B",
        "dataset": "TUM RGB-D · fr1/desk + Redwood",
        "metric": "point_error",
        "higher": False,
        "unit": "mm",
        "goal": "Reduce mean Euclidean error of dense 3D points at corresponding pixels on unseen scenes.",
        "data_note": (
            "X and Q are structured [N], one five-view scene per row. V=(N,5,392,518). "
            "rgb is uint8 V+(3,). depth, depth_conf, point_conf are V. "
            "world_points (baseline), point_head and required output are V+(3,) in model world units. "
            "intrinsics [N,5,3,3], world_to_camera [N,5,3,4], camera=R@point+t. "
            "Training y is V+(4,) with reference XYZ in the first camera (m) and a fixed scale "
            "in m/model unit (0 where invalid). Frame 0 fixes the original median depth scale. "
            "Pool all valid pixels of frames 1–4. Fit on one fr1/plant scene. "
            "TUM fr1/desk is primary, Redwood secondary. Scenes must be processed independently."
        ),
    }, "return Q['world_points'].copy()"


def _icp_reference(depth_pair):
    """Original identity-initialized point-to-point ICP, returning source-to-next pose."""
    rotation, offset = np.eye(3), np.zeros(3)
    for stride, cutoff in ((8, 0.10), (4, 0.05)):
        row, col = np.mgrid[:480:stride, :640:stride]
        rays = np.stack(
            (
                (col - _K[0, 2]) / _K[0, 0],
                (row - _K[1, 2]) / _K[1, 1],
                np.ones_like(row),
            ),
            -1,
        )
        a, b = depth_pair[:, ::stride, ::stride] / 5000
        src = (rays * a[..., None])[a > 0]
        target = (rays * b[..., None])[b > 0]
        tree = cKDTree(target)
        for _ in range(8):
            x = src @ rotation.T + offset
            dist, j = tree.query(x, distance_upper_bound=cutoff)
            valid = np.isfinite(dist)
            if valid.sum() < 6:
                continue
            p, q = x[valid], target[j[valid]]
            pc, qc = p.mean(0), q.mean(0)
            u, _, vh = np.linalg.svd((p - pc).T @ (q - qc))
            step = vh.T @ u.T
            if np.linalg.det(step) < 0:
                vh[-1] *= -1
                step = vh.T @ u.T
            shift = qc - step @ pc
            rotation, offset = step @ rotation, step @ offset + shift
    return np.column_stack((rotation, offset))


def _icp(home, dest):
    assets = home / "opencases/native28/assets"
    for split, path, cache in (
        ("fit", assets / _PLANT, assets / "plant"),
        ("target", home / "opencases/studio27/spatial" / _XYZ, assets / "xyz"),
    ):
        frames, poses = _sequence(path, cache)
        times = np.array(list(frames["depth"]))
        paired = (times[:-1] >= poses[0, 0]) & (times[1:] <= poses[-1, 0])
        keep = np.flatnonzero(paired)
        if (
            not len(keep)
            or np.any(np.diff(keep) != 1)
            or (split == "target" and len(keep) != 797)
        ):
            raise ValueError("Incomplete sequence of consecutive TUM depth pairs.")
        times = times[keep[0] : keep[-1] + 2]
        camera = _poses(poses, times)
        y = (np.linalg.inv(camera[1:]) @ camera[:-1])[:, :3]
        x = np.empty(
            len(keep), dtype=[("depth", "u2", (2, 480, 640)), ("pose", "f8", (3, 4))]
        )
        for i, t in enumerate(times):
            with Image.open(frames["depth"][t]) as image:
                if image.size != (640, 480):
                    raise ValueError("Unexpected raw depth dimensions.")
                frame = np.asarray(image, dtype=np.uint16)
            if i:
                x["depth"][i - 1, 1] = frame
            if i < len(keep):
                x["depth"][i, 0] = frame
        with ThreadPoolExecutor(max_workers=5) as pool:
            x["pose"] = list(pool.map(_icp_reference, x["depth"]))
        # Consecutive local pair numbers repeat across recordings.
        _save(dest, split, x, y, keep + (1_000_000 if split == "fit" else 0))
    return {
        "title": "连续深度帧点云配准",
        "model": "Point-to-point ICP",
        "dataset": "TUM RGB-D · fr1/plant → fr1/xyz",
        "metric": "pose_rms",
        "higher": False,
        "unit": "mm",
        "goal": "Reduce the mean full-density displacement RMS of rigid registration on unseen consecutive depth frames.",
        "data_note": (
            "X and Q are structured arrays [N]. Field depth is uint16 [N,2,480,640], "
            "source and next frames in 1/5000 m, 0 invalid. fx=fy=525, cx=319.5, cy=239.5 px. "
            "Field pose is the original point-to-point ICP baseline (identity initialization, "
            "8 updates with stride 8 and 0.10 m cutoff then 8 with stride 4 and 0.05 m cutoff). "
            "y, pose and return value are [N,3,4] source-to-next rigid [R|t], t in metres. "
            "Average per-pair RMS 3D displacement from reference poses over every valid source point. "
            "Pairs are chronological and neighboring pairs share a frame."
        ),
    }, "return Q['pose'].copy()"


def prepare(slug: str, home: Path, dest: Path):
    """The host retains labels. Only source and approved query inputs go to the guest."""
    loaders = {"wbc": _wbc, "icp": _icp, "vggt": _vggt}
    if slug not in loaders:
        raise ValueError(f"Unknown spatial project {slug!r}")
    dest = Path(dest)
    (dest / "source").mkdir(parents=True, exist_ok=True)
    spec, statement = loaders[slug](Path(home), dest)
    source = f'"""{spec["data_note"]}"""\n\n\ndef baseline(X, y, Q):\n    {statement}\n'
    (dest / "source/pretrained.py").write_text(source, encoding="utf8")
    save_json(dest / "descriptor.json", spec)
    return spec
