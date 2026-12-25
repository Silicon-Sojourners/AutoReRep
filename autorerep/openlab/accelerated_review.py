"""Optional retrospective CUDA replay. No research code, training or score selection."""

import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

_GUARD = {"top1": "cross_entropy", "mae": "peak_mae", "miou": "foreground_iou"}


def _cuda():
    """Run in the isolated local PyTorch image. Emit only device facts and aggregates."""
    import torch

    config = json.loads(Path("config.json").read_text())
    metric = config["metric"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required.")

    def load(name):
        data = np.load(f"/{name}.npy", allow_pickle=False)
        return torch.as_tensor(data, device="cuda", dtype=torch.float64)

    truth, ref, candidate = map(load, ["truth", "reference", "selected"])
    if ref.shape != candidate.shape or len(ref) != len(truth):
        raise ValueError("Unpaired predictions.")
    arms = torch.stack((ref, candidate))
    if not truth.isfinite().all() or not arms.isfinite().all():
        raise ValueError("Non-finite score input.")
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    extra = {}
    if metric == "top1":
        rows = torch.arange(len(truth), device="cuda")
        labels = truth.long()
        if (
            truth.ndim != 1
            or arms.ndim != 3
            or not (truth == labels).all()
            or (labels < 0).any()
            or (labels >= arms.shape[-1]).any()
        ):
            raise ValueError("Invalid classification dimensions.")
        picked = arms.argmax(-1)
        points = 100.0 * (picked == labels).double()
        primary = points.mean(1)
        scales = arms.new_tensor(config["scales"])[:, None, None]
        guard = -torch.log_softmax(arms * scales, dim=-1)[:, rows, labels].mean(1)
        extra["changed"] = (picked[0] != picked[1]).sum()
    elif metric == "mae":
        if truth.ndim != 2 or truth.shape != ref.shape:
            raise ValueError("Invalid forecast dimensions.")
        errors = (arms - truth).abs()
        points = errors.mean(2)
        primary = points.mean(1)
        peaks = truth.argmax(1)
        guard = errors[:, torch.arange(len(truth), device="cuda"), peaks].mean(1)
        extra["improved_horizons"] = (errors[1] < errors[0]).sum()
        extra["worsened_horizons"] = (errors[1] > errors[0]).sum()
    elif metric == "miou":
        if truth.ndim != 3 or truth.shape != ref.shape or (truth != truth.bool()).any():
            raise ValueError("Invalid segmentation masks.")
        if (arms < 0).any() or (arms > 1).any():
            raise ValueError("Invalid segmentation probabilities.")
        mask, actual = arms >= 0.5, truth.bool()
        hits = torch.stack([(mask & actual), (~mask & ~actual)], -1).sum((2, 3))
        unions = torch.stack([(mask | actual), (~mask | ~actual)], -1).sum((2, 3))

        def iou(num, den):
            ratios = num.double() / den.clamp_min(1)
            return 100 * ratios.sum(-1) / (den > 0).sum(-1).clamp_min(1)

        points = iou(hits, unions)
        matches, support = hits.sum(1), unions.sum(1)
        primary = iou(matches, support)
        guard = 100 * matches[:, 0].double() / support[:, 0].clamp_min(1)
        changed = mask[0] != mask[1]
        extra["corrected_pixels"] = (changed & (mask[1] == actual)).sum()
        extra["spoiled_pixels"] = (changed & (mask[0] == actual)).sum()
    else:
        raise ValueError("Unsupported metric.")
    delta = (points[1] - points[0]) * (-1 if metric == "mae" else 1)
    wins, losses = (delta > 0).sum(), (delta < 0).sum()
    stop.record()
    stop.synchronize()
    result = {
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "compute_capability": torch.cuda.get_device_capability(),
        "cuda_ms": start.elapsed_time(stop),
        "allocated_bytes": torch.cuda.max_memory_allocated(),
        "measurements": {
            "n": len(truth),
            "primary": primary.tolist(),
            "guard": guard.tolist(),
            "wins": int(wins),
            "losses": int(losses),
            **{k: int(v) for k, v in extra.items()},
        },
    }
    Path("review.json").write_text(json.dumps(result, allow_nan=False))


def review(base: Path, s: dict, *, trial_id: str | None = None) -> dict:
    """Replay one measured fit receipt or the released I1, never selecting a program."""
    from ..local import read_json
    from . import registered, repoexec

    b = s.get("study_results") or {}
    final = b.get("final") or {}
    metric = b.get("metric")
    if s.get("status") != "completed" or metric not in _GUARD or s["id"] != base.name:
        raise ValueError(
            "A completed, scored classification, forecast or segmentation is required."
        )
    private = base / "private"
    if trial_id is None:
        if not s["project"].get("holdout_used") or final.get("scope") != "target":
            raise ValueError("The target is still sealed.")
        receipt = read_json(private / "I1.json")
        chosen = registered.selected_trial(b)
        if receipt["selected"] != chosen["id"] or receipt["result"] != final:
            raise ValueError("Target receipt does not match the frozen program.")
        truth_path, label, count = private / "target.npz", "I1", b["test_count"]
        split = "target"
    else:
        import re

        if not re.fullmatch(r"D[1-9]\d*", trial_id):
            raise ValueError("Expected a measured trial ID.")
        chosen = next((d for d in b["trials"] if d["id"] == trial_id), None)
        if not chosen or chosen.get("result", {}).get("scope") != "cross_fit":
            raise ValueError("Missing cross-fit predictions.")
        receipt = read_json(private / f"{trial_id}.json")
        if any(
            receipt.get(k) != chosen.get(k)
            for k in ("id", "result", "code", "modules", "protocol")
        ):
            raise ValueError("Fit receipt does not match the measured program.")
        final = chosen["result"]
        truth_path, label, count = base / "explore/fit.npz", trial_id, b["train_count"]
        split = "fit"
    config = {"metric": metric}
    if metric == "top1":
        # Frozen fit temperatures only. Never refit them on the target.
        config["scales"] = chosen["result"]["details"]["scales"]
        if config["scales"] != final["details"]["scales"]:
            raise ValueError("Classification calibration changed after selection.")

    inputs = private / "predictions"
    resources = s.get("resources", {})
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "review"
        source.mkdir()
        copyfile(__file__, source / "verify.py")
        (source / "config.json").write_text(json.dumps(config, allow_nan=False))
        labels = Path(tmp) / "truth.npy"
        with np.load(truth_path, allow_pickle=False) as data:
            truth, groups = data["y"], data["groups"]
            if groups.shape != (len(truth),) or len(np.unique(groups)) != len(truth):
                raise ValueError("One group per scored query is required.")
            np.save(labels, truth, allow_pickle=False)
        log = repoexec.run(
            source,
            "python verify.py",
            {
                "image": repoexec.PROJECT_IMAGE,
                "gpu": True,
                **{
                    k: resources[k]
                    for k in ("gpu_memory_mb", "memory_mb", "cpus", "timeout")
                    if k in resources
                },
            },
            readonly={
                "truth.npy": labels,
                "reference.npy": inputs / f"reference-{split}.npy",
                "selected.npy": inputs / f"{label}.npy",
            },
        )
        if log["returncode"]:
            raise RuntimeError(
                f"CUDA scoring replay failed with exit {log['returncode']}."
            )
        record = read_json(source / "review.json")
    values = record["measurements"]
    guard = _GUARD[metric]
    details = final["details"]
    expected_counts = (
        ("corrected_pixels", "spoiled_pixels")
        if metric == "miou"
        else ("changed",)
        if metric == "top1"
        else ()
    )

    def matches(a, b):
        return bool(
            np.shape(a) == np.shape(b) == (2,)
            and np.allclose(a, b, rtol=1e-10, atol=1e-10)
        )

    checks = {
        "cuda_execution": bool(
            record["allocated_bytes"] > 0
            and record["cuda_ms"] > 0
            and log["device"] == record["device"]
            and (log["peak_mb"] or 0) > 0
        ),
        "n": values["n"] == final["n"] == final["n_groups"] == count,
        "primary": matches(values["primary"], [final["baseline"], final["candidate"]]),
        "guard": matches(values["guard"], details[guard]),
        **{k: values[k] == final[k] for k in ("wins", "losses")},
        **{k: values.get(k) == details[k] for k in expected_counts},
    }
    return {
        "project": s["project"]["id"],
        "study": s["id"],
        "selected": chosen["id"],
        "scope": f"Independent GPU replay of frozen {split} predictions only",
        "metric": metric,
        "guard": guard,
        "matches": checks,
        "passed": all(checks.values()),
        **record,
        "peak_mb": log["peak_mb"],
        "seconds": log["seconds"],
    }


if __name__ == "__main__":
    _cuda()
