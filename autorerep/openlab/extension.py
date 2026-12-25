"""Append a fixed tranche of diagnosis groups, leaving original splits and E/T intact."""

from tempfile import TemporaryDirectory

import numpy as np

from ..local import read_json, save_json, timestamp
from . import repojudge


def attach(base, s, directory):
    manifest = read_json(directory / "manifest.json")
    if (
        s.get("panel_extension")
        or s["project"].get("holdout_used")
        or s["status"] not in {"paused", "completed"}
        or manifest["project"] != s["project"]["id"]
    ):
        raise ValueError(
            "An inactive study with an unopened target and its own fresh groups is required."
        )
    old = s["hypothesis_panels"]
    private = base / "private"
    extra = manifest["panels"]
    if not extra or any(p["id"] != f"P{i}" for i, p in enumerate(extra, old + 1)):
        raise ValueError(
            "Supply contiguous new P identifiers after all reserved P panels."
        )
    metric = s["project"]["metric"]
    original = repojudge.validate(private / "data.npz", metric)
    columns = ("X", "y", "groups", "role")
    rows = [original]
    indexes = {}
    start = len(original["role"])
    for p in extra:
        pid = p["id"]
        batch = repojudge._arrays(directory / (pid + ".npz"))
        if set(batch) != set(columns) or set(batch["role"].astype(str)) != {
            "diagnosis"
        }:
            raise ValueError("Only new diagnosis rows are allowed.")
        groups = batch["groups"]
        if (
            len(np.unique(groups)) != p["groups"]
            or p["groups"] < 10
            or any(np.intersect1d(groups, r["groups"]).size for r in rows)
        ):
            raise ValueError("Duplicate, overlapping or incomplete assessment groups.")
        if any(
            len(batch[k]) != len(groups)
            or batch[k].shape[1:] != original[k].shape[1:]
            or batch[k].dtype != original[k].dtype
            for k in ("X", "y", "groups")
        ):
            raise ValueError("Sample units or dtypes do not match the study.")
        indexes[pid] = np.arange(start, start + len(groups))
        start += len(groups)
        rows.append(batch)
    # Reserve all rows before the first result. Never edit private/data.npz.
    with TemporaryDirectory(dir=private) as tmp:
        from pathlib import Path

        temp = Path(tmp)
        data = {k: v for k, v in original.items() if k.startswith("aux_")}
        data.update({k: np.concatenate([r[k] for r in rows]) for k in columns})
        np.savez(temp / "extended.npz", **data)
        repojudge.validate(temp / "extended.npz", metric)
        for pid, ids in indexes.items():
            np.save(temp / f"{pid}.npy", ids)
        save_json(temp / "manifest.json", manifest)
        temp.rename(private / "extension")
    s["panel_extension"] = {
        "original": old,
        "panels": extra,
        "at": timestamp(),
        "source": manifest.get("source", ""),
    }
    s["hypothesis_panels"] = old + len(extra)
    s["rounds"] += len(extra)
    s["events"].append(
        {
            "at": timestamp(),
            "role": "Host",
            "tool": "extend_panels",
            "node": s["current"],
            "summary": "Fresh diagnosis groups reserved",
            "detail": str(extra),
        }
    )


def panel_files(base, s, i):
    private = base / "private"
    if i > s.get("panel_extension", {}).get("original", s["hypothesis_panels"]):
        private = private / "extension"
        return private / f"P{i}.npy", private / "extended.npz"
    return private / f"P{i}.npy", private / "data.npz"
