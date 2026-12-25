"""Persist the registered experiment before fitting any projection."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .auditor import recompute
from .engine import _raw, stem, verify


def _supported(root, p):
    # Reconcile cached eligibility against the original diagnostic artifacts.
    for review in root.glob("hypothesis-*.audit.json"):
        plan = review.with_suffix("").with_suffix(".json")
        if not plan.is_file():
            continue
        prior = json.loads(plan.read_text(encoding="utf-8"))
        saved = json.loads(review.read_text(encoding="utf-8"))
        if (saved["eligible"] and all(c["passed"] for c in saved["checks"])
                and prior["kind"] == "hypothesis" and prior["methods"] == p["methods"]
                and prior["rank"] == p["rank"] and recompute(root, prior)["eligible"]):
            return True
    return False


def execute(root, protocol):
    """A retry of an identical completed trial returns only its manifest."""
    root, p = Path(root), protocol
    verify(root, p)
    base = stem(p)
    plan, outputs = root / (base + ".json"), root / (base + ".npz")
    manifest = dict(artifacts=[plan.name, outputs.name], sample_size=p["sample_size"],
                    rank=p["rank"], width=p["width"], split=p["split"], kind=p["kind"])
    if plan.exists():
        if json.loads(plan.read_text(encoding="utf-8")) != p:
            raise ValueError("同一轮次已有不同的预登记协议。")
        if outputs.is_file():
            return manifest
        if (root / (base + ".audit.json")).exists():
            raise ValueError("已审阅的原始记录缺失，请恢复原始文件。")
    elif p["kind"] == "intervention" and any(root.glob("intervention-*.json")):
        raise ValueError("该研究的独立目标集已使用。")
    if p["kind"] == "intervention" and not _supported(root, p):
        raise ValueError("尚无相同方向通过独立功能审阅。")
    if not plan.exists():
        with plan.open("x", encoding="utf-8") as file:
            json.dump(p, file, indent=2, ensure_ascii=False)
    with threadpool_limits(1):
        temp = outputs.with_suffix(".tmp.npz")
        np.savez(temp, **_raw(root, p))
        temp.replace(outputs)
    return manifest
