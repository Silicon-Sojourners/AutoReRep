"""Development-only transport diagnostics and prospective target predictions."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from langchain.tools import tool
from pydantic import BaseModel, Field


class Forecast(BaseModel):
    metric: str = Field(description="One original target metric, not a proxy.")
    reference: str = Field(
        description="Exact untreated comparator and evaluation population."
    )
    gain: float | None = Field(
        description="Predicted absolute improvement over that reference, positive for improvement. Rates in [0,1] units, lower-is-better uses reference minus candidate. Null if unidentified.",
        allow_inf_nan=False,
    )
    basis: str = Field(
        description="Measured paired evidence and how it translates to a forecast, or why not identifiable."
    )
    risk: str = Field(description="A plausible failure of the extrapolation.")


def estimate(values, lower):
    """Compare paired scores within environment, then withhold one environment at a time."""
    a = np.asarray(values, dtype=float)
    if (
        a.ndim != 2
        or a.shape[1] != 2
        or not 2 <= len(a) <= 10000
        or not np.isfinite(a).all()
    ):
        raise ValueError(
            "Return 2 to 10000 independent paired rows [reference,candidate]."
        )
    gains = (a[:, 0] - a[:, 1]) if lower else (a[:, 1] - a[:, 0])

    # Cross-fit a shrinkage coefficient. A useless or inconsistent surrogate
    # should be compared to predicting no gain, not to its own in-sample fit.
    def shrink(n, total, squares):
        scale = np.maximum(n * squares, np.finfo(float).tiny)
        return (total / n) * np.clip(total**2 / scale, 0, 1)

    n = len(gains)
    total, squares = gains.sum(), gains @ gains
    others = total - gains
    cv = shrink(n - 1, others, squares - gains**2)
    err, null = np.mean(abs(gains - cv)), np.mean(abs(gains))
    prediction = shrink(n, total, squares)
    if not np.isfinite([err, null, prediction]).all():
        raise ValueError("Unstable development scale.")
    return {
        "environments": n,
        "mean_gain": float(total / n),
        "positive": int((gains > 0).sum()),
        "deletion_range": [
            float(others.min() / (n - 1)),
            float(others.max() / (n - 1)),
        ],
        "held_environment_mae": float(err),
        "zero_mae": float(null),
        "working_gain": float(prediction)
        if err < null and n >= 3 and (others.min() > 0 or others.max() < 0)
        else None,
        "scope": "Exploratory. Mean gain times squared mean over mean square. Leave-one-environment-out comparison with zero assumes exchangeable and independent environments and a matched metric. No independent target inference.",
    }


def pooled_classification(target, right, left):
    """Fixed label universe. Pool confusion counts before taking any ratio."""
    target = np.asarray(target)
    if (
        target.ndim != 1
        or target.dtype.kind not in "iu"
        or right.ndim != 2
        or right.shape != left.shape
        or len(target) != len(right)
        or not len(target)
        or not 2 <= right.shape[1] <= 10000
        or target.min() < 0
        or target.max() >= right.shape[1]
        or not all(np.isfinite(x).all() for x in (left, right))
    ):
        raise ValueError(
            "Expected two matrices sharing rows, labels and class vocabulary."
        )
    k = right.shape[1]
    y = target.astype(np.int64, copy=False)
    true = np.bincount(y, minlength=k)

    def score(logits):
        pred = np.argmax(logits, axis=1)
        support = true + np.bincount(pred, minlength=k)
        hit = np.bincount(y[y == pred], minlength=k)
        return {
            "accuracy": float(np.mean(y == pred)),
            "macro_f1": float(np.mean(2 * hit / np.maximum(support, 1))),
        }

    a, b = score(right), score(left)
    return {
        "classes": k,
        "represented": int(np.count_nonzero(true)),
        "n": len(y),
        "right": a,
        "left": b,
        "gain": {m: b[m] - a[m] for m in a},
        "scope": "All score columns count, absent classes get zero. Pooled statistics, independent of the registered group-weighted test.",
    }


def group_projection(plan, values, groups, target, result):
    """Estimate a left-minus-right benefit from host-scored held groups only.

    Each group contributes one score. A paired mechanism may differ from the
    submitted operator, so this projection cannot be copied to a target metric.
    """
    from .discrimination import _readout

    kind = plan["readout"]
    pooled = {}
    if kind == "accuracy" and values["right"].shape[1] <= 10000:
        pooled["pooled"] = pooled_classification(
            target, values["right"], values["left"]
        )
        if (
            plan.get("second_context")
            and values["alt_right"].shape == values["right"].shape
        ):
            pooled["alternate_pooled"] = pooled_classification(
                target, values["alt_right"], values["alt_left"]
            )
    _, labels, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if len(counts) > 10000 or len(counts) < 2:
        return {"state": "unsupported_groups", **pooled}
    if not np.any(counts > 1):
        return {"state": "only_singletons", **pooled}

    def evaluate(prefix):
        arms = []
        for side in ("right", "left"):
            rows = _readout(kind, values[prefix + side], target)
            arms.append(np.bincount(labels, weights=rows) / counts)
        return estimate(np.column_stack(arms), kind != "accuracy")

    primary = evaluate("")
    summary = {
        **pooled,
        "state": "one_context",
        "primary": primary,
        "readout": kind,
        "scope": "Left over right on equally weighted internal held groups. Measured by host. Target gains and a causal interpretation remain unverified.",
    }
    if not plan.get("second_context"):
        return summary
    secondary = evaluate("alt_")
    summary.update(alternate=secondary, state="unresolved")
    a, b = primary["working_gain"], secondary["working_gain"]
    if (
        a is not None
        and b is not None
        and np.sign(a) == np.sign(b)
        and result.get("transfer", {}).get("status") == "agreement_on_fit"
        and result.get("discrimination", {}).get("status") == "held_groups"
    ):
        summary.update(state="consistent", aligned_gain=min((a, b), key=abs))
    return summary


def _run_pairs(agent, folder, path, index):
    from . import repoexec, repojudge

    program = f"""import importlib.util,numpy as np
spec=importlib.util.spec_from_file_location('assessment', {path!r})
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
raw=mod.paired()
if isinstance(raw,dict):
    assert set(raw)=={{'row','reference','candidate'}}
else:
    raw={{'scores':np.asarray(raw,dtype=float)}}
np.savez('predictions.npz',**raw)"""
    with TemporaryDirectory(dir=folder) as temp:
        work = Path(temp) / "work"
        repoexec.prepare(agent.root, work)
        if "predictions.npz" in repoexec.tree(work):
            repoexec.remove(work, "predictions.npz")
        resources = agent.resources().copy()
        resources["timeout"] = min(
            resources["timeout"],
            max(1, int(60 * agent.s["minutes"] - agent.s["elapsed"])),
        )
        receipt = repoexec.run(
            work,
            "python - <<'ARR_OUTLOOK'\n" + program + "\nARR_OUTLOOK",
            resources,
            readonly={"data": agent.base / "explore"},
            prediction_file=folder / f"reading{index}.npz",
        )
    if (
        repoexec.pause_for_engine(agent.s, receipt)
        or receipt["returncode"]
        or path not in receipt.get("executed_files", [])
    ):
        raise ValueError(
            "Could not evaluate the development module. " + receipt["output"][-400:]
        )
    raw = repojudge._arrays(
        folder / f"reading{index}.npz",
        measurements={"row", "reference", "candidate", "scores"},
    )
    return receipt, raw


def _summarize_scores(raw, metric, lower_is_better):
    result = estimate(raw, lower_is_better)
    result["scope"] = (
        "Investigator-provided scores. Group identity and training exclusions not independently verified. "
        + result["scope"]
    )
    result["exploratory_gain"] = result.pop("working_gain")
    if (
        metric.strip().lower().replace(" ", "_")
        not in {
            "accuracy",
            "mae",
            "mse",
            "log_loss",
            "nll",
            "error_rate",
            "top1_accuracy",
        }
        or len(np.unique(raw, axis=0)) == 1
    ):
        result["exploratory_gain"] = None
        result["scope"] += (
            " No aggregate projection. Verify distinct groups and pool primitive outcomes before computing nonlinear or unfamiliar metrics."
        )
    return result


def estimate_tool(agent):
    from . import repoexec

    @tool
    def estimate_gain(
        path: str, metric: str, reference: str, environment: str, lower_is_better: bool
    ):
        """Execute your development module. Preferred paired() returns dict(row=original fit positions,reference=untreated predictions,candidate=edited predictions) from grouped out-of-fold inference covering every row once. Accuracy and macro_f1 use [N,C] scores, AURC uses [N,2] predicted class and risk (lower is safer), mae/rmse use scalar predictions. The host recomputes on aligned fit labels. Alternatively return rows of [untreated_score,candidate_score] for distinct held environments to compare against zero. No training scores or invented labels. State the original reference and splitting procedure."""
        path = path.removeprefix("/work/")
        source = repoexec.read(agent.root, path)
        folder = agent.base / "outlook"
        folder.mkdir(exist_ok=True)
        entries = agent.s["inquiry_log"].setdefault("outlooks", [])
        receipt, raw = _run_pairs(agent, folder, path, len(entries) + 1)
        if set(raw) == {"scores"}:
            result = _summarize_scores(raw["scores"], metric, lower_is_better)
            kind = "provided"
        else:
            from .paired_metrics import measure

            result = measure(agent.base, raw, metric)
            if lower_is_better != result["lower_is_better"]:
                result["orientation_note"] = (
                    "The declared preference was reversed. The host used the metric definition."
                )
            lower_is_better = result["lower_is_better"]
            kind = "pooled"
        item = {
            "metric": metric,
            "reference": reference,
            "environment": environment,
            "path": path,
            "lower_is_better": lower_is_better,
            "estimate": result,
            "aggregation": kind,
            "hypothesis": agent.s.get("active_hypothesis"),
        }
        from ..local import save_json

        save_json(
            folder / f"reading{len(entries) + 1}.json",
            dict(receipt=receipt, source=source, **item),
        )
        entries.append(item)
        return item

    return estimate_gain


def direction_audit(log):
    """Each contrast stays on its own scale. Do not rank unrelated effects."""
    records = []
    for question in log.get("comparisons", []):
        result = question.get("result")
        if question.get("status") != "measured" or not result:
            continue
        match = result.get("numerical_match")
        rivals = [question.get("hypothesis"), question.get("rival")]
        transport = result.get("transfer", {})
        unstable = result.get("observed") in {
            "equivalent",
            "identical",
            "constant",
            "unstable",
        }
        same = transport.get("status") == "agreement_on_fit"
        kind = result.get("discrimination", {}).get("status")
        fingerprint = result.get("fingerprint")
        if result.get("scope") == "fit_implication":
            decision = "seek_target_link" if match else "change_contrast"
        elif fingerprint and fingerprint.get("numerical_lead") and not same:
            decision = "test_mechanism_not_gain"
            match = fingerprint["numerical_lead"]
        elif (
            not match
            or unstable
            or (transport and not same)
            or kind in ("coverage", "inactive", "fragile", "neither")
        ):
            decision = "change_contrast"
        elif not same or kind != "held_groups" or result.get("readout") == "custom":
            decision = "seek_target_link"
        else:
            decision = "try_on_new_groups"
        records.append(
            {
                "experiment": question.get("id"),
                "alternatives": rivals,
                "numerical_lead": None if decision == "change_contrast" else match,
                "next": decision,
                "readout": result.get("readout"),
                "context": transport.get("status", "one_only"),
            }
        )
    return records[-4:]


def natural_gap(test):
    if "batch_dependence" in test.get("proxy_audit", {}).get("risk", []):
        return {"next": "Check sample independence before interpreting changed ranks."}
    data = test.get("restriction")
    if not data:
        return None
    pair = data.get("observed")
    if pair and (pair["reversed"] or pair["ties_created"]):
        return {
            "finding": "A clean algebraic identity on constructed inputs need not survive natural rows.",
            "natural": pair,
            "constructed": data.get("restricted"),
            "next": "Derive what distribution the code actually assumes for the missing variables. Derive a distinct rival from the joint law. Keep the same observed features, fit convention and cost. Execute both on untouched natural development rows against the reference before choosing. Do not infer target accuracy from preservation alone.",
        }
    return None
