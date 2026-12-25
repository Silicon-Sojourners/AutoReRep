"""Rehearse hypothesis and intervention programs on fit groups. Never register a panel."""

import json
from itertools import combinations
from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory

import numpy as np

from . import hypothesis, repoaudit, repoexec, repojudge, site_test, taskmetrics

UNITS = {
    "measured": "User-defined signed reading. Check that all arms share units and controls are paired null differences.",
    "neg_mse": "Negative mean squared error, squared target units, at most zero.",
    "neg_mae": "Negative mean absolute error, target units, at most zero.",
    "neg_log_loss": "Log probability of the true class, nats, at most zero.",
    "accuracy": "Per-row top-1 correctness, averaged as a fraction in [0,1].",
    "psnr": "Mean per-image PSNR in dB on normalized images. Exact reconstruction capped at 120 dB.",
    "miou": "Per-example binary mean IoU at 0.5, a fraction in [0,1].",
}


CEILINGS = {"miou": 1, "accuracy": 1, "psnr": 120}


def check_scale(spec):
    """Validate units before executing any new program or learning its results."""
    mode = spec.get("scoring", "measured")
    if mode == "measured":
        return
    ceiling = CEILINGS.get(mode, 0)
    for arm in ("specialist_min", "baseline_min", "confirmation_min"):
        if spec[arm] >= ceiling:
            raise ValueError(
                f"{arm}={spec[arm]} cannot be strictly exceeded. {UNITS[mode]} "
                "Each arm floor is an absolute score. Only increment represents the specialist's gain "
                "over its rival. No execution or registration. Do not lower a previously rehearsed threshold."
            )


def latest_fit(state):
    """Keep the real host message available after a long engineering conversation."""
    if state["stage"] not in ("Experiment", "Intervention") or not state.get("routes"):
        return None
    method = "test_hypothesis" if state["stage"] == "Experiment" else "evaluate"
    for event in reversed(state["events"]):
        if event["tool"] != method or event["summary"].startswith("Retry"):
            continue
        if not event["summary"].startswith("Fit rehearsal"):
            break
        try:
            spec, result = map(json.loads, event["detail"].split("\n\n", 1))
        except (ValueError, KeyError):
            continue
        if (
            method == "test_hypothesis"
            and result.get("route") != state["routes"][-1]["id"]
        ):
            break
        if method == "evaluate" and event.get("node") != state["current"]:
            break
        return {
            "at": event.get("at"),
            "tool": method,
            "last_completed_rehearsal": spec,
            "scope": "Technical checks passed on an isolated copy at that time. No formal evidence. "
            "A predictions.npz in your working directory is unrelated to this host result. "
            "If the program has not changed and the design is sound, decide on registration "
            "using the same arguments with rehearsal=false. Do not repeat a successful fit run "
            "to seek a better result. Preserve adverse readings. Reroute for a design change.",
            "concerns": result.get("concerns", []),
            "means": {k: v["mean"] for k, v in result.get("readings", {}).items()},
            **{
                k: result[k]
                for k in (
                    "control_review",
                    "task_preview",
                    "scores",
                    "primary_gains",
                    "secondary_gains_vs_baseline",
                    "signal",
                )
                if k in result
            },
        }
    return None


def preserve_criteria(s, spec):
    """Apply the first successful fit rehearsal's declared scale to the same test."""
    for event in s.get("events", []):
        if event["tool"] != "test_hypothesis" or event["summary"].startswith("Retry"):
            continue
        try:
            raw, result = event["detail"].split("\n\n", 1)
            original = json.loads(raw)
            record = json.loads(result)
        except (ValueError, KeyError):
            continue
        if not isinstance(record, dict) or not record.get("scope", "").startswith(
            "Fit rehearsal only"
        ):
            continue
        same_claim = record.get("hypothesis", event.get("node")) == s.get(
            "active_hypothesis"
        )
        if not same_claim or spec["scoring"] != original.get("scoring", "measured"):
            continue
        if (
            spec["scoring"] == "measured"
            and record.get("route", s["routes"][-1]["id"]) != s["routes"][-1]["id"]
        ):
            continue
        floors = ("specialist_min", "baseline_min", "confirmation_min", "increment")
        strict = {k: float(original[k]) for k in (*floors, "control_tolerance")}
        strict["neutral_band"] = float(original.get("neutral_band", 0.0))
        if (
            any(spec[k] < strict[k] for k in floors)
            or spec["control_tolerance"] > strict["control_tolerance"]
            or spec.get("neutral_band", 0.0) > strict["neutral_band"]
        ):
            raise ValueError(
                "The same claim cannot use weaker limits after observing a fit rehearsal. "
                f"Retain these original limits or stricter ones: {strict}. No panel consumed. "
                "Recheck the estimator or test the adverse prediction as stated."
            )
        if original.get("site_test"):
            old = {k: v for k, v in original["site_test"].items() if k != "site"}
            if any(
                spec.get("site_test", {}).get(k) != v
                for k, v in site_test.SiteTest(**old).model_dump().items()
            ):
                raise ValueError(
                    "Keep the rehearsed scope, site and mediator bounds. Revise a changed hypothesis first."
                )


def _split(base, metric):
    data = repojudge._arrays(base / "explore" / "fit.npz")
    groups = np.load(base / "private" / "fit_groups.npy", allow_pickle=False)
    units, first, ix = np.unique(groups, return_index=True, return_inverse=True)
    if len(units) < 2:
        raise ValueError(
            "Need multiple fit groups to rehearse transfer. Use a fit-only instrument instead."
        )
    # A single deterministic split, never repeated until a favorable split is found.
    n = min(64, len(units) // 2, max(4, (len(units) + 3) // 4))
    rng = np.random.default_rng(repojudge.SEED)
    held = rng.permutation(units)[:n]
    if metric == "accuracy":
        labels = data["y"][first]
        classes = np.unique(labels)
        # Preserve classes when they are properties of whole groups. A subject
        # with many labels still belongs entirely to one side of the split.
        if len(classes) <= 256 and np.array_equal(labels[ix.ravel()], data["y"]):
            fraction = min(0.25, max(n, 2 * len(classes)) / len(units))
            strata = [rng.permutation(units[labels == y]) for y in classes]
            if all(len(part) >= 2 for part in strata):
                stratified = np.concatenate(
                    [part[: max(1, round(len(part) * fraction))] for part in strata]
                )
                if len(stratified) >= 3:
                    held = stratified
    query = np.isin(groups, held)
    if query.sum() < 3:
        raise ValueError(
            "Too few fit examples for a grouped rehearsal. Use a fit-only instrument instead."
        )
    data["role"] = np.where(query, "rehearsal", "fit")
    return data, np.flatnonzero(query), groups[query]


def summary(raw, groups, p):
    """Surface scale, pairing and separability without estimating a formal verdict."""
    grouped, names, margins = hypothesis.paired_table(raw, groups, p)
    n = len(margins)
    mode = p.get("scoring", "measured")
    concerns = []
    if n < 3:
        concerns.append(
            "Too few query groups to assess separability after aggregation."
        )
    elif reason := hypothesis.degeneracy(grouped):
        concerns.append(
            reason
            + " Check aggregation and measurement independence before drawing conclusions."
        )
    values = [grouped[k] for k in names[:3]]
    values.append(values[0] - values[2])
    values.extend(grouped["control"].reshape(n, -1).T)
    rows = {}
    for i, v in enumerate(values):
        name = names[i] if i < 4 else f"control_{i - 3}"
        row = rows[name] = {
            "mean": float(v.mean()),
            "group_range": [float(v.min()), float(v.max())],
            "mean_absolute": float(np.abs(v).mean()),
        }
        if i < 4:
            floor = p[name if i == 3 else name + "_min"]
            row.update(floor=floor, margin=float(margins[:, i].mean()))
            ceiling = CEILINGS.get(mode, 0)
            if i < 3 and mode != "measured" and floor >= ceiling:
                concerns.append(
                    f"{name} cannot strictly exceed this floor. Check the metric sign and units."
                )
            elif row["margin"] <= 0:
                concerns.append(
                    f"{name} has no positive mean margin on this fit split."
                )
            continue
        bound = p["control_tolerance"]
        if n >= 2:
            # A scale diagnostic, never used by the formal paired bootstrap.
            tail = 0.025 / (p.get("family", 1) * len(names))
            noise = float(np.std(v, ddof=1))
            half_width = NormalDist().inv_cdf(1 - tail) * noise / np.sqrt(n)
            row.update(group_sd=noise, normal_noise_scale_at_fit_n=float(half_width))
            if half_width >= bound:
                concerns.append(
                    f"{name} may be too noisy to distinguish zero within the band at this group count. "
                    "The normal approximation is a planning diagnostic only. Inspect variance and "
                    "nuisance matching. Do not broaden the band, select a lucky seed or suppress variation."
                )
        j = 4 + 2 * (i - 4)
        row.update(
            comparison=p["bundle"]["controls"][i - 4],
            tolerance=bound,
            upper_margin=float(margins[:, j].mean()),
            lower_margin=float(margins[:, j + 1].mean()),
        )
        if row["mean_absolute"] < 1e-5 * bound:
            concerns.append(
                f"{name} is negligible even before averaging. Check for rounding artifacts, "
                "algebraic identities (including the mean of a permutation) or a failed perturbation. "
                "An identity should be a software check, not a null comparison."
            )
        if abs(row["mean"]) >= bound:
            concerns.append(
                f"{name} exceeds or touches its band. Check matching, reference, column order and units."
            )
        elif row["mean_absolute"] > bound:
            concerns.append(
                f"{name} shows cancellation. Inspect opposite group effects before interpreting this null."
            )
    return {
        "units": UNITS[mode],
        "contrast": "Equal weight per group. Higher favors the claim. Increment = specialist minus baseline. "
        "Each signed control must be near zero. Both tolerance minus mean and tolerance plus mean must be positive.",
        "readings": rows,
        "concerns": concerns,
        "next": "Check the estimand and repair the design. Keep the cutoff. Never add jitter to defeat degeneracy. "
        "Retain genuine contrary findings. Formal scoring still requires a separate test_hypothesis call.",
    }


def performance(raw, y, groups, metric, sign):
    """Point estimates use the formal metrics. Do not bootstrap training data."""
    if metric == "miou" and y.ndim == 4:
        if any(raw[k].shape != y.shape for k in repojudge.ARMS):
            raise ValueError(
                "Single-channel segmentation predictions must match the ground-truth shape."
            )
        raw = {**raw, **{k: raw[k][:, 0] for k in repojudge.ARMS}}
        y = y[:, 0]
    guards = repoaudit.guards(metric, y)
    task = "regression" if "rmse" in guards else repoaudit._TASK[metric]
    if any(raw[k].shape != raw["candidate"].shape for k in repojudge.ARMS):
        raise ValueError("Prediction shapes must match across arms.")
    points = {k: taskmetrics.evaluate(task, raw[k], y) for k in repojudge.ARMS}
    comparisons = {
        arm: taskmetrics._gain(points, metric, arm) for arm in repojudge.ARMS[1:]
    }
    secondary = {key: taskmetrics._gain(points, key, "baseline") for key in guards}
    concerns = []
    if (metric == "accuracy" and len(np.unique(y)) < raw["candidate"].shape[1]) or (
        metric == "miou" and len(np.unique(y)) < 2
    ):
        concerns.append(
            "Some classes are missing in this rehearsal. Treat coverage as incomplete."
        )
    for a, b in combinations(repojudge.ARMS, 2):
        if np.allclose(raw[a], raw[b], rtol=1e-6, atol=1e-7):
            concerns.append(
                f"{a} and {b} agree within tolerance. Verify that both paths actually execute."
            )
    if any(v <= 0 for v in comparisons.values()):
        concerns.append("No point advantage over at least one comparator.")
    if any(v < -guards[k] for k, v in secondary.items()):
        concerns.append(
            "Secondary performance deteriorates relative to the original baseline."
        )
    delta = raw["candidate_signal"] - raw["control_signal"]
    spread = {k: float(np.std(raw[k])) for k in ("candidate_signal", "control_signal")}
    spread["paired_difference"] = float(np.std(delta))
    if min(spread.values()) == 0:
        concerns.append(
            "Constant signal or fixed offset. Check the same observable on both paths. A treatment label is not a mechanism measurement."
        )
    _, ids, count = np.unique(groups, return_inverse=True, return_counts=True)
    signed = np.bincount(ids.ravel(), weights=delta) / count
    if sign == "lower":
        signed *= -1
    if signed.mean() <= 0:
        concerns.append(
            "The average paired signal does not move in the predicted direction."
        )
    return {
        "metric": metric,
        "scores": points,
        "primary_gains": comparisons,
        "within_group_differences": repoaudit.breakdown(metric, raw, y, groups, ""),
        "secondary_gains_vs_baseline": secondary,
        "contrast": "Scores use the whole query. Positive gains favor candidate. Signal is the equally weighted group mean of candidate minus control, oriented as predicted.",
        "signal": {
            "predicted": sign,
            "per_example_sd": spread,
            "mean": float(signed.mean()),
            "group_range": [float(signed.min()), float(signed.max())],
        },
        "concerns": concerns,
        "next": "Verify equal budgets and the original baseline. Preserve contrary signals. A separate evaluate call is required for independent diagnosis.",
    }


def _pair(outputs, j):
    ndim = outputs["specialist"].ndim
    for key in ("control", "control_reference"):
        arm = outputs[key]
        yield arm[:, j] if arm.ndim == ndim + 1 else arm


def _reuse(outputs, arm):
    return next(
        (name for name in hypothesis.KEYS[:3] if np.array_equal(arm, outputs[name])),
        None,
    )


def shared_arms(outputs, k):
    """Look at actual predictions, without using labels or making a validity decision."""
    if "control_reference" not in outputs:
        return []
    notes = []
    for j in range(k):
        for side, arm in zip(
            ("control", "control_reference"), _pair(outputs, j), strict=True
        ):
            if name := _reuse(outputs, arm):
                notes.append(
                    f"{side}_{j + 1} reuses {name} predictions. Derive the difference under the "
                    "claimed mechanism. If the other arm removes only its informative term, "
                    "the contrast is a directional ablation. Test that separately and reroute "
                    "for a nuisance-matched pair. Reuse by itself is not a verdict."
                )
    return notes


def control_review(readings, outputs, p):
    """Advise the investigator about a paired null. No fit test grants or denies eligibility."""
    pairs = []
    bundle = p["bundle"]
    for j in range(len(bundle["controls"])):
        name = f"control_{j + 1}"
        row = readings[name]
        width, bound = row.get("normal_noise_scale_at_fit_n"), row["tolerance"]
        offset = abs(row["mean"])
        if row.get("mean_absolute", bound) < 1e-5 * bound:
            pattern = "negligible_variation"
        elif width is None:
            pattern = "too_few_groups"
        elif offset - width > bound:
            pattern = "offset_beyond_noise"
        elif offset + width >= bound:
            pattern = "imprecise"
        else:
            pattern = "within_band"
        pair = {
            "name": name,
            "fit_pattern": pattern,
            "difference": row["mean"],
            "tolerance": bound,
            "noise_scale": width,
        }
        if bundle.get("paired_nulls"):
            pair["mechanism"] = bundle["paired_nulls"][j]["mechanism"]
        reuse, relabeled = {}, False
        if "control_reference" in outputs:
            a, b = _pair(outputs, j)
            pair["mean_absolute_output_change"] = float(
                np.mean(np.abs(a.astype(float) - b))
            )
            if bound > 0 and "mean_absolute" in row:
                pair["absolute_score_to_band"] = row["mean_absolute"] / bound
            reuse = {
                side: role
                for side, arm in (("A", a), ("B", b))
                if (role := _reuse(outputs, arm))
            }
            if reuse:
                pair["matches"] = reuse
            if p["scoring"] in ("accuracy", "neg_log_loss"):
                # A pair of permutations can preserve every confidence yet move mass
                # between classes with very different conditional error distributions.
                relabeled = np.allclose(
                    np.sort(a, axis=1), np.sort(b, axis=1), rtol=1e-5, atol=1e-8
                )
                if relabeled:
                    pair["same_sorted_probabilities"] = True
        if "baseline" in reuse.values() and "specialist" in reuse.values():
            repair = "This pair repeats the specialist vs rival contrast. Keep that directional gain in increment. Isolate the nuisance in a separate matched pair."
        elif reuse and offset >= bound:
            repair = "Possible one-sided ablation. Trace the reused prediction. If one side removes predictive information, preserve this as a directional probe and match information on BOTH null arms."
        elif relabeled and pattern != "within_band":
            repair = "Each row preserves sorted class probabilities. Fixed relabelings can differ systematically in class difficulty. Match exposure to class semantics in both arms, or test this as a directional comparison."
        elif pattern == "offset_beyond_noise":
            repair = "The signed offset exceeds tolerance even allowing for fit noise. Check units and reference order. If both are correct, identify the unmatched nuisance or revise the hypothesis."
        else:
            repair = None
        if repair:
            pair["repair"] = repair
        elif pair.get("absolute_score_to_band", 1) < 0.01:
            # A diagnostic for actuator sensitivity, never an acceptance threshold.
            pair["fit_pattern"] = "negligible_variation"
            pair["inspection"] = (
                "Mean absolute score movement is below 1% of the equivalence band. "
                "Trace each transform before and after downstream clipping. For matched "
                "exposure, bracket the target on fit, check monotonicity and verify the "
                "achieved exposure separately in each arm. Demonstrate a positive sensitivity "
                "case on fit. A near-zero mean alone cannot establish a useful control."
            )
        pairs.append(pair)

    if any("repair" in pair for pair in pairs):
        decision = "reroute"
        action = "Preserve the observed gain and adverse readings. Correct implementation errors in place. For changed controls use revisit(mode='reroute'), derive symmetry under the claim and rehearse the new route."
    elif any(
        pair["fit_pattern"] != "within_band" or "matches" in pair for pair in pairs
    ):
        decision = "inspect"
        action = next(
            (pair["inspection"] for pair in pairs if "inspection" in pair),
            "Check shared arms, group variance and nuisance pairing. Imprecision alone cannot establish a design defect. Keep thresholds and seeds fixed.",
        )
    else:
        decision = "proceed"
        action = "Check that the nuisance can move the contrast and confirmation fails differently. A quiet fit pair cannot establish validity."
    return {"decision": decision, "action": action, "pairs": pairs}


def task_preview(outputs, y, metric):
    """Score the same blinded fit predictions in task units, separately from the P estimand."""
    guards = repoaudit.guards(metric, y)
    task = "regression" if "rmse" in guards else repoaudit._TASK[metric]
    scores = {}
    for role in ("specialist", "baseline"):
        pred = outputs[role]
        if metric == "miou" and y.ndim == 4 and y.shape[1] == 1:
            pred, truth = pred[:, 0], y[:, 0]
        else:
            truth = y
        scores[role] = taskmetrics.evaluate(task, pred, truth)
    trial = {"candidate": scores["specialist"], "baseline": scores["baseline"]}
    gains = {
        key: taskmetrics._gain(trial, key, "baseline") for key in (metric, *guards)
    }
    return {
        "scope": "Fit query only. Positive gains favor specialist over the scientific rival, which need not be the original checkpoint.",
        "metric": metric,
        "scores": scores,
        "gains": gains,
        "guard_declines": [key for key in guards if gains[key] < -guards[key]],
    }


def _run(agent, p, *, intervention):
    """Use the formal NPZ interface and preserve the current workspace."""
    data, query, groups = _split(agent.base, agent.s["project"]["metric"])
    with TemporaryDirectory(dir=agent.base) as directory:
        base = Path(directory)
        tree = base / "tree"
        repoexec.prepare(agent.root, tree)
        (tree / "predictions.npz").unlink(missing_ok=True)

        def trial(ids, stage):
            if not intervention:
                return hypothesis.run(base, tree, p, data, ids, stage)
            telemetry = []
            raw = repojudge._execute(
                tree,
                p["command"],
                p["resources"],
                data,
                ids,
                telemetry,
                stage,
                p.get("site_test"),
            )
            return raw, raw, telemetry[0]

        first = trial(query, "fit rehearsal")
        order = np.arange(len(query))[::-1]
        if len(query) >= 4:
            order = order[:-1]
        second = trial(query[order], "fit permutation")
        hypothesis.check_pairing(first, second, order, "fit")
        telemetry = [first[2], second[2]]
        del second
        result = (
            performance(
                first[0],
                data["y"][query],
                groups,
                agent.s["project"]["metric"],
                p["sign"],
            )
            if intervention
            else summary(first[0], groups, p)
        )
        if not intervention:
            review = control_review(result["readings"], first[1], p)
            result = {"control_review": review, **result}
            if "control_reference" in first[1]:
                try:
                    result["task_preview"] = task_preview(
                        first[1], data["y"][query], agent.s["project"]["metric"]
                    )
                except ValueError as exc:
                    result["concerns"].append(
                        f"Task score unavailable on the P scale: {exc}"
                    )
                else:
                    for key in result["task_preview"]["guard_declines"]:
                        result["concerns"].append(
                            f"{key} deteriorates against the scientific rival on fit. "
                            "Trace the affected examples before choosing an intervention."
                        )
            result["concerns"].extend(
                shared_arms(first[1], len(p["bundle"]["controls"]))
            )
        result.update(
            scope="Fit rehearsal only. One deterministic group split. No cross-validation, confidence interval or independent evidence.",
            train_rows=len(data["X"]) - len(query),
            query_rows=len(query),
            query_groups=len(np.unique(groups)),
            pairing="Reordering"
            + (" and deleting one row" if len(query) >= 4 else "")
            + " preserved outputs.",
            telemetry=telemetry,
        )
        if p.get("site_test"):
            trace = first[0][site_test.TRACE]
            result["site_preview"] = {
                "max_step": float(trace[:, [2, 6]].max()),
                "mean_readout_change": [
                    float((trace[:, j + 1] - trace[:, j]).mean()) for j in (0, 4)
                ],
                "bypass": telemetry[0]["bypass"],
                "scope_groups": {
                    name: len(np.unique(groups[mask]))
                    for name, mask in site_test.strata(trace, groups)
                },
            }
        return result


def rehearse(agent, protocol):
    bundle = agent.s["routes"][-1]
    hypothesis.validate(protocol, bundle)
    p = dict(
        protocol,
        bundle=bundle,
        resources=agent.resources(),
        family=agent.s.get("hypothesis_panels", 1),
    )
    result = _run(agent, p, intervention=False)
    result.update(route=bundle.get("id"), hypothesis=agent.s.get("active_hypothesis"))
    return result


def rehearse_intervention(agent, proposal):
    p = dict(proposal, resources=agent.resources())
    return _run(agent, p, intervention=True)
