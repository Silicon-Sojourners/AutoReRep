"""Read-only views of training diagnostics for notebook handoffs and presentation."""

import ast
import re

import numpy as np

from ..local import read_json
from . import repoexec


def expected(stat, key):
    if key == "worst_class":
        return min(stat["class_delta"])
    if key == "worst_fold":
        return min(stat["fold_delta"])
    return stat[key]


def frontier(trials, forecasts=None):
    """Nondominated choices, without an implicit trade-off or a second model veto."""

    def axes(row):
        a = row["stats"]
        axes = [a["delta"], a["stress_low"], min(a["fold_delta"]), -a["loss_delta"]]
        if training := row.get("full_training"):
            # Exposure may reward lookup. Protect existing successes, never reward
            # in-sample gains as a substitute for an excluded-group comparison.
            axes.append(-max(r["harmed"] for r in training["rows"]))
        if contrast := row.get("support_contrast"):
            axes.append(min(r["delta"] for r in contrast["rows"]))
        estimate = (forecasts or {}).get(row["id"], {})
        if risk := estimate.get("generalization"):
            axes.extend(
                [estimate["point"], min(risk["outward_delta"], risk["inward_delta"])]
            )
        return np.array(axes)

    scores = [axes(r) for r in trials]
    return [
        r["id"]
        for r, v in zip(trials, scores, strict=True)
        if not any((w >= v).all() and (w > v).any() for w in scores)
    ]


def needs_contrast(q):
    rows = q["trials"]
    if len(rows) != 1:
        return False
    a = rows[0]["stats"]
    return (
        "operator" in rows[0]
        or not rows[0]["supported"]
        or a["low"] <= 0
        or a["stress_low"] <= 0
        or a["loss_delta"] > 0
        or min(a["fold_delta"]) < 0
    )


def entrypoints(q):
    return (
        {"fit_operator", "displacement"}
        if q.get("operator_mode")
        else {"fit", "predict"}
    )


def drafts(agent):
    """Recover the researcher's own overwritten programs from this experiment frame."""
    rows = agent.s["benchmark"]["inquiry"]["trials"]
    if agent.s["stage"] != "Experiment" or not rows:
        return {}
    measured = {
        ast.dump(
            ast.parse(
                repoexec.read(agent.base / "fit_inquiry" / r["id"], "candidate.py")
            )
        )
        for r in rows
    }
    versions = {}
    for i, turn in enumerate(agent.active["turns"], 1):
        for j, (call, result) in enumerate(
            zip(turn.get("calls", []), turn.get("results", [])), 1
        ):
            if call["name"] != "write_file" or not result.startswith("Wrote "):
                continue
            args = call["args"]
            if args["path"].removeprefix("/work/") != "candidate.py":
                continue
            try:
                tree = ast.parse(args["text"])
            except SyntaxError:
                continue
            if not entrypoints(agent.s["benchmark"]["inquiry"]) <= {
                n.name for n in tree.body if isinstance(n, ast.FunctionDef)
            }:
                continue
            syntax = ast.dump(tree)
            if syntax not in measured:
                versions[syntax] = (f"W{i}.{j}", args["text"])
    return dict(list(versions.values())[-3:])


def replicated(agent):
    """Only count a new observed response as the required contrasting measurement."""
    rows = agent.s["benchmark"]["inquiry"]["trials"]
    if len(rows) < 2 or not needs_contrast({"trials": rows[:1]}):
        return False
    root = agent.base / "fit_inquiry"
    with np.load(root / rows[0]["id"] / "paired.npz", allow_pickle=False) as f:
        reference = f["candidate"]
    for other in rows[1:]:
        with np.load(root / other["id"] / "paired.npz", allow_pickle=False) as f:
            if not np.array_equal(reference, f["candidate"]):
                return False
    return True


def measurement_audit(folder):
    """Compare the measured program to its narrative without treating comments as code."""
    code = ast.parse(repoexec.read(folder, "candidate.py"))
    with np.load(folder / "paired.npz", allow_pickle=False) as pairs:
        base = pairs["baseline"]
        winner = pairs["candidate"].argmax(1)
    moved = winner != base.argmax(1)
    baseline = base[moved]
    value = baseline[np.arange(len(baseline)), winner[moved], None]
    ranks = 1 + (baseline > value).sum(axis=1)
    with np.load(folder / "operator.npz", allow_pickle=False) as probes:
        h, step = probes["geometry"].T
    active = (step > 0) & (h > 0)
    return {
        "trial": folder.name,
        "nonzero_displacements": int((step > 0).sum()),
        "median_relative_shift_if_active": float(np.median(step[active] / h[active]))
        if active.any()
        else None,
        "switches": int(moved.sum()),
        "baseline_rank_of_new_winner": {
            str(int(i)): int(n)
            for i, n in zip(*np.unique(ranks, return_counts=True), strict=True)
        },
        "switches_beyond_runner_up": int((ranks > 2).sum()),
        "rank_ties": int(((baseline == value).sum(axis=1) > 1).sum()),
        "source_comparisons": [
            ast.unparse(node)[:240]
            for node in ast.walk(code)
            if isinstance(node, ast.Compare)
        ][:12],
        "scope": "Ranks count strictly larger original probabilities plus one. Check the registered decision rule against actual outcomes and the measured program, not the draft or comments. A new winner need not be the intended target. Source comparisons are syntax excerpts, not a trace of branches taken.",
    }


def workspace_sizes(profile, memory_mb):
    """Memory of common dense observation shapes, before any temporary copies."""
    n, width = profile.get("n"), profile.get("width")
    if not n or not width:
        return {}
    return {
        "host_limit_MiB": memory_mb,
        "shape": [n, width],
        "float64_MiB": {
            "N,D": round(8 * n * width / 2**20, 2),
            "N,N": round(8 * n * n / 2**20, 2),
            "N,N,D": round(8 * n * n * width / 2**20, 2),
        },
        "scope": "Per tensor. Include intermediate copies, resident weights and data. Use bounded blocks for large broadcasts without changing the calculation.",
    }


def selection_handoff(agent):
    """An interface check travels with the measured program and activation site."""
    q = agent.s["benchmark"]["inquiry"]
    key = q["selection"]["id"]
    base = agent.base
    code = repoexec.read(base / "fit_inquiry" / key, "candidate.py")
    folder = base / "F1"
    same = (agent.root / "candidate.py").is_file() and code == repoexec.read(
        agent.root, "candidate.py"
    )
    checked = (
        same
        and (folder / "checked.py").is_file()
        and (folder / "check.json").is_file()
        and code == repoexec.read(folder, "checked.py")
        and read_json(folder / "check.json").get("site") == q["profile"]["site"]
    )
    return {"selected": key, "matches_selection": same, "interface_checked": checked}


def operator_status(agent):
    """Anchor the next derivation to the actual hook and last executed program."""
    q = agent.s["benchmark"]["inquiry"]
    layer = q.get("profile", {})
    if not layer:
        return {}
    root = agent.base / "fit_inquiry"
    shape = layer.get("activation_shape")
    status = {"site": layer["site"], "required_displacement": ["batch", *(shape or [])]}
    if q.get("executable_math") and (design := agent.s["benchmark"].get("design")):
        status["source_slots"] = [
            {"transfers_and_card_steps_index": i, "key": card}
            for i, card in enumerate(design["cards"])
        ]
    reference = root / "reference"
    if (
        q.get("local_extrapolation")
        and (reference / "receipts.json").is_file()
        and (reference / "paired.npz").is_file()
    ):
        receipts = read_json(reference / "receipts.json")
        if len(receipts) == q.get("folds") and receipts:
            status["original_order_check"] = {
                "folds_passed": len(receipts),
                "training_rows": sum(r["withheld"] for r in receipts),
                "execution": receipts[0].get("training_shape", "original batches"),
                "scope": "The unmodified checkpoint passed training-only permutation and deletion checks. Only diagnose_operator measures the edited predictor on these same folds.",
            }
    if q.get("trials") and q["trials"][-1].get("operator"):
        latest = root / q["trials"][-1]["id"]
        if (latest / "operator.npz").is_file():
            status["last_measured_program"] = measurement_audit(latest)
            if q.get("executable_math"):
                from .derivation import gate_contrasts

                if masks := gate_contrasts(latest):
                    status["conditional_gate_comparisons"] = masks
                    status["scope_of_masks"] = (
                        "Compare literal cutoffs with ORIGINAL confidence or top-two probability gap "
                        "on the same fit rows. Only relevant if that was your intended gate. A discrepancy "
                        "can reveal inconsistent units, readout, normalization or activation conditions. "
                        "Trace the predictor's actual computation before interpreting a mechanism."
                    )
            previous = q["trials"][:-1]
            if previous and (root / previous[-1]["id"] / "operator.npz").is_file():
                status["prior_measured_program"] = measurement_audit(
                    root / previous[-1]["id"]
                )
    if "classes" in layer:
        status["classes"] = len(layer["classes"])
        status["fit_probability_shape"] = ["support_rows", len(layer["classes"])]
        status["fit_label_shape"] = ["support_rows"]
        if problem := last_shape_problem(agent.s["events"], shape, status["classes"]):
            status["last_output_mismatch"] = problem
    if shape and len(shape) == 1:
        with np.load(
            root / f"layer{layer['layer_id']}.npz", allow_pickle=False
        ) as data:
            length = np.linalg.norm(data["vectors"].astype(float), axis=1)
        status["raw_norm_min_median_max"] = [
            float(length.min()),
            float(np.median(length)),
            float(length.max()),
        ]
    if q.get("selection") and q.get("executable_math"):
        status["handoff"] = selection_handoff(agent)
    if "candidate.py" in agent.s.get("files", []):
        try:
            code = repoexec.read(agent.root, "candidate.py")
            syntax = ast.dump(ast.parse(code))
            status["same_source_at_site"] = [
                row["id"]
                for row in q["trials"]
                if row["site"] == layer["site"]
                and ast.dump(ast.parse(repoexec.read(root / row["id"], "candidate.py")))
                == syntax
            ]
            status["current_code"] = code[:4000]
            if q.get("executable_math"):
                from .derivation import dependencies, record
                from .equation_checks import findings

                try:
                    registered = record(code, site=layer["site"], cards=[])
                    status["current_symbols"] = {
                        v["id"]: v["scope"] + "." + v["symbol"]
                        for v in registered["steps"]
                    }
                    status["syntactic_dependencies"] = dependencies(registered)
                    if problems := findings(registered):
                        status["draft_findings"] = problems
                    status["binding"] = (
                        "Use these current E numbers for card_steps. An outside_return term has no explicit path to the displacement. Limit-only sources use 'limit'. Omit draft for this file."
                    )
                except ValueError as exc:
                    status["definition_error"] = str(exc)
        except (SyntaxError, ValueError, OSError):
            status["code_error"] = "Read and repair candidate.py."
    for event in reversed(agent.s["events"][-4:]):
        if event["tool"] not in ("shell", "diagnose_operator"):
            continue
        dimensions = re.search(
            r"shapes cannot be multiplied \((\d+)x(\d+) and (\d+)x(\d+)\)",
            event["detail"],
        )
        if dimensions:
            m, k, j, n = map(int, dimensions.groups())
            status["last_failed_contraction"] = {
                "left": [m, k],
                "right": [j, n],
                "inner_dimensions_disagree": [k, j],
                "requirement": "Trace every factor. [m,k] @ [k,n] gives [m,n]. Reconstruct in the original activation space before adding the displacement. Do not silently reshape axes.",
            }
        break
    for event in reversed(agent.s["events"]):
        if event["tool"] == "diagnose_operator":
            if event["summary"].startswith("Retry"):
                status["unresolved_host_error"] = event["detail"].split("\n\n", 1)[-1][
                    -650:
                ]
                if "original_order_check" in status and status[
                    "unresolved_host_error"
                ].startswith("baseline failed train-only reorder/delete check"):
                    status["previous_baseline_error"] = status.pop(
                        "unresolved_host_error"
                    )
            break
    return status


def last_shape_problem(events, shape, classes):
    """Surface a measured mismatch even if a later submission only failed to bind."""
    if not shape:
        return None
    for e in reversed(events):
        if e["tool"] in ("fit_diagnostic", "inspect_representation"):
            break
        if (
            e["tool"] != "diagnose_operator"
            or "Execution of candidate failed" not in e["detail"]
        ):
            continue
        match = re.search(
            r"displacement must return a floating tensor with h shape \[([\d, ]+)\] [\w.]+\. Received \[([\d, ]+)\]",
            e["detail"],
        )
        if not match:
            break
        required, received = (
            [int(x) for x in group.split(",")] for group in match.groups()
        )
        if required[1:] != list(shape) or required == received:
            break
        class_width = received == [required[0], classes]
        return {
            "last_executed_output": received,
            "required_by_layer": required,
            "matches_class_shape": class_width,
            "check": (
                "The last displacement had the shape of p (class probabilities). A mean or normalization of p keeps the class axis. "
                if class_width
                else ""
            )
            + "Trace the fitted state and the actual return expression. The increment is added to h; derive a map into its coordinates or revise the operator. Padding, repeating or just reshaping axes cannot supply that map. A newer draft is unverified.",
        }
    return None


def exploration_cost(events):
    """Shell actions are exposure opportunities, not measurements or independent trials."""
    total = recent = 0
    for event in events:
        if event["tool"] == "fit_diagnostic":
            recent = 0
        elif event["tool"] == "shell":
            total += 1
            recent += 1
    return {
        "all_shell_calls": total,
        "shell_since_last_measurement": recent,
        "scope": "Counts include failed commands and file reads. The trial correction covers only registered programs, not unrecorded adaptive search in the shell.",
    }


def notebook_choice(agent):
    """At a notebook handoff, surface an unmeasured program before repeating probes."""
    s = agent.s
    stage = s.get("stage")
    if stage not in ("Grounding", "Experiment", "Exploration", "Method Router"):
        return None
    q = s["benchmark"].get("inquiry")
    measure = (
        "diagnose_operator" if (q or {}).get("operator_mode") else "diagnose_candidate"
    )
    frame = (s.get("frames") or [{}])[-1]
    if not q or q.get("selection"):
        return None
    if q.get("direction_validation"):
        # Present a decision point after a sequence of exploratory jobs. Keep
        # the notebook action available for a new, decision-changing question.
        recent = frame["turns"][-6:]
        actions = [c["name"] for t in recent for c in t.get("calls", [])]
        if (
            actions.count("shell") >= 4
            and set(actions)
            <= {
                "shell",
                "read_file",
                "write_file",
                "list_files",
                "edit_file",
                "search_code",
            }
            and q.get("profile")
        ):
            return {
                "exploration": exploration_cost(s.get("events", [])),
                "decision": "Use the current observations for the available stage action or record the unresolved question with plan to resume free exploration. Repeated probes on the same examples do not add independent evidence.",
            }
    if not frame.get("noted_until"):
        return None
    # Follow the workbench's existing notebook boundary. One plan action always
    # allows more development, even when the draft has not been measured yet.
    last = frame["turns"][-14:]
    if last and any(
        "tool is unavailable" in str(r) for r in last[-1].get("results", [])
    ):
        return None
    if stage == "Exploration" and q.get("executable_math") and q["trials"]:
        # A notebook conclusion is not a registered comparison. A reopened
        # project keeps its evidence and may revisit the last design directly.
        last_note = next(
            (
                c.get("args", {})
                for turn in reversed(last)
                for c in reversed(turn.get("calls", []))
                if c["name"] == "plan"
            ),
            {},
        )
        # A failed or skipped plan call must not close the notebook.
        if last_note.get("status") in (
            "completed",
            "limited",
        ) and any(
            n["id"] == last_note.get("node") and n["status"] == last_note["status"]
            for n in s["route"]
        ):
            return {
                "latest_diagnostic": q["trials"][-1]["id"],
                "contrast_required": needs_contrast(q) or replicated(agent),
                "decision": "Notebook entry closed. Select a measured challenger with select_candidate if available, even when retaining the baseline for deployment. Otherwise hypothesize from the observations or return_to_design to compare another operator under the same hypothesis.",
                "notebook_closed": True,
            }
    if stage == "Grounding":
        profile = q.get("profile")
        if (
            not q.get("operator_mode")
            or not profile
            or any(
                c["name"] in ("plan", "ground")
                for turn in last[-5:]
                for c in turn.get("calls", [])
            )
        ):
            return None
        return {
            "observation": profile["command_id"],
            "site": profile["site"],
            "decision": "The host measured the full checkpoint. Use the actual profile and cite its command_id to ground the observed puzzle now. Design and test your operator in Experiment.",
            "alternative": "If an essential observation is missing, use plan to continue free probing and identify it.",
        }
    if stage == "Experiment" and q.get("operator_mode") and len(last) >= 5:
        # A full notebook of simulations can leave an unchanged, already
        # measured file in /work. Bring the actual trade-off back at handoff.
        if q.get("local_extrapolation") and q["trials"] and len(last) == 14:
            calls = [c["name"] for t in last for c in t.get("calls", [])]
            if "shell" in calls and set(calls) <= {
                "shell",
                "list_files",
                "search_code",
                "read_file",
            }:
                latest = q["trials"][-1]
                risk = (
                    q.get("forecasts", {})
                    .get(latest["id"], {})
                    .get("generalization", {})
                )
                return {
                    "exploration": exploration_cost(s.get("events", [])),
                    "last_measurement": latest["id"],
                    "revision": latest.get("revision"),
                    "stability": {
                        k: risk[k]
                        for k in (
                            "fixes",
                            "stable_fixes",
                            "harms",
                            "stable_harms",
                            "unstable_n",
                        )
                        if k in risk
                    },
                    "choice": "A notebook of exploratory probes has not yielded another registered measurement. Implement a distinct test with define_operator or edit the source, measure the candidate, or choose a measured one if eligible. To continue unrestricted experiments, use plan and state what unresolved observation would change the decision.",
                }
        actions = [c for t in last[-5:] for c in t.get("calls", [])]
        if actions and all(
            c["name"] in ("shell", "read_file", "list_files", "search_code")
            for c in actions
        ):
            error = operator_status(agent).get("unresolved_host_error")
            if error:
                return {
                    "repair": error,
                    "choice": "Review the actual candidate.py against the host measurement. Use write_file to repair the actual operator or diagnose_operator if already repaired. Use plan for further exploration.",
                }
    if (
        stage == "Experiment"
        and q["trials"]
        and q["trials"][-1].get("interpretation")
        and replicated(agent)
        and not any(
            c["name"] == "plan" for turn in last[-3:] for c in turn.get("calls", [])
        )
        and drafts(agent)
    ):
        return {
            "choice": f"All trials produced identical probabilities. Choose an unmeasured draft with {measure}(draft=...) or call plan for further exploration."
        }
    if any(
        c["name"]
        in {
            "plan",
            "hypothesize",
            "plan_comparison",
            "diagnose_candidate",
            "diagnose_operator",
            "interpret_diagnostic",
            "select_candidate",
        }
        for t in last
        for c in t.get("calls", [])
    ):
        return None
    if stage != "Experiment":
        if q.get("operator_mode"):
            return {
                "decision": "hypothesize"
                if stage == "Exploration"
                else "plan_comparison",
                "alternative": "Continue with plan if a premise still needs testing.",
            }
        if not q["trials"] or not q["trials"][-1].get("interpretation"):
            return None
        return {
            "source": q["trials"][-1]["id"],
            "question": q["trials"][-1]["revision"],
            "decision": "hypothesize" if stage == "Exploration" else "plan_comparison",
            "alternative": "Call plan for more sandbox work on an unresolved issue.",
        }
    if "candidate.py" not in s.get("files", []):
        return None
    try:
        code = repoexec.read(agent.root, "candidate.py")
        tree = ast.parse(code)
        if not entrypoints(q) <= {
            n.name for n in tree.body if isinstance(n, ast.FunctionDef)
        }:
            return None
        if any(
            ast.dump(tree)
            == ast.dump(
                ast.parse(
                    repoexec.read(
                        agent.base / "fit_inquiry" / trial["id"], "candidate.py"
                    )
                )
            )
            for trial in q["trials"]
        ):
            return None
    except (SyntaxError, ValueError, OSError):
        return None
    return {
        "file": "candidate.py",
        "draft": code[:6000],
        "choice": f"This implementation is not measured on host folds. Register its prediction with {measure}, or call plan to continue unrestricted development and name the open question. No deadline or criterion changes.",
    }


def challenges(op):
    """Keep contrary findings visible for every alternative, including the winner."""
    effect = op["effect"]
    failed = [k for k, value in op["checks"].items() if not value]
    notes = [f"Prediction missed: {key}" for key in failed]
    for key, overlap in effect.get("comparisons", {}).items():
        if overlap.get("changed_decisions") == 0:
            notes.append(
                f"Same winning classes as {key}. Same source bytes: {overlap['same_code']}. "
                f"Rows with different probabilities: {overlap['changed_probabilities']}. "
                "Matching decisions alone do not establish equivalent mechanisms."
            )
    if band := op.get("prediction", {}).get("shift_band"):
        shift = effect["displacement_ratio"]
        if shift is None:
            notes.append("No finite relative shift. The stated scale is unverified.")
        elif not band[0] <= shift <= band[1]:
            notes.append(
                f"Measured median relative shift {shift:.6g} is outside {band}. "
                "Check norms, broadcasting, gates and implementation before using "
                "this trial to refute the intended operator."
            )
    for name in ("reverse", "null"):
        if effect[name]["delta"] >= effect["actual"]["delta"]:
            notes.append(f"{name} matched or exceeded the proposed direction.")
    if not effect["actual"]["changed"]:
        notes.append("No observed class changes.")
    elif effect["matched_changes"] < effect["observed"]["changed"]:
        notes.append("The local approximation missed some actual changes.")
    if effect["predicted"]["changed"] > effect["matched_changes"]:
        notes.append("Some extrapolated changes did not reach the predicted winner.")
    if effect["predicted"]["delta"] is not None and (
        effect["predicted"]["delta"] * effect["observed"]["delta"] < 0
    ):
        notes.append("The extrapolation and measured net gain have opposite signs.")
    return notes + effect["warnings"]


def reconcile(record, effect):
    """Compare predeclared claims to measured counts, independently of Top-1."""
    actual, null = effect["actual"], effect["null"]
    prediction = record["prediction"]
    specificity = (
        (actual["improved"] - actual["harmed"]) - (null["improved"] - null["harmed"])
    ) / effect["n"]
    return {
        **record,
        "effect": effect,
        "specificity": specificity,
        "checks": {
            "fixes": actual["improved"] >= prediction["min_fixes"],
            "harms": actual["harmed"] <= prediction["max_harms"],
            "specificity": specificity >= prediction["min_specificity"],
        },
    }


def geometry_contrasts(profile):
    """Calculate signed comparisons rather than leaving the model to infer their meaning."""
    nearest = profile.get("neighbor_accuracy")
    reference = profile.get("permutation_mean")
    result = {}
    if nearest is not None and reference is not None:
        result["label_agreement"] = {
            "observed": nearest,
            "permutation_mean": reference,
            "excess": nearest - reference,
            "relative_to_permutation": "above"
            if nearest > reference
            else "below"
            if nearest < reference
            else "equal",
            "upper_tail_p": profile.get("permutation_p"),
        }
    if (sep := profile.get("neighbor_separation")) is not None:
        result["distance_gap"] = {
            "mean": sep,
            "quantity": "Mean signed normalized gap, not a proportion. Gap magnitude and sign need not track the frequency of same-class neighbors.",
        }
    n = profile["n"]
    if "accuracy" in profile:
        right = round(profile["accuracy"] * n)
        result.update(correct=right, errors=n - right)
    return result


def brief(b):
    q = b.get("inquiry")
    if not q:
        return b
    selected = q.get("selection")
    rows = q["trials"]
    compact = []
    for t in rows:
        a = t["stats"]
        compact.append(
            {k: t[k] for k in ("full_training", "support_contrast") if k in t}
            | {
                k: t.get(k)
                for k in (
                    "id",
                    "title",
                    "hypothesis",
                    "metric",
                    "observed",
                    "supported",
                    "revision",
                )
            }
            | {
                k: a.get(k)
                for k in (
                    "n",
                    "baseline",
                    "candidate",
                    "improved",
                    "harmed",
                    "class_delta",
                    "break_even_tv",
                    "impact",
                    "delta",
                    "low",
                    "high",
                    "loss_delta",
                    "stress_low",
                    "stress_high",
                    "fold_delta",
                    "warnings",
                )
            }
            | {"correct": round(a["candidate"] * a["n"]) if a.get("n") else None}
        )
        if "seed_evidence" in t:
            compact[-1]["seed_evidence"] = t["seed_evidence"]
            if "decision_transfer" in t:
                compact[-1]["decision_transfer"] = t["decision_transfer"]
            if "direction_check" in t:
                compact[-1]["direction_check"] = {
                    k: v for k, v in t["direction_check"].items() if k != "rows"
                }
            if "error_path" in t:
                compact[-1]["error_path"] = t["error_path"]
        if op := t.get("operator"):
            compact[-1]["operator"] = {
                "site": op["site"],
                "equation": op["equation"],
                "unit_links": op["unit_links"],
                "prediction": op["prediction"],
                "checks": op["checks"],
                "specificity": op["specificity"],
                "response": op["effect"],
            }
            if "formal" in t:
                from .fit_diagnostics import error_profile

                compact[-1]["error_sensitivity"] = error_profile(
                    a["n"], round(a["n"] * a["baseline"]), a["improved"], a["harmed"]
                ) | {
                    "scope": "Training only. At hypothetical original error share e, gain = e*repair_rate - (1-e)*damage_rate if both rates transfer. A small denominator or absent errors makes this unreliable. Do not assume any target prevalence."
                }
                compact[-1]["actual_conditions"] = t["formal"]["conditions"]
                compact[-1]["consistency"] = t["consistency"]
                compact[-1]["forecast"] = q["forecasts"][t["id"]]
                if t is not rows[-1]:
                    # Retain concrete control outcomes and the signed estimate.
                    compact[-1]["operator"]["response"] = {
                        k: op["effect"][k]
                        for k in (
                            "actual",
                            "reverse",
                            "null",
                            "cosine",
                            "relative_error",
                            "displacement_ratio",
                        )
                    }
    state = {
        k: v
        for k, v in q.items()
        if k
        not in (
            "profiles",
            "trials",
            "retrieval_history",
            "forecasts",
            "training_probes",
        )
    }
    if q.get("full_training"):
        if probes := q.get("training_probes"):
            state["training_probes"] = [
                dict(
                    id=p["id"],
                    site=p["site"],
                    mean=p["full_training"]["mean"],
                    mismatch=p["full_training"]["mismatch"],
                    title=p["title"],
                )
                for p in probes
            ]
        state["interpretation_scope"] = (
            "full_training is the primary model diagnosis. Unprefixed history metrics, "
            "operator checks and forecasts use exclusion controls. Never use the in-sample "
            "gain, or the difference between regimes, as predicted generalization."
        )
    state.update(history=compact, contrast_required=needs_contrast(q))
    if q.get("development_seeds"):
        from .seed_panel import compare_trials

        state["seed_comparison"] = compare_trials(rows)
    if rows and q.get("local_extrapolation") and q.get("forecasts"):
        from .transfer_risk import comparison

        state["compare_before_deciding"] = comparison(q["forecasts"], rows[-1]["id"])
    if q.get("operator_mode") and (profile := q.get("profile")):
        state["computed_contrasts"] = geometry_contrasts(profile)
        state["counterevidence"] = {
            r["id"]: challenges(r["operator"]) for r in rows if r.get("operator")
        }
    if rows and not rows[-1].get("interpretation"):
        state["read_now"] = rows[-1]
    if selected:
        state["next"] = (
            "Run check_candidate on the restored selection, then freeze_candidate."
        )
    return {**b, "inquiry": state}
