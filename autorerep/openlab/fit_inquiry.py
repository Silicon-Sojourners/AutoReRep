"""Training-only diagnostics for frozen classifiers. No access to target or validation arrays."""

import ast
from shutil import copytree
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from langchain.tools import tool

from ..local import read_json, save_json, timestamp
from . import math_review, repoexec

from .fit_measurement import (
    _backbone_site as _backbone_site,
    _crossfit as _crossfit,
    _CAPTURE as _CAPTURE,
    _fit as _fit,
    _reference as _reference,
    initialize as initialize,
    fold_plan as fold_plan,
    neighborhood as neighborhood,
    profile_site as profile_site,
    exploratory_profile as exploratory_profile,
    development_observation as development_observation,
)
from .fit_context import (
    expected as expected,
    frontier as frontier,
    needs_contrast as needs_contrast,
    entrypoints as entrypoints,
    drafts as drafts,
    replicated as replicated,
    measurement_audit as measurement_audit,
    workspace_sizes as workspace_sizes,
    selection_handoff as selection_handoff,
    operator_status as operator_status,
    last_shape_problem as last_shape_problem,
    exploration_cost as exploration_cost,
    notebook_choice as notebook_choice,
    challenges as challenges,
    reconcile as reconcile,
    geometry_contrasts as geometry_contrasts,
    brief as brief,
)


def _trial(agent, spec, *, training_only=False):
    b = agent.s["benchmark"]
    q = b["inquiry"]
    if not q.get("profile"):
        profile_site(agent, "auto")
    root = agent.base / "fit_inquiry"
    trials = q["trials"]
    version = spec.get("draft")
    if version and any(t["id"] == version for t in q.get("training_probes", [])):
        snapshot = read_json(root / version / "prediction.json")
        if snapshot["site"] != q["profile"]["site"]:
            raise ValueError(
                "Return to the original training probe's activation site first."
            )
        code = repoexec.read(root / version, "candidate.py")
    elif version:
        options = drafts(agent)
        if version not in options:
            raise ValueError(
                f"Choose a current draft ID from {list(options)} or omit draft for candidate.py."
            )
        code = options[version]
    else:
        code = repoexec.read(agent.root, "candidate.py")
    try:
        syntax = ast.dump(ast.parse(code))
    except SyntaxError as exc:
        raise ValueError(f"Repair candidate.py line {exc.lineno}: {exc.msg}") from exc
    for r in trials:
        if (
            r.get("site") == q["profile"]["site"]
            and ast.dump(ast.parse(repoexec.read(root / r["id"], "candidate.py")))
            == syntax
        ):
            raise ValueError(
                f"This program was already measured as {r['id']}. Read its result and make a substantive revision, or select it."
            )
    previews = q.get("training_probes", [])
    if training_only and not q.get("full_training"):
        raise ValueError(
            "This archived protocol does not include full-training probes."
        )
    key = f"T{len(previews) + 1}" if training_only else f"D{len(trials) + 1}"
    layer = q["profile"]
    design = b["design"]
    if q.get("executable_math"):
        from . import derivation

        origin, novel = spec.pop("symbols", ([], []))
        spec["formal"] = derivation.record(
            code,
            site=layer["site"],
            cards=design["cards"],
            origin=origin,
            novel=novel,
            prior=trials[-1].get("formal") if trials else None,
        )
    registration = {
        **spec,
        "id": key,
        "parent": trials[-1]["id"] if trials else "",
        "hypothesis": design["hypothesis"],
        "cards": design["cards"],
        "design": design,
        "site": layer["site"],
        "layer_id": layer["layer_id"],
        "registered_at": timestamp(),
    }
    if q.get("math_review"):
        from .math_invariants import review

        declaration = registration["operator"]["prediction"]
        findings = review(code, claim=declaration["law"])
        if findings["errors"]:
            raise ValueError(
                f"Derivation contradiction before GPU execution: {findings['errors']}. Correct the equation or applicability claim."
            )
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "trial"
        folder.mkdir()
        repoexec.write(folder, "candidate.py", code)
        prior = None
        if q.get("full_training"):
            for entry in reversed(previews):
                source = root / entry["id"]
                if (
                    entry["site"] != layer["site"]
                    or repoexec.read(source, "candidate.py") != code
                ):
                    continue
                if (
                    q.get("direction_validation")
                    and repoexec.read(source, "math_witness.py")
                    != registration["operator"]["prediction"]["witness"]
                ):
                    continue
                prior = entry
                break
            if prior and training_only:
                return {**prior, "cached": True}
            if prior:
                registration["training_probe"] = prior["id"]
        save_json(folder / "prediction.json", registration)
        if q.get("direction_validation"):
            repoexec.write(
                folder,
                "math_witness.py",
                registration["operator"]["prediction"]["witness"],
            )
        if q.get("full_training"):
            from . import full_training

            train_seeds = q.get("development_seeds") or [agent.s["seed"]]
            if prior:
                source = root / prior["id"]
                report = full_training.validate(source, train_seeds)
                if report != prior["full_training"]:
                    raise ValueError(
                        "Training probe no longer matches its measurements."
                    )
                copytree(source / "full_train", folder / "full_train")
            else:
                report = full_training.measure(agent, folder, train_seeds)
            if training_only:
                preview = {
                    "id": key,
                    "site": layer["site"],
                    "title": registration["title"],
                    "hypothesis": registration["hypothesis"],
                    "full_training": report,
                    "next": "Exploratory full-training observation only. Revise the mechanism or "
                    "run diagnose_operator without training_only to obtain group controls. "
                    "A T record cannot be selected or submitted for testing.",
                }
                save_json(folder / "result.json", preview)
                repoexec.rename(folder, root / key)
                q.setdefault("training_probes", []).append(preview)
                agent.event(
                    "training_probe",
                    f"{key} · {preview['title']}",
                    str(report),
                    "Host",
                    key,
                )
                return preview
            registration["full_training"] = report
        stats = _crossfit(agent, folder, code)
        if seeds := q.get("development_seeds"):
            from .seed_panel import diagnosis, training_record

            for seed in seeds[1:]:
                other = folder / f"seed-{seed}"
                other.mkdir()
                _crossfit(agent, other, code, replica=seed)
            registration["seed_evidence"] = training_record(folder, seeds)
            if q.get("full_training"):
                from . import support_contrast

                registration["support_contrast"] = support_contrast.measure(
                    agent, folder, seeds
                )
            registration["error_path"] = diagnosis(
                folder, seeds, registration["operator"]["prediction"]
            )
        if "operator" in registration:
            registration["operator"] = reconcile(
                registration["operator"], stats.pop("effect")
            )
        observed = expected(stats, spec["metric"])
        direction = spec["direction"]
        met = observed is not None and (
            observed > spec["threshold"]
            if direction == "increase"
            else observed < spec["threshold"]
        )
        row = dict(
            registration,
            observed=observed,
            supported=bool(met),
            stats=stats,
            measured_at=timestamp(),
        )
        if q.get("executable_math"):
            from .equation_checks import evidence

            observed_program = {**measurement_audit(folder), "trial": key}
            row["consistency"] = {
                "observed": observed_program,
                "rules": derivation.claims(
                    observed_program, row["operator"]["prediction"]
                ),
                "implementation": evidence(
                    row["formal"],
                    row["operator"]["prediction"]["constraints"],
                    folder,
                    next(
                        (
                            r
                            for r in trials
                            if r["id"] == row.get("retest_of", row["parent"])
                        ),
                        None,
                    ),
                ),
            }
            bids = derivation.estimates(
                root, [r["id"] for r in trials] + [key], pending=folder
            )
            row["forecast"] = bids[key]
        if q.get("direction_validation"):
            from . import direction_validation as directions

            row["direction_check"] = directions.diagnose(folder, seeds)
            if q.get("decision_transfer"):
                from .decision_transfer import attribution

                row["decision_transfer"] = attribution(folder, seeds)
            panel = directions.estimates(root, trials + [row], seeds, pending=folder)
            row["panel_forecast"] = panel[key]
        save_json(folder / "result.json", row)
        if q.get("math_review"):
            staged = math_review.prepare_review(root, q, row, folder)
        repoexec.rename(folder, root / key)
    if q.get("executable_math"):
        q["forecasts"] = bids
    if q.get("direction_validation"):
        q["panel_forecasts"] = panel
    q.pop("selection", None)
    trials.append(row)
    if agent.s.get("hub"):
        from .decision_hub import benchmark

        benchmark(agent.s, row)
    if q.get("math_review"):
        q["math_review"].update(staged)
    q["frontier"] = frontier(trials, q.get("forecasts"))
    if q.get("local_extrapolation") and getattr(agent, "kb", None) is not None:
        from .inspiration import suggestions

        q["suggestions"] = suggestions(agent.kb, agent.s)
        q.setdefault("retrieval_history", []).append(q["suggestions"])
    if "operator" in row:
        q["counterevidence"] = {r["id"]: challenges(r["operator"]) for r in trials}
    agent.event("fit_diagnostic", f"{key} · {row['title']}", str(stats), "Host", key)
    return {
        **({"full_training": row["full_training"]} if "full_training" in row else {}),
        **row,
        **(
            {
                "local_review": q["math_review"]["checks"][-1],
                "leads": q["math_review"]["leads"],
            }
            if q.get("math_review")
            else {}
        ),
        **(
            {"measurement_audit": measurement_audit(root / key)}
            if "operator" in row
            else {}
        ),
        "executed_source": code[:6000],
        **(
            {"conditional_gate_comparisons": derivation.gate_contrasts(root / key)}
            if q.get("executable_math")
            else {}
        ),
        "needs_contrast": needs_contrast(q) or replicated(agent),
        "frontier": q["frontier"],
        "scope": q["scope"],
        "next": (
            "Explain errors and protected rows on the complete training model first. "
            "Compare gains after withholding fitting groups. Distinguish model and operator sensitivity. "
            if q.get("full_training")
            else ""
        )
        + "Check the executed operator against the prediction, then interpret_diagnostic. Report mismatches as implementation issues. Do not infer mechanism support from the observed sign.",
    }


def decision(agent, trial_id, reason, tradeoff):
    b = agent.s["benchmark"]
    q = b["inquiry"]
    rows = q["trials"]
    chosen = next((r for r in rows if r["id"] == trial_id), None)
    if not chosen or not reason.strip() or not tradeoff.strip():
        raise ValueError(
            "Choose a measured trial by ID and justify the primary metric and trade-off."
        )
    if not rows[-1].get("interpretation") or needs_contrast(q):
        raise ValueError(
            "First interpret the evidence and test one revised design against the original on the same training folds."
        )
    root = agent.base / "fit_inquiry"
    # A wrapper can change (e.g. remove an import) without producing a
    # counterdesign. Keep the record but don't spend the only test comparing
    # two identical outputs in lieu of a previously required contrast.
    if replicated(agent):
        raise ValueError(
            "All measured programs returned exactly the same probability for every row and class. "
            "Treat them as a single control. Read the executed source, check that it actually "
            "applies the proposed operator, then implement and measure one distinct predictor. "
            "A loss or a tie is acceptable. Retain the original for deployment if warranted, "
            "and compare a real challenger in the single test. Current measurement: "
            + repoexec.read(root / trial_id, "candidate.py")[:1800]
        )
    if q.get("math_review"):
        math_review.verify(root, q, trial_id)
    src = repoexec.read(root / trial_id, "candidate.py")
    if chosen.get("formal"):
        from .derivation import verify

        verify(root, chosen)
        if q.get("full_training"):
            from . import support_contrast

            support_contrast.verify(
                root / trial_id, chosen, q.get("development_seeds") or [agent.s["seed"]]
            )
            if chosen["full_training"]["mismatch"]:
                raise ValueError(
                    "Full training displacement disagrees with the registered equation. "
                    "Repair and retest the implementation or measure a new derivation."
                )
        if q.get("direction_validation"):
            from .direction_validation import validate

            validate(root, chosen, q["development_seeds"])
            check = chosen["direction_check"]
            if check["mismatch"]:
                raise ValueError(
                    f"{check['mismatch']} actual displacements disagree with the signed equation. "
                    "Repair the implementation and remeasure with retest_of, or propose a new derivation and measure it. "
                    "A losing program consistent with its definition is a valid challenger."
                )
    repoexec.write(agent.root, "candidate.py", src)
    b["design"] = chosen["design"]
    agent.s["current"] = agent.s["active_hypothesis"] = chosen["hypothesis"]
    q["profile"] = next(p for p in q["profiles"] if p["layer_id"] == chosen["layer_id"])
    q["selection"] = {
        "id": trial_id,
        "reason": reason,
        "tradeoff": tradeoff,
        "alternatives": [r["id"] for r in rows if r != chosen],
    }
    if chosen.get("formal"):
        if q.get("local_extrapolation"):
            from .transfer_risk import comparison

            q["selection"]["forecast_comparison"] = comparison(q["forecasts"], trial_id)
        q["selection"]["measured"] = {
            **{
                k: chosen[k]
                for k in ("full_training", "support_contrast")
                if k in chosen
            },
            "program": chosen["formal"]["program"],
            "conditions": chosen["formal"]["conditions"],
            "rules": chosen["consistency"]["rules"],
            "behavior": chosen["consistency"]["observed"],
            **(
                {"implementation": chosen["consistency"]["implementation"]}
                if "implementation" in chosen["consistency"]
                else {}
            ),
            "forecast": q["forecasts"][trial_id],
            "objections": challenges(chosen["operator"]),
        }
    save_json(root / "selection.json", q["selection"])
    if agent.s.get("hub"):
        from .decision_hub import follow

        follow(
            agent.s,
            "freeze",
            reason,
            chosen["hypothesis"],
            parent=trial_id,
            selected=trial_id,
        )
    return {
        "selected": trial_id,
        "title": chosen["title"],
        "authoritative": q["selection"].get("measured"),
        "next": "Selected program restored in candidate.py. Run check_candidate, then freeze_candidate.",
    }


def validate_choice(agent, code):
    q = agent.s["benchmark"].get("inquiry")
    if q is not None:
        key = q.get("selection", {}).get("id")
        if (
            not key
            or repoexec.read(agent.base / "fit_inquiry" / key, "candidate.py") != code
        ):
            raise ValueError(
                "Use restore_selection to recover the selected program, or reopen_design to measure edits."
                if key and q.get("executable_math")
                else "Select a measured program with select_candidate before freezing. Edited code requires a new test."
            )
        root = agent.base / "fit_inquiry"
        row = next(r for r in q["trials"] if r["id"] == key)
        if q.get("math_review"):
            math_review.verify(root, q, key)
        if row.get("operator"):
            _backbone_site(agent.s, row["operator"]["site"])
        logged = read_json(root / key / "result.json") | read_json(
            root / key / "reading.json"
        )
        if (
            row != logged
            or read_json(root / "selection.json") != q["selection"]
            or agent.s["benchmark"]["design"] != row["design"]
            or (
                row.get("operator")
                and (
                    not q.get("operator_mode")
                    or q["profile"]["site"] != row["operator"]["site"]
                    or q["profile"]["layer_id"] != row["layer_id"]
                )
            )
        ):
            raise ValueError(
                "Selection differs from the measured design or diagnostic record."
            )


def research_tools(agent):
    from . import cycle

    s = agent.s
    q = s["benchmark"]["inquiry"]
    trials = q["trials"]

    @tool
    def inspect_representation(site: str = "auto"):
        """Measure the untouched predictor's training activation, spectrum, class geometry, cross-group neighbor permutation null and conditional mistakes. Use auto for the last embedding, or an exact named_modules() path. A successful call counts as a measured command for ground. Never reads validation/test."""
        return profile_site(agent, site)

    @tool
    def diagnose_candidate(
        title: str,
        diagnosis: str,
        prediction: str,
        rival: str,
        metric: Literal[
            "delta",
            "stress_low",
            "worst_class",
            "worst_fold",
            "loss_delta",
            "neighborhood_gap",
        ],
        direction: Literal["increase", "decrease"],
        threshold: float,
        draft: str = "",
    ):
        """Register a directional design prediction and execute current candidate.py on host-managed training folds. Each fit sees its training complement only. increase means > threshold, decrease means < threshold. Units are fractions, candidate minus original. loss_delta is log loss, lower is better. neighborhood_gap is a retrospective contrast using the full training profile and its labels: gain where nearest cross-group neighbor has same class minus gain elsewhere. This stratum is not available in deployment. Give a falsifiable design problem and a competing explanation before seeing measurements."""
        if trials and not trials[-1].get("interpretation"):
            raise ValueError("Interpret the previous diagnostic first.")
        if not all(
            t.strip() for t in [title, diagnosis, prediction, rival]
        ) or not np.isfinite(threshold):
            raise ValueError(
                "Specify a concrete prediction, finite threshold and rival explanation."
            )
        return _trial(
            agent,
            {
                **({"draft": draft} if draft else {}),
                "title": title,
                "diagnosis": diagnosis,
                "prediction": prediction,
                "rival": rival,
                "metric": metric,
                "direction": direction,
                "threshold": threshold,
            },
        )

    @tool
    def check_equations(name: str, examples: dict | None = None):
        """Test candidate.py on tiny synthetic inputs. Derive expected deltas independently, include boundary and negative controls. Supply a name and examples with keys support (N×D), probabilities (N×K), labels (N integers), query (M×D), expected_delta (M×D), optional buffers (dictionary of numeric arrays). Execute fit_operator then displacement for each query. Expected deltas stay outside the sandbox. Revise your code on discrepancies, then call with just the same name to replay the unchanged examples. No accuracy claims or full-data trials."""
        from .equation_checks import numeric_examples

        return numeric_examples(agent, name, examples)

    @tool
    def define_operator(fit: list[str], state: str, query: list[str], delta: str):
        """Compile mathematical definitions into candidate.py, then call diagnose_operator. Supply ordered Python tensor equations, one fresh 'name = expression' per string. Fit starts with h,p,y,buffers; state is a Python expression packing fitted tensors. Query starts with just state and h (one row); delta is the Python expression for the additive displacement. torch, F (torch.nn.functional) and np are available. No test access. You may instead use write_file for complex Python, which is parsed into the same formal record."""
        from .derivation import dependencies, program, record
        from .equation_checks import findings

        code = program(fit, state, query, delta, unpack=True)
        parsed = record(code, site=(q.get("profile") or {}).get("site"), cards=[])
        repoexec.write(agent.root, "candidate.py", code)
        if "candidate.py" not in s["files"]:
            s["files"].append("candidate.py")
        return {
            "file": "candidate.py",
            "equations": parsed["steps"],
            "syntactic_dependencies": dependencies(parsed),
            "draft_findings": findings(parsed),
            **(
                {"static_review": math_review.review(code)}
                if q.get("math_review")
                else {}
            ),
            "next": "Inspect any flagged identities before measuring with diagnose_operator. Cite the exact equation IDs in card_steps and innovations.",
        }

    @tool
    def diagnose_operator(
        title: str,
        equation: str,
        assumptions: str,
        transfers: list[str],
        expectation: str,
        rival: str,
        min_fixes: int,
        max_harms: int,
        min_specificity: float,
        draft: str = "",
        shift_band: list[float] | None = None,
        card_steps: list[str] | dict[str, str] | None = None,
        innovations: list[str] | None = None,
        max_switch_rank: int | None = None,
        active_band: list[int] | None = None,
        activity_rule: str | None = None,
        active_scale: list[float] | None = None,
        retest_of: str = "",
        witness: list[str] | None = None,
        witness_fit: list[str] | None = None,
        training_only: bool = False,
        law: dict | None = None,
        answers_lead: str = "",
    ):
        """Register and test candidate.py at the current inspected site. Include the equation in $...$, derivation, scale and a counterexample in assumptions. Provide one transfer per design.cards key in order, explaining its concrete role or limit. Predict how the edit will affect the complete training model, including protected cases. For the separate group-withheld check provide min_fixes and max_harms as counts over all cross-fitted rows and min_specificity as Top-1 advantage over equal-norm channel scrambling in fraction units. Host measures full training first when enabled. Read signed controls separately for each regime. Supply draft only to measure an earlier W ID. When rederiving a pending signed effect provide answers_lead (e.g. L1) before measurement. Each registered response should target its dose and site. A trial at the wrong magnitude cannot discharge a lead even if it points the right way."""
        design = s["benchmark"]["design"]
        cards = design["cards"]
        from .equation_checks import constraints

        declared = constraints(activity_rule, active_scale)
        reference = {}
        if (
            q.get("math_review")
            and not retest_of
            and not law
            and any(t["id"] == draft for t in q.get("training_probes", []))
        ):
            saved = read_json(agent.base / "fit_inquiry" / draft / "prediction.json")[
                "operator"
            ]["prediction"]
            law, witness_fit = saved["law"], saved["reference_fit"]
        if q.get("math_review") and not retest_of:
            from .operator_proof import compile_reference

            reference = dict(
                law=law,
                reference_fit=witness_fit,
                reference_query=witness,
                witness=compile_reference(law, witness_fit, witness),
            )
        elif q.get("direction_validation") and not retest_of:
            from .direction_validation import witness_source

            if (
                not witness
                and not witness_fit
                and any(t["id"] == draft for t in q.get("training_probes", []))
            ):
                reference = {
                    "witness": repoexec.read(
                        agent.base / "fit_inquiry" / draft, "math_witness.py"
                    )
                }
            else:
                reference = {"witness": witness_source(witness, witness_fit or ())}
        if shift_band is not None and not (
            len(shift_band) == 2
            and np.isfinite(shift_band).all()
            and 0 <= shift_band[0] <= shift_band[1]
        ):
            raise ValueError(
                "shift_band requires two ordered, finite, nonnegative ratios."
            )
        layer = q.get("profile") or profile_site(agent, "auto")
        _backbone_site(agent.s, layer["site"])
        if not q.get("operator_mode") or layer["site"] == "output probabilities":
            raise ValueError(
                "Inspect a hidden module with one activation per example first."
            )
        if max_switch_rank is not None and not 1 <= max_switch_rank <= len(
            layer["classes"]
        ):
            raise ValueError(
                "max_switch_rank is the original rank bound of the new winning class."
            )
        if active_band is not None and not (
            len(active_band) == 2
            and 0 <= active_band[0] <= active_band[1] <= layer["n"]
        ):
            raise ValueError(
                "active_band=[minimum, maximum] counts nonzero displacements across all fit rows."
            )
        if not all(
            v.strip()
            for v in (title, equation, assumptions, expectation, rival, *transfers)
        ):
            raise ValueError(
                "Supply the derivation, its limits and a falsifiable expectation."
            )
        if len(transfers) != len(cards):
            raise ValueError(
                f"Supply one transfer explanation in order for each of {cards}."
            )
        if q.get("executable_math") and cards and not card_steps:
            raise ValueError(
                f"Missing card_steps for {cards}. Use the current equation IDs "
                "or exact scope.name in order. Use 'limit' for a source that "
                "only informed constraints. No computation has run."
            )
        if isinstance(card_steps, dict):
            if set(card_steps) != set(cards):
                raise ValueError(
                    f"Map precisely these keys to one equation ID each: {cards}. No computation has run."
                )
            card_steps = [card_steps[k] for k in cards]
        if q.get("executable_math") and card_steps and len(card_steps) != len(cards):
            raise ValueError(
                f"Expected {len(cards)} card_steps, received {len(card_steps)}. Supply one defining equation per design card. "
                f"Keys in order: {cards}. Submitted references: {card_steps}. If a derivation spans multiple steps, "
                "bind the step implementing the unit and explain dependencies in transfers. Put proposed contributions in innovations. "
                "No computation has run."
            )
        if not (
            0 <= min_fixes <= layer["n"]
            and 0 <= max_harms <= layer["n"]
            and -1 <= min_specificity <= 1
        ):
            raise ValueError("Use counts on training rows and fractional specificity.")
        if retest_of:
            prior = next((r for r in trials if r["id"] == retest_of), None)
            if not prior or prior["site"] != layer["site"] or "formal" not in prior:
                raise ValueError(
                    "Retest a measured operator at the same intervention site."
                )
            frozen = prior["operator"]["prediction"]
            if q.get("direction_validation"):
                if witness or witness_fit or law:
                    raise ValueError(
                        "For retest_of omit witness and witness_fit. The original equation is replayed exactly."
                    )
                reference = {
                    k: frozen[k]
                    for k in ("law", "witness", "reference_fit", "reference_query")
                    if k in frozen
                }
            # Reuse the numerical contract. A different assumption is a new design.
            for k, v in {
                "active_scale": active_scale,
                "activity_rule": activity_rule,
            }.items():
                if v is not None and declared[k] != frozen.get("constraints", {}).get(
                    k
                ):
                    raise ValueError(
                        "Keep the original assertion or omit retest_of for a new design."
                    )
            for k, v in {
                "shift_band": shift_band,
                "active_band": active_band,
                "max_switch_rank": max_switch_rank,
            }.items():
                if v is not None and v != frozen.get(k):
                    raise ValueError(
                        "Keep the original assertion or omit retest_of for a new design."
                    )
            declared = frozen.get("constraints", {})
            shift_band, active_band, max_switch_rank = (
                frozen.get(k) for k in ("shift_band", "active_band", "max_switch_rank")
            )
        return _trial(
            agent,
            {
                **({"draft": draft} if draft and draft != "candidate.py" else {}),
                **({"retest_of": retest_of} if retest_of else {}),
                **math_review.bind_lead(q, answers_lead, layer["site"]),
                "title": title,
                "diagnosis": assumptions,
                **(
                    {"symbols": (card_steps or [], innovations or [])}
                    if q.get("executable_math")
                    else {}
                ),
                "prediction": expectation,
                "rival": rival,
                "metric": "delta",
                "direction": "increase",
                "threshold": 0.0,
                "operator": {
                    "equation": equation,
                    "assumptions": assumptions,
                    "site": layer["site"],
                    "unit_links": dict(zip(cards, transfers, strict=True)),
                    "expectation": expectation,
                    "prediction": {
                        "min_fixes": min_fixes,
                        "max_harms": max_harms,
                        "min_specificity": min_specificity,
                        **reference,
                        **(
                            {"constraints": declared}
                            if q.get("executable_math")
                            else {}
                        ),
                        **(
                            {"max_switch_rank": max_switch_rank}
                            if max_switch_rank is not None
                            else {}
                        ),
                        **(
                            {"active_band": active_band}
                            if active_band is not None
                            else {}
                        ),
                        **({"shift_band": shift_band} if shift_band else {}),
                    },
                },
            },
            training_only=training_only,
        )

    @tool
    def test_signed_revision(
        source: str,
        dose: float,
        reason: str,
        expectation: str,
        rival: str,
        min_fixes: int,
        max_harms: int,
        min_specificity: float,
    ):
        """Remeasure a signed revision of a matched T or passed D at the original site. Give your chosen signed dose (e.g. -1 for reversal or +1 to promote T unchanged), rationale, rival and group-withheld predictions. Reuses your source and independently adjusts its mathematical sign and step, preserving support, conditions and references. Runs formal D checks; does not select or approve."""
        from .signed_trial import arguments

        program, spec = arguments(
            agent,
            source,
            dose,
            reason,
            expectation,
            rival,
            min_fixes,
            max_harms,
            min_specificity,
        )
        current = agent.root / "candidate.py"
        if current.is_file() and repoexec.read(agent.root, "candidate.py") != program:
            saved = agent.base / "fit_inquiry" / "unmeasured"
            saved.mkdir(exist_ok=True)
            repoexec.write(
                saved,
                f"draft{len(list(saved.glob('draft*.py'))) + 1}.py",
                repoexec.read(agent.root, "candidate.py"),
            )
        repoexec.write(agent.root, "candidate.py", program)
        return diagnose_operator.invoke(spec)

    @tool
    def repair_operator(attempt: str, changes: dict | None = None):
        """Inspect a failed R registration with just its ID. Pass changes to replace ONLY specified diagnose_operator fields and rerun with current candidate.py. Replace whole lists and the whole law if changing them. To retry unchanged arguments after a code fix send changes={"draft":""}. A failed R entry is never a measured D or T."""
        args = math_review.failed_arguments(agent, q, attempt, changes)
        if not changes:
            if any(
                e["tool"] == "repair_operator" and e["summary"] == "Repair operator"
                for e in s.get("events", [])[-2:]
            ):
                return {
                    "next": "Already inspected. Include changes={...} to execute a repair or call diagnose_operator with a fresh law. Repeated reads do not run experiments."
                }
            return args
        args = {
            k: v for k, v in args.items() if k in diagnose_operator.args or k in changes
        }
        unknown = set(args) - set(diagnose_operator.args)
        if unknown:
            raise ValueError(f"Unknown diagnose_operator fields: {sorted(unknown)}")
        return diagnose_operator.invoke(args)

    @tool
    def interpret_diagnostic(
        interpretation: str, revision: str, rethink_hypothesis: bool = False
    ):
        """Read the latest measured diagnostic before proceeding. Explain its numerical result and a rival explanation. Record how the finding changes design or selection. Set rethink_hypothesis=true to return to competing hypotheses and retrieve other methods; false to revise code or select here."""
        if (
            not trials
            or trials[-1].get("interpretation")
            or not interpretation.strip()
            or not revision.strip()
        ):
            raise ValueError(
                "Supply an interpretation and revision for the latest uninterpreted trial."
            )
        latest = trials[-1]
        implementation = latest.get("consistency", {}).get("implementation", {})
        latest.update(interpretation=interpretation, revision=revision)
        save_json(
            agent.base / "fit_inquiry" / latest["id"] / "reading.json",
            {"interpretation": interpretation, "revision": revision},
        )
        if rethink_hypothesis:
            if s.get("hub") and s["hub"]["decisions"]:
                from .decision_hub import follow

                follow(s, "revise", revision)
                s["hub"]["revising"] = s["hub"]["decisions"][-1]["id"]
            s["revisiting"] = latest["id"]
            return cycle.switch(s, "Exploration")
        evidence = {
            k: latest[k] for k in ("full_training", "support_contrast") if k in latest
        }
        if latest.get("seed_evidence"):
            from .seed_panel import compare_trials

            evidence["seed_comparison"] = compare_trials(trials)
            current = evidence["seed_comparison"][-1]
            if audit := latest.get("direction_check"):
                evidence["direction"] = audit
                evidence["replication_forecasts"] = q["panel_forecasts"]
                if audit["mismatch"] or latest.get("full_training", {}).get("mismatch"):
                    evidence["repair"] = (
                        "Check the first failing rows for an opposite sign, different gate or step scale. "
                        f"Remeasure the corrected implementation with retest_of='{latest['id']}' to reuse the same witness. "
                        "Changing the mathematical target is a new proposal, not a repair."
                    )
            if current.get("scale_misses") or current.get("row_misses"):
                evidence["discrepancy"] = (
                    f"Separate the implementation error from the proposed mechanism. To retest, "
                    f"edit the program and use diagnose_operator with retest_of='{latest['id']}' "
                    "at the same site. The host will replay the original assertions on every development seed."
                )
            if current["untouched_decisions"]:
                evidence["no_accuracy_change"] = (
                    "No training-fold correction or damage on any seed. Check whether any displacement "
                    "was applied and whether it brings common errors closer to the correct class. "
                    "A null effect cannot confirm the intervention. You may explore a different mechanism."
                )
        review_action = math_review.next_action(q)
        if review_action:
            evidence["math_review"] = dict(
                **review_action, last=q["math_review"]["checks"][-1]
            )
        return {
            **evidence,
            "next": "Test a revision under the same training and exclusion conditions. Resolve any pending empirical lead at its original site."
            if needs_contrast(q)
            or replicated(agent)
            or not review_action.get("ready", True)
            else "Compare the alternatives, select a measured candidate or revise again.",
            "frontier": q["frontier"],
            **(
                {"implementation": implementation}
                if implementation.get("advice")
                else {}
            ),
        }

    @tool
    def select_candidate(trial_id: str, reason: str, tradeoff: str):
        """Select a measured D ID. Explain the Top-1 trade-off with class-mix sensitivity, losses and uncertainty. Compare the transfer forecasts, harms, stability and rival controls when available. Explain any disagreement with their ranking. The host restores that exact code for check_candidate. No prescribed score or veto. Keep adverse findings."""
        chosen = decision(agent, trial_id, reason, tradeoff)
        if s["stage"] != "Experiment":
            s.pop("revisiting", None)
            cycle.switch(s, "Experiment")
        return chosen

    @tool
    def return_to_design(reason: str):
        """After reconsideration, return to the last measured hypothesis and its exact sources and site. State why a new measurement under that hypothesis is useful. Use hypothesize to change the hypothesis or sources."""
        prior = trials[-1]
        if prior["design"] != s["benchmark"]["design"] or not reason.strip():
            raise ValueError("Keep the recorded design and explain the next contrast.")
        q["profile"] = next(
            p for p in q["profiles"] if p["layer_id"] == prior["layer_id"]
        )
        q.setdefault("reconsiderations", []).append(
            {"trial": prior["id"], "hypothesis": prior["hypothesis"], "reason": reason}
        )
        s.pop("revisiting", None)
        (s.get("hub") or {}).pop("revising", None)
        s["current"] = s["active_hypothesis"] = prior["hypothesis"]
        return cycle.switch(s, "Experiment")

    if (
        s["stage"] == "Exploration"
        and q.get("executable_math")
        and trials
        and trials[-1].get("interpretation")
        and s.get("revisiting") == trials[-1]["id"]
    ):
        choices = [inspect_representation, return_to_design]
        if (
            not needs_contrast(q)
            and not replicated(agent)
            and math_review.next_action(q).get("ready", True)
        ):
            choices.append(select_candidate)
        return choices
    if s["stage"] != "Experiment":
        return [inspect_representation] if s["stage"] != "Evidence Hub" else []
    if q.get("selection") and q.get("operator_mode"):
        if not q.get("executable_math"):
            return []

        @tool
        def restore_selection():
            """Restore the previously selected source exactly. Preserve any divergent draft. No new measurement or selection."""
            key = q["selection"]["id"]
            base = agent.base / "fit_inquiry"
            code = repoexec.read(base / key, "candidate.py")
            validate_choice(agent, code)
            if (agent.root / "candidate.py").is_file():
                working = repoexec.read(agent.root, "candidate.py")
                if working != code:
                    files = base / "unmeasured"
                    files.mkdir(exist_ok=True)
                    repoexec.write(
                        files,
                        f"draft{len(list(files.glob('draft*.py'))) + 1}.py",
                        working,
                    )
            repoexec.write(agent.root, "candidate.py", code)
            return operator_status(agent)["handoff"]

        @tool
        def reopen_design(reason: str):
            """Before freezing, return to the sandbox to measure a new alternative. Explain the unresolved issue. Keeps all prior measurements and the current draft."""
            if not reason.strip() or s["benchmark"]["status"] != "exploring":
                raise ValueError("Explain the unresolved issue before registration.")
            q.setdefault("reopened", []).append(
                {"selection": q.pop("selection"), "reason": reason}
            )
            return cycle.switch(s, "Experiment")

        return [restore_selection, reopen_design]
    if q.get("operator_mode"):
        if q.get("full_training"):
            diagnose_operator.description += (
                " Use training_only=true for a fast in-sample T probe while iterating. "
                "It does not run exclusion controls or create a selectable candidate. "
                "Repeat with training_only=false for a formal D comparison. Use draft='T1' "
                "to promote that archived program at its original site, omitting witness to reuse it. Identical code, "
                "site and reference reuse the measured full-training response."
            )
        if q.get("executable_math"):
            slots = s["benchmark"].get("design", {}).get("cards", [])
            if q.get("math_review"):
                diagnose_operator.description += (
                    " REQUIRED: law={direction: increase|decrease, potential: [equations..., final scalar torch expression], "
                    "step: positive scalar expression string, step_rule: constant|adaptive, gate_scope: none|fit|query|both}. "
                    "Include law.when (boolean tensor expression) only for a query gate. Default field is the gradient of potential. "
                    "law.field can replace it by explicit unsigned vector equations before direction and step. Supply independent witness_fit as "
                    "ordered assignment strings and a final state expression (['()'] for stateless). Omit witness. For retest_of omit law and witness_fit. "
                    "law={direction: control} is a strict zero control and cannot be selected."
                )
            elif q.get("direction_validation"):
                diagnose_operator.description += (
                    " REQUIRED for a new design: witness is a list of torch expressions independently computing your predicted signed displacement. "
                    "Use fresh 'name = expression' strings followed by one final 'return expression' string. Inputs: state and h as in displacement. "
                    "Optional witness_fit has the same syntax ending with a fitted state expression from h,p,y,buffers. "
                    "Use an independent derivation (different algebra, direct distances, explicit reductions, etc). No candidate calls. "
                    "For retest_of omit both lists. A copy is not independent evidence."
                )
            diagnose_operator.description += (
                f" Use exactly {len(slots)} transfers and {len(slots)} card_steps. You may map each key to its defining equation ID directly: {slots}."
                " Bind each design card with card_steps=[one equation ID or exact fit.name or query.name per card, or 'limit' if not implemented]. "
                "innovations lists equation IDs or named definitions for your contribution. "
                "active_band=[minimum,maximum] counts rows with nonzero displacement. "
                "If mathematically implied, register activity_rule such as 'gap < 0.05' or 'confidence >= 0.8' for exactly when ||d|| > 0, using the ORIGINAL probability top-two gap or maximum. "
                "active_scale=[lo,hi] bounds ||d||/||h|| on EVERY nonzero step with ||h||>0. Allow numerical tolerance. "
                "For a correction supply retest_of='D1' (or another measured ID) and omit numerical implementation bounds to automatically replay its original rank, activity, row-scale and median constraints at the same site. State a fresh performance prediction and identify the code change. "
                "If claiming switches cannot go beyond a given original rank, include max_switch_rank. These assertions are checked against actual behavior."
            )
        diagnose_operator.description += (
            " When the equation predicts a scale, supply shift_band=[low,high] "
            "for the median ||d(h)|| / ||h|| over all nonzero training-fold activations, "
            "including gated zeros. Use fractions with a numerical tolerance. "
            "A miss questions implementation fidelity independently of accuracy."
        )
        interpret_diagnostic.description += " Separate the registered predictions, local extrapolation and full responses. Account for harmed classes, control failures and unit transfer limits."
        if q.get("local_extrapolation"):
            interpret_diagnostic.description += " Contrast repairs and damage at the original and both displaced activations. Name an observed failure, a discriminating next change, and which control or observation would count against it."
    if trials and not trials[-1].get("interpretation"):
        return [interpret_diagnostic]
    choices = [
        inspect_representation,
        diagnose_operator if q.get("operator_mode") else diagnose_candidate,
    ]
    if q.get("executable_math"):
        choices.extend([define_operator, check_equations])
        if q.get("math_review", {}).get("repairs"):
            choices.append(repair_operator)
        if q.get("math_review") and (q.get("training_probes") or trials):
            choices.append(test_signed_revision)
    diagnose_candidate.description += " To measure an earlier version you wrote, pass its W ID in draft. Omit draft for the current candidate.py. Selection restores the measured version automatically."
    if (
        trials
        and not needs_contrast(q)
        and not replicated(agent)
        and math_review.next_action(q).get("ready", True)
    ):
        choices.append(select_candidate)
    return choices
