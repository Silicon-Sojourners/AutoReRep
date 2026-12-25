"""Persist and replay alternative directions from training evidence only."""

from pathlib import Path
from shutil import copyfile

import numpy as np

from ..local import read_json, save_json
from . import direction_validation as dv
from . import operator_proof
from .math_invariants import review


def initialize():
    return {
        "version": 1,
        "bind_dose": True,
        "checks": [],
        "leads": [],
        "history": [],
        "repairs": [],
    }


def _gains(row, dose):
    return [
        [r["curve"][dose]["delta"] for r in row[key]["rows"]]
        for key in ("full_training", "direction_check")
    ]


def opportunity(row):
    """Flag replicated sign or scale counterexamples, including misimplemented proposals."""
    full, folds = _gains(row, "candidate")
    if min(full + folds) > 0 and not any(
        row[k]["mismatch"] for k in ("full_training", "direction_check")
    ):
        return None
    choices = []
    for key, dose in dv.DOSES.items():
        if key == "candidate":
            continue
        a, b = _gains(row, key)
        if min(a + b) > 0 and all(
            x > y for x, y in zip(a + b, full + folds, strict=True)
        ):
            choices.append((min(a + b), dose, a, b))
    if not choices:
        return None
    _, dose, a, b = max(choices)
    return {
        "source": row["id"],
        "site": row["site"],
        "dose": dose,
        "full": a,
        "folds": b,
        "status": "pending",
        "reason": "Alternative dominates the executed step on every development seed, both full and cross-fitted. A lead only. Derive and remeasure the effect independently.",
    }


def import_training(root: Path, prior: Path, q):
    """Whitelist old train-only files, never import the previous run or its decision."""
    from .full_training import validate

    seeds = q["development_seeds"]
    state = q["math_review"]
    for path in sorted(prior.glob("D[0-9]*/prediction.json")):
        src = path.parent
        registration = read_json(path)
        name = f"prior/{src.name}"
        row = {
            "id": name,
            "site": registration["site"],
            "full_training": validate(src, seeds),
            "direction_check": dv.diagnose(src, seeds),
        }
        code = (src / "candidate.py").read_text(encoding="utf8")
        summary = {
            "id": name,
            "site": row["site"],
            "file": f"prior_{src.name}.py",
            "title": registration["title"],
            "invariants": review(code),
            "mismatch": sum(
                row[k]["mismatch"] for k in ("full_training", "direction_check")
            ),
            "response": {dose: _gains(row, dose) for dose in dv.DOSES},
        }
        state["history"].append(summary)
        copyfile(src / "candidate.py", root.parent / "work" / summary["file"])
        if not opportunity(row):
            continue
        dst = root / name
        dst.mkdir(parents=True, exist_ok=True)
        copyfile(src / "candidate.py", dst / "candidate.py")
        for i, seed in enumerate(seeds):
            fold = Path(f"seed-{seed}") if i else Path(".")
            for item in (
                Path("full_train") / f"seed-{seed}.npz",
                fold / "paired.npz",
                fold / "operator.npz",
                fold / "counterfactual.npz",
            ):
                (dst / item).parent.mkdir(parents=True, exist_ok=True)
                copyfile(src / item, dst / item)
    save_json(root / "prior_training.json", state["history"])
    state["leads"] = replay(root, q, [])


def _response(folder, seed, i, key, full):
    if full:
        path = folder / "full_train" / f"seed-{seed}.npz"
        extra = path
    else:
        part = folder / f"seed-{seed}" if i else folder
        path = part / "paired.npz"
        extra = part / ("counterfactual.npz" if "half" in key else "operator.npz")
    with (
        np.load(path, allow_pickle=False) as d,
        np.load(extra, allow_pickle=False) as other,
    ):
        y = d["truth"]
        baseline = d["baseline"]
        prediction = d[key] if key in d else other[key]
        if (
            baseline.ndim != 2
            or baseline.shape != prediction.shape
            or y.shape != (len(baseline),)
            or not np.isfinite(prediction).all()
            or not np.isfinite(baseline).all()
        ):
            raise ValueError("Non-finite or unaligned training predictions.")
        identity = tuple(d[k] for k in ("groups", "folds") if k in d)
        change = prediction - baseline
        gain = float(
            (prediction.argmax(1) == y).mean() - (baseline.argmax(1) == y).mean()
        )
        return (y, *identity), baseline, change.astype(float).ravel(), gain


def bind_lead(q, key, site):
    if not key:
        return {}
    for lead in q["math_review"]["leads"]:
        if lead["id"] == key and lead["status"] == "pending" and lead["site"] == site:
            return {
                "lead_target": {k: lead[k] for k in ("id", "source", "dose", "site")}
            }
    raise ValueError(
        "Choose an unanswered lead at the current site or omit answers_lead."
    )


def correspondence(
    root, lead, row, seeds, *, ratios=None, pending=None, verify_gains=False
):
    """A new title or an unrelated win cannot discharge a counterexample."""
    if row["site"] != lead["site"]:
        return []
    key = next(k for k, v in dv.DOSES.items() if v == lead["dose"])
    cosines = []
    for full in (True, False):
        for i, seed in enumerate(seeds):
            y, b, x, old_gain = _response(root / lead["source"], seed, i, key, full)
            target, base, z, gain = _response(
                pending or root / row["id"], seed, i, "candidate", full
            )
            if (
                len(y) != len(target)
                or any(not np.array_equal(a, c) for a, c in zip(y, target))
                or not np.allclose(b, base, atol=1e-6, rtol=1e-5)
            ):
                raise ValueError(
                    "Training labels or predictions changed across the two studies."
                )
            if verify_gains and (
                abs(lead["full" if full else "folds"][i] - old_gain) > 1e-12
                or abs(_gains(row, "candidate")[int(not full)][i] - gain) > 1e-12
            ):
                raise ValueError(
                    "Signed lead gains disagree with paired training predictions."
                )
            original, revised = np.linalg.norm(x), np.linalg.norm(z)
            scale = original * revised
            if ratios is not None:
                ratios.append(float(revised / original) if original else 0.0)
            cosines.append(float((x @ z) / scale) if scale else 0.0)
    return cosines


def replay(root, q, checks, *, pending=None):
    state = q["math_review"]
    leads = []

    def add(lead):
        if lead:
            leads.append(dict(id=f"L{len(leads) + 1}", **lead))

    for prior in state["history"]:
        panel = {}
        for i, k in enumerate(("full_training", "direction_check")):
            gains = prior["response"]
            panel[k] = {
                "mismatch": prior["mismatch"],
                "rows": [
                    {"curve": {d: {"delta": v[i][j]} for d, v in gains.items()}}
                    for j in range(len(q["development_seeds"]))
                ],
            }
        add(opportunity(dict(id=prior["id"], site=prior["site"], **panel)))
    for row, check in zip(q["trials"], checks, strict=True):
        if row["id"] != check["id"]:
            raise ValueError("Trial and derivation check IDs differ.")
        if check["status"] == "passed":
            for lead in leads:
                if lead["status"] != "pending":
                    continue
                linked = state.get("bind_dose")
                if linked and row.get("lead_target") != {
                    k: lead[k] for k in ("id", "source", "dose", "site")
                }:
                    continue
                scales = []
                aligned = correspondence(
                    root,
                    lead,
                    row,
                    q["development_seeds"],
                    ratios=scales,
                    pending=pending if row is q["trials"][-1] else None,
                    verify_gains=True,
                )
                if not aligned or not all(v >= 0.5 for v in aligned):
                    continue
                if linked and not all(0.5 <= v <= 2.0 for v in scales):
                    continue
                if linked:
                    lead["response_ratios"] = scales
                a, b = _gains(row, "candidate")
                outcome = "tested" if min(a + b) > 0 else "refuted"
                lead.update(
                    status=outcome,
                    trial=row["id"],
                    cosines=aligned,
                    reason=(
                        f"Measured a corresponding signed prediction change on all panels (minimum cosine {min(aligned):.3f}). "
                        + (
                            "Gains remained positive on all training panels."
                            if outcome == "tested"
                            else "Positive gains did not persist on all training panels."
                        )
                        + " No independent test conclusion."
                    ),
                )
        add(opportunity(row))
    return leads


def prepare_review(root, q, row, pending):
    """Stage checks before publishing either the trial directory or its metadata."""
    state = q["math_review"]
    check = operator_proof.inspect(pending, row, q["development_seeds"])
    checks = [*state["checks"], check]
    observed = dict(q, trials=[*q["trials"], row])
    return {"checks": checks, "leads": replay(root, observed, checks, pending=pending)}


def verify(root, q, key):
    if not (state := q.get("math_review")):
        return
    archive = root / "prior_training.json"
    if state["history"] != (read_json(archive) if archive.exists() else []):
        raise ValueError("Archived training evidence changed.")
    if state.get("bind_dose"):
        for row in q["trials"]:
            declared = root / row["id"] / "prediction.json"
            if (
                row.get("lead_target")
                and read_json(declared).get("lead_target") != row["lead_target"]
            ):
                raise ValueError(
                    "Signed lead association differs from the registered trial."
                )
    checks = [
        operator_proof.inspect(root / r["id"], r, q["development_seeds"])
        for r in q["trials"]
    ]
    leads = replay(root, q, checks)
    if checks != state["checks"] or leads != state["leads"]:
        raise ValueError(
            "Recomputed derivation or pending counterexamples disagree with the saved record."
        )
    if pending := [lead for lead in leads if lead["status"] == "pending"]:
        raise ValueError(
            f"Unanswered training lead: {pending[0]}. Independently derive a corresponding change and measure it before selection. A control or an unrelated trial cannot answer it."
        )
    chosen = next(c for c in checks if c["id"] == key)
    if chosen["status"] != "passed":
        raise ValueError(
            f"Select an active derivation that passed the local check. Controls and rejected programs are retained as contrasts. {chosen['errors'][:4]}"
        )


def next_action(q):
    """A pending counterexample stays visible even across a role change."""
    state = q.get("math_review")
    if not state:
        return {}
    pending = [lead for lead in state["leads"] if lead["status"] == "pending"]
    eligible = [r["id"] for r in state["checks"] if r["status"] == "passed"]
    return {
        "unanswered": pending,
        "law_checked": eligible,
        "ready": not pending and bool(eligible),
    }


def brief(q):
    state = q["math_review"]
    return dict(
        **next_action(q),
        leads=state["leads"],
        history=state["history"],
        checks=state["checks"],
        recent_repairs=state["repairs"][-2:],
        corrections=state.get("corrections", {}),
    )


def remember_failure(agent, q, args, error):
    """Keep an editable, pre-measurement declaration separate from all D/T records."""
    state = q["math_review"]
    root = agent.base / "fit_inquiry"
    key = f"R{len(state['repairs']) + 1}"
    note = {
        "id": key,
        "title": str(args.get("title", "Registration")),
        "errors": [error[-850:]],
    }
    save_json(root / f"{key}.json", {"attempt": args, **note})
    if (agent.root / "candidate.py").is_file():
        copyfile(agent.root / "candidate.py", root / f"{key}.py")
    state["repairs"].append(note)
    return key


def failed_arguments(agent, q, key, changes):
    from . import repoexec

    state = q["math_review"]
    if key not in {r["id"] for r in state["repairs"]}:
        raise ValueError("Use a registered failed R ID.")
    saved = read_json(agent.base / "fit_inquiry" / f"{key}.json")
    args = saved["attempt"]
    if changes:
        # Preserve declared controls, only patch explicit changes.
        fields = {
            "direction",
            "field",
            "gate_scope",
            "potential",
            "step",
            "step_rule",
            "when",
        }
        patch = {k: v for k, v in changes.items() if k in fields}
        if patch and "law" not in changes:
            changes = {k: v for k, v in changes.items() if k not in fields}
            changes["law"] = {**(args.get("law") or {}), **patch}
        if "law" in changes:
            args = {k: v for k, v in args.items() if k not in fields}
        args.update(changes)
        return args
    return {
        "arguments": args,
        "source": repoexec.read(agent.base / "fit_inquiry", f"{key}.py")[:4000]
        if (agent.base / "fit_inquiry" / f"{key}.py").exists()
        else None,
        "errors": saved["errors"],
    }
