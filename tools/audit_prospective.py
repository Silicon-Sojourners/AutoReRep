"""Offline, read-only replay of executable definitions and pre-test Top-1 forecasts.

python -m tools.audit_prospective RUN_ID --output NEW_REPORT.json

Check the receipts and the original split separately.
Never import an experiment program or open its private inputs.
"""

import argparse
import ast
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import beta

from autorerep.local import Workspace, read_json
from tools.audit_values import compare, require


def _difference(y, a, b):
    require(
        y.ndim == 1
        and y.dtype.kind in "biu"
        and len(y)
        and a.ndim == 2
        and a.shape == b.shape
        and a.shape[0] == len(y)
        and a.shape[1] > 1
        and 0 <= y.min() <= y.max() < a.shape[1]
        and all(
            p.min() >= 0
            and p.max() <= 1
            and np.allclose(p.sum(1), 1, atol=1e-6, rtol=0)
            for p in (a, b)
        ),
        "Invalid paired labels or class probabilities",
    )
    return (b.argmax(1) == y).astype(int) - (a.argmax(1) == y)


def replay(pairs, m):
    """Use row masks, posterior quantiles and a weighted median dual for class shifts."""
    y, a, b, g, f = (
        pairs[k] for k in ("truth", "baseline", "candidate", "groups", "folds")
    )
    d = _difference(y, a, b)
    groups, folds = np.unique(g), np.unique(f)
    require(
        g.shape == f.shape == y.shape
        and f.dtype.kind in "iu"
        and len(folds) >= 2
        and len(set(zip(g, f, strict=True))) == len(groups),
        "Expect group-disjoint fit folds",
    )
    n, raw = len(d), float(d.mean())
    eff = n * n / sum(size**2 for size in Counter(g).values())
    point = raw / (1 + 1.5 / eff)
    tail = 0.05 / (4 * m)

    def bounds(value):
        s = eff * np.mean(d == value)
        return beta.ppf([tail, 1 - tail], s + 0.5, eff - s + 1)

    a0, a1 = bounds(1)
    b0, b1 = bounds(-1)
    lower, upper = float(a0 - b1), float(a1 - b0)

    def limits(values):
        return float(min(values)), float(max(values))

    fold = limits([d[f == k].mean() for k in folds])
    drop_fold = limits([d[f != k].mean() for k in folds])
    _, inv, sizes = np.unique(g, return_inverse=True, return_counts=True)
    drop_group = limits((d.sum() - np.bincount(inv, weights=d)) / (n - sizes))
    classes, weights = np.unique(y, return_counts=True)
    effects = [float(d[y == k].mean()) for k in classes]
    # Lagrange multiplier for preserving total probability is a weighted median.
    # Repeat each class effect once per training row to represent its mass.
    repeated = np.repeat(effects, weights)
    radius = float(np.mean(np.abs(repeated - np.median(repeated))) / 2)
    low = max(-1.0, min(lower - radius, drop_fold[0], drop_group[0]))
    high = min(1.0, max(upper + radius, drop_fold[1], drop_group[1]))
    missing = len(effects) != a.shape[1]
    # The host snaps floating residuals in the class-mix LP to zero.
    mix = tuple(v if abs(v) > 1e-15 else 0.0 for v in (raw - radius, raw + radius))
    fragile = (fold[0] < 0 < fold[1]) or (
        raw != 0 and any(lo <= 0 <= hi for lo, hi in (mix, drop_fold, drop_group))
    )
    limited = missing or not d.any() or low <= 0 <= high
    result = {
        "tried": m,
        "n": n,
        "groups": len(groups),
        "folds": len(folds),
        "effective_groups": eff,
        "discordant_groups": len(set(g[d != 0])),
        "raw": raw,
        "point": point,
        "low": low,
        "high": high,
        "direction": "positive" if raw > 0 else "negative" if raw < 0 else "flat",
        "balanced": None if missing else float(np.mean(effects)),
        "confidence": "fragile" if fragile else "limited" if limited else "consistent",
        "advice": "retain"
        if raw <= 0
        else "challenge"
        if fragile or missing
        else "compare",
    }
    for name, (lo, hi) in {
        "fold": fold,
        "leave_one_fold": drop_fold,
        "leave_one_group": drop_group,
        "stationary": (lower, upper),
        "mix": mix,
        "unrestricted": (-1.0, 1.0) if missing else limits(effects),
    }.items():
        result.update({name + "_low": lo, name + "_high": hi})
    return result


def _statements(tree):
    """Enumerate top-level statements, keeping local control flow as a single step."""
    names = {"fit_operator": "fit", "displacement": "query"}
    definitions = Counter(n.name for n in tree.body if isinstance(n, ast.FunctionDef))
    require(all(definitions[k] == 1 for k in names), "Invalid operator definitions")

    def body(node):
        return node.body[int(ast.get_docstring(node) is not None) :]

    for item in body(tree):
        if isinstance(item, ast.FunctionDef):
            for stmt in body(item):
                yield names.get(item.name, "helper." + item.name), stmt
        else:
            yield "module", item


def _verify_program(folder, row, previous, run):
    spec = row["formal"]
    tree = ast.parse((folder / "candidate.py").read_text(encoding="utf8"))
    require(
        ast.dump(tree) == ast.dump(ast.parse(spec["program"]))
        and spec["program"] == ast.unparse(tree)
        and spec["site"] == row["site"] == row["operator"]["site"]
        and spec["update"] == "h + t * displacement(state, h)",
        "Program or site changed",
    )
    conditions = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Compare)]
    require(conditions == spec["conditions"], "Program conditions changed")
    steps = spec["steps"]
    statements = [
        (s, n)
        for s, n in _statements(tree)
        if not isinstance(n, (ast.Import, ast.ImportFrom))
    ]
    for i, ((scope, stmt), step) in enumerate(zip(statements, steps, strict=True), 1):
        expr = stmt
        symbol = type(stmt).__name__
        if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Return)):
            expr = stmt.value or stmt
            if isinstance(stmt, ast.Return):
                symbol = "return"
            else:
                targets = (
                    stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                )
                symbol = ",".join(map(ast.unparse, targets))
        refs = sorted(
            {
                v.id
                for v in ast.walk(expr)
                if isinstance(v, ast.Name) and isinstance(v.ctx, ast.Load)
            }
        )
        require(
            step["id"] == f"E{i}"
            and step["scope"] == scope
            and step["symbol"] == symbol
            and step["expression"] == ast.unparse(expr)
            and step["uses"] == refs
            and step["lines"] == [stmt.lineno, stmt.end_lineno],
            f"Invalid {row['id']} step E{i}",
        )

    def diff(left, right):
        def label(r):
            return r["scope"], r["symbol"], r["expression"]

        known = set(map(label, right))
        return [s["id"] for s in left if label(s) not in known]

    ids = {s["id"] for s in steps}
    links = spec["bindings"]
    keys = set(row["cards"])
    require(
        spec["changed"] == diff(steps, previous)
        and spec["removed"] == diff(previous, steps)
        and set(spec["proposed_contributions"]) <= ids,
        "Contribution references changed",
    )
    require(
        keys
        == set(row["operator"]["unit_links"])
        == set(row["design"]["cards"])
        != set()
        and (not links or set(links) == keys)
        and set(links.values()) <= ids | {"limit"},
        "Invalid step or unit binding",
    )
    for key in keys:
        card = run["cards"].get(key, {})
        i = card.get("index")
        require(
            card.get("relation")
            and card.get("relation_id")
            and row["operator"]["unit_links"][key].strip()
            and type(i) is int
            and 0 <= i < len(run["lookup"])
            and run["lookup"][i] == [card["unit_id"], card["method_id"]]
            and "/".join(run["lookup"][i]) == key,
            "Untraceable source card " + key,
        )
    return {
        "steps": len(ids),
        "conditions": len(conditions),
        "bindings": links,
        "unbound": sorted(keys - set(links)),
        "proposed": spec["proposed_contributions"],
        "changed": spec["changed"],
        "removed": spec["removed"],
    }


def _recount(declaration, pairs, geometry):
    checks = []
    for name in ("activity_rule", "active_scale"):
        if name not in declaration:
            continue
        claim = declaration[name]
        missing = extra = undefined = n = 0
        failures = []
        for i, ((norm, length), scores) in enumerate(
            zip(geometry, pairs["baseline"], strict=True)
        ):
            active = bool(length)
            if name == "activity_rule":
                basis, comparison, threshold = claim
                a, b = sorted(map(float, scores), reverse=True)[:2]
                value = a if basis == "confidence" else a - b
                expected = {
                    "<": value < threshold,
                    "<=": value <= threshold,
                    ">": value > threshold,
                    ">=": value >= threshold,
                }[comparison]
                wrong = expected != active
                missing += int(expected and not active)
                extra += int(active and not expected)
            else:
                if not active or not norm:
                    undefined += int(active)
                    continue
                value = float(length) / float(norm)
                wrong = not claim[0] <= value <= claim[1]
            n += 1
            if wrong:
                failures.append({"row": i, "value": value, "active": active})
        checks.append(
            {
                "rule": name,
                "assertion": claim,
                "n": n,
                "violations": len(failures),
                "examples": failures[:3],
                "verdict": "contradicted"
                if failures
                else "observed"
                if n and not undefined
                else "unobserved",
                **(
                    {"extra": extra, "missing": missing}
                    if name == "activity_rule"
                    else {"undefined": undefined}
                ),
            }
        )
    return checks


def _implementation_parent(row, earlier):
    """Replay a named retest against its original assertions, not a later draft."""
    previous = earlier[-1] if earlier else None
    require(
        row["parent"] == (previous["id"] if previous else ""),
        "Trial chronology changed",
    )
    if "retest_of" not in row:
        return previous
    target = next((r for r in earlier if r["id"] == row["retest_of"]), None)
    require(
        target is not None and target["site"] == row["site"],
        "Retest needs an earlier trial at the same site",
    )
    old, new = target["operator"]["prediction"], row["operator"]["prediction"]
    require(
        "constraints" in new
        and all(
            old.get(k) == new.get(k)
            for k in ("constraints", "active_band", "max_switch_rank", "shift_band")
        ),
        "Retest implementation bounds changed",
    )
    return target


def _implementation(folder, pairs, row, previous):
    """Re-count every declared mask and per-active-row bound without running Python candidates."""
    declaration = row["operator"]["prediction"].get("constraints")
    recorded = row["consistency"].get("implementation")
    if declaration is None:
        require(recorded is None, "Missing declaration for implementation checks")
        return
    require(recorded is not None, "Missing implementation evidence")
    with np.load(folder / "operator.npz", allow_pickle=False) as probes:
        geometry = probes["geometry"].astype(float)
    require(
        geometry.shape == (len(pairs["baseline"]), 2)
        and np.isfinite(geometry).all()
        and geometry.min() >= 0,
        "Invalid per-row geometry",
    )
    checks = _recount(declaration, pairs, geometry)
    require(checks == recorded["checks"], "Per-row counterexamples changed")
    steps = {step["id"]: step for step in row["formal"]["steps"]}
    for issue in recorded["findings"]:
        require(
            steps[issue["step"]]["expression"][:240] == issue["expression"]
            and issue["cards"]
            == [k for k, v in row["formal"]["bindings"].items() if v == issue["step"]],
            "Implementation warning differs from recorded equation",
        )
    prior = (previous or {}).get("consistency", {}).get("implementation")
    if prior and row["site"] == previous["site"]:
        earlier = [c for c in prior["checks"] if c["violations"]]
        kinds = sorted({item["kind"] for item in prior["findings"]})
    else:
        earlier, kinds = [], []
    retest = recorded.get("retest")
    require(bool(retest) == bool(earlier or kinds), "Retest coverage changed")
    if retest:
        require(
            previous
            and retest["parent"] == previous["id"]
            and row["site"] == previous["site"],
            "Retest parent changed",
        )
        require(
            retest["prior_patterns"] == kinds
            and retest["remaining_patterns"]
            == sorted(
                {item["kind"] for item in recorded["findings"] if item["kind"] in kinds}
            ),
            "Static pattern inventory changed",
        )
        for before, old in zip(retest["checks"], earlier, strict=True):
            now = next(
                (
                    item
                    for item in checks
                    if item["rule"] == before["rule"]
                    and old["assertion"] == item["assertion"]
                ),
                None,
            )
            replay = (
                None
                if now
                else _recount({old["rule"]: old["assertion"]}, pairs, geometry)[0]
            )
            require(
                before["rule"] == old["rule"]
                and before.get("original_replay") == replay
                and before["before"] == old["violations"] > 0
                and before["after"] == (now["violations"] if now else None)
                and before["verdict"]
                == (now["verdict"] if now else "changed_or_dropped"),
                "Retest count changed",
            )
    return recorded


def _rules(folder, pairs, row):
    p = row["operator"]["prediction"]
    a = pairs["baseline"]
    hist = Counter()
    ties = 0
    for scores, winner in zip(a, pairs["candidate"].argmax(1), strict=True):
        if winner != scores.argmax():
            hist[1 + int(sum(scores > scores[winner]))] += 1
            ties += int(sum(scores == scores[winner]) > 1)
    with np.load(folder / "operator.npz", allow_pickle=False) as probes:
        norms, lengths = probes["geometry"].T
    require(
        len(lengths) == len(a) and np.isfinite(lengths).all() and lengths.min() >= 0,
        "Invalid step lengths",
    )
    active = int(np.count_nonzero(lengths))
    ratios = [
        step / base
        for base, step in zip(norms, lengths, strict=True)
        if base > 0 and step > 0
    ]
    observed = row["consistency"]["observed"]
    require(
        observed["baseline_rank_of_new_winner"] == {str(r): n for r, n in hist.items()},
        "Switch histogram changed",
    )
    compare(
        observed,
        {
            "trial": row["id"],
            "switches": hist.total(),
            "rank_ties": ties,
            "nonzero_displacements": active,
            "median_relative_shift_if_active": float(np.median(ratios))
            if ratios
            else None,
            "switches_beyond_runner_up": sum(n for k, n in hist.items() if k > 2),
            "source_comparisons": [s[:240] for s in row["formal"]["conditions"][:12]],
        },
    )
    rules = []
    if "max_switch_rank" in p:
        k = p["max_switch_rank"]
        bad = sum(n for rank, n in hist.items() if rank > k)
        rules.append(
            {
                "rule": "original_rank(new_winner) <= bound",
                "bound": k,
                "n": hist.total(),
                "violations": bad,
                "verdict": "contradicted"
                if bad
                else "unobserved"
                if ties or not hist
                else "observed",
            }
        )
    if "active_band" in p:
        lo, hi = p["active_band"]
        ok = lo <= active <= hi
        rules.append(
            {
                "rule": "nonzero_steps in [lo,hi]",
                "bound": [lo, hi],
                "n": active,
                "violations": int(not ok),
                "verdict": "observed" if ok else "contradicted",
            }
        )
    require(row["consistency"]["rules"] == rules, "Registered rule verdict changed")
    return rules


def check(ws, run_id):
    run = ws.load(run_id)
    b = run["benchmark"]
    require(
        run["id"] == run_id
        and run["status"] == "completed"
        and b["status"] == "scored",
        "Only audit a completed, scored study",
    )
    base = ws.folder(run_id)
    root, final = base / "fit_inquiry", base / "F1"
    locked = read_json(final / "registration.json")["benchmark"]
    snapshot = read_json(root / "prospective.json")
    q = locked["inquiry"]
    require(
        locked["status"] == "frozen"
        and locked["metric"] == "accuracy"
        and q.get("executable_math")
        and q == b["inquiry"]
        and snapshot == locked["prospective"] == b["prospective"]
        and not {"result", "forecast_review"}.intersection(locked)
        and snapshot["forecasts"] == q["forecasts"],
        "Frozen forecast changed",
    )
    ids = snapshot["trials"]
    chosen = snapshot["choice"]
    require(
        ids == [f"D{i + 1}" for i in range(len(q["trials"]))]
        and set(ids)
        == set(snapshot["forecasts"])
        == set(snapshot["claims"])
        == {p.name for p in root.glob("D[0-9]*")}
        and chosen in ids,
        "Incomplete candidate inventory",
    )
    with np.load(root / "reference/paired.npz", allow_pickle=False) as ref:
        reference = dict(ref)
    previous = []
    trials = {}
    for i, (key, row) in enumerate(zip(ids, q["trials"], strict=True), 1):
        folder = root / key
        pred = read_json(folder / "prediction.json")
        result = read_json(folder / "result.json")
        require(
            row["id"] == pred["id"] == result["id"] == key
            and all(
                pred[k] == result[k] == row[k]
                for k in ("formal", "site", "cards", "registered_at", "parent")
            )
            and pred.get("retest_of") == result.get("retest_of") == row.get("retest_of")
            and pred["operator"]["prediction"]
            == result["operator"]["prediction"]
            == row["operator"]["prediction"]
            and all(
                result[k] == row[k] for k in ("consistency", "forecast", "measured_at")
            )
            and "forecast" not in pred,
            key + " mismatched trial archives",
        )
        program = _verify_program(folder, row, previous, run)
        previous = row["formal"]["steps"]
        with np.load(folder / "paired.npz", allow_pickle=False) as p:
            pairs = dict(p)
        require(
            all(
                np.array_equal(pairs[k], reference[k])
                for k in ("baseline", "groups", "folds", "truth")
            ),
            key + " unpaired",
        )
        rules = _rules(folder, pairs, row)
        require(snapshot["claims"][key] == rules, key + " frozen claims changed")
        original = replay(pairs, i)
        forecast = replay(pairs, len(ids))
        if q.get("local_extrapolation"):
            from tools.audit_transfer import scenarios, update

            observations = scenarios(folder, row, pairs)
            original = update(original, observations)
            forecast = update(forecast, observations)
        compare(row["forecast"], original, key + ".original")
        compare(snapshot["forecasts"][key], forecast, key + ".frozen")
        trials[key] = {"program": program, "rules": rules, "forecast": forecast}
        parent = _implementation_parent(row, q["trials"][: i - 1])
        evidence = _implementation(folder, pairs, row, parent)
        if evidence is not None:
            trials[key]["implementation"] = evidence
    selected = q["trials"][ids.index(chosen)]
    choice = read_json(root / "selection.json")
    measured = choice["measured"]
    require(
        choice == q["selection"]
        and choice["id"] == chosen
        and measured["forecast"] == snapshot["forecasts"][chosen]
        and measured["program"] == selected["formal"]["program"]
        and measured["conditions"] == selected["formal"]["conditions"]
        and measured["rules"] == snapshot["claims"][chosen]
        and measured["behavior"] == selected["consistency"]["observed"]
        and measured.get("implementation")
        == selected["consistency"].get("implementation"),
        "Selection no longer matches",
    )
    scores = [
        e["at"]
        for e in run["events"]
        if e["tool"] == "benchmark"
        and e["role"] == "Host"
        and e["summary"] == "Original test · F1"
    ]
    frozen = locked["frozen_at"]
    require(
        len(scores) == 1
        and frozen == b["frozen_at"]
        and all(
            datetime.fromisoformat(t["measured_at"])
            <= datetime.fromisoformat(frozen)
            <= datetime.fromisoformat(scores[0])
            for t in q["trials"]
        ),
        "Invalid forecast chronology",
    )
    files = [
        root / "selection.json",
        root / "prospective.json",
        final / "registration.json",
        final / "raw.npz",
        final / "audit.json",
    ]
    dates = [p.stat().st_mtime_ns for p in files]
    require(dates == sorted(dates), "Out-of-order local forecast or scoring records")
    # Only after reconstructing all pre-test fields, examine final decisions.
    with np.load(final / "raw.npz", allow_pickle=False) as raw:
        d = _difference(raw["truth"], raw["baseline"], raw["candidate"])
    audit = read_json(final / "audit.json")
    actual = float(d.mean())
    require(audit == b["result"], "Score record mismatch")
    compare(audit, {"n": len(d), "metric": "accuracy", "delta": actual})
    p = trials[chosen]["forecast"]
    review = {
        "estimated": p["point"],
        "actual": actual,
        "error": actual - p["point"],
        "inside": p["low"] <= actual <= p["high"],
    }
    compare(b["forecast_review"], review, "forecast_review")
    return {
        "run_id": run_id,
        "selected": chosen,
        "tried": len(ids),
        "trials": trials,
        "frozen_at": frozen,
        "scored_at": scores[0],
        "review": review,
        "same_direction": bool(np.sign(actual) == np.sign(p["point"])),
        "absolute_error": {
            "point": abs(review["error"]),
            "raw": abs(actual - p["raw"]),
            "zero": abs(actual),
            **(
                {"previous": abs(actual - p["generalization"]["previous_point"])}
                if "generalization" in p
                else {}
            ),
        },
        "scope": "Local archive consistency in accuracy fractions. Timestamps and file ordering are local evidence only. AST comparisons cannot prove mathematical validity or source fidelity. Unbound cards have no equation reference. Sensitivity ranges do not establish test coverage.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ws = Workspace()
    require(
        not args.output.resolve().is_relative_to(ws.runs),
        "Write the report outside the run archive",
    )
    report = check(ws, args.run_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
