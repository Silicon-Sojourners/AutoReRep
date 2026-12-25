"""Falsifiable properties of an operator, independent of the sign of its gain.

Never run submitted code on the host. Algebraic warnings assume pure tensor
definitions and ordinary elementwise comparisons. Measurement uses only paired
training rows already produced by the original sandbox.
"""

import ast
import operator
import re

import numpy as np

from .derivation import dependencies

_COMPARATORS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def constraints(activity_rule=None, active_scale=None):
    """Normalize optional declarations before seeing any measured rows."""
    result = {}
    if activity_rule:
        match = re.fullmatch(
            r"\s*(confidence|gap)\s*(<=|>=|<|>)\s*([0-9.]+(?:[eE][-+]?\d+)?)\s*",
            activity_rule,
        )
        if not match or not 0 <= float(match[3]) <= 1:
            raise ValueError(
                "Use e.g. 'gap < 0.05' or 'confidence >= 0.8' in baseline probability units, or omit activity_rule."
            )
        result["activity_rule"] = [match[1], match[2], float(match[3])]
    if active_scale is not None:
        if not (
            len(active_scale) == 2
            and np.isfinite(active_scale).all()
            and 0 <= active_scale[0] <= active_scale[1]
        ):
            raise ValueError(
                "active_scale requires finite ordered [low,high] for ||d|| / ||h|| on active rows."
            )
        result["active_scale"] = list(active_scale)
    return result


def _collapse(call):
    """Identify equality selectors which cannot change one input's numeric value."""
    if not isinstance(call, ast.Call) or ast.unparse(call.func) not in (
        "torch.where",
        "np.where",
    ):
        return
    if len(call.args) != 3 or call.keywords:
        return
    condition, yes, no = call.args
    if not isinstance(yes, ast.Name) or not isinstance(no, ast.Name):
        return
    if yes.id == no.id:
        return yes.id
    if not isinstance(condition, ast.Compare) or len(condition.ops) != 1:
        return
    a, b = condition.left, condition.comparators[0]
    if (
        not isinstance(a, ast.Name)
        or not isinstance(b, ast.Name)
        or {a.id, b.id} != {yes.id, no.id}
    ):
        return
    if isinstance(condition.ops[0], ast.Eq):
        return no.id
    if isinstance(condition.ops[0], ast.NotEq):
        return yes.id


def findings(spec):
    """Give inspectable symbols, equation IDs and transferred units, never a veto."""
    links = dependencies(spec)
    outside = set(links["outside_return"]) if links else set()
    rows = []
    for step in spec["steps"]:
        key = step["id"]
        expression = step["expression"]
        cards = [k for k, v in spec["bindings"].items() if v == key]

        def issue(kind, detail, step_id=key, text=expression, sources=cards):
            rows.append(
                {
                    "kind": kind,
                    "step": step_id,
                    "expression": text[:240],
                    "detail": detail,
                    "cards": sources,
                }
            )

        if key in outside and (cards or key in spec["proposed_contributions"]):
            issue(
                "unconnected",
                f"{step['scope']}.{step['symbol']} is credited but has no explicit path to the returned displacement. Check for omitted use or a limitation-only citation.",
            )
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError:
            # Statements such as if/for blocks are not independent equations.
            continue
        for op in ast.walk(tree):
            if target := _collapse(op):
                issue(
                    "selector_identity",
                    f"{ast.unparse(op)[:120]} selects the values of {target} in both cases after broadcasting and type promotion. Trace that variable to its ranking or source. Does a counterexample ever choose a different value?",
                )
            elif (
                isinstance(op, ast.BinOp)
                and isinstance(op.op, ast.Sub)
                and isinstance(op.left, ast.Name)
                and isinstance(op.right, ast.Name)
                and op.left.id == op.right.id
            ):
                issue(
                    "self_difference",
                    f"{op.left.id} minus itself vanishes on finite entries. Check which two quantities were intended.",
                )
    return rows


def check_rows(declared, baseline, geometry):
    """Compare intentions with individual counterexamples, including inactive rows."""
    h, d = geometry.astype(float).T
    active = d > 0
    checks = []

    def report(rule, expected, mask, bad, values):
        wrong = np.flatnonzero(bad)
        checks.append(
            {
                "rule": rule,
                "assertion": expected,
                "n": int(mask.sum()),
                "violations": len(wrong),
                "verdict": "contradicted"
                if len(wrong)
                else "observed"
                if mask.any()
                else "unobserved",
                "examples": [
                    {
                        "row": int(i),
                        "value": float(values[i]),
                        "active": bool(active[i]),
                    }
                    for i in wrong[:3]
                ],
            }
        )

    if gate := declared.get("activity_rule"):
        measure, op, threshold = gate
        top = np.sort(baseline.astype(float), axis=1)[:, -2:]
        values = top[:, 1] if measure == "confidence" else top[:, 1] - top[:, 0]
        want = _COMPARATORS[op](values, threshold)
        report("activity_rule", gate, np.ones_like(active), active != want, values)
        checks[-1].update(
            missing=int((want & ~active).sum()), extra=int((~want & active).sum())
        )
    if bounds := declared.get("active_scale"):
        valid = active & (h > 0)
        ratio = np.divide(d, h, out=np.zeros_like(h), where=valid)
        report(
            "active_scale",
            bounds,
            valid,
            valid & ((ratio < bounds[0]) | (ratio > bounds[1])),
            ratio,
        )
        checks[-1]["undefined"] = int((active & ~valid).sum())
        if checks[-1]["undefined"] and not checks[-1]["violations"]:
            checks[-1]["verdict"] = "unobserved"
    return checks


def comparison(parent, site, checks, warnings, measure):
    """Keep a prior discrepancy visible when an assertion is dropped or weakened."""
    prior = (parent or {}).get("consistency", {}).get("implementation")
    if not prior or site != parent["site"]:
        return None
    rows = []
    for old in prior["checks"]:
        if not old["violations"]:
            continue
        new = next(
            (
                x
                for x in checks
                if x["rule"] == old["rule"] and x["assertion"] == old["assertion"]
            ),
            None,
        )
        rows.append(
            {
                "rule": old["rule"],
                "before": old["violations"],
                "after": new["violations"] if new else None,
                "verdict": new["verdict"] if new else "changed_or_dropped",
            }
        )
        if new is None:
            # Do not let a withdrawn assertion masquerade as a repair.
            rows[-1]["original_replay"] = measure({old["rule"]: old["assertion"]})[0]
    kinds = sorted({w["kind"] for w in prior["findings"]})
    if rows or kinds:
        return {
            "parent": parent["id"],
            "checks": rows,
            "prior_patterns": kinds,
            "remaining_patterns": sorted(
                {w["kind"] for w in warnings}.intersection(kinds)
            ),
        }


def evidence(spec, declared, folder, parent=None):
    warnings = findings(spec)

    def measure(rules):
        if not rules:
            return []
        with (
            np.load(folder / "paired.npz", allow_pickle=False) as p,
            np.load(folder / "operator.npz", allow_pickle=False) as o,
        ):
            return check_rows(rules, p["baseline"], o["geometry"])

    checks = measure(declared)
    retest = comparison(parent, spec["site"], checks, warnings, measure)
    answer = {"findings": warnings, "checks": checks, "retest": retest}
    if warnings or any(c["violations"] for c in checks):
        answer["advice"] = (
            "Inspect the flagged expression and actual rows before interpreting performance. "
            "If unintended, revise candidate.py, keep the same assertion and site and remeasure. "
            "If intentional, narrow the claim and record why. No automatic program change."
        )
    elif retest:
        answer["advice"] = (
            "A missing pattern does not prove a repair. Compare exposure and controls. original_replay checks a changed or withdrawn parent assertion against this program, not a new claim."
        )
    return answer


def numeric_examples(agent, name, fixture=None):
    """Run the current operator on small constructed examples, keeping expected values outside the sandbox."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from ..local import read_json, save_json
    from . import repoexec, repojudge

    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,49}", name):
        raise ValueError("Choose a short ASCII identifier for the example set.")
    root = agent.base / "fit_inquiry" / "examples" / name
    root.mkdir(parents=True, exist_ok=True)
    source = repoexec.read(agent.root, "candidate.py")
    contract = root / "examples.json"
    if contract.exists():
        prior = read_json(contract)
        if fixture and fixture != prior:
            raise ValueError(
                "That example set is fixed. Omit examples to retest it, or give a different name."
            )
        fixture = prior
    if not fixture:
        raise ValueError(
            "Supply support, probabilities, labels, query, expected_delta and optional buffers."
        )
    arrays = {
        k: np.asarray(fixture[k], dtype=np.float32)
        for k in ("support", "probabilities", "query", "expected_delta")
    }
    labels = np.asarray(fixture["labels"])
    for k, value in fixture.get("buffers", {}).items():
        arrays["buf_" + k] = np.asarray(value, dtype=np.float32)
    support, probs = arrays["support"], arrays["probabilities"]
    query, target = arrays["query"], arrays.pop("expected_delta")
    if (
        support.ndim < 2
        or query.shape != target.shape
        or query.shape[1:] != support.shape[1:]
        or probs.ndim != 2
        or not len(query)
        or not len(support)
        or len(support) != len(probs)
        or labels.shape != (len(support),)
        or labels.dtype.kind not in "iu"
        or np.any(labels < 0)
        or np.any(labels >= probs.shape[1])
        or not all(np.isfinite(v).all() and v.size for v in [*arrays.values(), target])
    ):
        raise ValueError("Check finite tensor shapes and integer label range.")
    if not contract.exists():
        save_json(contract, fixture)
    record = root / f"attempt-{1 + len(list(root.glob('attempt-*')))}"
    record.mkdir()
    repoexec.write(record, "candidate.py", source)
    with TemporaryDirectory(dir=agent.base) as tmp:
        tmp = Path(tmp)
        inputs = tmp / "inputs"
        inputs.mkdir()
        np.savez(inputs / "rows.npz", **arrays, labels=labels.astype(np.int64))
        results = tmp / "observed.npz"
        receipt = repoexec.run(
            record,
            _EXAMPLES,
            agent.resources(),
            readonly={"inputs": inputs},
            prediction_file=results,
        )
        if receipt["returncode"]:
            raise ValueError("Example execution failed. " + receipt["output"][-700:])
        observed = repojudge._arrays(results, measurements={"delta"})["delta"]
        if observed.shape != target.shape:
            raise ValueError(f"Expected {target.shape}, received {observed.shape}.")
        results.replace(record / "observed.npz")
    bad = np.flatnonzero(
        ~np.isclose(observed, target, rtol=1e-5, atol=1e-6)
        .reshape(len(query), -1)
        .all(1)
    )
    result = {
        "name": name,
        "attempt": record.name,
        "rows": len(query),
        "violations": len(bad),
        "max_abs_error": float(np.max(np.abs(observed.astype(float) - target))),
        "counterexamples": [
            {
                "row": int(i),
                "expected": target[i].ravel()[:10].tolist(),
                "actual": observed[i].ravel()[:10].tolist(),
            }
            for i in bad[:3]
        ],
        "scope": "Constructed examples only. Self-authored assertions are not independent outcome evidence.",
    }
    save_json(record / "result.json", result)
    return result


_EXAMPLES = """
python - <<'PY'
import torch, numpy as np, candidate
torch.manual_seed(17)
np.random.seed(17)
device='cuda' if torch.cuda.is_available() else 'cpu'
with np.load('/inputs/rows.npz',allow_pickle=False) as f, torch.no_grad():
    a={k:torch.as_tensor(f[k],device=device) for k in f.files}
    buffers={k[4:]:v for k,v in a.items() if k.startswith('buf_')}
    state=candidate.fit_operator(a['support'],a['probabilities'],a['labels'],buffers)
    delta=torch.cat([candidate.displacement(state,row.clone()) for row in a['query'].split(1)])
    np.savez('predictions.npz',delta=delta.float().cpu().numpy())
PY
"""
