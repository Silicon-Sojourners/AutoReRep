"""Executable tensor definitions. Parse on host, evaluate only in the project sandbox."""

import ast
import builtins
import symtable
from collections import Counter
from pathlib import Path

import numpy as np

from ..local import read_json, save_json


def program(fit, state, edit, delta, *, unpack=False):
    """Render a pair of ordered, single-definition tensor systems into executable Python."""

    def state_bindings(missing):
        """Give exact bindings for named return values without silently changing an equation."""
        packed = ast.parse(state.strip(), mode="eval").body
        if isinstance(packed, (ast.Tuple, ast.List)):
            pairs = (
                [(v, f"state[{i}]") for i, v in enumerate(packed.elts)]
                if not any(isinstance(v, ast.Starred) for v in packed.elts)
                else []
            )
        elif (
            isinstance(packed, ast.Dict)
            and all(isinstance(k, ast.Constant) for k in packed.keys)
            and len({k.value for k in packed.keys}) == len(packed.keys)
        ):
            pairs = [
                (v, f"state[{ast.unparse(k)}]")
                for k, v in zip(packed.keys, packed.values, strict=True)
            ]
        else:
            pairs = [(packed, "state")]
        names = {
            v.id: src for v, src in pairs if isinstance(v, ast.Name) and v.id in missing
        }
        return [f"{name} = {src}" for name, src in names.items()]

    def expression(node, seen):
        text = ast.unparse(node)
        if any(
            isinstance(item, (ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom))
            for item in ast.walk(node)
        ):
            raise ValueError(
                "An equation must return a value without creating another binding."
            )

        # Only inspect the compiler's symbol tables. No imports or evaluation of agent code.
        def external(table):
            return {
                s.get_name()
                for s in table.get_symbols()
                if s.is_referenced() and s.is_global()
            }.union(*(external(child) for child in table.get_children()))

        # A function scope matches generated code, including comprehensions
        # whose loop variables are inlined in Python 3.12.
        table = symtable.symtable(
            f"def equation(): return {text}", "<equation>", "exec"
        )
        unknown = (
            external(table.get_children()[0])
            - seen
            - {"torch", "F", "np"}
            - set(vars(builtins))
        )
        if unknown:
            hint = ""
            if "state" in seen and (bindings := state_bindings(unknown)):
                hint = f" Insert these equations before first use in query: {bindings}. No code has been changed."
            raise ValueError(
                f"Undefined in this phase: {sorted(unknown)}. Define before use and pass fit values through state."
                + hint
            )
        return text

    def build(name, arguments, rows, output):
        seen = set(arguments.split(", "))
        lines = [f"def {name}({arguments}):"]
        for row in rows:
            body = ast.parse(row.strip()).body
            if (
                len(body) != 1
                or not isinstance(body[0], ast.Assign)
                or len(body[0].targets) != 1
            ):
                raise ValueError(f"Expected a single named equation, got {row[:140]}")
            lhs = body[0].targets[0]
            if not unpack and not isinstance(lhs, ast.Name):
                raise ValueError(f"Expected a single named equation, got {row[:140]}")
            targets = lhs.elts if isinstance(lhs, (ast.Tuple, ast.List)) else [lhs]
            if not targets or not all(isinstance(t, ast.Name) for t in targets):
                raise ValueError(
                    f"Expected named symbols to the left of '=', got {row[:140]}"
                )
            # Evaluate multi-output operations such as topk and eigh once.
            rhs = expression(body[0].value, seen)
            for target in targets:
                if target.id in seen or target.id in {"torch", "F", "np"}:
                    raise ValueError(
                        f"{target.id} already defined. Give each step a fresh name."
                    )
                seen.add(target.id)
            lines.append(f"    {ast.unparse(lhs)} = {rhs}")
        result = expression(ast.parse(output.strip(), mode="eval").body, seen)
        return "\n".join(lines + ["    return " + result])

    blocks = ["import torch\nimport torch.nn.functional as F\nimport numpy as np"]
    for name, args, rows, value, field in (
        ("fit_operator", "h, p, y, buffers", fit, state, "state"),
        ("displacement", "state, h", edit, delta, "delta"),
    ):
        try:
            blocks.append(build(name, args, rows, value))
        except SyntaxError as exc:
            raise ValueError(
                f"Invalid {name} equation near {(exc.text or '')[:120]!r}: {exc.msg}. "
                f"Each step needs one assignment. Pass only the return expression in {field}, "
                "without a name assignment or return keyword. The source has not changed."
            ) from exc
    return "\n\n".join(blocks) + "\n"


def _ops(code):
    tree = ast.parse(code)
    canonical = ast.unparse(tree)
    if ast.dump(tree) != ast.dump(ast.parse(canonical)):
        raise ValueError("Cannot normalize this source. Simplify the expression.")
    phases = {"fit_operator": "fit", "displacement": "query"}
    definitions = [v.name for v in tree.body if isinstance(v, ast.FunctionDef)]
    if any(definitions.count(k) != 1 for k in phases):
        raise ValueError("Define fit_operator and displacement exactly once.")
    nodes = []

    def emit(scope, body):
        for i, step in enumerate(body):
            if isinstance(step, (ast.Import, ast.ImportFrom)):
                continue
            if (
                i == 0
                and isinstance(step, ast.Expr)
                and isinstance(step.value, ast.Constant)
                and isinstance(step.value.value, str)
            ):
                continue
            if scope == "module" and isinstance(step, ast.FunctionDef):
                emit(phases.get(step.name, "helper." + step.name), step.body)
                continue
            plain = isinstance(step, (ast.Assign, ast.Return, ast.AnnAssign))
            ids = (
                [ast.unparse(t) for t in step.targets]
                if isinstance(step, ast.Assign)
                else [ast.unparse(step.target)]
                if isinstance(step, ast.AnnAssign)
                else ["return"]
                if isinstance(step, ast.Return)
                else [type(step).__name__]
            )
            expr = step.value if plain and step.value is not None else step
            nodes.append(
                {
                    "id": f"E{len(nodes) + 1}",
                    "scope": scope,
                    "symbol": ",".join(ids),
                    "expression": ast.unparse(expr),
                    "uses": sorted(
                        {
                            n.id
                            for n in ast.walk(expr)
                            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                        }
                    ),
                    "lines": [step.lineno, step.end_lineno],
                }
            )

    emit("module", tree.body)
    return canonical, nodes


def record(code, *, site, cards, origin=(), novel=(), prior=None):
    canonical, nodes = _ops(code)

    def label(node):
        return f"{node['scope']}.{node['symbol']} ({node['id']})"

    def resolve(name):
        seq = [
            n["id"]
            for n in nodes
            if name in (n["id"], n["symbol"], n["scope"] + "." + n["symbol"], label(n))
        ]
        if len(seq) != 1:
            raise ValueError(
                f"Bind {name!r} to one actual definition. Use one exact E number. "
                + (f"Matching definitions: {seq}. " if seq else "")
                + "Available: "
                + str([label(n) for n in nodes][:60])
            )
        return seq[0]

    if origin and len(origin) != len(cards):
        raise ValueError(
            "One source binding per design card, in order. Use limit for a constraint only."
        )
    links = {
        k: ("limit" if ref == "limit" else resolve(ref))
        for k, ref in zip(cards, origin)
    }

    def terms(rows):
        return {(n["scope"], n["symbol"], n["expression"]) for n in rows}

    parent = terms((prior or {}).get("steps", []))
    changed = [
        n["id"]
        for n in nodes
        if (n["scope"], n["symbol"], n["expression"]) not in parent
    ]
    removed = [
        n["id"]
        for n in (prior or {}).get("steps", [])
        if (n["scope"], n["symbol"], n["expression"]) not in terms(nodes)
    ]
    return {
        "site": site,
        "update": "h + t * displacement(state, h)",
        "program": canonical,
        "steps": nodes,
        "bindings": links,
        "proposed_contributions": [resolve(n) for n in novel],
        "changed": changed,
        "removed": removed,
        "conditions": [
            ast.unparse(n)
            for n in ast.walk(ast.parse(code))
            if isinstance(n, ast.Compare)
        ],
        "scope": "Canonical executable definitions. Symbol references are lexical. Branches are syntax, not coverage. Differences and proposed contributions do not certify novelty.",
    }


def dependencies(spec):
    """Syntactic dependence of the returned delta, for single-definition programs.

    A path from a symbol to the returned expression is not evidence of a nonzero
    causal effect. Never infer such a path through a Python loop or helper.
    """
    module = ast.parse(spec["program"])
    phases = {"fit_operator": "fit", "displacement": "query"}
    parts = {}
    for f in module.body:
        if isinstance(f, (ast.Import, ast.ImportFrom)):
            continue
        if (
            not isinstance(f, ast.FunctionDef)
            or f.name not in phases
            or f.decorator_list
        ):
            return None
        if not isinstance(f.body[-1], ast.Return) or any(
            not isinstance(v, ast.Assign)
            or len(v.targets) != 1
            or not isinstance(v.targets[0], ast.Name)
            for v in f.body[:-1]
        ):
            return None
        parts[phases[f.name]] = f
    if set(parts) != {"fit", "query"}:
        return None
    links = {}
    definitions = {}
    for phase in ("fit", "query"):
        f = parts[phase]
        names = {v.arg: None for v in f.args.args}
        if phase == "query":
            if not f.args.args:
                return None
            names[f.args.args[0].arg] = definitions["fit"]
        rows = [i for i in spec["steps"] if i["scope"] == phase]
        if len(rows) != len(f.body):
            return None
        for row in rows:
            if row["symbol"] in names:
                return None
            links[row["id"]] = [names[x] for x in row["uses"] if names.get(x)]
            names[row["symbol"]] = row["id"]
        definitions[phase] = names["return"]
    reached = set()
    todo = [definitions["query"]]
    while todo:
        key = todo.pop()
        if key not in reached:
            reached.add(key)
            todo.extend(links[key])
    return {"inputs": links, "outside_return": [k for k in links if k not in reached]}


def gate_contrasts(folder):
    """Counterfactual masks at the program's literal cutoffs, on paired fit rows.

    No guessing what a variable means. A mismatch is only a counterexample if
    the proposal actually claims this baseline confidence rule.
    """
    tree = ast.parse((folder / "candidate.py").read_text(encoding="utf8"))
    ops = {
        ast.Lt: ("<", np.less),
        ast.LtE: ("<=", np.less_equal),
        ast.Gt: (">", np.greater),
        ast.GtE: (">=", np.greater_equal),
    }
    # Only unambiguous literal top-level bindings. Never execute a module
    # or guess the value of a threshold that may be shadowed or reassigned.
    names = Counter()
    for part in ast.walk(tree):
        if isinstance(part, ast.Name) and not isinstance(part.ctx, ast.Load):
            names[part.id] += 1
        elif isinstance(part, ast.arg):
            names[part.arg] += 1
        elif isinstance(part, ast.alias):
            names[part.asname or part.name.split(".")[0]] += 1
        elif (
            isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            or isinstance(part, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar))
            and part.name
        ):
            names[part.name] += 1
    literals = {
        target.id: item.value
        for item in tree.body
        if isinstance(item, ast.Assign) and len(item.targets) == 1
        for target in item.targets
        if isinstance(target, ast.Name)
        and names[target.id] == 1
        and isinstance(item.value, ast.Constant)
    }

    def resolved(value):
        return literals.get(value.id, value) if isinstance(value, ast.Name) else value

    tests = []
    for node in ast.walk(tree):
        if (
            not isinstance(node, ast.Compare)
            or len(node.ops) != 1
            or type(node.ops[0]) not in ops
        ):
            continue
        left, right = resolved(node.left), resolved(node.comparators[0])
        if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
            continue
        reverse = isinstance(left, ast.Constant)
        const = left if reverse else right
        if (
            not isinstance(const, ast.Constant)
            or type(const.value) is not float
            or not 0 < const.value < 1
        ):
            continue
        symbol, op = ops[type(node.ops[0])]
        tests.append((node, const.value, reverse, symbol, op))
    if not tests:
        return []
    with np.load(folder / "paired.npz", allow_pickle=False) as f:
        p = np.sort(f["baseline"], axis=1)[:, -2:]
    with np.load(folder / "operator.npz", allow_pickle=False) as f:
        active = f["geometry"][:, 1] > 0
    rows = []
    for node, cutoff, reverse, symbol, op in tests:
        for label, values in (
            ("max(p)", p[:, 1]),
            ("top1(p)-top2(p)", p[:, 1] - p[:, 0]),
        ):
            condition = op(cutoff, values) if reverse else op(values, cutoff)
            rows.append(
                {
                    "line": node.lineno,
                    "comparison": ast.unparse(node)[:180],
                    "reference": f"{cutoff} {symbol} {label}"
                    if reverse
                    else f"{label} {symbol} {cutoff}",
                    "expected": int(condition.sum()),
                    "active": int(active.sum()),
                    "extra": int((active & ~condition).sum()),
                    "missing": int((condition & ~active).sum()),
                }
            )
    return rows


def claims(audit, prediction):
    """Test universal assertions separately from empirical performance forecasts."""
    rows = []
    if "max_switch_rank" in prediction:
        limit = prediction["max_switch_rank"]
        errors = sum(
            n for k, n in audit["baseline_rank_of_new_winner"].items() if int(k) > limit
        )
        rows.append(
            {
                "rule": "original_rank(new_winner) <= bound",
                "bound": limit,
                "n": audit["switches"],
                "violations": errors,
                "verdict": "contradicted"
                if errors
                else "unobserved"
                if not audit["switches"] or audit["rank_ties"]
                else "observed",
            }
        )
    if "active_band" in prediction:
        a, b = prediction["active_band"]
        observed = audit["nonzero_displacements"]
        rows.append(
            {
                "rule": "nonzero_steps in [lo,hi]",
                "bound": [a, b],
                "n": observed,
                "violations": int(not a <= observed <= b),
                "verdict": "observed" if a <= observed <= b else "contradicted",
            }
        )
    return rows


def estimates(root: Path, ids, pending=None):
    """Each comparison gets the same search correction before the model selects."""
    from .fit_forecast import forecast

    result = {}
    for key in ids:
        folder = pending if pending is not None and key == ids[-1] else root / key
        if (folder / "stress.npz").is_file():
            from .transfer_risk import project

            with (
                np.load(folder / "paired.npz", allow_pickle=False) as p,
                np.load(folder / "stress.npz", allow_pickle=False) as stress,
                np.load(folder / "operator.npz", allow_pickle=False) as controls,
            ):
                result[key] = project(p, stress, stress, controls["null"], len(ids))
            continue
        with np.load(folder / "paired.npz", allow_pickle=False) as p:
            result[key] = forecast(
                *(p[k] for k in ("truth", "baseline", "candidate", "groups", "folds")),
                tried=len(ids),
            )
    return result


def verify(root, row):
    from .fit_inquiry import measurement_audit

    src = (root / row["id"] / "candidate.py").read_text(encoding="utf8")
    spec = row["formal"]
    previous = (
        read_json(root / row["parent"] / "prediction.json").get("formal")
        if row["parent"]
        else None
    )
    bindings = spec["bindings"]
    expected = record(
        src,
        site=row["site"],
        cards=row["cards"],
        origin=[bindings[k] for k in row["cards"]] if bindings else [],
        novel=spec["proposed_contributions"],
        prior=previous,
    )
    saved = read_json(root / row["id"] / "prediction.json")
    audit = measurement_audit(root / row["id"])
    expected_check = {
        "observed": audit,
        "rules": claims(audit, saved["operator"]["prediction"]),
    }
    prediction = saved["operator"]["prediction"]
    if "constraints" in prediction:
        from .equation_checks import evidence

        ref = row.get("retest_of", row["parent"])
        if row.get("retest_of") != saved.get("retest_of"):
            raise ValueError("The target of the retest changed.")
        parent = read_json(root / ref / "result.json") if ref else None
        if row.get("retest_of"):
            old = parent["operator"]["prediction"]
            if parent["site"] != row["site"] or any(
                old.get(key) != prediction.get(key)
                for key in (
                    "constraints",
                    "active_band",
                    "max_switch_rank",
                    "shift_band",
                    "witness",
                )
            ):
                raise ValueError("Retest changed its site or implementation bounds.")
        expected_check["implementation"] = evidence(
            expected, prediction["constraints"], root / row["id"], parent
        )
    if row["consistency"] != expected_check:
        raise ValueError("Measured behavior does not match the archived assertions.")
    if (
        expected != spec
        or saved.get("formal") != spec
        or saved["operator"]["prediction"] != row["operator"]["prediction"]
    ):
        raise ValueError(
            "The named derivation and measured program differ. Re-measure the intended program."
        )


def freeze(root, q):
    verified_layers={}
    ids = [t["id"] for t in q["trials"]]
    expected = estimates(root, ids)
    if expected != q["forecasts"]:
        raise ValueError("Training forecast no longer matches its paired records.")
    for row in q["trials"]:
        verify(root, row)
        if q.get("full_training"):
            from . import support_contrast

            full_seeds = q.get("development_seeds") or [
                row["full_training"]["rows"][0]["seed"]
            ]
            support_contrast.verify(root / row["id"], row, full_seeds)
            if row["id"] == q["selection"]["id"] and row["full_training"]["mismatch"]:
                raise ValueError(
                    "Selected full-training direction does not match its equation."
                )
        if seeds := q.get("development_seeds"):
            from .seed_panel import diagnosis, training_record

            if training_record(root / row["id"], seeds) != row.get("seed_evidence"):
                raise ValueError("The paired training-seed measurements changed.")
            if (
                "error_path" in row
                and diagnosis(root / row["id"], seeds, row["operator"]["prediction"])
                != row["error_path"]
            ):
                raise ValueError("The training-only error margin diagnostics changed.")
        if q.get("local_extrapolation"):
            from .transfer_risk import neighborhood

            folder = root / row["id"]
            with (
                np.load(
                    root / f"layer{row['layer_id']}.npz", allow_pickle=False
                ) as layer,
                np.load(folder / "paired.npz", allow_pickle=False) as pairs,
                np.load(folder / "stress.npz", allow_pickle=False) as stress,
            ):
                panel = tuple(pairs[key] for key in ("truth","groups","folds"))
                key=row["layer_id"]
                if key not in verified_layers:
                    verified_layers[key]=(panel,neighborhood(layer["vectors"],*panel))
                prior,zones=verified_layers[key]
                if any(not np.array_equal(a,b) for a,b in zip(prior,panel,strict=True)):
                    raise ValueError("Layer diagnostics must share the same identities, labels and folds.")
                if any(
                    not np.array_equal(values, stress[key])
                    for key, values in zones.items()
                ):
                    raise ValueError(
                        "Training neighborhood no longer matches the inspected representation."
                    )
    selected = q["selection"]["id"]
    if q.get("direction_validation"):
        from . import direction_validation

        seeds = q["development_seeds"]
        for row in q["trials"]:
            direction_validation.validate(root, row, seeds)
            if q.get("decision_transfer"):
                from .decision_transfer import attribution

                if attribution(root / row["id"], seeds) != row["decision_transfer"]:
                    raise ValueError("The fold-level decision contrasts changed.")
        if q["panel_forecasts"] != direction_validation.estimates(
            root, q["trials"], seeds
        ):
            raise ValueError("The paired replication forecasts changed.")
    snapshot = {
        "trials": ids,
        "choice": selected,
        "forecasts": expected,
        **(
            {"panel_forecasts": q["panel_forecasts"]}
            if q.get("direction_validation")
            else {}
        ),
        "claims": {t["id"]: t["consistency"]["rules"] for t in q["trials"]},
    }
    if q.get("full_training"):
        snapshot["exploratory_training_ids"] = [
            p["id"] for p in q.get("training_probes", [])
        ]
        snapshot["training_diagnostics"] = {
            row["id"]: {
                k: row[k] for k in ("full_training", "support_contrast") if k in row
            }
            for row in q["trials"]
        }
    save_json(root / "prospective.json", snapshot)
    return snapshot
