"""Read the measured operator, never the mutable workspace or holdout arrays."""

import ast
import json
import re
from pathlib import Path


def _receipts(trial, folder):
    """registered.measure receives the trial source and writes its result to D*.json."""
    records = []
    conflicts = []
    did = trial["id"]
    if folder is not None and re.fullmatch(r"D\d+", did):
        root = Path(folder) / "private"
        for suffix, label in (("-protocol", "protocol"), ("", "receipt")):
            path = root / f"{did}{suffix}.json"
            if path.is_symlink() or root.is_symlink():
                continue
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                conflicts.append(f"Unreadable {label}.")
                continue
            fields = (
                "id",
                "hypothesis",
                "role",
                "entry",
                "code",
                "modules",
                "protocol",
            )
            if not isinstance(row, dict) or any(
                row.get(k) != trial.get(k) for k in fields
            ):
                conflicts.append(f"Trial source or assignment differs from {label}.")
                continue
            records.append(label)
    executions = trial["result"].get("executions") or []
    if any(row.get("returncode") != 0 for row in executions):
        conflicts.append("Incomplete or failed execution record.")
    return records, conflicts


def _reachable(tree):
    """Only inspect the host entry point and local helpers that it may call."""
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    used = set()
    queue = ["predict"]
    while queue:
        key = queue.pop()
        if key in used or key not in functions:
            continue
        used.add(key)
        fn = functions[key]
        yield fn
        for call in ast.walk(fn):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                queue.append(call.func.id)


def _mathline(node):
    """Keep short mathematical statements, stripping paths, comments and literals."""
    if any(
        isinstance(child, ast.Constant)
        and (
            (
                isinstance(child.value, (str, bytes))
                and child.value not in ("reflect", "nearest", "constant")
            )
            or isinstance(child.value, int)
            and abs(child.value) > 10**8
        )
        for child in ast.walk(node)
    ):
        return ""
    text = ast.unparse(node)
    if len(text) > 142 or re.search(
        r"(?i)token|secret|passw|apikey|api_key|credential|__|\w{25}", text
    ):
        return ""
    text = re.sub(r"\b(?:np|numpy|torch)(?:\.linalg)?\.", "", text)
    text = re.sub(r", dtype=\w+", "", text).replace(" * ", "·").replace(" ** ", "^")
    return text.replace(" = ", " ← ")


def _column_check(line, layout, issues, checks):
    # Resolve only full input arrays. Helper slices on a preselected array may
    # have a different last column and must not be resolved against this width.
    width = re.search(r"\[\w+\s*,\s*(\d+)\s*\]", layout)
    tail = re.search(r"\b([XQ])\[:, -(\d+):\]\.mean\(", line)
    if not width or not tail:
        return
    end = int(width[1])
    start = max(0, end - int(tail[2]))
    for lo, hi, words in re.findall(
        r"\b(\d+):(\d+)\s+(?:are |is )?([^.,;\n]+)", layout
    ):
        if int(lo) <= start < end <= int(hi):
            label = (
                "predicted values"
                if re.search(r"forecast|predict|logit", words, re.IGNORECASE)
                else "check input layout"
            )
            issues.append(
                f"Tail mean uses input columns [{start},{end}), entirely within "
                f"{lo}:{hi} ({label}). Check the proposed input source."
            )
            item = {
                "code": "tail_slice",
                "start": start,
                "stop": end,
                "block_start": int(lo),
                "block_stop": int(hi),
                "meaning": label,
            }
            if item not in checks:
                checks.append(item)
            break


def _bindings(fn, checks):
    """A syntactic initialization is not a fitted coefficient, even if literal."""
    writes = {}
    for statement in ast.walk(fn):
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, (ast.AugAssign, ast.AnnAssign)):
            targets = [statement.target]
        else:
            continue
        for target in targets:
            for name in ast.walk(target):
                if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                    writes.setdefault(name.id, []).append(statement)
    scalars = {}
    init = set()
    updates = []
    for variable, assignments in writes.items():
        first, *rest = sorted(assignments, key=lambda v: v.lineno)
        if first not in fn.body or not isinstance(first, ast.Assign):
            continue
        if not (
            isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, (int, float))
        ) and not (
            isinstance(first.value, ast.Call)
            and isinstance(first.value.func, ast.Attribute)
            and first.value.func.attr in {"linspace", "arange"}
        ):
            continue
        if not _mathline(first):
            continue
        if not rest:
            if isinstance(first.value, ast.Constant):
                scalars[variable] = first.value.value
            continue
        last = rest[-1]
        init.add(first.lineno)
        checks.append(
            {
                "code": "reassigned",
                "variable": variable,
                "initial_line": first.lineno,
                "update_line": last.lineno,
            }
        )
        change = _mathline(last)
        updates.append(
            (
                last.lineno,
                f"{change or variable} (updates L{first.lineno}; fitted value unknown)",
            )
        )
    return scalars, init, updates


def _scan(trial, layout, issues, checks):
    code = trial.get("code")
    if not isinstance(code, str) or not code.strip():
        issues.append(
            "Missing measured source. Do not infer implementation from the proposal."
        )
        return []
    try:
        functions = list(_reachable(ast.parse(code)))
    except (SyntaxError, ValueError, RecursionError):
        functions = []
    if not functions:
        issues.append("No inspectable predict entry point. Implementation unresolved.")
        return []
    proposal = str(trial.get("derivation", "")) + " " + str(trial.get("formula", ""))
    rates = []
    facts = []
    for fn in functions:
        scalar, initial, updates = _bindings(fn, checks)
        facts[:0] = updates
        for node in sorted(ast.walk(fn), key=lambda v: getattr(v, "lineno", 0)):
            if not isinstance(node, (ast.Assign, ast.AugAssign, ast.Return)):
                continue
            line = _mathline(node)
            if not line or len(line) > 112 or node.lineno in initial:
                continue
            _column_check(line, layout, issues, checks)
            if match := re.search(r"\(1(?:\.0)? - (\w+)\)·[^+]+ \+ \1·.*eye\(", line):
                rates.append(scalar.get(match[1], match[1]))
            if indexed := re.search(r"(\w+)\[y\] - (\w+)\[y\]", line):
                checks.append(
                    {
                        "code": "label_index",
                        "line": node.lineno,
                        "indices": "y",
                        "left": indexed[1],
                        "right": indexed[2],
                    }
                )
                issues.append(
                    f"Check row indexing: {line}. Both operands use y as indices. A sample matrix indexed by class IDs would repeat rows."
                )
            if re.search(
                r"← (?:asarray\(\w+\)|zeros|empty|list\(|len\(|\w+\.shape)", line
            ):
                continue
            if not re.search(
                r"[·^@]|[-+/]=|(?:argmax|mean|clip|power|trace|eigh|maximum|log|inv|linspace|arange|norm|filter|median)\(|[:,] [:\d-]|← -?[\d.]+$|\] - \w+\[",
                line,
            ):
                continue
            facts.append((node.lineno, line))
    if rates:
        facts.insert(
            0,
            (
                0,
                f"Shrinkage assignment sites: {len(rates)}; coefficients {', '.join(map(str, rates))}.",
            ),
        )
        if len(rates) == 1 and re.search(
            r"(?i)two estimators|heavily shrunk|blend.+estimator", proposal
        ):
            checks.append(
                {"code": "shrinkage", "count": len(rates), "coefficient": rates[0]}
            )
            issues.append(
                f"Only one explicit shrinkage site ({rates[0]}). An equivalent weighted formula does not show two estimators ran."
            )
    if (
        re.search(r"(?i)class[- ]balanced weight", proposal)
        and any(re.search(r"(\w+)\.T @ \1$", line) for _, line in facts)
        and any("/= float(n)" in line for _, line in facts)
    ):
        checks.append({"code": "sample_weighting", "divisor": "n"})
        issues.append(
            "Scatter is summed then divided by n. Do not claim class-balanced weighting without a separate weighting step."
        )
    if trial.get("modules"):
        issues.append("External helper bodies not traced; entry-point operations only.")
    selected = []
    seen = set()
    for number, math in facts:
        if math in seen:
            continue
        seen.add(math)
        fact = f"L{number}: {math}" if number else math
        if sum(map(len, selected)) + len(fact) > 680:
            break
        selected.append(fact)
    return selected


def design_facts(s, folder=None):
    """Compact, English, citation-local implementation facts. Never execute user code."""
    result = {}
    layout = (s.get("project") or {}).get("data_note") or ""
    for trial in (s.get("study_results") or {}).get("trials", []):
        if not trial.get("result") or not trial.get("id"):
            continue
        records, issues = _receipts(trial, folder)
        conflict = bool(issues)
        checks = []
        steps = [] if conflict else _scan(trial, layout, issues, checks)
        basis = "Static scan of measured trial. Initial values are not fitted values."
        if records:
            basis += " Source matches " + " and ".join(records) + "."
        result[trial["id"]] = {
            "basis": basis,
            "conflict": conflict,
            "steps": steps,
            "checks": checks,
            "issues": list(dict.fromkeys(issues)),
        }
    return result
