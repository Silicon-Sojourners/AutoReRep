"""Read successful, numbered observation commands. Never execute probe text."""

import ast
import math
import re
import shlex

from .cycle import failed_probe
from .repo_views import scrub

_NUM = re.compile(r"(?<![\w.])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?(?!\w)")
_METRIC = re.compile(
    r"\b(?:acc(?:uracy)?|(?:cross[_ -]?)?entropy|ce|loss|mae|mse|rmse|m?iou|"
    r"\w{1,10}iou|precision|recall|fg|bg|f1|auc|corr|slope|std|mean|"
    r"range|norms?|unnorm|variance|median|bias|min|max|error|score|top[_ -]?[15])\b",
    re.IGNORECASE,
)


def _inline(command):
    """Only inspect a Python invocation whose source is actually in the record."""
    try:
        args = shlex.split(command)
        for i, arg in enumerate(args[:-2]):
            if (
                re.fullmatch(r"(?:.*/)?python(?:3(?:\.\d+)?)?", arg)
                and args[i + 1] == "-c"
            ):
                return ast.parse(args[i + 2])
    except (SyntaxError, ValueError, RecursionError):
        pass
    return None


def _name(call):
    return getattr(call.func, "attr", getattr(call.func, "id", ""))


def _print_columns(tree, readings):
    """Keep bindings between aggregate labels and indexed values of the same array."""
    columns = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _name(node) != "print":
            continue
        for label, value in zip(node.args, node.args[1:], strict=False):
            name = getattr(label, "value", None)
            if not isinstance(name, str) or not re.fullmatch(
                r"[A-Za-z][\w ]{0,20}", name
            ):
                continue
            if not any(re.search(rf"\b{re.escape(name)}\s+[-\d]", r) for r in readings):
                continue
            # Restrict to array reductions and indexed scalars. Do not copy paths,
            # string literals, arbitrary function calls or model-generated comments.
            expr = ast.unparse(value)
            if re.fullmatch(
                r"\(?[A-Za-z]\w{0,9}(?:\[[a-z]\])?(?: [<>]=? \d(?:\.\d+)?)?\)?(?:\.mean\(\))?(?:\.round\(\d\))?",
                expr,
            ) and ("[" in expr or ".mean()" in expr):
                columns.append(f"{name} = {expr}")
    return "Printed columns: " + "; ".join(columns[:8]) if columns else ""


def _math(tree, output, finding, facts):
    """Check the operand of a negative log, not a normalization elsewhere."""
    operations, issues = facts["operations"], facts["issues"]
    normalized, raw, checked = set(), False, False
    residual_fit = False
    residuals = {}
    nodes = sorted(
        ast.walk(tree),
        key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)),
    )
    for node in nodes:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            target, value = node.targets[0].id, node.value
            normalized.discard(target)
            residuals.pop(target, None)
            if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Sub):
                residuals[target] = ast.dump(value.right)
            if isinstance(value, ast.Call) and _name(value) == "softmax":
                normalized.add(target)
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Div):
            v = node.value
            if (
                isinstance(node.target, ast.Name)
                and isinstance(v, ast.Call)
                and _name(v) == "sum"
                and isinstance(v.func, ast.Attribute)
                and getattr(v.func.value, "id", None) == node.target.id
            ):
                normalized.add(node.target.id)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            call = next(
                (
                    n
                    for n in ast.walk(node.operand)
                    if isinstance(n, ast.Call)
                    and _name(n) == "log"
                    and n.args
                    and isinstance(n.args[0], ast.Subscript)
                ),
                None,
            )
            if call:
                base = call.args[0].value
                if (
                    getattr(base, "id", None) in normalized
                    or isinstance(base, ast.Call)
                    and _name(base) == "softmax"
                ):
                    checked = True
                else:
                    raw = True
        elif isinstance(node, ast.Call) and _name(node) == "lstsq":
            operations.append("Least-squares coefficients, not raw prediction errors.")
            if len(node.args) > 1:
                response = node.args[1]
                name = getattr(getattr(response, "value", response), "id", None)
                if (
                    name in residuals
                    and list(residuals.values()).count(residuals[name]) > 1
                ):
                    residual_fit = True
                    operations.append(
                        "The response is a difference from a shared reference. Do not describe a regression on raw levels."
                    )
        elif isinstance(node, ast.Call) and _name(node) in ("KFold", "StratifiedKFold"):
            count = (
                node.args[0]
                if node.args
                else next((k.value for k in node.keywords if k.arg == "n_splits"), None)
            )
            if isinstance(count, ast.Constant) and isinstance(count.value, int):
                operations.append(
                    f"{count.value}-fold probe; keep separate from the audited comparison."
                )
    if residual_fit:
        # Retain the printed index, not a guessed one-based horizon.
        groups, slopes = [], []
        for line in output.splitlines():
            if re.fullmatch(r"\d+\s+slope\s+\[[^]]+\]\s*", line):
                values = list(map(float, _NUM.findall(line)))
                if len(values) == 3 and all(map(math.isfinite, values)):
                    groups.append(int(values[0]))
                    slopes.append(values[2])
        facts["checks"].append(
            {
                "code": "residual_regression",
                "groups": groups[:32],
                "slopes": slopes[:32],
            }
        )
    if checked:
        operations.append(
            "Negative log of indexed scores after softmax or division by their sum."
        )
    if raw:
        operations.append(
            "Direct negative log of indexed scores. No class-probability normalization verified."
        )
        if re.search(
            r"\b(?:ce|cross[-_ ]?entropy|nll)\b|交叉熵", finding, re.IGNORECASE
        ):
            facts["checks"].append({"code": "unnormalized_log"})
            issues.append(
                "Do not label this score cross-entropy or compare it to normalized CE. Feature normalization does not normalize class probabilities."
            )


def _uses_last_column(tree, score):
    """Trace simple assignments feeding the printed loss, ignoring other probes."""
    needed = {n.id for n in ast.walk(score) if isinstance(n, ast.Name)}
    sources = [score]
    steps = [
        s
        for s in ast.walk(tree)
        if isinstance(s, ast.Assign) and s.lineno <= score.lineno
    ]
    for step in sorted(steps, key=lambda s: (s.lineno, s.col_offset), reverse=True):
        key = getattr(step.targets[0], "id", None)
        if key in needed:
            needed.discard(key)
            needed.update(n.id for n in ast.walk(step.value) if isinstance(n, ast.Name))
            sources.append(step.value)
    return any(
        isinstance(n, ast.Subscript)
        and isinstance(n.slice, ast.Tuple)
        and len(n.slice.elts) == 2
        and ast.unparse(n.slice.elts[-1]) == "-1"
        for source in sources
        for n in ast.walk(source)
    )


def _grid(tree, output, finding, facts):
    """Identify a printed (group, parameter, mean absolute error) sweep."""
    for call in ast.walk(tree):
        if (
            not isinstance(call, ast.Call)
            or _name(call) != "print"
            or len(call.args) != 3
        ):
            continue
        functions = {
            _name(n) for n in ast.walk(call.args[-1]) if isinstance(n, ast.Call)
        }
        if not {"abs", "mean"} <= functions:
            continue
        rows = {}
        for line in output.splitlines():
            parts = line.split()
            if (
                len(parts) == 3
                and parts[0].isdigit()
                and all(_NUM.fullmatch(x) for x in parts)
            ):
                group, arg, score = map(float, parts)
                if all(map(math.isfinite, (group, arg, score))):
                    rows.setdefault(int(group), []).append((score, arg))
        if not rows or len(rows) > 16 or any(len(g) < 2 for g in rows.values()):
            continue
        facts["operations"].append(
            "MAE sweep. Only printed groups are supported; minima are on the sampled grid."
        )
        groups, weights = [], []
        for group, pairs in rows.items():
            best = min(pairs)[0]
            args = [a for v, a in pairs if v == best]
            groups.extend([group] * len(args))
            weights.extend(args)
            facts["readings"].append(
                f"Group {group}: minimum {best:g} at {args[:4]} ({len(pairs)} points)."
            )
            if len(args) == 1 and re.search(
                rf"<\s*{re.escape(str(args[0]))}\s+[a-zA-Z]?{group}\b", finding
            ):
                facts["issues"].append(
                    f"Group {group}: the minimizing parameter equals {args[0]:g}, not less."
                )
        if max(rows) - min(rows) + 1 > len(rows) and re.search(
            r"\b(?:all|every|each)\b", finding, re.IGNORECASE
        ):
            facts["issues"].append(
                f"Only indices {sorted(rows)} were scanned. No claim about every index."
            )
        last_column = _uses_last_column(tree, call.args[-1])
        if last_column:
            facts["operations"].append(
                "The probe uses a single last-column value, not a temporal average."
            )
        for assign in (a for a in ast.walk(tree) if isinstance(a, ast.Assign)):
            expr = ast.unparse(assign.value)
            if (
                re.fullmatch(r"\w+ \* \w+ \+ \(1(?:\.0)? - \w+\) \* \w+", expr)
                and isinstance(assign.targets[0], ast.Name)
                and assign.targets[0].id
                in {n.id for n in ast.walk(call.args[-1]) if isinstance(n, ast.Name)}
            ):
                facts["operations"].append("Swept mixture: " + expr)
        if len(groups) <= 64:
            facts["checks"].append(
                {
                    "code": "grid_minima",
                    "groups": groups,
                    "weights": weights,
                    "last_column": last_column,
                }
            )
        if last_column and re.search(
            r"\d+[- ](?:day|step).*?mean", finding, re.IGNORECASE
        ):
            facts["issues"].append(
                "The sweep indexes the last column directly. The claimed window mean is not verified."
            )
        break


def _readings(output, finding, facts):
    """Keep bounded scientific summaries and cited rows, never whole sample tables."""
    readings = facts["readings"]
    cited = set(
        re.findall(
            r"\b(?:image|row|index|sample|case)\s*#?(\d+)\b", finding, re.IGNORECASE
        )
    )
    numbers = []
    for line in scrub(output).splitlines():
        if (
            len(line) > 180
            or not _METRIC.search(line)
            or not _NUM.search(line)
            or not re.fullmatch(r"[\w.,\[\]() +%:=\-/]+", line, re.ASCII)
            or re.search(
                r"(?i)(?:password|secret|token|key|redacted|file|path|patient|users?|https?|[/\\]\w+[/\\]|\w\.[a-z])",
                line,
            )
        ):
            continue
        index = re.match(r"^(\d+)\s", line)
        if index and index[1] not in cited and not re.match(r"^\d+\s+slope\b", line):
            continue
        numbers.extend(map(float, _NUM.findall(line)))
        if len(readings) < 12:
            readings.append(_NUM.sub(lambda m: f"{float(m[0]):.7g}", line)[:145])
    # Rounding to the stated precision is allowed. Missing numbers can come
    # from another experiment; absence here is not evidence they are false.
    if numbers or readings:
        numbers.extend(float(v) for r in readings for v in _NUM.findall(r))
        absent = []
        for term in _NUM.findall(finding):
            if "." not in term or "e" in term.lower() or len(term) > 15:
                continue
            tolerance = 0.500001 * 10 ** -len(term.split(".")[1])
            if not any(abs(float(term) - v) <= tolerance for v in numbers):
                absent.append(term)
        if absent:
            facts["checks"].append(
                {"code": "unmatched_values", "values": list(map(float, absent[:5]))}
            )
            facts["issues"].append(
                f"Not reproduced by this probe's labeled readings: {', '.join(absent[:5])}. Verify separately or omit."
            )


def _scope(r, facts):
    """A preliminary readout does not replace the formal baseline."""
    metric = r.get("metric")
    trials = r.get("trials") or []
    if not metric or not trials:
        return
    baseline = (trials[0].get("result") or {}).get("baseline")
    if not isinstance(baseline, (int, float)):
        return
    for row in facts["readings"]:
        match = re.search(
            rf"\b{re.escape(metric)}\s*[:=]?\s*(\d+\.\d+)", row, re.IGNORECASE
        )
        if not match:
            continue
        unit = r.get("unit")
        scale = 100 if unit == "%" and baseline > 1 and float(match[1]) <= 1 else 1
        value = float(match[1]) * scale
        tolerance = scale * 0.500001 * 10 ** -len(match[1].split(".")[1])
        if abs(value - baseline) > tolerance:
            facts["checks"].append(
                {
                    "code": "aggregation",
                    "metric": metric,
                    "unit": unit or "",
                    "observed": value,
                    "official": baseline,
                }
            )
            facts["issues"].append(
                f"Preliminary {metric} {match[1]} differs from the audited fit baseline ({baseline:.7g} {unit or ''}). Keep their scopes separate."
            )
        break


def probe_facts(s):
    commands = s.get("commands") or []
    result = {}
    for obs in (s.get("grounding") or {}).get("observations", []):
        num = obs.get("command")
        if num is None or not obs.get("id"):
            continue
        cmd = commands[num - 1] if type(num) is int and 0 < num <= len(commands) else {}
        facts = result[obs["id"]] = {
            "command": num,
            "checks": [],
            "issues": [],
            "operations": [],
            "readings": [],
            "conflict": False,
        }
        output = cmd.get("output") or ""
        if cmd.get("returncode") != 0 or not output.strip() or failed_probe(cmd):
            facts["issues"].append(
                "Missing, failed or empty probe. No quantitative support."
            )
            facts["conflict"] = True
            continue
        tree = _inline(cmd.get("command") or "")
        finding = obs.get("finding") or ""
        if tree:
            _math(tree, output, finding, facts)
            _grid(tree, output, finding, facts)
        _readings(output, finding, facts)
        if tree and (columns := _print_columns(tree, facts["readings"])):
            facts["operations"].append(columns)
        _scope(s.get("study_results") or {}, facts)
        facts["operations"] = list(dict.fromkeys(facts["operations"]))[:5]
        facts["issues"] = facts["issues"][:6]
        facts["conflict"] = not facts["readings"]
        if facts["conflict"]:
            facts["issues"].append(
                "No attributable metric was recovered from stored stdout."
            )
    return result
