"""Conservative, non-executing checks on fit_operator and displacement.

Facts concern finite real values on the defined branch. Bounds do not imply
nonempty masks, nonzero norms, numerical stability or a change in accuracy.
Only categorical fit probabilities have a positive maximum by contract.
"""

import ast
import math
from dataclasses import dataclass, replace

_INF = math.inf


@dataclass(frozen=True)
class _Value:
    low: float = -_INF
    high: float = _INF
    positive: bool = False
    probability: bool = False
    matrix: bool = False
    rank: tuple = ()
    fields: dict | None = None
    mask: bool = False
    guards: tuple = ()
    filtered: bool = False
    gate: bool = False
    norm: bool = False
    summed: object = None
    reversed_sum: bool = False
    locked: bool = False
    # Restricted grammar proving that no query-dependent gate reaches the output.
    form: str = "unknown"  # fixed, raw, norm
    dose: bool = False


def _number(node):
    if isinstance(node, ast.Constant) and type(node.value) in (float, int):
        return node.value if math.isfinite(node.value) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _number(node.operand)
        return -value if value is not None else None


def _key(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, str):
        return node.value


def _fixed(x):
    return _Value(x, x, x > 0, form="fixed")


def _meta(*args):
    return {
        "gate": any(v.gate for v in args),
        "filtered": any(v.filtered for v in args),
    }


def _order(a, b):
    """Compare ranks only within one sorted output and identical row slices."""
    if a.rank and b.rank and a.rank[:-1] == b.rank[:-1]:
        _, descending, _, i = a.rank
        j = b.rank[-1]
        if i is not None and j is not None:
            return (j - i) if descending else (i - j)


def _parts(node):
    return node.elts if isinstance(node, ast.Tuple) else [node]


def _monotone(x, transform):
    if not x.rank:
        return ()
    origin, descending, context, index = x.rank
    return ((origin, transform), descending, context, index)


class _Analysis:
    def __init__(self):
        self.results = {"errors": [], "warnings": [], "facts": []}
        self.env = {}
        self.phase = "fit"
        self.nonempty = []
        self.partial = set()
        self.user_functions = set()

    def note(self, kind, node, message):
        location = f"{self.phase} L{node.lineno}" if node is not None else self.phase
        text = f"{location} — {message}"
        if text not in self.results[kind]:
            self.results[kind].append(text)

    def unknown(self):
        self.partial.add(self.phase)
        return _Value()

    def value(self, node):
        if isinstance(node, ast.Name):
            return self.env.get(node.id, _Value())
        if (number := _number(node)) is not None:
            return _fixed(number)
        if isinstance(node, ast.Constant):
            return _Value(form="fixed")
        if isinstance(node, (ast.Tuple, ast.List, ast.Dict)):
            if isinstance(node, ast.Dict):
                fields = {
                    _key(k): self.value(v) for k, v in zip(node.keys, node.values)
                }
            else:
                fields = {i: self.value(v) for i, v in enumerate(node.elts)}
            return _Value(fields=fields, gate=any(v.gate for v in fields.values()))
        if isinstance(node, ast.Attribute):
            if node.attr == "values":
                return (self.value(node.value).fields or {}).get(0, _Value())
            if node.attr == "indices":
                return _Value(0)
            return _Value()
        if isinstance(node, ast.Subscript):
            return self.select(node)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            source = self.value(node.left)
            limit = self.value(node.comparators[0])
            strict = isinstance(node.ops[0], ast.Gt) and limit.low >= 0
            lower = isinstance(node.ops[0], ast.GtE) and limit.low > 0
            return _Value(
                0, 1, mask=True, gate=True, guards=(source,) if strict or lower else ()
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            x = self.value(node.operand)
            return _Value(-x.high, -x.low, **_meta(x), form=x.form, dose=x.dose)
        if isinstance(node, ast.BinOp):
            return self.binary(node, self.value(node.left), self.value(node.right))
        if isinstance(node, ast.Call):
            return self.call(node)
        return self.unknown()

    def select(self, node):
        parent = self.value(node.value)
        key = _key(node.slice)
        if parent.fields is not None and key in parent.fields:
            return parent.fields[key]
        if key is not None and parent.form == "fixed":
            return _Value(parent.low, parent.high, form="fixed", dose=parent.dose)
        parts = _parts(node.slice)
        masks = [
            self.value(p)
            for p in parts
            if isinstance(p, (ast.Name, ast.Compare, ast.BinOp))
        ]
        masks = [m for m in masks if m.mask]
        positive = parent.positive or any(parent is x for m in masks for x in m.guards)
        filtered = parent.filtered or any(
            all(m is not v for v in self.nonempty) for m in masks
        )
        rank = ()
        if parent.rank and parent.rank[-1] is None and len(parts) == 2:
            marker, desc, (count, axis), _ = parent.rank
            i = _number(parts[-1])
            row = parts[0]
            # An ellipsis selects the last axis, [:, i] the second. They
            # coincide for categorical probabilities, not for arbitrary h.
            last_axis = isinstance(row, ast.Constant) and row.value is Ellipsis
            selector = None
            if isinstance(row, ast.Name) and row.id in self.env:
                selector = self.bindings.get(row.id)
            elif (
                last_axis
                or _number(row) is not None
                or (
                    isinstance(row, ast.Slice)
                    and not (row.lower or row.upper or row.step)
                )
            ):
                selector = ast.dump(row)
            if (
                type(i) is int
                and 0 <= i < count
                and selector is not None
                and (parent.matrix or last_axis == (axis == -1))
            ):
                rank = (marker, desc, selector, i)
                positive |= parent.probability and desc and i == 0
        return _Value(
            parent.low,
            parent.high,
            positive,
            rank=rank,
            filtered=filtered,
            gate=parent.gate or bool(masks),
            norm=parent.norm,
        )

    def binary(self, node, a, b):
        op = node.op
        m = _meta(a, b)
        if isinstance(op, (ast.BitAnd, ast.BitOr)) and a.mask and b.mask:
            guards = a.guards + b.guards if isinstance(op, ast.BitAnd) else ()
            return _Value(0, 1, mask=True, gate=True, guards=guards)
        if isinstance(op, ast.Add):
            return _Value(a.low + b.low, a.high + b.high, **m)
        if isinstance(op, ast.Sub):
            if a is b:
                return _Value(0, 0, **m)
            lo, hi = a.low - b.high, a.high - b.low
            order = _order(a, b)
            if order is not None:
                if order <= 0:
                    hi = 0
                if order >= 0:
                    lo = 0
                self.note(
                    "facts",
                    node,
                    "Sorted top-k values fix the sign of this difference.",
                )
            return _Value(lo, hi, **m)
        if isinstance(op, ast.Div):
            return self.divide(node, a, b)
        if isinstance(op, ast.Pow) and b.low == b.high == 2:
            return _Value(0, **m)
        if isinstance(op, ast.Mult):
            form = "unknown"
            if a.form == "fixed" or b.form == "fixed":
                form = b.form if a.form == "fixed" else a.form
            meta = dict(**m, form=form, dose=a.dose or b.dose)
            if a is b:
                return _Value(0, **meta)
            if a.low == a.high == 0 or b.low == b.high == 0:
                return _Value(0, 0, **meta)
            if (a.low >= 0 and b.low >= 0) or (a.high <= 0 and b.high <= 0):
                return _Value(0, **meta)
            if (a.high <= 0 and b.low >= 0) or (a.low >= 0 and b.high <= 0):
                return _Value(high=0, **meta)
            return _Value(**meta)
        return self.unknown()

    def divide(self, node, a, b):
        if b.low == b.high == 0:
            self.note(
                "errors", node, "The denominator is identically zero on finite inputs."
            )
            return _Value()
        if b.low <= 0 <= b.high and not b.positive:
            risk = "A norm" if b.norm else "The denominator"
            self.note(
                "warnings",
                node,
                risk
                + " may be zero. Test a zero vector, a tie and a vanishing denominator.",
            )
        if b.reversed_sum and b.summed is a and a.high <= 0:
            self.note(
                "errors",
                node,
                "Sign reversal in self-normalization. A nonpositive sum is clamped to a positive denominator. The weights are nonpositive and cannot sum to one. Test two unequal probabilities.",
            )
        m = _meta(a, b)
        if b.low >= 0:
            order = _order(a, b)
            if order is not None and a.low >= 0:
                if order <= 0:
                    self.note(
                        "facts",
                        node,
                        "Sorted nonnegative top-k values give a ratio at most one wherever defined.",
                    )
                    return _Value(0, 1, **m)
                return _Value(1, **m)
            if a.low >= 0:
                return _Value(0, positive=a.positive or a.low > 0, **m)
            if a.high <= 0:
                return _Value(high=0, **m)
        if b.high <= 0:
            if a.low >= 0:
                return _Value(high=0, **m)
            if a.high <= 0:
                return _Value(0, **m)
        return _Value(**m)

    def call(self, node):
        if isinstance(node.func, ast.Attribute):
            name = node.func.attr
            owner = node.func.value
            while isinstance(owner, ast.Attribute):
                owner = owner.value
            function = isinstance(owner, ast.Name) and owner.id in {"torch", "np", "F"}
            args = node.args if function else [node.func.value, *node.args]
        elif isinstance(node.func, ast.Name):
            name, args = node.func.id, node.args
            if name in self.user_functions:
                return self.unknown()
        else:
            return self.unknown()
        kwargs = {k.arg: k.value for k in node.keywords}

        def arg(i, key):
            return args[i] if len(args) > i else kwargs.get(key)

        source = arg(0, "input")
        if source is None:
            return self.unknown()
        x = self.value(source)
        m = _meta(x)
        if name in {"float", "double", "clone", "detach", "contiguous", "item"}:
            return x
        if name in {"reshape", "view", "reshape_as", "flatten", "squeeze", "unsqueeze"}:
            return replace(
                x, probability=False, matrix=False, rank=(), summed=None, fields=None
            )
        if name in {"softmax", "log_softmax"}:
            dim = _number(arg(1, "dim"))
            if name == "log_softmax":
                return _Value(high=0, **m)
            return _Value(
                0, 1, probability=x.matrix and dim in (1, -1), matrix=x.matrix, **m
            )
        if name == "topk":
            k, dim = _number(arg(1, "k")), arg(2, "dim")
            largest, ordered = arg(3, "largest"), arg(4, "sorted")
            if (
                type(k) is not int
                or k < 1
                or (dim and _number(dim) not in (1, -1))
                or (
                    ordered
                    and not (
                        isinstance(ordered, ast.Constant) and ordered.value is True
                    )
                )
                or (
                    largest
                    and not (
                        isinstance(largest, ast.Constant)
                        and type(largest.value) is bool
                    )
                )
            ):
                return self.unknown()
            desc = largest is None or largest.value
            axis = -1 if dim is None else _number(dim)
            values = _Value(
                x.low,
                x.high,
                probability=x.probability,
                matrix=x.matrix,
                rank=(node, desc, (k, axis), None),
                **m,
            )
            return _Value(fields={0: values, 1: _Value(0)})
        if name in {"norm", "vector_norm", "matrix_norm", "abs", "square"}:
            norm = name.endswith("norm")
            form = "norm" if norm and x.form == "raw" else "unknown"
            return _Value(0, norm=norm, form=form, **m)
        if name in {"clamp", "clip", "clamp_min", "clamp_max"}:
            lo, hi = arg(1, "min"), arg(2, "max")
            if name == "clamp_max":
                lo, hi = None, arg(1, "max")
            low, high = -_INF, _INF
            if lo is not None and not (
                isinstance(lo, ast.Constant) and lo.value is None
            ):
                bound = self.value(lo)
                low = bound.low
                if not math.isfinite(low) or bound.high != low:
                    return self.unknown()
            if hi is not None and not (
                isinstance(hi, ast.Constant) and hi.value is None
            ):
                bound = self.value(hi)
                high = bound.high
                if not math.isfinite(high) or bound.low != high:
                    return self.unknown()
            if low > high:
                self.note(
                    "warnings",
                    node,
                    "Clamp bounds are reversed. Verify backend behavior on both sides of the interval.",
                )
                return self.unknown()
            locked = x.high <= low or x.low >= high or low == high
            if locked:
                self.note(
                    "facts",
                    node,
                    "This clamp is locked at a constant bound on every defined finite input.",
                )
                self.note(
                    "warnings",
                    node,
                    "A clamp removes all variation. Compare unequal margins and a tie before calling the step adaptive.",
                )
            reversed_sum = x.summed is not None and x.high <= 0 < low
            if reversed_sum:
                self.note(
                    "facts",
                    node,
                    "A nonpositive sum is always replaced by the positive clamp floor.",
                )
            return _Value(
                min(max(x.low, low), high),
                min(max(x.high, low), high),
                summed=x.summed,
                reversed_sum=reversed_sum,
                locked=locked,
                rank=_monotone(x, (low, high)),
                matrix=x.matrix,
                **m,
            )
        if name in {"log", "log2", "log10"}:
            if x.high <= 0:
                self.note(
                    "errors",
                    node,
                    "The logarithm has no positive input on its defined real branch.",
                )
                return _Value()
            if x.low <= 0 and not x.positive:
                self.note(
                    "warnings",
                    node,
                    "The logarithm may see zero or a negative value. Test a zero probability or underflow.",
                )
            if x.high <= 1:
                self.note(
                    "facts", node, "The logarithm is nonpositive wherever defined."
                )
                return _Value(high=0, rank=_monotone(x, name), matrix=x.matrix, **m)
            if x.low >= 1:
                return _Value(0, **m)
            return _Value(rank=_monotone(x, name), matrix=x.matrix, **m)
        if name in {"sum", "mean", "median", "amin", "amax", "quantile"}:
            if x.filtered and name != "sum":
                self.note(
                    "warnings",
                    node,
                    "A filtered reduction can receive an empty selection. Test a batch where no row passes the mask and verify the fallback.",
                )
            if name == "sum":
                return _Value(
                    0 if x.low >= 0 else -_INF,
                    0 if x.high <= 0 else _INF,
                    summed=x,
                    gate=x.gate,
                )
            return _Value(x.low, x.high, gate=x.gate)
        if name == "where" and len(args) == 3:
            mask, yes, no = x, self.value(args[1]), self.value(args[2])
            return _Value(min(yes.low, no.low), max(yes.high, no.high), gate=mask.mask)
        if name in {"ones_like", "zeros_like"}:
            return _fixed(1 if name == "ones_like" else 0)
        return self.unknown()

    def bind(self, target, val):
        if isinstance(target, ast.Name):
            self.env[target.id] = val
            self.bindings[target.id] = target
        elif isinstance(target, (ast.Tuple, ast.List)) and val.fields:
            for i, elt in enumerate(target.elts):
                self.bind(elt, val.fields.get(i, _Value()))
        else:
            self.unknown()

    def function(self, function, phase, state=None):
        self.phase = phase
        self.bindings = {
            a.arg: a for a in function.args.posonlyargs + function.args.args
        }
        names = list(self.bindings)
        self.env = {name: _Value() for name in names}
        if function.decorator_list or len(names) < 2:
            return self.unknown()
        if phase == "fit":
            self.env[names[1]] = _Value(0, 1, probability=True, matrix=True)
        else:
            cache = {}

            def fitted(v):
                if id(v) not in cache:
                    fields = (
                        {k: fitted(c) for k, c in v.fields.items()}
                        if v.fields
                        else None
                    )
                    cache[id(v)] = _Value(
                        v.low, v.high, fields=fields, form="fixed", dose=v.locked
                    )
                return cache[id(v)]

            self.env[names[0]] = fitted(state)
            self.env[names[1]] = _Value(form="raw")
        for s in function.body:
            if isinstance(s, (ast.Assign, ast.AnnAssign)):
                targets = s.targets if isinstance(s, ast.Assign) else [s.target]
                if any(
                    not isinstance(t, (ast.Name, ast.Tuple, ast.List)) for t in targets
                ):
                    return self.unknown()
                val = self.value(s.value)
                for t in targets:
                    self.bind(t, val)
            elif isinstance(s, ast.Return):
                return self.value(s.value)
            elif isinstance(s, (ast.Import, ast.ImportFrom)) or (
                isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
            ):
                continue
            elif (
                isinstance(s, ast.If)
                and not s.orelse
                and len(s.body) == 1
                and isinstance(s.body[0], ast.Return)
                and isinstance(s.test, ast.UnaryOp)
                and isinstance(s.test.op, ast.Not)
                and isinstance(s.test.operand, ast.Call)
                and isinstance(s.test.operand.func, ast.Attribute)
                and s.test.operand.func.attr == "any"
                and not s.test.operand.args
                and not s.test.operand.keywords
            ):
                self.nonempty.append(self.value(s.test.operand.func.value))
                self.partial.add(phase)
            else:
                return self.unknown()
        return self.unknown()

    def run(self, tree, claim):
        funcs = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                if node.name in funcs:
                    self.unknown()
                    return
                funcs[node.name] = node
        if "fit_operator" not in funcs or "displacement" not in funcs:
            self.unknown()
            return
        self.user_functions = set(funcs)
        x = self.function(funcs["fit_operator"], "fit")
        scope = claim.get("gate_scope")
        if x.gate:
            self.note(
                "facts",
                funcs["fit_operator"],
                "A fit-side mask or comparison feeds the fitted state.",
            )
        if scope in {"fit", "both"} and not x.gate:
            self.note(
                "warnings",
                None,
                "Fit gating is unverified. Compare an all-selected and an all-rejected batch.",
            )
        y = self.function(funcs["displacement"], "query", x)
        if y.gate:
            self.note(
                "facts",
                None,
                "A mask or comparison feeds the query displacement. Test both sides for actual activity.",
            )
        ungated = y.form in {"raw", "norm", "fixed"} and "query" not in self.partial
        if ungated:
            self.note(
                "facts",
                None,
                "The query output is fixed or scaled by the raw query or its norm. No query gate is applied.",
            )
            if scope in {"query", "both"}:
                self.note(
                    "errors",
                    None,
                    "Claimed query gating is absent from the returned displacement. Fit selection cannot gate individual queries.",
                )
            if y.dose:
                self.note(
                    "facts",
                    None,
                    "A locked fitted coefficient multiplies the query output.",
                )
                if claim.get("step_rule") == "adaptive":
                    self.note(
                        "errors",
                        None,
                        "The claimed adaptive step uses a locked coefficient. Query norm scaling does not restore the fitted coefficient's variation.",
                    )
        elif scope in {"query", "both"} and not y.gate:
            self.note(
                "warnings",
                None,
                "Query gating is unverified. Test one intended active and one inactive query with identical fitted state.",
            )
        if claim.get("step_rule") == "adaptive" and not (ungated and y.dose):
            self.note(
                "warnings",
                None,
                "Step adaptivity is unverified. Vary margins at fixed norm and compare the relative dose.",
            )


def review(code: str, *, claim: dict | None = None) -> dict:
    """Inspect tensor equations only. Never import or execute the submitted program."""
    check = _Analysis()
    try:
        tree = ast.parse(code)
        check.run(tree, claim or {})
    except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError):
        check.partial.add("source")
    if check.partial or not any(check.results.values()):
        check.results["warnings"].append(
            "Static coverage is incomplete. Test signs, tied probabilities, zero norms and empty masks with independent numerical witnesses."
        )
    return check.results
