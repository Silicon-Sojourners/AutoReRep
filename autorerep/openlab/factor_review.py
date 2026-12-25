"""Conditional tensor identities for fit/query code. Never evaluate candidate source."""

import ast
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class _Matrix:
    kind: str = "unknown"
    origin: object = field(default_factory=object)
    transposed: bool = False
    grouping: object = None

    def transpose(self):
        return replace(self, transposed=not self.transposed)


def _literal(node):
    if isinstance(node, ast.Constant):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) is int
    ):
        return -node.operand.value


def review(code: str) -> dict:
    """Conventions are relative to a canonical lower factor L, even for upper=True."""
    out = {"errors": [], "warnings": [], "facts": []}
    env = {}

    def note(kind, node, text):
        message = f"L{node.lineno} — {text}"
        if message not in out[kind]:
            out[kind].append(message)

    def solve(node, factor, rhs, opts, triangular):
        if factor.kind in {"basis", "root"} and triangular:
            note(
                "facts",
                node,
                "An eigenvector factor has no general triangular structure.",
            )
            note(
                "warnings",
                node,
                "Triangular solve on an eigenvector factor ignores entries. "
                "For eigenvalues (1,4) with swapped axes, R = [[0,2],[1,0]] is invertible "
                "but both triangular parts are singular. Use a dense solve on R then R.T "
                "for (R R.T)^-1, or obtain a Cholesky factor first.",
            )
        if factor.kind != "chol" or opts.get("unitriangular", False) is not False:
            return
        if triangular and opts.get("upper") is not factor.transposed:
            if type(opts.get("upper")) is bool:
                note(
                    "warnings",
                    node,
                    "Triangle flag disagrees with the Cholesky orientation. "
                    "For L=[[1,0],[1,1]], solving L against (1,0) using only the upper "
                    "triangle gives (1,0) instead of (1,-1). Match upper to the factor.",
                )
            return
        if opts.get("left", True) is not True:
            return
        if rhs.origin is factor.origin and not rhs.transposed:
            if rhs.kind == "upper-solve" and not factor.transposed:
                note(
                    "facts",
                    node,
                    "Column RHS solved first with L.T then L applies (L.T L)^-1.",
                )
                note(
                    "warnings",
                    node,
                    "If the intended precision is (L L.T)^-1, solve L first, then L.T. "
                    "For L=[[1,0],[1,1]] and b=(1,0), reversed order gives (1,-1), "
                    "while the covariance precision gives (2,-1). State the intended metric.",
                )
            if rhs.kind == "lower-solve" and factor.transposed:
                note(
                    "facts",
                    node,
                    "Column RHS solved first with L then L.T applies (L L.T)^-1.",
                )
        return _Matrix(
            "upper-solve" if factor.transposed else "lower-solve", factor.origin
        )

    def value(n):
        if isinstance(n, ast.Name):
            return env.get(n.id, _Matrix())
        if isinstance(n, (ast.Tuple, ast.List)):
            return {i: value(e) for i, e in enumerate(n.elts)}
        if isinstance(n, ast.Dict):
            return {_literal(k): value(e) for k, e in zip(n.keys, n.values)}
        if isinstance(n, ast.Subscript):
            parent, key = value(n.value), _literal(n.slice)
            if isinstance(parent, dict) and key is not None:
                return parent.get(key, _Matrix())
        if isinstance(n, ast.Attribute) and n.attr in {"T", "mT"}:
            a = value(n.value)
            if isinstance(a, _Matrix):
                return a.transpose()
        if isinstance(n, ast.BinOp):
            a, b = value(n.left), value(n.right)
            if (
                not isinstance(a, _Matrix)
                or not isinstance(b, _Matrix)
                or a.origin is not b.origin
            ):
                return _Matrix()
            if isinstance(n.op, ast.MatMult):
                if a.kind == "basis" and b.kind == "diagonal-root":
                    return _Matrix("root", a.origin)
                if (
                    a.kind == b.kind
                    and a.grouping is b.grouping
                    and a.transposed
                    and not b.transposed
                ):
                    return _Matrix(
                        "group-gram" if a.kind == "sums" else "gram", a.origin
                    )
            if isinstance(n.op, ast.Mult) and a.kind == "basis" and b.kind == "sqrt":
                return _Matrix("root", a.origin)
            if (
                isinstance(n.op, ast.Sub)
                and a.kind == "gram"
                and b.kind == "group-gram"
            ):
                note(
                    "facts",
                    n,
                    "The unweighted Gram of accumulated rows is subtracted from the raw Gram matrix.",
                )
                note(
                    "warnings",
                    n,
                    "If each row belongs to one group, pooled within-group scatter is "
                    "X.T X - S.T diag(1/n_g) S for group sums S and positive counts n_g. "
                    "Groups [1,3] and [2] give 14-20=-6 without count normalization, "
                    "versus 14-12=2 after weighting. Exclude empty groups before division.",
                )
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            return call(n) or _Matrix()
        return _Matrix()

    def call(n):
        name = n.func.attr
        owner = ast.unparse(n.func.value)
        tensor = owner not in {"torch", "torch.linalg"}
        args = [n.func.value, *n.args] if tensor else n.args
        opts = {kw.arg: _literal(kw.value) for kw in n.keywords}
        if None in opts or "out" in opts:
            return
        if (
            not tensor
            and name == "cholesky"
            and len(args) == 1
            and type(opts.get("upper", False)) is bool
        ):
            return _Matrix("chol", transposed=opts.get("upper", False))
        if owner == "torch.linalg" and name == "eigh":
            vals = _Matrix("spectrum")
            return {0: vals, 1: _Matrix("basis", vals.origin)}
        if name in {"zeros", "zeros_like", "new_zeros"}:
            return _Matrix("zeros")
        if not args or not isinstance(a := value(args[0]), _Matrix):
            return
        if name in {"double", "float", "clone", "contiguous", "detach", "to"}:
            return a
        if name == "t" or (
            name == "transpose" and set(map(_literal, args[1:])) in ({0, 1}, {-2, -1})
        ):
            return a.transpose()
        if name == "sqrt" and a.kind == "spectrum":
            return _Matrix("sqrt", a.origin)
        if name in {"clamp", "clamp_min", "clip"} and a.kind == "spectrum":
            return a
        if name in {"diag", "diag_embed"} and a.kind == "sqrt":
            return _Matrix("diagonal-root", a.origin)
        if (
            name in {"scatter_add", "index_add", "scatter_add_", "index_add_"}
            and len(args) == 4
            and a.kind == "zeros"
        ):
            src = value(args[3])
            if (
                _literal(args[1]) == 0
                and isinstance(src, _Matrix)
                and not src.transposed
                and opts.get("alpha", 1) == 1
            ):
                return _Matrix("sums", src.origin, grouping=n)
        if (
            owner == "torch.linalg"
            and name in {"solve", "solve_triangular"}
            and len(args) == 2
        ):
            rhs = value(args[1])
            if isinstance(rhs, _Matrix):
                return solve(n, a, rhs, opts, name == "solve_triangular")

    def function(fn, state):
        env.clear()
        args = fn.args.posonlyargs + fn.args.args
        for arg in args:
            env[arg.arg] = _Matrix()
        if state is not None and args:
            env[args[0].arg] = state
        for step in fn.body:
            if isinstance(step, ast.Return):
                return value(step.value)
            if isinstance(step, ast.Expr) and isinstance(step.value, ast.Call):
                method = step.value.func
                if (
                    isinstance(method, ast.Attribute)
                    and isinstance(method.value, ast.Name)
                    and method.attr.endswith("_")
                ):
                    env[method.value.id] = value(step.value)
                continue
            if isinstance(step, ast.Assign) and len(step.targets) == 1:
                target, val = step.targets[0], value(step.value)
                if isinstance(target, ast.Name):
                    env[target.id] = val
                    continue
                if isinstance(target, (ast.Tuple, ast.List)) and isinstance(val, dict):
                    for i, item in enumerate(target.elts):
                        if isinstance(item, ast.Name):
                            env[item.id] = val.get(i, _Matrix())
                    continue
            for item in ast.walk(step):
                if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store):
                    env.pop(item.id, None)
        return _Matrix()

    try:
        funcs = {
            f.name: f for f in ast.parse(code).body if isinstance(f, ast.FunctionDef)
        }
        state = (
            function(funcs["fit_operator"], None) if "fit_operator" in funcs else None
        )
        for name, fn in funcs.items():
            if name != "fit_operator":
                function(
                    fn,
                    state
                    if name in {"displacement", "energy", "field", "coefficient"}
                    else None,
                )
    except (SyntaxError, ValueError, TypeError, RecursionError, OverflowError):
        out["warnings"].append(
            "Factor analysis is incomplete. Check a nonsymmetric triangular factor by hand."
        )
    return out
