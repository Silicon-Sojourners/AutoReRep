"""Audit the signed scalar potential on h+t*d without evaluating submitted code.

With fixed state and actual d, a polynomial of degree <= 2 has signed change
q(t)=a*t+b*t². Thus a=4*q(1/2)-q(1) and q'(1)=2*q(1)-a. Degrees are upper
bounds on real arithmetic, conditional on defined operations and scalar output.
"""

import ast
import math

import numpy as np


def _degree(node, env):
    def degree(x):
        return _degree(x, env)

    def fixed(x):
        if x is None or isinstance(x, ast.Constant):
            return True
        if isinstance(x, (ast.Tuple, ast.List, ast.Slice)):
            return all(
                fixed(c) for c in ast.iter_child_nodes(x) if not isinstance(c, ast.Load)
            )
        return degree(x) == 0

    if isinstance(node, ast.Name):
        return env[node.id]
    if (
        isinstance(node, ast.Constant)
        and type(node.value) in (int, float)
        and math.isfinite(node.value)
    ):
        return 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return degree(node.operand)
    if isinstance(node, ast.Attribute) and node.attr in {"T", "mT", "shape"}:
        d = degree(node.value)
        return 0 if node.attr == "shape" else d
    if isinstance(node, ast.Subscript):
        if not fixed(node.slice):
            raise ValueError
        return degree(node.value)
    if isinstance(node, ast.BinOp):
        if (
            isinstance(node.op, ast.Pow)
            and isinstance(node.right, ast.Constant)
            and node.right.value == 2
        ):
            return _square(node.left, env)
        a, b = degree(node.left), degree(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return max(a, b)
        if isinstance(node.op, (ast.Mult, ast.MatMult)):
            return a + b
        if isinstance(node.op, ast.Div) and b == 0:
            return a
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        raise TypeError
    fn = node.func.attr
    owner = node.func.value
    is_torch = isinstance(owner, ast.Name) and owner.id == "torch"
    args = node.args if is_torch else [owner, *node.args]
    if any(
        k.arg not in {"dim", "keepdim", "start_dim", "end_dim"} or not fixed(k.value)
        for k in node.keywords
    ):
        raise ValueError
    if (fn == "square" and len(args) == 1) or (
        fn == "pow"
        and len(args) == 2
        and isinstance(args[1], ast.Constant)
        and args[1].value == 2
    ):
        return _square(args[0], env)
    if fn in {"matmul", "mm", "bmm", "mv", "dot", "inner", "outer"} and len(args) == 2:
        return sum(map(degree, args))
    if (
        fn == "einsum"
        and is_torch
        and len(args) > 1
        and isinstance(args[0], ast.Constant)
    ):
        return sum(map(degree, args[1:]))
    if (
        fn == "linear"
        and isinstance(owner, ast.Name)
        and owner.id == "F"
        and len(node.args) in (2, 3)
    ):
        return max(
            sum(map(degree, node.args[:2])),
            degree(node.args[2]) if len(node.args) == 3 else 0,
        )
    if (
        fn
        in {
            "sum",
            "mean",
            "transpose",
            "t",
            "reshape",
            "flatten",
            "squeeze",
            "unsqueeze",
            "contiguous",
            "clone",
            "double",
            "trace",
            "numel",
            "size",
        }
        and args
        and all(map(fixed, args[1:]))
    ):
        d = degree(args[0])
        return 0 if fn in {"numel", "size"} else d
    raise ValueError


def _square(x, env):
    # Only the default Euclidean/Frobenius norm. Matrix spectral and l1 norms
    # are not quadratic after squaring.
    if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute):
        owner, fn = x.func.value, x.func.attr
        if fn in {"vector_norm", "norm"}:
            namespace = ast.unparse(owner)
            args = (
                x.args if namespace in {"torch", "torch.linalg"} else [owner, *x.args]
            )
            spectral = namespace == "torch.linalg" and fn == "norm"

            def allowed_order(value):
                return (
                    isinstance(value, ast.Constant)
                    and not spectral
                    and value.value == 2
                )

            if not (len(args) == 1 or len(args) == 2 and allowed_order(args[1])):
                raise ValueError
            if any(
                not (
                    isinstance(k.value, ast.Constant)
                    and k.arg in {"dim", "keepdim"}
                    or k.arg in {"p", "ord"}
                    and allowed_order(k.value)
                )
                for k in x.keywords
            ):
                raise ValueError
            x = args[0]
    return 2 * _degree(x, env)


def _classify(law):
    rows = law.get("potential")
    rows = [rows] if isinstance(rows, str) else rows
    if not isinstance(rows, list) or not rows:
        raise ValueError
    env = {"h": 1, "state": 0}
    for i, row in enumerate(rows):
        (statement,) = ast.parse(row.strip()).body
        if not isinstance(statement, (ast.Assign, ast.Return, ast.Expr)):
            raise TypeError
        expr = statement.value
        if i == len(rows) - 1:
            if (
                law.get("direction") == "increase"
                and isinstance(expr, ast.Call)
                and isinstance(expr.func, ast.Attribute)
                and expr.func.attr in {"max", "amax"}
                and not expr.keywords
            ):
                parent = expr.func.value
                args = (
                    expr.args
                    if isinstance(parent, ast.Name) and parent.id == "torch"
                    else [parent, *expr.args]
                )
                if len(args) == 1 and _degree(args[0], env) <= 1:
                    return "max_affine"
            degree = _degree(expr, env)
            if degree > 2:
                raise ValueError
            return ("constant", "affine", "quadratic")[degree]
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            raise ValueError
        target = statement.targets[0]
        if not isinstance(target, ast.Name) or target.id in {*env, "torch", "F"}:
            raise ValueError
        env[target.id] = _degree(expr, env)


def audit(law: dict, witness: np.ndarray, certificate: np.ndarray) -> dict:
    """Check emitted signed deltas, never infer predictive accuracy.

    Double-precision allowance is 1e-9 absolute plus 1e-7 of the largest term.
    Allow at least 64 storage epsilons on each scale for lower precision.
    This is a discrepancy diagnostic, not a roundoff theorem: the unreported
    absolute potential can cause cancellation when two large values are subtracted.
    """
    result = {
        "kind": "unknown",
        "checked": 0,
        "failures": 0,
        "warnings": [],
        "facts": [],
        "stationary_before_unit": 0,
        "turn_before_unit": 0,
    }
    try:
        result["kind"] = kind = _classify(law)
    except (
        KeyError,
        IndexError,
        ValueError,
        SyntaxError,
        AttributeError,
        TypeError,
        OverflowError,
        RecursionError,
    ):
        result["warnings"].append(
            "No analytic ray identity established. Use numerical derivative and finite-step checks."
        )
        return result
    if (
        witness.shape != certificate.shape
        or witness.shape[1:] != (5,)
        or not np.isfinite(certificate).all()
        or not np.isfinite(witness).all()
        or (witness < 0).any()
    ):
        raise ValueError("Expected paired finite geometry and signed certificates.")
    active = witness[:, 1] > 1e-7 * witness[:, 0]
    if not active.any():
        result["warnings"].append("No active displacements for the ray check.")
        return result
    slope, half, end = certificate[active, 2:].astype(float).T
    eps = 64 * np.finfo(certificate.dtype).eps if certificate.dtype.kind == "f" else 0
    with np.errstate(over="raise", invalid="raise"):
        scale = np.maximum.reduce([np.abs(slope), 4 * np.abs(half), np.abs(end)])
        tol = max(1e-9, eps) + max(1e-7, eps) * scale
        if kind == "max_affine":
            # A subgradient at a tie still supplies a valid supporting plane.
            residual = np.maximum.reduce(
                [np.zeros_like(end), slope - 2 * half, 2 * half - end]
            )
            result["facts"].append(
                "For an increasing maximum of affine scores, slope <= twice the half-step change <= the full change."
            )
        else:
            residual = np.abs(4 * half - end - slope)
            if kind in {"constant", "affine"}:
                residual = np.maximum(residual, np.abs(end - slope))
            if kind == "constant":
                residual = np.maximum(residual, np.abs(slope))
            result["facts"].append(
                "Fixed-state polynomial ray. Four times the half-step change minus the full change equals the initial signed derivative."
            )
            if kind == "quadratic":
                final = 2 * end - slope
                peaks = (slope > tol) & (final < -tol)
                troughs = (slope < -tol) & (final > tol)
                turns = (peaks | troughs) & (residual <= tol)
                result["stationary_before_unit"] = int(turns.sum())
                result["turn_before_unit"] = int((turns & peaks).sum())
                if turns.any():
                    t = slope[turns] / (slope[turns] - final[turns])
                    result["median_stationary_dose"] = float(np.median(t))
                    result["facts"].append(
                        "Interior stationary points describe this signed potential only. Compare smaller doses on the same rows."
                    )
    result.update(
        checked=len(end),
        failures=int((residual > tol).sum()),
        max_abs_residual=float(residual.max()),
        max_tolerance=float(tol.max()),
    )
    if result["failures"]:
        result["warnings"].append(
            "Ray residual exceeds tolerance. Check cancellation, derivative and executed displacement on the same rows."
        )
    return result
