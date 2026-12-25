"""A signed local potential, separate from the program that edits the model.

Only render source on the host. The original training worker differentiates the
registered potential and checks the finite, *executed* step, including its gate.
No inference about accuracy follows from satisfying this contract.
"""

import ast
from pathlib import Path

import numpy as np

from .derivation import program
from .direction_validation import _equations, witness_source
from .math_invariants import review


def _bindings(rows, scope):
    """Lower repeated local assignments to fresh names without mutating the law.

    Only support straight-line equations. The normal compiler still validates
    every definition. Expressions with nested scopes keep its original rules.
    """
    trees = [ast.parse(line.strip()) for line in rows]
    symbols = [n for tree in trees for n in ast.walk(tree)]
    if any(isinstance(n, (ast.Lambda, ast.NamedExpr)) for n in symbols):
        return rows
    local = {
        n.id
        for item in symbols
        if isinstance(item, ast.comprehension)
        for n in ast.walk(item.target)
        if isinstance(n, ast.Name)
    }
    reserved = {n.id for n in symbols if isinstance(n, ast.Name)}
    seen = set(scope)
    bound = {}
    result = []
    for i, tree in enumerate(trees):
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                node.id = bound.get(node.id, node.id)
        if (
            len(tree.body) == 1
            and isinstance(stmt := tree.body[0], ast.Assign)
            and len(stmt.targets) == 1
        ):
            lhs = stmt.targets[0]
            targets = lhs.elts if isinstance(lhs, (ast.Tuple, ast.List)) else [lhs]
            for name in targets:
                if not isinstance(name, ast.Name):
                    break
                ident = name.id
                if ident in seen:
                    if ident in local:
                        return rows
                    alias = f"_eq_{i}_{ident}"
                    while alias in reserved:
                        alias += "_"
                    reserved.add(alias)
                    name.id = bound[ident] = alias
                seen.add(ident)
        if (
            len(tree.body) == 1
            and i + 1 < len(trees)
            and isinstance(stmt := tree.body[0], ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and stmt.value.func.attr
            in {"index_add_", "scatter_add_", "scatter_reduce_", "index_copy_"}
        ):
            name = f"_update_{i}"
            while name in reserved:
                name += "_"
            result.append(f"{name} = {ast.unparse(stmt.value)}")
            continue
        result.append(ast.unparse(tree))
    return result


class _BatchIndex(ast.NodeTransformer):
    """Indexing by a zero-dimensional tensor otherwise calls item() in vmap.

    For a known floating tensor T and a scalar global argmin/argmax index i,
    T[i] = T.index_select(0, i.reshape(1)).squeeze(0). Keep the raw declaration.
    No change to arbitrary subscripts, dimension-specific or boolean indexing.
    """

    def visit_Subscript(self, node):
        self.generic_visit(node)
        value = node.value
        idx = node.slice
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr in {"double", "float", "to"}
            and isinstance(idx, ast.Call)
            and isinstance(idx.func, ast.Attribute)
            and idx.func.attr in {"argmax", "argmin"}
            and not idx.keywords
        ):
            return node
        expected = (
            1
            if isinstance(idx.func.value, ast.Name) and idx.func.value.id == "torch"
            else 0
        )
        if len(idx.args) != expected:
            return node
        result = ast.parse(
            f"({ast.unparse(value)}).index_select(0, ({ast.unparse(idx)}).reshape(1)).squeeze(0)",
            mode="eval",
        )
        return ast.copy_location(result.body, node)


def _function(name, rows):
    if isinstance(rows, str):
        rows = [rows]
    if (
        not isinstance(rows, list)
        or not rows
        or not all(isinstance(x, str) for x in rows)
    ):
        raise ValueError(
            f"Supply {name} as tensor equations ending in one scalar expression."
        )
    src = program([], "()", *_equations(_bindings(rows, ("state", "h"))), unpack=True)
    fn = ast.parse(src).body[-1]
    fn.name = name
    return ast.unparse(_BatchIndex().visit(fn))


def _law_field(name, rows, potential):
    """Allow a direct reference to an unambiguous prior potential binding.

    Expand only the necessary, already declared assignments. No symbols from
    the candidate, other fields or support fit are captured.
    """
    try:
        return _function(name, rows)
    except ValueError as exc:
        if "Undefined in this phase" not in str(exc) or not isinstance(potential, list):
            raise
        error = exc
    rows = [rows] if isinstance(rows, str) else rows

    def refs(tree):
        return {
            n.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }

    query = ast.parse("\n".join(rows))
    local = {
        v.id
        for v in ast.walk(query)
        if isinstance(v, ast.Name) and isinstance(v.ctx, ast.Store)
    }
    missing = refs(query) - local - {"h", "state", "torch", "F", "np"}
    definitions = {}
    for line in potential[:-1]:
        item = ast.parse(line.strip()).body[0]
        if (
            not isinstance(item, ast.Assign)
            or len(item.targets) != 1
            or not isinstance(item.targets[0], ast.Name)
        ):
            raise error
        key = item.targets[0].id
        if (
            key in definitions
            or key in {"h", "state"}
            or any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr.endswith("_")
                for n in ast.walk(item)
            )
        ):
            raise error
        definitions[key] = (line, refs(item.value))
    prefix = []
    for symbol, (line, used) in reversed(definitions.items()):
        if symbol in missing:
            if used & local:
                raise error
            prefix.insert(0, line)
            missing.update(used)
    return _function(name, prefix + rows)


def _state_access(source, fit_function):
    """Reject provably inconsistent state references before running the worker."""
    result = fit_function.body[-1].value
    if isinstance(result, ast.Dict) and all(
        isinstance(k, ast.Constant) for k in result.keys
    ):
        fields = {k.value for k in result.keys}
    elif isinstance(result, (ast.Tuple, ast.List)) and not any(
        isinstance(k, ast.Starred) for k in result.elts
    ):
        fields = set(range(-len(result.elts), len(result.elts)))
    else:
        return
    for expr in ast.walk(ast.parse(source)):
        if (
            isinstance(expr, ast.Subscript)
            and isinstance(expr.value, ast.Name)
            and expr.value.id == "state"
            and isinstance(expr.slice, ast.Constant)
            and expr.slice.value not in fields
        ):
            raise ValueError(
                f"Reference equations read {ast.unparse(expr)} but witness_fit returned {ast.unparse(result)[:200]}. "
                "Define the reference support calculation independently and return every required field. The candidate's fitted state is never implicitly reused."
            )


def compile_reference(law, fit, query=None):
    if not isinstance(law, dict):
        raise TypeError(
            "Register law with direction, potential, step, step_rule and gate_scope."
        )
    if law == {"direction": "control"}:
        return witness_source(["torch.zeros_like(h)"])
    direction = law.get("direction")
    if direction not in ("increase", "decrease") or not fit:
        raise ValueError(
            "Use increase/decrease and supply independent witness_fit, ending in the reference state (e.g. ['()'] for no fit)."
        )
    rule, scope = law.get("step_rule"), law.get("gate_scope")
    if rule not in ("constant", "adaptive") or scope not in (
        "none",
        "fit",
        "query",
        "both",
    ):
        raise ValueError(
            "Use step_rule=constant|adaptive and gate_scope=none|fit|query|both."
        )
    if (scope in ("query", "both")) != bool(law.get("when")):
        raise ValueError(
            "Include when for query/both gates only. Use a scalar boolean tensor predicate over state,h."
        )
    if set(law) - {
        "direction",
        "potential",
        "step",
        "step_rule",
        "gate_scope",
        "when",
        "field",
    }:
        raise ValueError(
            "Unknown law key. Use direction, potential, step, step_rule, gate_scope, when, field only."
        )
    if query:
        raise ValueError(
            "Put an optional unsigned vector field (before step and sign) in law.field. Omit witness. The host derives the gradient when field is absent."
        )
    fit_module = ast.parse(
        witness_source(
            ["torch.zeros_like(h)"], _bindings(fit, ("h", "p", "y", "buffers"))
        )
    )
    fit_function = next(
        node for node in fit_module.body if isinstance(node, ast.FunctionDef)
    )
    source = "import torch\nimport torch.nn.functional as F\nimport numpy as np\n\n"
    source += ast.unparse(fit_function) + "\n\nindependent_fit = True\n\n\n"
    source += _function("energy", law.get("potential"))
    source += "\n\n" + _law_field("coefficient", law.get("step"), law["potential"])
    source += "\n\n" + _law_field(
        "applicable", law.get("when", "True"), law["potential"]
    )
    if law.get("field"):
        source += "\n\n" + _law_field("field", law["field"], law["potential"])
    else:
        source += "\n\ndef field(state,x):\n    return torch.func.grad(lambda z: _energy(state,z))(x)"
    _state_access(source, fit_function)
    return (
        source
        + f"\n\norientation = {1 if direction == 'increase' else -1}\n"
        + _CERTIFICATE
        + _GRADIENT
    )


# Compiled into math_witness.py. Support is independently fit once per partition.
# Under vmap h still has shape (1, ...); no cross-query statistics are allowed.
_CERTIFICATE = """
def _scalar(value,h):
    if torch.is_tensor(value):
        return value.reshape(())
    return h.new_tensor(value)

def _domain(state,h):
    value=applicable(state,h)
    if type(value) is bool:
        return torch.tensor(value, device=h.device)
    if value.dtype != torch.bool:
        raise ValueError("Applicability must be boolean")
    return value.reshape(())

def _energy(state,h):
    return energy(state,h).reshape(())

def certificate(state,h,actual):
    x=h.double()
    d=actual.double()
    g,base=torch.func.grad_and_value(lambda z: _energy(state,z))(x)
    local=orientation*(g*d).sum()
    finite=orientation*(_energy(state,x+d)-base)
    half=orientation*(_energy(state,x+0.5*d)-base)
    eta=_scalar(coefficient(state,x),x)
    gate=_domain(state,x)
    return torch.stack([gate.double(),eta,local,half,finite])
"""

_GRADIENT = """
def displacement(state,h):
    x=h.double()
    g=field(state,x)
    eta=_scalar(coefficient(state,x),x)
    return torch.where(_domain(state,x),orientation*eta*g,torch.zeros_like(x)).to(h)
"""


def verify_rows(w, proof, law, folds=None):
    """A local, finite-sample check, not a global proof of the hypothesis."""
    if proof.shape != w.shape or w.shape[1:] != (5,) or not np.isfinite(proof).all():
        raise ValueError("Missing or nonfinite local directional evidence.")
    gate, eta, slope, half, end = proof.T
    active = w[:, 1] > 1e-7 * w[:, 0]
    gated = gate == 1
    if not np.isin(gate, [0, 1]).all():
        raise ValueError("Non-boolean applicability evidence.")
    errors = []
    if law["gate_scope"] in ("none", "fit") and not gated.all():
        errors.append("Undeclared query gate.")
    for mask, message in [
        (gated & (eta <= 0), "Nonpositive step on the declared domain"),
        (~gated & (w[:, 1] != 0), "Edit outside applicability domain"),
        (active & (slope <= 0), "Wrong local sign or stationary potential"),
        (active & (half <= 0), "Wrong signed change at half step"),
        (active & (end <= 0), "Wrong signed change at full step"),
    ]:
        if mask.any():
            errors.append(f"{message}: {mask.sum()} rows, first index {mask.argmax()}.")
    if not active.any():
        errors.append("No active rows. Cannot validate a nonzero direction.")
    if law["gate_scope"] in ("query", "both") and gated.all():
        errors.append(
            "Query gate never closes. Verify a non-vacuous domain or remove the claim."
        )
    # The coefficient is conditional on one *fixed* support fit. In particular
    # different fold medians are not evidence of query-by-query adaptation.
    if folds is None:
        folds = np.zeros(len(w), dtype=int)
    if folds.shape != active.shape or not np.issubdtype(folds.dtype, np.integer):
        raise ValueError("Missing coefficient fit membership.")
    for group in np.unique(folds[active]):
        coefficients = eta[active & (folds == group)]
        variable = np.ptp(coefficients) > 1e-10 * np.abs(coefficients).max()
        if variable != (law["step_rule"] == "adaptive"):
            errors.append("Executed coefficient variation contradicts step_rule.")
            break
    return errors, int(active.sum())


def inspect(folder: Path, row, seeds):
    pred = row["operator"]["prediction"]
    law = pred.get("law", {})
    code = (folder / "candidate.py").read_text(encoding="utf8")
    entry = review(code, claim=law)
    from .factor_review import review as factors

    for tag, text in [("Program", code), ("Independent fit", pred["witness"])]:
        audit_findings = factors(text)
        for category in ("facts", "warnings"):
            entry[category].extend(
                f"{tag}: {note}" for note in audit_findings[category]
            )
    errors = entry["errors"]
    ref = compile_reference(law, pred.get("reference_fit"), pred.get("reference_query"))
    if ref != pred["witness"] or ref != (folder / "math_witness.py").read_text(
        encoding="utf8"
    ):
        raise ValueError("Executable law has changed since registration.")
    control = law["direction"] == "control"
    from .ray_identity import audit

    panels = []
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("No distinct training seeds.")
    checked = mismatch = active = reversed_count = 0
    for i, seed in enumerate(seeds):
        fold = folder / f"seed-{seed}" if i else folder
        for regime, path in [
            ("full", folder / "full_train" / f"seed-{seed}.npz"),
            ("folds", fold / "counterfactual.npz"),
        ]:
            with np.load(path, allow_pickle=False) as z:
                from .direction_validation import agreement

                w = z["witness"]
                if not len(w):
                    raise ValueError("No measured training rows.")
                counts = agreement(w)
                checked += len(w)
                mismatch += counts["mismatch"]
                reversed_count += counts["reversed"]
                if control:
                    if np.any(w[:, 1:3] != 0):
                        errors.append("Control must preserve every activation exactly.")
                    continue
                certificate = z["certificate"]
                fitted_groups = None
                if regime == "folds" and (fold / "paired.npz").exists():
                    with np.load(fold / "paired.npz", allow_pickle=False) as pairs:
                        fitted_groups = pairs["folds"]
                failures, changed = verify_rows(w, certificate, law, fitted_groups)
                proof = audit(law, w, certificate)
                if proof["failures"]:
                    failures.append(
                        f"Analytic {proof['kind']} ray identity failed on {proof['failures']} rows."
                    )
                panels.append({"regime": regime, "seed": seed, **proof})
                if counts["mismatch"]:
                    # Recover the signed least-squares multiplier of the declared field
                    # from the stored squared lengths, without seeing any query label.
                    _, _actual, expected, diff, total = w.astype(float).T
                    if norm := float(expected @ expected):
                        multiplier = float((total @ total - diff @ diff) / (4 * norm))
                        entry["warnings"].append(
                            f"{regime}/{seed} actual along reference = {multiplier:.6g} times the declared step (least squares). Inspect signs, coefficient and orthogonal residual before remeasurement."
                        )
                active += changed
                errors.extend(f"{regime}/{seed} {v}" for v in failures)
    if panels:
        entry["facts"].extend(
            dict.fromkeys(fact for panel in panels for fact in panel["facts"])
        )
        entry["warnings"].extend(
            dict.fromkeys(warn for panel in panels for warn in panel["warnings"])
        )
        turns = sum(panel["turn_before_unit"] for panel in panels)
        if turns:
            entry["warnings"].append(
                f"Interior maximum before unit dose on {turns} active rays. A shorter step could improve the internal objective, not necessarily accuracy."
            )
    if not checked:
        raise ValueError("No measured training rows.")
    if mismatch:
        errors.append(
            f"{mismatch} displacement mismatches, {reversed_count} reversed. Repair implementation or derive a new law."
        )
    if not control:
        entry["facts"].append(
            f"Checked the signed derivative, half and full step using actual displacements on {active} active rows. This is a local test only."
        )
    return dict(
        **entry,
        analytic=panels,
        id=row["id"],
        parent=row.get("parent", ""),
        direction=law["direction"],
        potential=str(law.get("potential", "")),
        step_rule=law.get("step_rule", "none"),
        gate_scope=law.get("gate_scope", "none"),
        checked=checked,
        mismatches=mismatch,
        active=active,
        reversed=reversed_count,
        status="rejected" if errors else "control" if control else "passed",
    )
