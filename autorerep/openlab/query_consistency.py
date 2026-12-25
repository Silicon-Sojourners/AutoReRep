"""Small fit-only witnesses for explicit query independence and causality contracts."""

import ast
import inspect
import re

import numpy as np


def _mode(contract):
    text = " ".join(contract.lower().split())
    if re.search(
        r"\b(?:no|never|without|cannot|must not|do not)\b[^.;]{0,30}\bfuture\b|no windows beyond the end of its batch",
        text,
    ):
        match = re.search(r"\bbatch(?:es)?(?:[ _-]size)?(?: of|[=:])?\s*(\d+)\b", text)
        if not match and "batch" in text:
            return None
        width = int(match[1]) if match else 1
        return ("prefix", width) if 1 <= width <= 256 else None
    # Per-domain or within-batch normalization may be a legitimate intervention.
    if re.search(
        r"within[- ](?:subject|batch)|transductive (?:fitting|statistics) (?:is )?allowed",
        text,
    ):
        return None
    if re.search(
        r"independent quer(?:y|ies)|quer(?:y|ies) (?:are |must be )?independent|arbitrary individual|no (?:transductive )?query(?:[ -]batch)?[ -]dependence|no dependence on (?:the )?(?:query batch|other quer)|(?:no|forbid) batch depend|batch[ -]independent|independently of other quer",
        text,
    ):
        return "independent", 8
    if re.search(
        r"no (?:sample|row|query)[ -]order dependence|no dependence on query order|permutation equivarian",
        text,
    ):
        return "order", 8
    return None


def _targets(source):
    """Consider only helpers actually called on Q. Never refit a learned predictor."""
    definitions = {
        f.name: f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef)
    }
    pred = definitions.get("predict")
    if not pred or pred.args.kwonlyargs or pred.args.vararg:
        return []
    args = [p.arg for p in pred.args.posonlyargs + pred.args.args]
    if [a.lower() for a in args] not in (
        ["x", "y", "q"],
        ["x", "y", "g", "q"],
        ["x", "y", "groups", "q"],
    ):
        return []

    def light(name, seen):
        if name in seen:
            return False
        for call in (n for n in ast.walk(definitions[name]) if isinstance(n, ast.Call)):
            fn = call.func
            key = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", "")
            if re.match(
                "fit|train|backward|cuda|load_model|partial_fit|optimi[sz]e", key
            ):
                return False
            if key in definitions and not light(key, seen | {name}):
                return False
        return True

    names = [
        n.func.id
        for n in ast.walk(pred)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id in definitions
        and len(n.args) == 1
        and not n.keywords
        and isinstance(n.args[0], ast.Name)
        and n.args[0].id == args[-1]
        and light(n.func.id, set())
    ]
    return (["predict"] if light("predict", set()) else []) + list(
        dict.fromkeys(names)
    )[:3]


def applies(contract: str, source: str) -> bool:
    if not _mode(contract) or re.search(
        r"not images|pandas DataFrame|different (?:shape|modality)",
        contract,
        re.IGNORECASE,
    ):
        return False
    try:
        return bool(_targets(source))
    except (SyntaxError, ValueError, RecursionError):
        return False


def _compare(call, query, mode):
    """Keep common rows fixed. Prefix endpoints must fall on legal batch boundaries."""

    def read(q):
        v = np.asarray(call(q.copy()))
        if (
            not v.ndim
            or len(v) != len(q)
            or not v.size
            or v.dtype.kind not in "biuf"
            or not np.isfinite(v).all()
        ):
            raise ValueError("Need a finite numerical array indexed by query row.")
        return v.copy()

    def diff(a, b):
        if a.shape != b.shape:
            raise ValueError("Query output changed shape.")
        failed = (
            a != b if a.dtype.kind in "biu" else ~np.isclose(a, b, atol=1e-6, rtol=1e-5)
        )
        changed = np.flatnonzero(failed.reshape(len(a), -1).any(1))
        return {
            "rows": len(a),
            "changed": len(changed),
            "first": int(changed[0]) if len(changed) else None,
            "max_abs": float(np.max(np.abs(a.astype(float) - b.astype(float)))),
        }

    ref = read(query)
    if diff(ref, read(query))["changed"]:
        return {"inconclusive": "Repeated input produced different outputs."}
    checks = {}
    if mode != "prefix":
        checks["permutation"] = diff(ref, read(query[::-1])[::-1])
    if mode != "order":
        half = len(query) // 2
        checks["prefix"] = diff(ref[:half], read(query[:half]))
    return checks


def _run(path, contract):
    import importlib.util
    from pathlib import Path

    if not contract:
        contract = Path("README.md").read_text(encoding="utf8")
    mode_width = _mode(contract)
    if not mode_width:
        raise ValueError("No explicit query consistency contract.")
    mode, width = mode_width
    names = _targets(Path(path).read_text(encoding="utf8"))
    spec = importlib.util.spec_from_file_location("checked_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with np.load("/data/fit.npz", allow_pickle=False) as z:
        X, y = z["X"], z["y"]
        if X.ndim == 3 and "2d logits for a single seed" in contract.lower():
            X = X[:, 0]
        if len(X) != len(y) or len(X) < 2 * width + 2 or X.dtype.kind not in "biufSU":
            raise ValueError("Incompatible fit rows or short development prefix.")
        start = min(128, len(X) - 2 * width)
        if mode == "prefix":
            start = min(max(1, 128 // width), (len(X) - 2 * width) // width) * width
            if not start:
                raise ValueError(
                    "Need a complete reference block before both query blocks."
                )
        query = X[start : start + 2 * width]
        args = [X[:start], y[:start]]
        if len(inspect.signature(module.predict).parameters) == 4:
            args.append(z["groups"][:start])
    results = {}
    for name in names:
        fn = getattr(module, name)
        try:
            if name == "predict":

                def run(q):
                    return module.predict(*(v.copy() for v in args), q)

                results[name] = _compare(run, query, mode)
            else:
                results[name] = _compare(fn, query, mode)
        except (
            TypeError,
            ValueError,
            IndexError,
            ArithmeticError,
            RuntimeError,
        ) as exc:
            results[name] = {"inconclusive": str(exc)[:150]}
    return {"mode": mode, "prefix_rows": width, "operators": results}


def program(path: str, contract: str = "") -> str:
    """Pass the host contract when available. The standalone project also records it in README.md."""
    parts = [inspect.getsource(f) for f in (_mode, _targets, _compare, _run)]
    return "\n".join(
        [
            "import ast, inspect, re, json, numpy as np",
            *parts,
            f"print(json.dumps(_run({path!r},{contract!r}),allow_nan=False))",
        ]
    )


def summarize(output) -> dict:
    tests = output["operators"]
    measured = {k: v for k, v in tests.items() if "inconclusive" not in v}
    changed = [
        k for k, v in measured.items() if any(row["changed"] for row in v.values())
    ]
    return {
        **output,
        "status": "dependency_observed"
        if changed
        else "no_change_observed"
        if measured
        else "unmeasured",
        "changed": changed,
        "prediction_change_observed": "predict" in changed
        if "predict" in measured
        else None,
        "scope": "Fit-only replay on fixed sample identities. Integer checks are exact, float atol=1e-6 and rtol=1e-5. "
        "For streams only completed prefixes are compared. A helper discrepancy warrants checking the "
        "downstream prediction; it is not evidence of accuracy loss. The sample cannot certify invariance.",
    }
