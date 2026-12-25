"""Read-only, citation-addressable Evidence Hub material for the summary writer."""

import ast
import re

from .cycle import checked_prerequisites
from .repo_views import scrub


def _excerpt(value, limit=400):
    """Short excerpts of prose, never command transcripts or executable blocks."""
    if not isinstance(value, str):
        return ""
    text = scrub(value).strip()
    text = re.sub(r"(?s)(```|~~~).*?(?:\1|$)", "[omitted]", text)
    if re.search(r"(?m)^\s*(?:def \w+\(|import \w|from [\w.]+ import |#!|\$ )", text):
        return "[omitted]"
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " …"


def _pick(record, fields):
    """Project only known scalar fields, excluding arbitrary nested objects."""
    out = {}
    for key in fields.split():
        value = record.get(key)
        if isinstance(value, str) and value:
            out[key] = _excerpt(value)
        elif isinstance(value, (bool, int, float)):
            out[key] = value
    return out


def _refs(record, *keys):
    return {
        key: [scrub(v) for v in record[key] if isinstance(v, str)]
        for key in keys
        if isinstance(record.get(key), list) and record[key]
    }


def _numbers(row, fields):
    return {
        key: row[key]
        for key in fields.split()
        if isinstance(row.get(key), list)
        and 0 < len(row[key]) <= 32
        and all(isinstance(x, (float, int)) for x in row[key])
    }


def _reading(row):
    data = _pick(row, "scope n n_groups partitions baseline candidate wins losses")
    data.update(_numbers(row, "interval"))
    details = row.get("details") or {}
    metrics = _pick(
        details,
        "changed guard_ok foreground_preserved corrected_pixels spoiled_pixels "
        "win_unit count_unit primary classes categories images pairs",
    )
    metrics.update(
        _numbers(
            details,
            "accuracy balanced_accuracy cross_entropy foreground_iou peak_mae "
            "precision_at_1 median_mm mean_translation_mm block60",
        )
    )
    if metrics:
        data["details"] = metrics
    return data


def _audit(row):
    return {
        **_pick(row, "reference scope validity direction level guard_ok stable gain"),
        **_numbers(row, "interval fold_gains"),
    }


def _slices(code):
    """Static input-column provenance, without sending code, samples or logs."""
    if not isinstance(code, str):
        return []
    try:
        root = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return []
    seen = []
    for item in ast.walk(root):
        if not isinstance(item, ast.Subscript) or not isinstance(item.value, ast.Name):
            continue
        if not isinstance(item.slice, ast.Tuple) or len(item.slice.elts) != 2:
            continue
        rows, columns = item.slice.elts
        if not isinstance(rows, ast.Slice) or not isinstance(columns, ast.Slice):
            continue
        span = ast.unparse(columns)
        if span == ":" or not re.fullmatch(r"-?\d{0,6}:-?\d{0,6}", span):
            continue
        pair = {"array": item.value.id[:24], "columns": span}
        if pair not in seen:
            seen.append(pair)
    return seen[:16]


def build_packet(s: dict) -> dict:
    """Return only the graph facts of a completed, non-withdrawn registered study.

    Nodes follow researchGraph.ts. K checks are properties of methods, not
    independently addressable graph nodes. Do not invent client-side C ids.
    """
    r = s.get("study_results")
    if s.get("status") != "completed" or s.get("retired") or not r:
        raise ValueError("A completed registered study is required.")
    hub = s.get("hub") or {}
    nodes = {}
    packet = {
        "goal": _excerpt(s.get("goal"), 1200),
        "dataset": _excerpt((s.get("project") or {}).get("dataset")),
        "protocol": _pick(
            r, "metric higher unit model train_count test_count reused_benchmark"
        ),
        "selection": {
            "selected": r.get("selected"),
            "target_scored": bool(r.get("final")),
            "hub_status": hub.get("status"),
            "validated": s.get("validated", []),
        },
        "nodes": nodes,
    }
    if layout := _excerpt((s.get("project") or {}).get("data_note"), 850):
        packet["protocol"]["input_layout"] = layout
    if review := r.get("implementation_review"):
        packet["implementation_review"] = {
            "verdict": review.get("verdict"),
            "note": _excerpt((review.get("note") or {}).get("en"), 1300),
        }
    for o in (s.get("grounding") or {}).get("observations", []):
        nodes[o["id"]] = {"kind": "observation", **_pick(o, "title finding")}
    for h in s.get("hypotheses", []):
        nodes[h["id"]] = {
            "kind": "hypothesis",
            **_refs(h, "parents", "observations"),
            **_pick(h, "claim falsifier"),
        }
    trials = {d["id"]: d for d in r.get("trials", [])}
    for direction in s.get("directions", []):
        did = direction["id"]
        trial = trials.get(did)
        if not trial:
            continue
        nodes[did] = {
            "kind": "design",
            **_pick(trial, "title hypothesis role"),
            **_refs(trial, "parents", "units"),
            "proposed_formula": _excerpt(trial.get("formula"), 900),
            "fit": _reading(trial.get("result") or {}),
        }
        if columns := _slices(trial.get("code")):
            nodes[did]["column_slices"] = columns
        # Make the units explicit before the editor compares a relative goal to
        # an absolute gain. Never calculate a percentage across two partitions.
        fit = nodes[did]["fit"]
        baseline, candidate = fit.get("baseline"), fit.get("candidate")
        if (
            r.get("metric") in {"mae", "mse", "rmse", "log_loss"}
            and isinstance(baseline, (float, int))
            and baseline > 0
            and isinstance(candidate, (float, int))
        ):
            fit["relative_reduction_percent"] = round(
                100 * (baseline - candidate) / baseline, 3
            )
    for e in s.get("evidence", []):
        node = {
            "kind": "evidence",
            "type": e.get("kind"),
            **_pick(e, "hypothesis direction_id stage validity direction level gate"),
            **_refs(e, "parents"),
        }
        if (
            e.get("stage") == "target"
            and r.get("final")
            and r.get("selected") in trials
            and e.get("direction_id") == r.get("selected")
        ):
            node["target"] = _reading(r["final"])
        nodes[e["id"]] = node
    for j in hub.get("decisions", []):
        node = {
            "kind": "decision",
            **_pick(
                j,
                "trial hypothesis evidence choice selected next_hypothesis role auxiliary "
                "validity direction level gate reason",
            ),
            "audit": _audit(j.get("audit") or {}),
        }
        if j.get("controls"):
            node["controls"] = [_audit(c) for c in j["controls"]]
        nodes[j["id"]] = node
    # Keep the reported test and its status together. An interrupted or
    # failed probe is not a measured zero or a successful prerequisite.
    checks = []
    for check in checked_prerequisites(s):
        row = _pick(check, "id hypothesis method status")
        if check["status"] != "unresolved":
            row.update(_pick(check, "value minimum maximum"))
            row["condition"] = _excerpt(check.get("condition"), 260)
        checks.append(row)
    if checks:
        packet["method_checks_not_citations"] = checks
    return packet
