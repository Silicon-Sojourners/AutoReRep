"""Read-only, time-scoped projection from original receipts. No inference from names."""

from copy import deepcopy

from .discrimination import public_comparison
from .research_kernel import active_comparison, capabilities, next_question

_ORDER = {
    kind: index
    for index, kind in enumerate(
        (
            "observation",
            "hypothesis",
            "premise",
            "route",
            "synthesis",
            "direction",
            "evidence",
            "evaluation",
            "decision",
        )
    )
}


def _fields(row, keys):
    return {k: row[k] for k in keys.split() if k in row}


def _nodes(s):
    version = (s.get("grounding") or {}).get("version", 0)

    def node(kind, row, keys):
        return dict(
            ref=f"{s.get('id', '')}/{row.get('task_version', version)}/{kind}/{row['id']}",
            kind=kind,
            **_fields(row, keys),
        )

    nodes = []
    for collection, kind, fields in (
        (
            (s.get("grounding") or {}).get("observations", []),
            "observation",
            "id title sites finding command observation_type value reduction unit axes paired_to",
        ),
        (
            s.get("hypotheses", []),
            "hypothesis",
            "id claim status site estimand parents observations prediction falsifier scope combination",
        ),
        (
            s.get("prerequisites", []),
            "premise",
            "id method hypothesis source status value minimum maximum reading execution readout",
        ),
        (
            s.get("routes", []),
            "route",
            "id hypothesis specialist baseline confirmation synthesis methods",
        ),
        (
            (s.get("hub") or {}).get("syntheses", []),
            "synthesis",
            "id synthesis source measurement error",
        ),
        (
            s.get("directions", []),
            "direction",
            "id hypothesis site prediction target operator operation predicted_change scope parents status verification_blocked",
        ),
        (
            s.get("evidence", []),
            "evidence",
            "id hypothesis site stage parents validity direction level summary scope_checks mechanism_check",
        ),
        (
            s.get("evaluations", []),
            "evaluation",
            "id stage node verdict reviewed eligible verification_blocked",
        ),
        (
            (s.get("hub") or {}).get("decisions", []),
            "decision",
            "id hypothesis trial evidence validity direction level action allowed choice rationale reason next_hypothesis selected revisits measured_choices"
            + (
                " reopened_from"
                if s.get("inquiry_log", {}).get("projection_version", 1) >= 2
                else ""
            ),
        ),
    ):
        for row in collection:
            if not row.get("id"):
                continue
            r = node(kind, row, fields)
            if kind in ("decision", "evidence") and r.get("validity") != "V":
                r.update(level=None, direction=None)
            nodes.append(r)
    return sorted(nodes, key=lambda node: _ORDER.get(node["kind"], len(_ORDER)))


def _current(s):
    log = s.get("inquiry_log", {})
    decisions = (s.get("hub") or {}).get("decisions", [])
    last = next(
        (
            j
            for j in reversed(decisions)
            if j.get("hypothesis") == s.get("active_hypothesis")
        ),
        None,
    )
    q = active_comparison(s) if log else None
    return {
        "kernel": s.get("kernel_version", 1),
        "stage": s.get("stage"),
        "status": s.get("status"),
        "capabilities": capabilities(s),
        "active": s.get("active_hypothesis"),
        "next_question": next_question(s, q, last),
        "nodes": _nodes(s),
        "comparisons": [public_comparison(r) for r in log.get("comparisons", [])],
        **{
            k: log[k]
            for k in ("outlooks", "benefit_forecast", "operator_rivals")
            if k in log
        },
        "changes": log.get("changes", []),
        "insights": log.get("insights", []),
        **(
            {
                "stress_tests": [
                    {k: v for k, v in row.items() if k not in ("program", "output")}
                    for row in log["stress_tests"]
                ]
            }
            if "stress_tests" in log
            else {}
        ),
        **({"literature": log["literature"]} if "literature" in log else {}),
    }


def _keyed(view):
    """Rows are immutable by default. Save a replacement only for a changed row."""
    for key, items in view.items():
        if key in {"nodes", "comparisons", "changes", "insights"}:
            for i, row in enumerate(items):
                yield f"{key}/{row.get('ref', row.get('id', i))}", row
        else:
            yield key, items


def _read(timeline, step):
    values = {}
    for i in range(step):
        change = timeline[i]
        for key in change["removed"]:
            values.pop(key, None)
        values.update(change["set"])
    return values


def checkpoint(s):
    log = s["inquiry_log"]
    timeline = log["timeline"]
    before = _read(timeline, len(timeline))
    current = dict(_keyed(_current(s)))
    patch = {
        k: deepcopy(v) for k, v in current.items() if k not in before or before[k] != v
    }
    removed = sorted(before.keys() - current.keys())
    if removed or patch:
        timeline.append(
            {
                "event": len(s["events"]),
                "at": s["updated_at"],
                "set": patch,
                "removed": removed,
            }
        )


def project(s, step=None):
    timeline = s.get("inquiry_log", {}).get("timeline", [])
    if step is None:
        return dict(_current(s), steps=len(timeline), step=len(timeline))
    if step < 0 or step > len(timeline) or not timeline:
        raise ValueError("This journal does not contain that research step.")
    view = {
        "kernel": 2,
        "nodes": [],
        "comparisons": [],
        "changes": [],
        "insights": [],
        "steps": len(timeline),
        "step": step,
    }
    for key, value in _read(timeline, step).items():
        name, sep, _ = key.partition("/")
        if sep:
            view[name].append(deepcopy(value))
        else:
            view[name] = deepcopy(value)
    if step:
        view.update(at=timeline[step - 1]["at"], event=timeline[step - 1]["event"])
    # Arrival order interleaves D, E and J. Keep the same stable column order
    # when users switch between the final replay step and the live projection.
    view["nodes"].sort(key=lambda node: _ORDER.get(node["kind"], len(_ORDER)))
    return view
