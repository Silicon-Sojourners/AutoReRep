"""Private, project-local research leads, never inherited evidence or KB publication."""

import re

from langchain.tools import tool

from ..local import read_record
from .repo_views import tip


def draft(s, q):
    if q.get("status") != "measured":
        return
    result = q["result"]
    items = s["inquiry_log"]["insights"]
    if any(q["id"] in row["sources"] for row in items):
        return
    items.append(
        {
            "id": f"L{len(items) + 1}",
            "sources": [q["id"]],
            "question": q["question"],
            "idea": f"{q['left']} vs {q['right']} ({q['unit']}). {q['justification']}",
            "finding": result["interpretation"],
            "limitation": "Fit sensitivity only. No independent mechanism claim.",
            "next_test": q["consequence"],
            "status": "draft",
        }
    )


def draft_trial(s, trial):
    """Keep the investigator's prospective mechanism separate from the host measurement."""
    hub = s["hub"]
    row = next((j for j in hub["decisions"] if j["id"] == hub.get("pending")), None)
    if not row or row.get("trial") != trial["id"] or row.get("validity") != "V":
        return
    audit = row.get("audit") or {}
    if audit.get("scope") not in {"cross_fit", "in_sample"}:
        return
    h = next((v for v in s["hypotheses"] if v["id"] == trial["hypothesis"]), None)
    if not h or not trial.get("formula") or not h.get("prediction"):
        return
    items = s["inquiry_log"]["insights"]
    if any(trial["id"] in item["sources"] for item in items):
        return
    items.append(
        {
            "id": f"L{len(items) + 1}",
            "sources": [h["id"], trial["id"], row["id"]],
            "question": h["prediction"],
            "idea": trial["formula"],
            "finding": audit.get("reason", ""),
            "measurement": {
                key: audit[key]
                for key in (
                    "metric",
                    "scope",
                    "baseline",
                    "candidate",
                    "guard_ok",
                    "n_groups",
                )
                if key in audit
            },
            "limitation": "Fit comparison only. Recheck the method and controls locally.",
            "counterexample": trial.get("falsifier") or h.get("falsifier", ""),
            "next_test": trial.get("next_step", ""),
            "status": "draft",
        }
    )


def candidates(agent, query):
    """Only candidate ideas cross projects. No sample data, results, scores or method eligibility."""
    if agent.s.get("isolate_study"):
        return []
    terms = {token.lower() for token in re.findall(r"[\w-]{3,}", query)}
    if not terms:
        return []
    key = agent.s["project"]["id"]
    results = []
    for path in agent.ws.runs.glob("*/run.json"):
        if path.parent.name == agent.s["id"]:
            continue
        try:
            record = read_record(path)
        except (OSError, ValueError):
            continue
        if (
            record.get("status") != "completed"
            or record.get("retired")
            or record.get("isolate_study")
            or record.get("project", {}).get("id") == key
        ):
            continue
        for item in record.get("inquiry_log", {}).get("insights", []):
            text = " ".join(item[k] for k in ("question", "idea")).lower()
            score = sum(t in text for t in terms)
            if score:
                results.append(
                    (
                        score,
                        {
                            "origin": record["id"] + "/" + item["id"],
                            "idea": tip(item["idea"], 680),
                            "question": tip(item["question"], 400),
                            "requirement": "Unverified analogy. Derive a local prediction and measure premises afresh.",
                        },
                    )
                )
    return [
        row
        for _, row in sorted(results, key=lambda pair: (-pair[0], pair[1]["origin"]))[
            :4
        ]
    ]


def borrow_tool(agent):
    @tool
    def borrow_idea(query: str, origin: str = "", local_prediction: str = ""):
        """Search prior local fit questions by mechanism terms. To reuse a result repeat the same query with its origin and a new testable local prediction. Never cite this as a KB method or evidence."""
        matches = candidates(agent, query)
        if not origin:
            return matches
        item = next((x for x in matches if x["origin"] == origin), None)
        if not item or not local_prediction.strip():
            raise ValueError(
                "Choose an idea from these matches and state a local prediction."
            )
        lead = dict(
            **item,
            local_prediction=local_prediction,
            hypothesis=agent.s["active_hypothesis"],
        )
        agent.s["inquiry_log"]["borrowed"].append(lead)
        return lead

    return borrow_idea
