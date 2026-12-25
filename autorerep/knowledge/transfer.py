"""Source-grounded method retrieval for the autonomous workbench."""

import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field

from .retrieval import POSITIVE, quote, terms

ROLES = ("specialist", "baseline", "confirmation")


class MethodTransfer(BaseModel):
    """Operational correspondence, as proposed by the researcher. Never a measured result."""

    correspondence: Literal["direct", "proxy", "analogy", "unknown"]
    operation: str = Field(
        description="Map the source operation to the observed input and output."
    )
    premise: str = Field(
        description="Condition at this site established by the cited O or K."
    )
    premise_kind: Literal["interface", "quantitative"] = Field(
        default="interface",
        description="Use quantitative for any numerical assumption. Cite a method-specific K.",
    )
    failure_mode: str = Field(description="Specific failure this arm is sensitive to.")
    prediction: str = Field(
        description="Expected result on the shared estimand if the hypothesis holds."
    )
    required_controls: list[int] = Field(
        description="One-based positions of matched nulls required for this method. Share positions across roles."
    )
    relation: str = Field(
        default="", description="Exact grounded input relation, if required."
    )
    departure: str = Field(
        default="", description="What cannot transfer and what was changed."
    )


def prior_routes(state):
    """Supply the fate of each test, without turning invalid controls into negative evidence."""
    history = []
    for bundle in state["routes"]:
        trials = []
        for e in state["evidence"]:
            if e.get("route") != bundle["id"] or e.get("kind") != "hypothesis":
                continue
            trials.append(
                {
                    "panel": e["id"],
                    "validity": e["validity"],
                    "direction": e["direction"],
                    "unmet": [
                        c["name"] for c in e.get("checks", []) if not c["passed"]
                    ],
                }
            )
        history.append(
            {
                "route": bundle["id"],
                "hypothesis": bundle["hypothesis"],
                **{role: bundle[role] for role in ROLES},
                "tests": trials,
            }
        )
    return history


def search(kb, state, queries, limit=24, contrasts=False):
    """Fuse unit and operator hits. Diversity breaks near ties, never a scientific gate."""
    requests = list(dict.fromkeys(q.strip() for q in queries if q.strip()))
    if not requests:
        return []
    h = next(
        (h for h in state["hypotheses"] if h["id"] == state["active_hypothesis"]), {}
    )
    relevance = {}
    if h:
        hits = kb.search(h["estimand"] + " " + h["claim"], "unit", 60)
        relevance = {
            u["id"]: u["score"] / hits[0]["score"] for u in hits if hits[0]["score"]
        }
    used = Counter(b[role] for b in state["routes"] for role in ROLES)
    for trial in (state.get("benchmark") or {}).get("inquiry", {}).get("trials", []):
        used.update(key.split("/", 1)[-1] for key in trial.get("cards", []))
    lookup = state.setdefault("lookup", [])
    scores, records, anchors = Counter(), {}, []
    for query in requests:
        words = set(terms(query))
        lane = {}
        relations = {"contrasts"} if contrasts else POSITIVE
        for u in kb.search(query, "unit", 48):
            for edge in u["methods"]:
                if edge["type"] not in relations or not edge["evidence"].strip():
                    continue
                uid, mid = u["id"], edge["id"]
                if (
                    re.fullmatch(r"M-F\d+-\d+", query, re.IGNORECASE)
                    and mid != query.upper()
                ):
                    continue
                m = kb.detail(mid)
                title = m["metadata"].get("name_en") or m["title"]
                # A unit may link unrelated operations. Reward the actual matched edge.
                hit = words.intersection(
                    terms(title + " " + m["title"] + " " + edge["evidence"])
                )
                lane[uid, mid] = u["score"] * (1 + len(hit) / max(1, len(words)))
                _, _, matched = records.setdefault((uid, mid), (m["group"], title, []))
                matched.extend(t for t in u["match"]["terms"] if t not in matched)
        if lane and max(lane.values()) > 0:
            leader = max(lane, key=lane.get)
            anchors.append(leader)
            for pair, value in lane.items():
                scores[pair] += value / lane[leader]

    # Keep each direct answer. Prefer additional relevant unit/operator families
    # over repeated citations. Never promote a contrast to a supporting link.
    selected = list(dict.fromkeys(anchors))[:limit]
    pool = [p for p in scores if p not in selected]
    units = {u for u, _ in selected}
    methods = {m for _, m in selected}
    families = {records[p][0] for p in selected}

    def priority(p):
        uid, mid = p
        return (
            scores[p]
            * (1 + 0.25 * relevance.get(uid, 0))
            * (0.6 if uid in units else 1)
            * (0.55 if mid in methods else 1)
            * (0.88 if records[p][0] in families else 1)
            * (0.72 if used[mid] else 1)
            * (0.82 if uid + "/" + mid in state["cards"] else 1)
        )

    while pool and len(selected) < limit:
        best = max(pool, key=priority)
        selected.append(best)
        pool.remove(best)
        units.add(best[0])
        methods.add(best[1])
        families.add(records[best][0])
    rows = []
    for uid, mid in selected:
        _, title, matched = records[uid, mid]
        u = kb.detail(uid)
        label = u["metadata"].get("title_original") or u["title"]
        if contrasts:
            # Boundary-only units can explain *why* an operator might fail. Their
            # references never enter lookup or the set of eligible source cards.
            edge = next(
                x for x in u["relations"] if x["id"] == mid and x["type"] == "contrasts"
            )
            sections = _sections(kb.detail(mid)["content"])
            rows.append(
                {
                    "boundary_only": uid + "/" + mid,
                    "source": label,
                    "method": title,
                    "contrast": quote(edge["evidence"], 280),
                    "unit_limit": u["facets"]["limit"],
                    "assumptions": quote(sections.get(4, ""), 180),
                    "counterexample": quote(sections.get(10, ""), 250),
                }
            )
            continue
        pair = [uid, mid]
        if pair not in lookup:
            lookup.append(pair)
        rows.append(
            [
                lookup.index(pair),
                uid,
                quote(label, 100),
                mid,
                quote(title, 86),
                matched[:6],
                used[mid],
                uid + "/" + mid in state["cards"],
            ]
        )
    return rows


def _sections(text):
    return {
        int(n): s.strip()
        for n, s in re.findall(
            r"^## (\d+)\.[^\n]*\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL
        )
    }


def operator_candidates(kb, state):
    """Provide both kinds of evidence at a hypothesis handoff without selecting any."""
    h = next(
        (
            row
            for row in state["hypotheses"]
            if row["id"] == state.get("active_hypothesis")
        ),
        None,
    )
    if not h:
        return {}
    queries = [h["claim"], h["estimand"]]
    queries.extend(row["claim"] for row in state["hypotheses"][-3:] if row != h)
    return {
        "hypothesis": h["id"],
        "actions_to_read": search(kb, state, queries, limit=8),
        "failure_cases_only": search(kb, state, queries, limit=2, contrasts=True),
        "use": "Read relevant operations by the index in actions_to_read, or search further. Boundary-only entries are objections and have no index.",
    }


def read(kb, state, indices, section="", offset=0):
    """Only real positive unit-method links enter the evidence ledger."""
    lookup = state.get("lookup", [])
    if any(i < 0 or i >= len(lookup) for i in indices):
        raise ValueError("Use a zero-based index returned by search_units.")
    result, read_cards = [], {}
    for i in dict.fromkeys(indices):
        uid, mid = lookup[i]
        u, m = kb.detail(uid), kb.detail(mid)
        if u is None or m is None:
            raise ValueError("This unit or method is absent from the active library. Search again or restore the original library.")
        edge = next(
            (
                x
                for x in u["relations"]
                if x["id"] == mid and x["type"] in POSITIVE and x["evidence"].strip()
            ),
            None,
        )
        if edge is None:
            raise ValueError("No documented positive relation for this source pair.")
        source, method = _sections(u["content"]), _sections(m["content"])
        card = {
            "unit_id": uid,
            "method_id": mid,
            "index": i,
            "unit_title": u["metadata"].get("title_original") or u["title"],
            "method_title": m["metadata"].get("name_en") or m["title"],
            "relation_id": edge["relation_id"],
            "relation": quote(edge["evidence"], 210),
            "operator": quote(source.get(4, u["content"]), 360),
            "premise": quote(source.get(6, ""), 210),
            "principle": quote(method.get(1, m["content"]), 250),
            "interface": quote(method.get(4, ""), 220),
            "diagnostics": quote(method.get(9, ""), 180),
            "counterexample": quote(method.get(10, ""), 180),
            "transfer_limit": quote(source.get(12, ""), 185),
            "proposed_test": quote(source.get(14, ""), 160),
            "contrasts": [x["id"] for x in u["methods"] if x["type"] == "contrasts"],
        }
        if state.get("kernel_version") == 2:
            card.update(
                source_status=u["metadata"].get(
                    "record_status", u["metadata"].get("origin", "unspecified")
                ),
                source_paper=u["metadata"].get("paper_id"),
                relation_type=edge["type"],
                experiment=quote(source.get(7, ""), 180),
                transfer_condition=quote(source.get(13, ""), 180),
            )
        if section:
            match = re.fullmatch(r"(unit|method)\.(\d+)(?:\s+.*)?", section.strip())
            if not match:
                raise ValueError(
                    f"Use a numbered section, e.g. unit.4 or method.9. Unit {list(source)}, method {list(method)}."
                )
            key, number = match.groups()
            body = {"unit": source, "method": method}.get(key, {}).get(int(number))
            if not body or offset < 0 or offset >= len(body):
                raise ValueError(
                    f"Check offset or section for index {i}. Unit {list(source)}, method {list(method)}."
                )
            result.append(
                {
                    "index": i,
                    "section": section,
                    "length": len(body),
                    "text": body[offset : offset + 4500],
                }
            )
        else:
            result.append(card)
        read_cards[uid + "/" + mid] = card
    for key, card in read_cards.items():
        state["cards"].setdefault(key, card)
    return result


def active_bundle(state):
    """A direction may cite an earlier branch, even after a later test failed."""
    if not state["routes"] or state["stage"] in ("Exploration", "Method Router"):
        return None
    if state["stage"] == "Intervention" and state["directions"]:
        rid = state["directions"][-1]["route"]
        return next(r for r in state["routes"] if r["id"] == rid)
    return state["routes"][-1]


def handoff(state):
    """A new role starts with fresh tool history. Carry the selected math across."""
    if state["stage"] == "Method Router":
        return {"route_history": prior_routes(state)[-6:]}
    route = active_bundle(state)
    if not route or state["stage"] not in ("Experiment", "Intervention"):
        return {}
    basis = {}
    for c in route["methods"]:
        if c["method"] != route[c["role"]] or not c["eligible"]:
            continue
        card = state["cards"][c["unit"] + "/" + c["method"]]
        basis[c["role"]] = {
            k: card[k] if k == "index" else quote(card[k], 120)
            for k in (
                "index",
                "method_id",
                "unit_id",
                "operator",
                "interface",
                "counterexample",
            )
            if k in card
        }
        if c.get("transfer"):
            basis[c["role"]].update(
                relation_id=card["relation_id"],
                source_status=card.get("source_status", "unspecified"),
                transfer=c["transfer"],
                support=c["support"],
                limitations=c.get("limitations", []),
            )
    return {"method_basis": basis}
