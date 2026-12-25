"""Compare two workbench retrieval paths offline on identical source queries.

Run python -m tools.compare_routing --output retrieval.json. No model calls,
experimental panels, GPU jobs, source changes, or precomputed study logs.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

from autorerep.knowledge import transfer
from autorerep.local import Workspace
from autorerep.openlab import notebook
from tools.benchmark_kb import HeldOut, hidden_query, masked


def empty_state():
    return {"hypotheses": [], "routes": [], "cards": {}}


def compare(kb, cases, column):
    """Score source recovery by rank among pairs, with cold state for each query."""
    results = []
    for target, query in cases:
        options = []
        old = notebook.references(kb, [query], {}, {}, options)
        new = transfer.search(kb, empty_state(), [query])
        row = {"target": target}
        for name, pairs in (
            ("before", [options[r[0]] for r in old[:10]]),
            ("after", [[r[1], r[3]] for r in new[:10]]),
        ):
            row[name] = {
                "rank_in_10": next(
                    (i for i, p in enumerate(pairs, 1) if p[column] == target), 0
                ),
                "pairs": [f"{u}/{m}" for u, m in pairs],
                "units": len({u for u, _ in pairs}),
                "methods": len({m for _, m in pairs}),
                "families": len({kb.detail(m)["group"] for _, m in pairs}),
            }
        results.append(row)
    if not results:
        return {"n": 0}
    summary = {"n": len(results)}
    hits = {}
    for name in ("before", "after"):
        rows = [r[name] for r in results]
        metrics = {}
        for k in (1, 5, 10):
            count = sum(0 < r["rank_in_10"] <= k for r in rows)
            metrics[f"top_{k}"] = {"hits": count, "rate": round(count / len(rows), 6)}
        for field in ("units", "methods", "families"):
            metrics[f"mean_distinct_{field}_in_10"] = round(
                mean(r[field] for r in rows), 4
            )
        summary[name] = metrics
        hits[name] = {r["target"] for r in results if 0 < r[name]["rank_in_10"] <= 5}
    summary["gains_5"] = sorted(hits["after"] - hits["before"])
    summary["losses_5"] = sorted(hits["before"] - hits["after"])
    summary["cases"] = results
    return summary


def run(kb):
    masked_units = []
    for paper, text in sorted(kb.held.items()):
        uid = "U-" + paper.removeprefix("P-")
        unit = kb.detail(uid)
        q = hidden_query(kb.detail(paper), unit, text)
        if q and (query := masked(q, unit)):
            masked_units.append((uid, query))

    methods, boundaries = [], []
    state = empty_state()
    for node in kb.graph()["nodes"]:
        if node["kind"] == "paper":
            continue
        key = node["id"]
        item = kb.detail(key)
        if any(
            e["type"] in transfer.POSITIVE and (e["evidence"] or "").strip()
            for e in item["relations"]
        ):
            if node["kind"] == "method" and item["metadata"].get("name_en"):
                methods.append((key, item["metadata"]["name_en"]))
        elif any(e["type"] == "contrasts" for e in item["relations"]):
            rows = transfer.search(kb, state, [key], contrasts=True)
            boundaries.append(
                {
                    "id": key,
                    "found": any(key in r["boundary_only"].split("/") for r in rows),
                }
            )
    if state["cards"] or state.get("lookup"):
        raise ValueError("Boundary-only lookups must not create eligible pairs.")
    return {
        "corpus": kb.stats(),
        "before": "notebook.references",
        "after": "transfer.search",
        "unit_of_rank": "A unit-method pair. Rank 0 means absent in the top 10.",
        "scope": "Cold single-query retrieval only. No method selection, model or intervention.",
        "papers_with_section_10": len(kb.held),
        "boundary_only": sorted(boundaries, key=lambda r: r["id"]),
        "masked_unit": compare(kb, masked_units, 0),
        "method_name": compare(kb, sorted(methods), 1),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--corpus", type=Path, help="Default: the configured local knowledge base."
    )
    p.add_argument("--output", type=Path, help="Write the full per-query JSON here.")
    args = p.parse_args()
    path = args.corpus or Workspace().config["kb_path"]
    if not path:
        p.error("Supply --corpus or configure the local knowledge base.")
    report = run(HeldOut(path))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(report["corpus"], "section 10:", report["papers_with_section_10"])
    for kind in ("masked_unit", "method_name"):
        r = report[kind]
        print(kind, r["n"], r.get("before"), r.get("after"))
        print(
            "Top 5 gains:",
            len(r.get("gains_5", [])),
            "losses:",
            len(r.get("losses_5", [])),
        )
    print(
        "Boundary lookups:",
        sum(r["found"] for r in report["boundary_only"]),
        "/",
        len(report["boundary_only"]),
    )


if __name__ == "__main__":
    main()
