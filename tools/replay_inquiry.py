"""Read-only workbench replay. Report aggregate counts, never raw records or paths.

    python -m tools.replay_inquiry RUN_OR_RUNS_DIRECTORY [--corpus CURRENT_LIBRARY]

Only fit measurements are recomputed. No candidate execution, target access,
model calls, grade updates or journal writes. Current catalog status is not
attributed retroactively to historical reads.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from autorerep.knowledge import KnowledgeBase
from autorerep.knowledge.retrieval import POSITIVE
from autorerep.local import read_json, read_record
from autorerep.openlab import (
    discrimination,
    hub_measure,
    hub_probes,
    hub_synthesis,
    research_record,
)


def require(condition):
    if not condition:
        raise ValueError("Journal mismatch")


def _trace(s, counts):
    current = research_record.project(s)
    steps = current["steps"]
    if s.get("kernel_version") == 2:
        require(steps > 0)
    event = 0
    for step in range(steps + 1):
        view = research_record.project(s, step) if steps else current
        if step:
            require(event <= view["event"] <= len(s["events"]))
            for name, row in s["inquiry_log"]["timeline"][step - 1]["set"].items():
                if name.startswith("nodes/"):
                    require(name == "nodes/" + row["ref"])
            event = view["event"]
            counts["as_of_steps"] += 1
        nodes = {r["ref"]: r for r in view["nodes"]}
        require(len(nodes) == len(view["nodes"]))
        if steps and not step:
            require(not nodes and not view["comparisons"])
        for ref, row in nodes.items():
            run, version, kind, key = ref.split("/")
            require(
                (run, kind, key) == (s["id"], row["kind"], row["id"])
                and version.isdigit()
            )
            if kind in ("evidence", "decision") and row.get("validity") != "V":
                require(row.get("direction") is None and row.get("level") is None)
        require(all("program" not in q for q in view["comparisons"]))
    require(nodes == {r["ref"]: r for r in current["nodes"]})
    for key in ("comparisons", "changes", "insights"):
        require(view[key] == current[key])
    counts["typed_nodes"] += len(nodes)
    counts["decisions"] += len((s.get("hub") or {}).get("decisions", []))


def _fit(agent, row):
    key = row["id"]
    require(re.fullmatch(r"D[1-9]\d*", key))
    root = agent.base / "private"
    for name in (f"{key}-protocol.json", f"{key}.json"):
        receipt = read_json(root / name)
        require(receipt.get("id") == key and receipt.items() <= row.items())
    result = hub_measure.assess(agent, row)
    require(result.get("gain") is not None)
    for decision in agent.s.get("hub", {}).get("decisions", []):
        if decision.get("trial") == key and (audit := decision.get("audit")):
            for field in (
                "baseline",
                "candidate",
                "gain",
                "wins",
                "losses",
                "interval",
                "n",
                "n_groups",
                "guard_ok",
            ):
                require(result[field] == audit[field])


def _premise(agent, row, counts):
    require(re.fullmatch(r"K[1-9]\d*", row["id"]))
    root = agent.base / row["id"]
    plan = read_json(root / "protocol.json")
    require(plan["id"] == row["id"] and read_json(root / "audit.json") == row)
    require(all(row[k] == v for k, v in plan.items() if k != "status"))
    require(1 <= row["source"] <= len(agent.s["commands"]))
    if "readout" in plan:
        require(hub_probes.assess_premise(root) == row)
        counts["premises_recomputed"] += 1
    else:
        counts["legacy_premise_receipts"] += 1
    require(row["status"] in {"confirmed", "falsified", "unresolved"})
    counts["premises_" + row["status"]] += 1
    if (
        row["status"] == "unresolved"
        and agent.s["commands"][row["source"] - 1]["returncode"] == 0
    ):
        counts["unresolved_after_exit_zero"] += 1


def _card(card, kb, counts):
    def status(label):
        if label == "model_reviewed_draft":
            return "draft"
        return "other" if label and label != "unspecified" else "unspecified"

    require(card.get("relation_id") and card.get("relation", "").strip())
    counts["recorded_" + status(card.get("source_status"))] += 1
    if kb:
        unit = kb.detail(card["unit_id"])
        require(
            unit
            and any(
                e["id"] == card["method_id"]
                and e["relation_id"] == card["relation_id"]
                and e["type"] in POSITIVE
                and e["evidence"].strip()
                for e in unit["relations"]
            )
        )
        counts["current_" + status(unit["metadata"].get("record_status"))] += 1


def replay(base, kb=None):
    counts, failures = Counter(), Counter()
    files = (
        [base / "run.json"]
        if (base / "run.json").is_file()
        else sorted(base.glob("*/run.json"))
    )
    for file in files:
        step = "journal"
        try:
            s = read_record(file)
            agent = SimpleNamespace(s=s, base=file.parent)
            counts["v2" if s.get("kernel_version") == 2 else "v1"] += 1
            step = "trace"
            _trace(s, counts)
            step = "source"
            for row in s.get("cards", {}).values():
                _card(row, kb, counts)
            step = "premise"
            for row in s.get("prerequisites", []):
                _premise(agent, row, counts)
            step = "fit"
            for row in (s.get("study_results") or {}).get("trials", []):
                _fit(agent, row)
                counts["fit_recomputed"] += 1
            step = "comparison"
            for row in s.get("inquiry_log", {}).get("comparisons", []):
                if row["status"] != "measured":
                    counts["comparisons_unmeasured"] += 1
                    continue
                require(re.fullmatch(r"Q[1-9]\d*", row["id"]))
                plan = read_json(agent.base / "private" / (row["id"] + ".json"))
                require(all(row[k] == v for k, v in plan.items() if k != "status"))
                require(
                    discrimination.read_comparison(agent.base, row) == row["result"]
                )
                counts["comparisons_recomputed"] += 1
            step = "synthesis"
            for row in (s.get("hub") or {}).get("syntheses", []):
                require(re.fullmatch(r"J[1-9]\d*", row["id"]))
                root = agent.base / row["id"]
                require(read_json(root / "audit.json") == row)
                require(
                    read_json(root / "protocol.json")["synthesis"] == row["synthesis"]
                )
                if "measurement" in row:
                    require(hub_synthesis.assess(root) == row["measurement"])
                    counts["syntheses_recomputed"] += 1
                else:
                    counts["syntheses_unmeasured"] += 1
            counts["verified_runs"] += 1
        except (
            KeyError,
            OSError,
            TypeError,
            ValueError,
            IndexError,
            ArithmeticError,
            EOFError,
            AttributeError,
        ):
            failures[step] += 1
    return {
        "runs": len(files),
        "counts": dict(counts),
        "failed_runs_by_first_issue": dict(failures),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    try:
        summary = replay(
            args.directory, KnowledgeBase(args.corpus) if args.corpus else None
        )
    except (OSError, ValueError, KeyError, TypeError):
        parser.error("The catalog or journal directory could not be read.")
    print(json.dumps(summary, indent=2))
    raise SystemExit(
        0 if summary["runs"] and not summary["failed_runs_by_first_issue"] else 1
    )
