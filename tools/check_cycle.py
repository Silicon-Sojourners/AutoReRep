"""Replay an AutoReRep workbench cycle without executing a project or opening unused outcomes.

python -m tools.check_cycle RUN_ID [RUN_ID ...] [--output summary.json] [--check-allocations]

The optional host allocation check inspects role, group and row-index metadata
only. Default replay needs no private directory. Model calls, CUDA allocations, command
receipts and numerical results are different observations and are reported separately.
"""

import argparse
import json
import os
import re
from collections import Counter
from datetime import datetime
from itertools import groupby
from pathlib import Path
from statistics import NormalDist

import numpy as np

from autorerep.openlab import (
    cycle,
    findings,
    hypothesis,
    repoaudit,
    site_test,
    taskmetrics,
)
from autorerep.openlab.repoagent import best
from tools.check_repositories import (
    checked,
    files,
    pair,
    read,
    replay,
    require,
    same,
    same_file,
)


def panel_family(s, at, n=0):
    """Use the number reserved at registration, even for an older, still unused panel."""
    ext = s.get("panel_extension")
    if ext:
        require(isinstance(at, str), "Missing registration time")
    if ext and datetime.fromisoformat(at) < datetime.fromisoformat(ext["at"]):
        require(n <= ext["original"], "Panel used before reservation")
        return ext["original"]
    return s["hypothesis_panels"]


def reservation(s):
    ext = s.get("panel_extension")
    events = [e for e in s["events"] if e["tool"] == "extend_panels"]
    same(len(events), int(bool(ext)), "Extension event count")
    if not ext:
        return None
    original, added = ext["original"], ext["panels"]
    same(events[0]["role"], "Host", "Extension owner")
    same(events[0]["detail"], str(added), "Reserved panel details")
    require(
        original > 0
        and added
        and datetime.fromisoformat(events[0]["at"])
        >= datetime.fromisoformat(ext["at"]),
        "Extension registration",
    )
    same(original + len(added), s["hypothesis_panels"], "Extension family")
    for j, p in enumerate(added, original + 1):
        same(p["id"], f"P{j}", "Extension panel order")
        require(p["groups"] >= 10, "Extension group count")
    return ext


def allocation_metadata(path):
    # NumPy's NPZ reader is lazy. Do not materialize X, y or any auxiliary tensors.
    with np.load(checked(path), allow_pickle=False) as data:
        return data["role"].astype(str), data["groups"]


def allocations(root, s):
    """Independently bind all scored panels to the original or appended allocation."""
    private = root / "private"
    require(
        private.is_dir()
        and not private.is_symlink()
        and not getattr(private, "is_junction", lambda: False)(),
        "Missing local allocation metadata",
    )
    home = root.parent.parent
    slug = s["project"]["id"]
    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", slug), "Allocation project ID")
    source = checked(checked(home / "projects") / slug)
    role, groups = allocation_metadata(private / "data.npz")
    source_role, source_groups = allocation_metadata(source / "data.npz")
    require(
        np.array_equal(role, source_role) and np.array_equal(groups, source_groups),
        "Changed original allocations",
    )
    original_rows = len(groups)
    ext = s.get("panel_extension")
    initial = ext["original"] if ext else s["hypothesis_panels"]
    plan = {f"P{i}": private for i in range(1, initial + 1)}
    plan.update({f"E{i}": private for i in range(1, s["panels"] + 1)})
    plan["T1"] = private
    if ext:
        attached = checked(private / "extension")
        stage = checked(checked(home / "supplemental-panels") / slug)
        manifest = read(attached / "manifest.json")
        same(manifest, read(stage / "manifest.json"), "Reservation manifest")
        same(manifest["project"], slug, "Extension project")
        same(manifest.get("source", ""), ext["source"], "Extension source")
        same(manifest["panels"], ext["panels"], "Extension panels")
        for panel in ext["panels"]:
            key = panel["id"]
            roles, tags = allocation_metadata(stage / f"{key}.npz")
            require(
                set(roles) == {"diagnosis"}
                and len(np.unique(tags)) == panel["groups"]
                and not np.intersect1d(groups, tags).size,
                "Extension group overlap or role mismatch",
            )
            ids = np.load(checked(attached / f"{key}.npy"), allow_pickle=False)
            require(
                np.array_equal(ids, np.arange(len(groups), len(groups) + len(tags))),
                "Extension row allocation",
            )
            role, groups = np.concatenate((role, roles)), np.concatenate((groups, tags))
            plan[key] = attached
        new_role, new_groups = allocation_metadata(attached / "extended.npz")
        require(
            np.array_equal(role, new_role) and np.array_equal(groups, new_groups),
            "Extended allocation differs from original and staged groups",
        )
    recorded = {item["id"] for item in s["evidence"]}
    used = np.zeros(len(groups), dtype=bool)
    seen = set(groups[np.isin(role, ["fit", "pilot"])].tolist())
    counts = {}
    for key, folder in plan.items():
        ids = np.load(checked(folder / f"{key}.npy"), allow_pickle=False)
        require(
            ids.ndim == 1
            and ids.dtype.kind in "iu"
            and 0 < len(ids) == len(np.unique(ids))
            and ids.min() >= 0
            and ids.max() < (original_rows if folder == private else len(groups)),
            key + " row allocation",
        )
        stage = "target" if key == "T1" else "diagnosis"
        tags = set(groups[ids].tolist())
        require(
            not used[ids].any()
            and not seen.intersection(tags)
            and np.all(role[ids] == stage),
            key + " reused or wrong-role allocation",
        )
        used[ids] = True
        seen.update(tags)
        counts[key] = len(tags)
        if key not in recorded:
            continue
        panel = checked(root / key)
        same(
            read(panel / "protocol.json")["ids"], ids.tolist(), key + " allocated rows"
        )
        if (panel / "matrix.npz").exists():
            with np.load(checked(panel / "matrix.npz"), allow_pickle=False) as matrix:
                require(
                    np.array_equal(matrix["groups"], groups[ids]),
                    key + " allocated groups",
                )
    require(
        np.array_equal(used, np.isin(role, ["diagnosis", "target"])),
        "Incomplete assessment allocation",
    )
    return counts


def _load_receipt(item):
    value = item.get("checkpoint_loaded")
    require(value is None or isinstance(value, bool), "Invalid checkpoint receipt")
    if item.get("loaded_parameters") is not None:
        count = item["loaded_parameters"]
        require(type(count) is int and count >= 0, "Invalid parameter count")
        same(value, count > 0, "Checkpoint receipt")
    return value


def command_log(s):
    commands, calls = s["commands"], s["calls"]
    tools = Counter(t for c in calls for t in c["tools"])
    roles = Counter(c["role"] for c in calls)
    stages = [name for name, _ in groupby(c["role"] for c in calls)]
    requested = Counter((c["role"], name) for c in calls for name in c["tools"])
    require(len(calls) <= s["usage"]["requests"], "Extra model calls")
    same(sum(c["tokens"] for c in calls), s["usage"]["tokens"], "Usage")
    receipts = {}
    for event in s["events"]:
        if event["tool"] in {
            "shell",
            "ground",
            "hypothesize",
            "prerequisite",
            "route_methods",
            "test_hypothesis",
            "direction",
            "evaluate",
        }:
            key = (event["role"], event["tool"])
            require(requested[key] > 0, "No matching model request for stage and tool")
            requested[key] -= 1
        if event["tool"] != "shell" or event["summary"].startswith("Retry"):
            continue
        detail = event["detail"]
        if "…omitted…" in detail and len(detail) >= 30000:
            # The event logger retains just the beginning and end of long commands.
            match = re.search(r'"command_id":(\d+)}$', detail)
            require(match, "Missing shell command_id in truncated receipt")
            num = int(match[1])
            require(
                1 <= num <= len(commands) and num not in receipts,
                "Invalid truncated command_id",
            )
            require(
                detail.startswith(
                    '{"command":'
                    + json.dumps(commands[num - 1]["command"], ensure_ascii=False)[:300]
                ),
                "Shell prefix",
            )
            receipts[num] = "partial"
            continue
        args, response = map(json.loads, detail.split("\n\n", 1))
        num = response.pop("command_id")
        require(
            type(num) is int and 1 <= num <= len(commands) and num not in receipts,
            "Invalid shell command_id",
        )
        command = commands[num - 1]
        same(args["command"], command["command"], f"Command {num}")
        same(
            response,
            {k: v for k, v in command.items() if k not in ("at", "command", "node")},
            f"Shell output {num}",
        )
        receipts[num] = "shell"
    for n, c in enumerate(commands, 1):
        _load_receipt(c)
        if "cuda_peaks_mb" in c:
            require(
                all(np.isfinite(x) and x >= 0 for x in c["cuda_peaks_mb"]),
                "Invalid CUDA measurement",
            )
            same(
                c.get("peak_mb"),
                max(c["cuda_peaks_mb"], default=None),
                f"CUDA peak {n}",
            )
    require(
        len(receipts) <= tools["shell"], "More receipts than requested shell commands"
    )
    return {
        "models": dict(Counter(c["model"] for c in calls)),
        "calls": len(calls),
        "requests_without_reply": s["usage"]["requests"] - len(calls),
        "roles": dict(roles),
        "stages": stages,
        "tools": dict(tools),
        "tokens": s["usage"]["tokens"],
    }, receipts


def anchors(root, s, receipts):
    commands = s["commands"]
    observations = []
    for n, k in enumerate(s["prerequisites"], 1):
        key = f"K{n}"
        same(k["id"], key, "Prerequisite ID")
        folder = checked(root / key)
        same(read(folder / "audit.json"), k, key)
        protocol = read(folder / "protocol.json")
        same(
            protocol,
            {
                **{
                    name: value
                    for name, value in k.items()
                    if name not in {"source", "value", "error"}
                },
                "status": "unresolved",
            },
            key,
        )
        if k.get("retry_of"):
            previous = next(
                (
                    item
                    for item in s["prerequisites"][: n - 1]
                    if item["id"] == k["retry_of"]
                ),
                None,
            )
            require(
                previous and previous["status"] == "unresolved",
                "Invalid prerequisite retry",
            )
            for field in ("method", "hypothesis", "condition", "minimum", "maximum"):
                same(k[field], previous[field], key + " retry " + field)
        num = k["source"]
        require(
            1 <= num <= len(commands) and num not in receipts,
            "Invalid prerequisite command_id",
        )
        cmd = commands[num - 1]
        same(cmd["command"], k["command"], key + " command")
        receipts[num] = key
        value = None
        if cmd["returncode"] == 0:
            try:
                line = cmd["output"].strip().splitlines()[-1]
                # Earlier, prefix-free probes must retain their original unresolved outcomes.
                if "retry_of" in protocol:
                    line = re.sub(
                        r"^(?:PROBE_STAT|STATISTIC|RESULT)\s*[:=]?\s*",
                        "",
                        line,
                        flags=re.IGNORECASE,
                    )
                value = float(line)
            except (ValueError, IndexError):
                pass
        if value is None or not np.isfinite(value):
            same(k["status"], "unresolved", key + " status")
        else:
            same(k["value"], value, key + " output")
            same(
                k["status"],
                "confirmed" if k["minimum"] <= value <= k["maximum"] else "falsified",
                key + " status",
            )
    for i, card in enumerate(s["task_cards"], 1):
        same(card["version"], i, "Task version")
        same(read(root / f"task-v{i}.json"), card, "Task card")
        same(card["task"]["objective"], s["goal"], "Task objective")
        same(card["metric"], s["project"]["metric"], "Task metric")
        for o in card["observations"]:
            num = o["command"]
            require(num in receipts, "Missing observation command_id")
            c = commands[num - 1]
            require(
                c["returncode"] == 0 and c["output"].strip(),
                "Failed observation source",
            )
            same(o["source"], c["command"][:260], "Observation command")
            same(o["output"], c["output"][-1000:], "Observation output")
            same(o["device"], c.get("device"), "Observation device")
            observations.append(
                {"id": o["id"], "command_id": num, "peak_mb": c.get("peak_mb")}
            )
    same(s["grounding"], s["task_cards"][-1] if s["task_cards"] else {}, "Grounding")
    return observations


def fit_diagnostics(s, event, r):
    """Check fit-only feedback on retained aggregates. Never infer raw arm reuse."""
    review = r.get("control_review")
    if review:
        rows = {k: v for k, v in r["readings"].items() if k.startswith("control_")}
        same(
            [p["name"] for p in review["pairs"]], list(rows), "Fit control review order"
        )
        for item in review["pairs"]:
            row = rows[item["name"]]
            width = row.get("normal_noise_scale_at_fit_n")
            same(item["difference"], row["mean"], "Fit control review difference")
            same(item["tolerance"], row["tolerance"], "Fit control review tolerance")
            same(item["noise_scale"], width, "Fit control review noise")
            if width is not None:
                family = panel_family(s, event.get("at"))
                tail = 0.025 / (family * (4 + 2 * len(rows)))
                scale = (
                    NormalDist().inv_cdf(1 - tail)
                    * row["group_sd"]
                    / np.sqrt(r["query_groups"])
                )
                same(width, float(scale), "Fit control scale")
    preview = r.get("task_preview")
    if preview:
        metric = s["project"]["metric"]
        same(preview["metric"], metric, "Fit preview metric")
        scores = {
            "candidate": preview["scores"]["specialist"],
            "baseline": preview["scores"]["baseline"],
        }
        guards = repoaudit.GUARDS[metric]
        if metric == "mae" and "peak_mae" not in scores["baseline"]:
            guards = {"rmse": 0.0}
        gains = {k: taskmetrics._gain(scores, k, "baseline") for k in (metric, *guards)}
        same(preview["gains"], gains, "Fit preview gains")
        same(
            preview["guard_declines"],
            [k for k in guards if gains[k] < -guards[k]],
            "Fit guard declines",
        )
    return {k: r[k] for k in ("control_review", "task_preview") if k in r}


def rehearsals(s):
    """Check arithmetic in retained tool responses. No fit examples or raw queries are opened."""
    out = []
    for event in s["events"]:
        if event["tool"] not in {"test_hypothesis", "evaluate"} or event[
            "summary"
        ].startswith("Retry"):
            continue
        detail = event["detail"]
        if "…omitted…" in detail or '"rehearsal"' not in detail:
            continue
        args, text = detail.split("\n\n", 1)
        args = json.loads(args)
        if str(args.get("rehearsal")).lower() not in {"true", "1"}:
            continue
        r = json.loads(text)
        require(
            r["scope"].startswith("Fit rehearsal only")
            and not {"validity", "gate", "eligible"} & r.keys(),
            "Rehearsal presented as evidence",
        )
        same(
            [t["stage"] for t in r["telemetry"]],
            ["fit rehearsal", "fit permutation"],
            "Fit execution",
        )
        require(all(t["returncode"] == 0 for t in r["telemetry"]), "Failed rehearsal")
        if event["tool"] == "test_hypothesis":
            rows = r["readings"]
            same(
                rows["increment"]["mean"],
                rows["specialist"]["mean"] - rows["baseline"]["mean"],
                "Fit increment",
            )
            for name, row in rows.items():
                value = row["mean"]
                if name.startswith("control_"):
                    bound = float(args["control_tolerance"])
                    same(row["tolerance"], bound, "Fit control bound")
                    same(row["upper_margin"], bound - value, "Fit upper margin")
                    same(row["lower_margin"], bound + value, "Fit lower margin")
                else:
                    floor = float(args[name if name == "increment" else name + "_min"])
                    same(row["floor"], floor, "Fit floor")
                    same(row["margin"], value - floor, "Fit margin")
        else:
            same(r["metric"], s["project"]["metric"], "Fit task")
            same(r["signal"]["predicted"], args["sign"], "Fit mechanism sign")
            for arm in ("baseline", "control", "reference"):
                same(
                    r["primary_gains"][arm],
                    taskmetrics._gain(r["scores"], r["metric"], arm),
                    "Fit primary",
                )
            for guard, gain in r["secondary_gains_vs_baseline"].items():
                same(
                    gain,
                    taskmetrics._gain(r["scores"], guard, "baseline"),
                    "Fit secondary",
                )
        out.append(
            {
                "tool": event["tool"],
                "groups": r["query_groups"],
                "rows": r["query_rows"],
                "concerns": r["concerns"],
                "checkpoint_loaded": _load_receipt(r["telemetry"][0]),
                **fit_diagnostics(s, event, r),
            }
        )
    return out


def pretrained(root, s):
    info = s["project"].get("pretrained")
    if not info:
        return None
    weights = files(root / "weights")
    same(sorted(weights), sorted(info["weights"]), "Pretrained file set")
    size = sum(path.stat().st_size for path in weights.values())
    require(size > 0, "Empty pretrained weights")
    same(size, info["bytes"], "Pretrained bytes")
    if baseline := info.get("baseline"):
        same(read(root / "baseline.json"), baseline, "Pretrained baseline")
        same(baseline["metric"], s["project"]["metric"], "Baseline metric")
        if "scores" in baseline:
            same(
                baseline["scores"][baseline["metric"]],
                baseline["value"],
                "Reference measurement",
            )
        require(
            np.isfinite(baseline["value"])
            and baseline["n"] > 0
            and baseline["parameters"] > 0,
            "Missing or invalid pretrained baseline",
        )
    return {
        "weights": sorted(weights),
        "bytes": size,
        "baseline": info.get("baseline"),
        "load_commands": [
            i
            for i, c in enumerate(s["commands"], 1)
            if c.get("checkpoint_loaded") is True
        ],
    }


def telemetry(logs, tree, original, stages):
    same([x["stage"] for x in logs], stages, "Measurement stages")
    require(all(x["returncode"] == 0 for x in logs), "Failed scored command")
    used = set(logs[-1].get("executed_files") or []) & tree.keys()
    author = used & original.keys()
    unchanged = {f for f in author if same_file(original[f], tree[f])}
    return {
        "stages": stages,
        "device": logs[-1]["device"],
        "peak_mb": logs[-1]["peak_mb"],
        "checkpoint_loaded": _load_receipt(logs[-1]),
        "loaded_parameters": logs[-1].get("loaded_parameters"),
        "baseline_max_error": logs[-1].get("baseline_max_error"),
        "author_unchanged": sorted(unchanged),
        "author_modified": sorted(author - unchanged),
        "added": sorted(used - author),
    }


def control_exposure(path, count):
    """Describe changes in raw output units. A quiet score alone cannot establish sensitivity."""
    with np.load(checked(path), allow_pickle=False) as data:
        arms = {k: data[k] for k in hypothesis.KEYS[:3]}
        a, b = data["control"], data["control_reference"]
    if a.ndim == arms["specialist"].ndim:
        a, b = a[:, None], b[:, None]
    out = []
    for j in range(count):
        left, right = a[:, j], b[:, j]
        delta = np.abs(left.astype(float) - right).reshape(len(left), -1)
        out.append(
            {
                "name": f"control_{j + 1}",
                "exact_matches": {
                    side: key
                    for side, arm in (("A", left), ("B", right))
                    for key, values in arms.items()
                    if np.array_equal(arm, values)
                },
                "mean_abs_change": float(delta.mean()),
                "max_abs_change": float(delta.max()),
                "changed_rows": int(np.count_nonzero(delta.any(axis=1))),
            }
        )
    return out


def mechanism(root, s, e, n, original, seen_rows, seen_groups):
    key = f"P{n}"
    require(
        key == e["id"] == e["protocol"] and n <= s["hypothesis_panels"],
        "Hypothesis panel order",
    )
    folder = checked(root / key)
    p = read(folder / "protocol.json")
    same(p.get("study_id", s["id"]), s["id"], "Registered owner")
    same(p["id"], key, "Registered hypothesis")
    same(p["family"], panel_family(s, p.get("time"), n), "Multiplicity")
    same(p["seed"], 17, "Seed")
    for name in ("gpu", "cpus", "memory_mb"):
        same(p["resources"][name], s[name], key + " " + name)
    b = p["bundle"]
    hypothesis.validate(p, b)
    h = p["hypothesis"]
    same(
        b,
        next((v for v in s["routes"] if v["id"] == e["route"]), None),
        "Registered methods",
    )
    require(
        h["id"] == b["hypothesis"] == e["hypothesis"] and h["site"] == e["site"],
        "Hypothesis binding",
    )
    live = next((v for v in s["hypotheses"] if v["id"] == h["id"]), None)
    require(live is not None, "Missing hypothesis")
    same({**live, "status": h["status"]}, h, "Registered hypothesis")
    require(1 <= p["task_version"] <= len(s["task_cards"]), "Unregistered task version")
    card = s["task_cards"][p["task_version"] - 1]
    for m in b["methods"]:
        require(m["unit"] + "/" + m["method"] in s["cards"], "Missing source method")
    row = {
        k: e.get(k)
        for k in (
            "id",
            "hypothesis",
            "route",
            "validity",
            "direction",
            "level",
            "gate",
            "summary",
        )
    }
    scoring = p.get("scoring", "measured")
    same(e.get("scoring", scoring), scoring, key + " scoring")
    band = p.get("neutral_band", 0.0)
    same(e.get("neutral_band", 0.0), band, key + " neutral band")
    row.update(
        verified=False,
        family=p["family"],
        analysis_recorded=bool(e.get("analysis")),
        scoring=scoring,
        neutral_band=band,
    )
    if not (folder / "audit.json").is_file():
        require(
            e["validity"] == "X"
            and not e["gate"]
            and e["summary"].startswith("Interrupted"),
            "Missing audit",
        )
        return row
    a = read(folder / "audit.json")
    for name, value in a.items():
        same(e.get(name), value, key + " " + name)
    same(a["telemetry"][:2], read(folder / "pilot.json"), key + " pilot")
    if "checks" not in a:
        require(
            a["validity"] == "X"
            and not e["gate"]
            and a["summary"].startswith("Protocol failure"),
            "Missing measurements",
        )
        return row
    with np.load(checked(folder / "matrix.npz"), allow_pickle=False) as matrix:
        raw = {k: matrix[k] for k in hypothesis.KEYS}
        if p.get("site_test"):
            same(e.get("site_test"), p["site_test"], key + " site protocol")
            raw[site_test.TRACE] = matrix[site_test.TRACE]
            require(
                a["telemetry"][0].get("bypass"), key + " missing reachability check"
            )
        idx, groups = matrix["index"], matrix["groups"]
    size = len(p["ids"])
    require(
        idx.tolist() == p["ids"]
        and len(set(p["ids"])) == size
        and groups.shape == (size,),
        "Row registration",
    )
    tags = set(groups.tolist())
    ext = s.get("panel_extension")
    if ext and n > ext["original"]:
        same(
            len(tags),
            ext["panels"][n - ext["original"] - 1]["groups"],
            key + " reserved groups",
        )
    require(
        not seen_rows.intersection(p["ids"]) and not seen_groups.intersection(tags),
        "Reused row or group",
    )
    seen_rows.update(p["ids"])
    seen_groups.update(tags)
    k = len(b["controls"])
    for name, x in raw.items():
        shapes = (
            [(size,)]
            if name != "control"
            else ([(size, k), (size,)] if k == 1 else [(size, k)])
        )
        require(x.shape in shapes and np.isfinite(x).all(), key + " invalid " + name)
    hypothesis.verify_scores(checked(folder / "raw.npz"), p, raw)
    if scoring != "measured":
        row["control_exposure"] = control_exposure(folder / "raw.npz", k)
    fresh = hypothesis.audit(raw, groups, p)
    if fresh["direction"] == 0:
        require(
            fresh["validity"] == "V"
            and band > 0
            and not e["gate"]
            and all(
                -band < c["low"] <= c["high"] < band
                if c["name"] in {"specialist", "confirmation", "increment"}
                else c["passed"]
                for c in fresh["checks"]
            ),
            key + " neutral result violates registered bounds",
        )
    for name, value in fresh.items():
        same(a[name], value, key + " recomputed " + name)
    # Keep the unshifted performance effect and the thresholded attribution separate.
    derived = findings.panel(dict(fresh, kind="hypothesis", scoring=scoring))
    signal = derived.get("performance")
    if "performance" in e or "performance" in s:
        same(e.get("performance"), signal, key + " performance signal")
    if signal:
        delta = next(c for c in fresh["checks"] if c["name"] == "increment")
        minimum = float(p["increment"])
        same(signal["minimum"], minimum, key + " performance threshold")
        for k in ("low", "high"):
            same(signal[k], delta[k] + minimum, key + " unshifted " + k)
    row.update(derived)
    gate = (
        fresh["validity"] == "V"
        and fresh["direction"] == 1
        and fresh["level"] == "F"
        and h["site"] in card["model"]["modifiable"]
    )
    same(e["gate"], gate, key + " gate")
    execution = telemetry(
        a["telemetry"],
        files(folder / "tree"),
        original,
        ["pilot", "permutation", "diagnosis"],
    )
    row.update(
        verified=True,
        execution=execution,
        rows=size,
        groups=len(tags),
        checks=fresh["checks"],
    )
    return row


def _decision(s, event, index):
    """Replay the evidence decision at the time of the trial, excluding later findings."""
    key = event["id"]
    order = next((i for i, item in enumerate(s["evidence"]) if item["id"] == key), None)
    require(order is not None, key + " missing evidence")
    evidence = s["evidence"][order]
    state = {
        **s,
        "evidence": s["evidence"][:order],
        "evaluations": s["evaluations"][:index],
        "directions": [dict(d) for d in s["directions"]],
        "validated": [],
        "round": 0,
    }
    d = next((d for d in state["directions"] if d["id"] == event["node"]), None)
    require(
        d and cycle.live_direction(state, d),
        key + " unsupported intervention direction",
    )
    same(event["claim"], d["operation"], key + " intervention claim")
    same(event["control"], d["control"], key + " intervention control")
    same(event["parents"], [d["id"]], key + " parent direction")
    eligible = {}
    if key == "T1":
        # A strong performance interval alone cannot qualify a contradicted mechanism.
        for earlier in state["evaluations"]:
            if best({**state, "evaluations": [earlier]}):
                eligible[earlier["id"]] = min(c["low"] for c in earlier["comparisons"])
    cycle.intervention_result(state, event)
    for field, value in state["evidence"][-1].items():
        same(evidence.get(field), value, key + " evidence " + field)
    return bool(state["validated"]), eligible


def interventions(root, s, original, seen_rows, seen_groups):
    trees, trials, validated = {}, [], []
    same(
        [item["id"] for item in s["evidence"] if item["kind"] == "intervention"],
        [e["id"] for e in s["evaluations"]],
        "Intervention journal order",
    )
    for n, event in enumerate(s["evaluations"], 1):
        key = event["id"]
        target = key == "T1"
        require(
            (target and n == len(s["evaluations"]) and s["project"]["holdout_used"])
            or (key == f"E{n}" and n <= s["panels"]),
            "Unregistered trial",
        )
        folder = checked(root / key)
        p, a = read(folder / "protocol.json"), read(folder / "audit.json")
        same(p["stage"], "target" if target else "diagnosis", key + " stage")
        same(p["study_id"], s["id"], key + " owner")
        same(p["family"], 1 if target else s["panels"], key + " family")
        same(p["metric"], s["project"]["metric"], key + " metric")
        same(p["seed"], 17, key + " seed")
        same(p["proposal"]["id"], key, key + " proposal")
        for name in ("gpu", "cpus", "memory_mb"):
            same(p["resources"][name], s[name], key + " " + name)
        for name in ("metric", "stage", "guards"):
            same(a[name], p[name], key + " " + name)
        for name, value in p["proposal"].items():
            same(a[name], value, key + " proposal " + name)
        for name, value in a.items():
            same(event.get(name), value, key + " audit " + name)
        verified_direction, eligible = _decision(s, event, n - 1)
        if verified_direction:
            validated.append(event["node"])
        row = {
            "id": key,
            "stage": p["stage"],
            "verified": False,
            "verdict": a["verdict"],
            "validated": verified_direction,
            "scores": a["scores"],
            "comparisons": a.get("comparisons", []),
            "guard_checks": a.get("guard_checks", []),
        }
        trials.append(row)
        if not a["scores"]:
            require(a["verdict"] == "invalid" and not a["eligible"], key + " unscored")
            continue
        trees[key] = (folder, files(folder / "tree"))
        if target:
            row["pair"] = pair(root.parent.parent, s, p, eligible, trees)
        row.update(
            replay(folder, p, a, s["project"]["dataset"], seen_rows, seen_groups)
        )
        if p["proposal"].get("site_test"):
            with (
                np.load(checked(folder / "matrix.npz"), allow_pickle=False) as matrix,
                np.load(checked(folder / "raw.npz"), allow_pickle=False) as frozen,
            ):
                require(
                    np.array_equal(matrix[site_test.TRACE], frozen[site_test.TRACE]),
                    key + " site trace",
                )
                checks = site_test.verify_step(
                    matrix,
                    matrix["truth"],
                    matrix["groups"],
                    p["proposal"],
                    p["metric"],
                    p["family"],
                    target,
                )
                for field, expected in checks.items():
                    same(a.get(field), expected, key + " " + field)
        logs = read(folder / "telemetry.json")
        same(logs, a["telemetry"], key + " execution")
        same(logs[:-1], p["telemetry"], key + " pilots")
        row["execution"] = telemetry(
            logs,
            trees[key][1],
            original,
            ["target"] if target else ["pilot", "permutation", "diagnosis"],
        )
    same(s.get("validated", []), validated, "Validated directions")
    return trials


def verify(root, *, check_allocations=False):
    root = checked(Path(root))
    s = read(root / "run.json")
    require(
        root.name == s["id"] and s.get("project") and "hypothesis_panels" in s,
        "Expected a workbench cycle",
    )
    brief = read(root / "brief.json")
    ext = reservation(s)
    same(s["goal"], brief["goal"], "Goal")
    project = s["project"]
    source = {}
    for k in (
        "id",
        "title",
        "venue",
        "paper_url",
        "repo_url",
        "commit",
        "dataset",
        "metric",
        "pretrained",
    ):
        same(project.get(k), brief["source"].get(k), "Source " + k)
        source[k] = project.get(k)
    original = files(root / "original")
    calls, receipts = command_log(s)
    observations = anchors(root, s, receipts)
    commands = s["commands"]
    unknown = sorted(set(range(1, len(commands) + 1)) - set(receipts))
    require(not unknown or s["status"] != "completed", "Unlinked commands")
    shell = {
        "count": len(commands),
        "failed": sum(c["returncode"] != 0 for c in commands),
        "linked": len(receipts),
        "unlinked": unknown,
        "partial": sum(v == "partial" for v in receipts.values()),
        "devices": dict(Counter(c.get("device") or "unknown" for c in commands)),
        "cuda_commands": [
            i for i, c in enumerate(commands, 1) if (c.get("peak_mb") or 0) > 0
        ],
        "peak_mb": max((c.get("peak_mb") or 0 for c in commands), default=0),
        "author_paths": sorted(
            {p for c in commands for p in c.get("executed_files", []) if p in original}
        ),
    }
    seen_rows, seen_groups = set(), set()
    panels = [e for e in s["evidence"] if e["kind"] == "hypothesis"]
    tests = [
        mechanism(root, s, e, i, original, seen_rows, seen_groups)
        for i, e in enumerate(panels, 1)
    ]
    trials = interventions(root, s, original, seen_rows, seen_groups)
    signal = findings.performance(s)
    if "performance" in s:
        same(s["performance"], signal, "Study performance and final target")
    if project.get("pretrained", {}).get("baseline"):
        for row in trials:
            if not row["verified"]:
                continue
            error = row["execution"]["baseline_max_error"]
            require(
                error is not None and np.isfinite(error) and error >= 0,
                "Missing blinded baseline comparison",
            )
            if row["validated"]:
                direction = next(
                    d for d in s["directions"] if d["id"] in s["validated"]
                )
                used = {*direction["parents"], row["pair"]["selected"], "T1"}
                row["checkpoint_chain"] = all(
                    item["execution"]["checkpoint_loaded"] is True
                    for item in tests + trials
                    if item["id"] in used
                )
    return {
        "id": s["id"],
        "extension": ext,
        "allocation_groups": allocations(root, s) if check_allocations else None,
        "performance": signal,
        "project": source,
        "status": s["status"],
        "stage": s["stage"],
        "review_pending": s["review_pending"],
        "calls": calls,
        "shell": shell,
        "pretrained": pretrained(root, s),
        "rehearsals": rehearsals(s),
        "observations": observations,
        "hypotheses": len(s["hypotheses"]),
        "routes": len(s["routes"]),
        "units": sorted({m["unit"] for b in s["routes"] for m in b["methods"]}),
        "tests": tests,
        "trials": trials,
        "replayed_groups": len(seen_groups),
        "replayed_rows": len(seen_rows),
    }


def report(home, ids, *, check_allocations=False):
    require(
        ids
        and len(set(ids)) == len(ids)
        and all(re.fullmatch(r"[a-f0-9]{32}", i) for i in ids),
        "Expected distinct run IDs",
    )
    runs = checked(Path(home) / "runs")
    studies = [verify(runs / rid, check_allocations=check_allocations) for rid in ids]
    panels = [p for s in studies for p in s["tests"] + s["trials"]]
    summary = {
        "studies": len(studies),
        "calls": sum(s["calls"]["calls"] for s in studies),
        "commands": sum(s["shell"]["count"] for s in studies),
        "cuda_commands": sum(len(s["shell"]["cuda_commands"]) for s in studies),
        "panels": len(panels),
        "replayed": sum(p["verified"] for p in panels),
        "unscored": sum(not p["verified"] for p in panels),
        "fit_rehearsals_checked": sum(len(s["rehearsals"]) for s in studies),
        "allocation_checks": sum(s["allocation_groups"] is not None for s in studies),
        "fit_controls_checked": sum(
            "control_review" in fit for s in studies for fit in s["rehearsals"]
        ),
        "fit_previews_checked": sum(
            "task_preview" in fit for s in studies for fit in s["rehearsals"]
        ),
        "scored_checkpoint_loads": sum(
            p.get("execution", {}).get("checkpoint_loaded") is True for p in panels
        ),
        "validated_interventions": sum(
            t["validated"] for s in studies for t in s["trials"]
        ),
        "validated_with_checkpoint_receipts": sum(
            t.get("checkpoint_chain", False) for s in studies for t in s["trials"]
        ),
    }
    return {
        "summary": summary,
        "studies": studies,
        "scope": (
            "Read-only replay of recorded panels. CUDA counts require a positive recorded allocation. "
            "Executed paths identify loaded files but cannot establish which functions ran in each arm. "
            "File names, sizes and checkpoint load receipts do not establish that every arm used those parameters. "
            "Fit rehearsals have arithmetic checks on logged aggregates only. "
            "Numerical agreement does not establish the meaning of a measurement or support for an intervention."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--check-allocations",
        action="store_true",
        help="Verify group and row metadata without opening unused outcomes.",
    )
    args = parser.parse_args(argv)
    home = (
        Path(os.environ.get("AUTOREREP_HOME") or Path.home() / ".autorerep-studio")
        .expanduser()
        .resolve()
    )
    result = report(home, args.ids, check_allocations=args.check_allocations)
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        out = args.output.resolve()
        require(
            out.suffix == ".json"
            and not any(out.is_relative_to(home / p) for p in ("runs", "projects")),
            "Keep reports outside projects and runs",
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf8")
        print(json.dumps(result["summary"]))
    else:
        print(text)


if __name__ == "__main__":
    main()
