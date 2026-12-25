"""Read-only, CPU-only replay of published repository measurements.

python -m tools.check_repositories --output report.json STUDY_ID [STUDY_ID ...]

Use only trials already listed in study.json. Do not enumerate the run root,
load a project dataset, import a submitted program, or request a new prediction.
"""

import argparse
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

from autorerep.openlab import repoaudit

ARMS = ("candidate", "baseline", "control", "reference")
SIGNALS = ("candidate_signal", "control_signal")
ETT = repoaudit.ETT
breakdown = repoaudit.breakdown


def require(test, message):
    if not test:
        raise ValueError(message)


def checked(path):
    require(
        path.name.lower() != "private"
        and not path.is_symlink()
        and not getattr(path, "is_junction", lambda: False)(),
        f"不读取链接或私有目录 {path.name}",
    )
    return path


def read(path):
    return json.loads(checked(path).read_text(encoding="utf-8"))


def same(actual, expected, where):
    """Allow only floating-point roundoff, never a changed decision."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), where + " 字段不同")
        for key, value in expected.items():
            same(actual[key], value, f"{where}.{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), where + " 长度不同")
        for i, value in enumerate(expected):
            same(actual[i], value, f"{where}[{i}]")
    elif isinstance(expected, float):
        require(
            type(actual) in (float, int) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12),
            where + " 数值不一致",
        )
    else:
        require(type(actual) is type(expected) and actual == expected, where + " 不一致")


def signal(raw, groups, sign, seed, family):
    """Independent grouped direction check using integer draws in bounded batches."""
    require(sign in ("higher", "lower"), "预言方向未登记")
    a, b = (np.asarray(raw[k], dtype=float) for k in SIGNALS)
    require(
        a.shape == b.shape == groups.shape and np.isfinite(a).all() and np.isfinite(b).all(),
        "机制读数必须逐例且有限",
    )
    _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    means = np.bincount(idx, weights=(a - b if sign == "higher" else b - a)) / counts
    rng, n = np.random.default_rng(seed), len(means)
    draws = np.empty(max(5000, 500 * family))
    step = max(1, 200000 // n)
    for pos in range(0, len(draws), step):
        block = draws[pos : pos + step]
        block[:] = means[rng.integers(n, size=(len(block), n))].mean(1)
    tail = 0.025 / family
    low, high = map(float, np.quantile(draws, [tail, 1 - tail]))
    state = "unresolved"
    if n > 1:
        state = "exploratory" if low > 0 else "contradicted" if high < 0 else state
    return {"state": state, "low": low, "high": high, "n": n, "delta": float(means.mean())}


def same_file(a, b):
    if a.stat().st_size != b.stat().st_size:
        return False
    with a.open("rb") as first, b.open("rb") as second:
        while block := first.read(1024**2):
            if block != second.read(len(block)):
                return False
    return True


def files(root):
    """Visit just the specified frozen source tree. Never follow links."""
    stack = [checked(root)]
    out = {}
    while stack:
        for path in stack.pop().iterdir():
            if path.name.lower() == "private":
                continue
            if checked(path).is_dir():
                stack.append(path)
            elif path.is_file():
                out[path.relative_to(root).as_posix()] = path
    return out


def pair(home, study, protocol, eligible, trees):
    selected = protocol["proposal"]["from"]
    require(eligible and max(eligible, key=eligible.get) == selected, "留出未选最弱优势下界最高的合格方案")
    source = read(trees[selected][0] / "protocol.json")
    expected = {**source["proposal"], "from": selected, "id": "T1"}
    same(protocol["proposal"], expected, "T1 方案")
    for key in ("resources", "metric", "seed", "guards"):
        same(protocol[key], source[key], "T1 " + key)
    original, target = trees[selected][1], trees["T1"][1]
    require(
        original.keys() == target.keys() and all(same_file(original[k], target[k]) for k in original),
        "T1 与入选工作树不一致",
    )
    slug = study["project"]["id"]
    projects = checked(home / "projects")
    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", slug), "工程标识无效")
    meta = read(checked(projects / slug) / "meta.json")
    owner = meta.get("dataset_owner", slug)
    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", owner), "工程归属无效")
    marker = read(checked(projects / owner) / "holdout.json")
    require(marker["study_id"] == study["id"] and marker["source"] == selected, "留出启用记录不符")
    return {"selected": selected, "same_snapshot": True, "files": len(original), "activation_verified": True}


def replay(folder, p, audit, dataset, seen_rows, seen_groups):
    with (
        np.load(checked(folder / "matrix.npz"), allow_pickle=False) as matrix,
        np.load(checked(folder / "raw.npz"), allow_pickle=False) as stored,
    ):
        y, groups, idx = (matrix[k] for k in ("truth", "groups", "index"))
        raw = {key: matrix[key] for key in (*ARMS, *SIGNALS)}
        for key, array in raw.items():
            require(np.array_equal(array, stored[key]), f"{key} 与原始输出不符")
    require(idx.tolist() == p["ids"] and len(set(p["ids"])) == len(y), "样本排列或唯一性错误")
    tags = set(groups.tolist())
    require(not seen_rows.intersection(p["ids"]) and not seen_groups.intersection(tags), "评分批次行或组重复")
    seen_rows.update(p["ids"])
    seen_groups.update(tags)
    metric, family = p["metric"], p["family"]
    same(p["guards"], repoaudit.guards(metric, y), "保护指标")
    outputs = {k: raw[k] for k in ARMS}
    fresh = repoaudit.audit(metric, outputs, y, groups, family, p["stage"] == "target")
    for key in (
        "n",
        "n_groups",
        "scores",
        "by_arm",
        "comparisons",
        "direction",
        "level",
        "validity",
        "eligible",
        "bootstrap",
        "family_size",
        "verdict",
        "reviewed",
        "review",
        "review_detail",
        "checks",
    ):
        same(audit.get(key), fresh.get(key), key)
    same(audit["guard_checks"], fresh["guards"], "保护指标区间")
    forecast = signal(raw, groups, p["proposal"]["sign"], p["seed"], family)
    for k, v in forecast.items():
        same(audit["prediction_test"].get(k), v, "机制预言." + k)
    same(audit["mechanism"], "unresolved" if fresh["verdict"] == "invalid" else forecast["state"], "机制方向")
    review = fresh.get("review_detail", {})
    return {
        "verified": True,
        "metrics": review.get("comparisons", 0),
        "max_abs_error": review.get("max_abs_error"),
        "prediction": forecast,
        "descriptive": breakdown(metric, outputs, y, groups, dataset),
    }


def verify(root):
    root = checked(Path(root))
    s = read(root / "study.json")
    require(root.name == s["id"], "研究编号不符")
    project = s["project"]
    author = files(root / "original")
    seen_rows, seen_groups = set(), set()
    trials, trees, eligible = [], {}, {}
    for i, event in enumerate(s["evaluations"], 1):
        name = event["id"]
        target = name == "T1"
        require(
            (target and i == len(s["evaluations"])) or (name == f"E{i}" and i <= s["panels"]), "评分顺序不符"
        )
        folder = checked(root / name)
        p, a = read(folder / "protocol.json"), read(folder / "audit.json")
        require(
            p["stage"] == ("target" if target else "diagnosis")
            and p["study_id"] == s["id"]
            and p["seed"] == 17
            and p["metric"] == project["metric"]
            and p["proposal"]["id"] == name
            and p["family"] == (1 if target else s["panels"]),
            name + " 登记不一致",
        )
        for key in ("cpus", "memory_mb", "gpu"):
            same(p["resources"][key], s[key], name + " " + key)
        for key in ("metric", "stage", "guards"):
            same(a[key], p[key], name + " " + key)
        for key, value in p["proposal"].items():
            same(a[key], value, name + " " + key)
        for key, value in a.items():
            same(event.get(key), value, name + " 归档 " + key)
        row = {
            k: a.get(k)
            for k in (
                "id",
                "stage",
                "verdict",
                "metric",
                "n",
                "n_groups",
                "reviewed",
                "scores",
                "by_arm",
                "direction",
                "level",
                "comparisons",
                "guard_checks",
                "mechanism",
                "units",
            )
        }
        tree = files(folder / "tree")
        trees[name] = (folder, tree)
        if not a["scores"]:
            require(a["verdict"] == "invalid" and not a["eligible"], name + " 缺少评分")
            trials.append({**row, "verified": False, "reason": a["reason"]})
            continue
        if target:
            row["pair"] = pair(root.parent.parent, s, p, eligible, trees)
        row.update(replay(folder, p, a, project["dataset"], seen_rows, seen_groups))
        if a["eligible"]:
            eligible[name] = min(item["low"] for item in a["comparisons"])
        logs = read(folder / "telemetry.json")
        same(a["telemetry"], logs, name + " 运行记录")
        same(p["telemetry"], logs[:-1], name + " 先导记录")
        require(
            [v["stage"] for v in logs] == (["target"] if target else ["pilot", "permutation", "diagnosis"])
            and all(v["returncode"] == 0 for v in logs),
            name + " 执行阶段不符",
        )
        executed = set(logs[-1].get("executed_files", [])) & tree.keys()
        existing = executed & author.keys()
        unmodified = {f for f in existing if same_file(author[f], tree[f])}
        row["execution"] = {
            "telemetry": [{k: t.get(k) for k in ("stage", "device", "peak_mb", "seconds")} for t in logs],
            "author_unchanged": sorted(unmodified),
            "author_modified": sorted(existing - unmodified),
            "added": sorted(executed - existing),
        }
        trials.append(row)
    commands, calls = s.get("commands", []), s["calls"]
    return {
        "id": s["id"],
        "project": project["id"],
        "title": project.get("title", project["id"]),
        "venue": project.get("venue", ""),
        "dataset": project["dataset"],
        "model": s["model"],
        "status": s["status"],
        "goal": s["goal"],
        "elapsed": s["elapsed"],
        "usage": s["usage"],
        "logged_models": dict(Counter(c["model"] for c in calls)),
        "logged_tokens": sum(c["tokens"] for c in calls),
        "roles": dict(Counter(c["role"] for c in calls)),
        "tools": dict(Counter(tool for c in calls for tool in c["tools"])),
        "shell": {
            "count": len(commands),
            "failed": sum(c["returncode"] != 0 for c in commands),
            "seconds": sum(c.get("seconds", 0) for c in commands),
            "author_paths": sorted({f for c in commands for f in c.get("executed_files", []) if f in author}),
        },
        "trials": trials,
    }


def report(home, ids):
    require(
        len(ids) == len(set(ids)) and all(re.fullmatch("[a-f0-9]{32}", rid) for rid in ids),
        "请提供不重复的研究编号",
    )
    runs = checked(Path(home) / "project-runs")
    studies = [verify(runs / rid) for rid in ids]
    trials = [t for s in studies for t in s["trials"]]
    measurements = [t["execution"]["telemetry"][-1] for t in trials if t["verified"]]
    summary = {
        "studies": len(studies),
        "verified": sum(t["verified"] for t in trials),
        "unscored": sum(not t["verified"] for t in trials),
        "scored_diagnoses": sum(t["verified"] and t["stage"] == "diagnosis" for t in trials),
        "scored_targets": sum(t["verified"] and t["stage"] == "target" for t in trials),
        "distinct_units": len({u for t in trials for u in t.get("units") or []}),
        "scoring_devices": dict(Counter(t["device"] or "unrecorded" for t in measurements)),
        "max_recorded_scoring_peak_mb": max(
            (t["peak_mb"] for t in measurements if t["peak_mb"] is not None), default=None
        ),
        "calls_by_model": dict(sum((Counter(s["logged_models"]) for s in studies), Counter())),
        "shell_commands": sum(s["shell"]["count"] for s in studies),
        "metrics": sum(t.get("metrics", 0) for t in trials),
        "max_abs_error": max((t.get("max_abs_error") or 0 for t in trials), default=None),
        "independent_support": sum(t["stage"] == "target" and t["verdict"] == "supported" for t in trials),
        "requests": sum(s["usage"]["requests"] for s in studies),
        "tokens": sum(s["usage"]["tokens"] for s in studies),
    }
    return {
        "summary": summary,
        "studies": studies,
        "scope": "仅复核已评分预测。描述性分解不改变判据。Python 执行路径表明文件被加载，不能证明各臂分别调用了哪些函数。",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("ids", nargs="+")
    args = parser.parse_args(argv)
    home = Path(os.environ.get("AUTOREREP_HOME") or Path.home() / ".autorerep-studio").expanduser().resolve()
    out = args.output.resolve()
    require(
        out.suffix == ".json"
        and not out.is_relative_to(home / "project-runs")
        and not out.is_relative_to(home / "projects"),
        "报告应位于工程和运行目录之外。",
    )
    result = report(home, args.ids)
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(text + "\n", encoding="utf8")
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
