"""Human-readable study report and portable, explicitly scoped research records."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .advisor import compact
from .experiments import METHODS

STATUS = dict(supported="支持", limited="有局限", rejected="反向", abstained="暂缓", active="检验中",
              validated="已验证", delimited="限定范围", pending="待定")


def report(run):
    if run.get("engine") == "openlab":
        from .openlab.report import markdown
        return markdown(run)
    card = run["card"]
    lines = [f"# {run['title']}", "", run["question"], "",
             f"AutoReRep · {run['created_at'][:10]} · {run['dataset']} · seed {run['seed']}",
             "", "## 研究结论", "", run["conclusion"] or "尚未收束。", ""]
    if run.get("model_issue"):
        lines.extend([run["model_issue"], ""])
    lines += [f"研究模式为 {run['model']}。共请求 {run['usage']['requests']} 次，"
              f"服务报告 {run['usage']['tokens']} token。", ""]
    if card:
        n = card["splits"]
        lines += ["## 任务卡 v1", "", card["provenance"], "",
                  f"{card['model']}，操作位置 `{card['site']}`。拟合 {n['train']} 例，"
                  f"诊断 {n['diagnostic']} 例，目标留出 {n['target']} 例。", "",
                  card["estimand"] + "。" + card["allowed"] + "。", ""]
    if budget := run.get("budget"):
        lines += ["## 目标与诊断预算", ""]
        if card:
            lines += [card["selection"], ""]
        timing = f"活跃探索用时 {budget['active_seconds']:.1f} 秒"
        if budget["max_minutes"] is not None:
            timing += f"，轮间时限 {budget['max_minutes']} 分钟"
        lines += [f"已提出 {budget['used']}/{budget['limit']} 个假设，完成 {budget['completed']} 项诊断审计，"
                  f"{budget['eligible']} 项满足全部条件。{timing}。独立留出试验另计，最多一次。", ""]
        if budget.get("stop"):
            lines += [budget["stop"], ""]
        if selection := run.get("selection"):
            lines += [f"已测方案中选定 {selection['hypothesis']}（{selection['evidence']}），保留 {selection['rank']} 维，"
                      f"相对同维基线的交叉熵优势区间下界为 {selection['low']:+.4f} nat。", ""]
        if budget["completed"] > 1:
            lines += ["多轮共用同一诊断集，单轮区间未覆盖自适应选择带来的不确定性。"
                      "跨轮排序用于选择留出候选，不能证明全局最优或跨次稳定。", ""]
    for h in run["hypotheses"]:
        lines += [f"## {h['id']} · {STATUS[h['status']]}", "", h["claim"], "",
                  h["reason"], "", h["prediction"], "", h["limit"], ""]
        if h.get("draft"):
            lines += ["**模型提议，按上面的可检验命题判定**", "", h["draft"]["claim"], ""]
        if h.get("transfers"):
            lines += ["### 研究单元的迁移依据", ""]
            for ref in h["transfers"]:
                lines += [f"- {ref['unit_id']} · {ref['title']} → {ref['method_id']} {ref['method']}",
                          f"  - 原文定位　{ref['evidence']}", f"  - 迁移　{ref['adaptation']}",
                          f"  - 边界　{ref['limitation']}", ""]
        route = next((v for v in run["routes"] if v["hypothesis_id"] == h["id"]), None)
        if route:
            for key, title in [("specialist", "主方法"), ("baseline", "直接基线"), ("confirmation", "复核")]:
                m = next((x for x in route["candidates"] if x["role"] == key), None)
                if m:
                    src = m["source"]
                    lines += [f"- {title}　{m['title']} · {m['id']} ← {src['unit_id']} · {src['evidence']}"]
            lines += [""]
        for e in run["experiments"]:
            if h["id"] != e["hypothesis_id"] or not e["audit"]:
                continue
            a, p = e["audit"], e["protocol"]
            sign = {1:"+1", -1:"−1", 0:"0", None:"未赋值"}[a["direction"]]
            lines += [f"### {e['id']} · {a['validity']} / {sign} / {a['level'] or '未赋值'}",
                      "", a["summary"], "", f"主方法为{METHODS[p['methods']['specialist']]}。"
                      f"每种随机条件重复 {p['repeats']} 次，按样本配对自助重采样 {p['bootstrap']} 次。", ""]
            if e.get("companions"):
                lines += ["**文献补充诊断（描述性，不参与审计判定）**", ""]
                for m in e["companions"]:
                    value = f"{m['value']:.6g} {m['unit']}" if "value" in m else m["issue"]
                    lines += [f"- {m['title']}　{value} · {m['n']} 例 · {m['unit_id']} → {m['method_id']}。{m['meaning']}"]
                lines += [""]
            if a["metrics"]:
                lines += ["| 指标 | 数值 |", "|:--|--:|"]
                lines += [f"| {m['name']} | {m['value']:.4f} {m['unit']} |" for m in a["metrics"]]
                lines += [""]
            lines += [f"- {'通过' if c['passed'] else '未通过'} · {c['name']}　{c['detail']}" for c in a["checks"]]
            if dist := a.get("distribution"):
                mistakes = "、".join(f"{x['actual']} → {x['predicted']}（{x['count']} 例）" for x in dist["top_confusions"])
                lines += ["", "主方法常见错分（类别索引）　" + (mistakes or "无"),
                          "", "从未预测的类别　" + ("、".join(map(str, dist["missing"])) or "无")]
            lines += ["", "产物　" + "、".join(f"`{x}`" for x in e["result"]["artifacts"]), ""]
    lines += ["## 干预与适用范围", ""]
    for d in run["directions"]:
        lines += [f"{d['id']} ← {d['hypothesis_id']} · {STATUS[d['status']]} · {d['operation']}。", ""]
    lines += ["已验证方向　" + ("、".join(run["validated"]) or "无"), "",
              "结论限于给定划分、模型、读出头、保留维数与操作。诊断集用于选择方案。"
              "单次留出评估不估计跨训练种子的稳定性。等维对照也不代表等推理耗时。", ""]
    if comment := run.get("commentary"):
        lines += ["## 模型解读（仅供参考）", "", comment["interpretation"], "", comment["alternative"], ""]
    return "\n".join(lines)


def artifacts(run):
    if run.get("engine") == "openlab":
        from .openlab.report import files
        return files(run)
    return {name for e in run["experiments"] if e["result"]
            for name in e["result"].get("artifacts", []) if Path(name).name == name}


def bundle(root, run):
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as z:
        z.writestr("report.md", report(run))
        snapshot=run
        if run.get("resources"):
            snapshot={**run,"resources":{**run["resources"],"host":""}}
        if run.get("use_native"):
            snapshot={k:v for k,v in snapshot.items() if k!="native_entry"}
            lab=snapshot["lab"]=dict(run["lab"])
            if "takeover" in lab:
                lab["takeover"]={k:v for k,v in lab["takeover"].items() if k!="projection"}
        z.writestr("run.json", compact(snapshot))
        files = artifacts(run) | {"task-v1.json", "prerequisite.json", "prerequisite.result.json"}
        files.update(f"{h['id']}.route.json" for h in run["hypotheses"])
        files.update(f"{e['id']}.plan.json" for e in run["experiments"] if e["audit"])
        for name in sorted(files):
            path = root / name
            if path.is_file():
                if run.get("use_native") and name=="takeover.json":
                    z.writestr(name,compact(snapshot["lab"]["takeover"]))
                else:
                    z.write(path, name)
    return output.getvalue()
