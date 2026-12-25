"""Export generated source, registered data roles and measured results separately."""

from pathlib import Path

from .training import coverage_summary


def trials(r):
    lab = r["lab"]
    return [*lab["trials"], *([lab["target"]] if lab["target"] else [])]


def files(r):
    names = {"task-v1.json", "roles.json"}
    if r["lab"].get("kind")=="taskbench":
        names.add("driver.py")
    if "takeover" in r["lab"]:
        names.add("takeover.json")
    if "initial_scale" in r["lab"]:
        names.add("initial-scale.json")
    if r["lab"].get("review_note"):
        names.add("reassessment.json")
    if r["budget"]["holdout_used"]:
        names.add("target.started.json")
    names.update(n for t in trials(r) for n in t["files"] if Path(n).name == n)
    return names if r["card"] else set()


def _native_entry(bridge):
    trace = bridge["native_trace"]
    targets = {"input": "与输入相同", "project target": "由原程序提供"}
    target = targets.get(trace.get("loss_target"), "未单独观测")
    rates = trace["learning_rates"]
    lines = [
        "\n### 接管探查 · 原程序实测",
        (
            f"\n{coverage_summary(trace)}"
            f"原入口运行 {trace['epochs']} 轮，训练前向 {trace['batches']} 次，"
            f"反向 {trace['backward']} 次，优化器更新 {trace['steps']} 次。此次探查未施加干预，不计入诊断评分。"
        ),
        "\n调用栈中出现的工程函数　" + "、".join(f"`{name}`" for name in trace["calls"]),
        f"\n优化器 {bridge['optimizer']}，首参数组学习率记录 {rates[0]:.6g} → {rates[-1]:.6g}。"
        f"调度器 {trace['scheduler'] or '未观测到'}，自动混合精度{'已观测到' if trace['amp'] else '未观测到'}。"
        f"训练损失目标{target}。训练中恢复权重 {trace.get('checkpoint_restores', 0)} 次。"
        + (f"恢复记录对应第 {trace['best_epoch']} 轮。" if "best_epoch" in trace else ""),
    ]
    if trace.get("scheduler_steps"):
        lines += [f"\n观测到调度器调用 {trace['scheduler_steps']} 次。"]
    if bridge.get("reconstruct_input"):
        lines += ["\n自重建模式。在探查、校准、训练和内验中均用输入替代干净目标。"]
    if trace["loaders"]:
        lines += [
            f"\n数据加载器 · 数据集、采样器、组批函数与批大小，工作进程数 {trace['workers']}\n",
            *[f"- {row}" for row in trace["loaders"]],
        ]
    else:
        lines += ["\n未观测到 PyTorch DataLoader。"]
    lines += [
        (
            f"\n另取内部训练前 {bridge['probe_rows']} 例，在初始模型副本上计算探查损失 {bridge['loss']:.6g}，"
            f"参数梯度范数 {bridge['gradient_norm']:.5g}。该测量使用绑定定义的探查目标，可能与原程序训练目标不同。"
        ),
        f"\n**Agent 绑定说明**　{bridge['recipe']}\n\n{bridge['reason']}",
    ]
    return lines


def _native_training(tr):
    labels = {"candidate": "候选", "baseline": "原工程", "control": "机制对照"}
    lines = [
        (
            f"\n每臂预算 {tr['epochs_budget']} 轮。各臂分别调用原训练入口，记录实际执行轮数和干预调用次数。"
            f"候选原权重变化范数 {tr['update_norm']:.6g}。"
        ),
        "\n| 实验臂 | 轮数 | 训练前向 | 反向 | 更新 | 干预 | 恢复权重 | 探查损失 | 末轮训练损失 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in labels.items():
        record, values = tr["native"][key], tr["curves"][key]
        lines.append(
            f"| {label} | {record['epochs']} | {record['batches']} | {record['backward']} | "
            f"{record['steps']} | {record['interventions']} | {record.get('checkpoint_restores', 0)} | "
            f"{values[0]:.7g} | {values[-1]:.7g} |"
        )
    lines += [""] + [
        f"- {label}　{coverage_summary(tr['native'][key])}" for key, label in labels.items()
    ]
    lines += [
        (
            f"\n探查损失取自公共初值，定义为 {tr['objective']}。"
            "末轮记录原程序可观测损失按批样本数加权的均值，未截获基础损失时记录反向传播输入。"
            "两列的样本范围和目标可能不同。恢复权重后用于评分的模型可能来自更早轮次。"
        ),
    ]
    return lines


def inquiry_section(t):
    """Expose exploratory failures as well as wins, outside the formal outcome section."""
    q = t.get("inquiry")
    if not q or t.get("from"):
        return []
    lines = [
        "\n### 病因与竞争解释",
        "\n**病因假设**　" + q["diagnosis"],
        "\n**竞争解释**　" + q["alternative"],
        "\n**可推翻条件**　" + q["falsifier"],
        "\n拟合区训练完成后的观测",
        *["- " + v for v in q["evidence"]],
    ]
    if q.get("workspace_version"):
        lines += ["\n### 探究记录"]
        for h in q["hypotheses"]:
            lines += [f"- {h['id']}　{h['claim']}　可反驳条件　{h['falsifier']}"]
        for item in q["workspace"]:
            lines += [f"\n**{item['tool']}**　{item['question']}"]
            if item.get("error"):
                lines += ["\n未得到有效结果　"+item["error"]]
            elif item["tool"]=="dynamics":
                lines+=["\n同一拟合前缀的短训练。移除算子后的收益只用于诊断。"]
                for arm,a in item["result"]["arms"].items():
                    lines += [f"- {arm}　原损失 {a['loss']:.6g}　移除算子后收益 {a['learned_benefit']:+.6g}"]
            elif item["tool"] in ("observe","math"):
                lines += ["\n"+str(item["result"])]
    names = {
        "baseline": "原模型",
        "candidate": "组合",
        "control": "匹配对照",
        "a_only": "仅 A",
        "b_only": "仅 B",
    }
    for n, obs in enumerate([*q["history"], q], 1):
        if obs.get("no_probe"): continue
        names["candidate"]="组合" if len(obs["contributions"])==2 else "主方法"
        lines += [
            f"\n### 拟合探查 {n} · 固定训练后权重",
            "\n仅用于选题与修订，不参与独立评分。",
        ]
        for i, term in enumerate(obs["contributions"]):
            lines += [
                f"\n**{chr(65 + i)}**　{term['unit_id']} {term['unit_title']} → {term['method_id']} {term['method_title']}。{term['role']}"
            ]
        lines += [
            f"\n位置　`{obs['site']}`",
            "\n方法推导　" + obs["synthesis"],
            "\n匹配依据　" + obs["control"],
            f"\n事前预测（{obs['predicted_at']}）　{names[obs['expected']]} 占优。"
            + obs["prediction"],
        ]
        if m := obs["measurements"]:
            lines += [
                f"\n观测（{obs['measured_at']}）　拟合区内部训练前 {m['rows']} 例，原损失 {m['baseline_loss']:.7g}。正数优势表示相对原损失下降。",
                "\n| 处理 | 损失 | 一阶预测优势 | 实测优势 | 前半 | 后半 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for k, a in m["arms"].items():
                lines += [
                    f"| {names[k]} | {a['loss']:.7g} | {a['first_order_benefit']:+.6g} | {a['benefit']:+.6g} | {a['half_benefits'][0]:+.6g} | {a['half_benefits'][1]:+.6g} |"
                ]
        else:
            lines += ["\n探查失败　" + obs["error"]]
        result = {
            "consistent": "符合预测",
            "mixed": "分组不一致或并列",
            "contradicted": "与预测相悖",
            "unavailable": "无法判断",
        }[obs["verdict"]]
        lines += ["\n**" + result + "**　" + obs["revision"]]
    if t["plan"].get("observation_only"):
        return lines + ["\n本轮仅作观察，未登记干预。"+q["revision"]]
    if k := t["plan"].get("from_probe"):
        lines += [f"\n草案选择「{names[q.get('candidate_arm','candidate')]}」，以「{names[k]}」作为单一机制对照。"]
    else:
        lines += ["\n正式草案另行推导。拟合探查不能作为新算式的实证。"]
    return lines + ["\n### 正式草案与判据"]


def markdown(r):
    if r["lab"].get("kind")=="taskbench":
        return task_report(r)
    usage, b, lab = r["usage"], r["budget"], r["lab"]
    lines = [
        f"# {r['title']}",
        "",
        r["question"],
        "",
        r.get("conclusion") or r["summary"],
        "",
        f"AutoReRep · 自主编程实验 · {r['dataset']} · seed {r['seed']}",
        f"\n{r['model']} 共请求 {usage['requests']} 次，记录 {usage['tokens']} token。",
        f"\n{lab['runtime']}。已使用 {b['used']}/{b['limit']} 轮，{b['eligible']} 轮满足功能条件。",
        "\n" + b.get("stop", ""),
    ]
    if brief := r.get("brief"):
        res = r["resources"]
        intake = r.get("intake_usage", {})
        lines += [
            f"\n## 立项目标 · {brief['title']}",
            f"\n**目标**　{brief['objective']}",
            f"\n**成功条件**　{brief['success']}",
            f"\n**边界**　{brief['scope']}",
            f"\n立项对话额外使用 {intake.get('requests', 0)} 次模型请求、{intake.get('tokens', 0)} token。立项阶段未绑定研究单元。",
            f"\n实验沙箱使用 {res['location']} Docker，{res['cpus']} CPU、{res['memory_mb']} MiB 内存，单次限时 {res['timeout']} 秒。",
        ]
        if res["gpu"]:
            lines += [f"\nPyTorch 分配上限为 {res['gpu_memory_mb']} MiB，驱动与系统开销另计。"]
        if r.get("use_model"):
            lines += [
                "\n检查点用作"
                + (
                    "首层表征的只读来源。"
                    if brief["kind"] == "analyze"
                    else "三臂共同初值。独立性取决于导入前的训练历史。"
                )
            ]
    if lab.get("review_note"):
        lines[1:1] = ["", "> 事后复核　" + lab["review_note"]]
    if lab.get("kind")=="pretrained":
        info=r.get("presentation",{})
        if info.get("caveat"):
            lines.extend(["\n### 结论范围",info["caveat"]])
        lines.append("\n图像分类对数损失为主指标。Top-1 仅作描述，校准的增量应与同样双视图的未校准读出比较。")
    if card := r["card"]:
        sizes = card["splits"]
        lines += [
            f"\n## 研究范围\n\n{card['description']}",
            f"\n拟合 {sizes['fit']} 例，先导 {sizes['pilot']} 例，诊断 {sizes['diagnosis']} 例，独立目标 {sizes['target']} 例。",
            f"\n在结果公开前分配 {card['panels']} 个互斥诊断批次。每轮以分配的行为配对单位，几何研究使用固定锚点下的查询行。",
            (
                "各臂取平均损失，优势为对照减候选，正值有利。每轮按预分配批次和三项对照作 Bonferroni 校正。"
                "多轮使用不同样本，不能把分数变化解读成同一批样本上的提升。"
                "留出仅供选中程序的独立评估。有效功能支持有多项时，选择最弱一项对照优势下界最高者。"
            ),
            (
                "\n程序复审与统计复算分立。方法迁移结果只在登记的数据、实现、超参数和对照范围内成立。"
                "模型生成的解释与修订建议不能替代审计。本报告不作医疗或其他高风险决策建议。"
            ),
        ]
        if card.get("duplicate_rows") is not None:
            lines += [
                f"\n全体输入中有 {card['duplicate_rows']} 行与其他行特征完全相同（去除每组首行后计数）。按行分配，不能保证实体或来源独立。"
            ]
    if bridge := lab.get("takeover"):
        lines += [
            f"\n## 原工程接管 · {bridge['model']}",
            f"\n入口 `{bridge['entry']}`，{bridge['parameters']:,} 个原参数，{bridge['trainable']:,} 个可训练。"
            + (
                "使用上传权重，原训练数据与当前留出区是否独立需另行核实。"
                if bridge["checkpoint"]
                else "同种子初始化，未导入权重。"
            ),
        ]
        if bridge.get("native_trace"):
            lines += _native_entry(bridge)
        else:
            lines += [
                f"\n{bridge['recipe']}\n\n{bridge['reason']}",
                f"\n实际执行 {bridge['optimizer']}，初始学习率 {bridge['lr']}，批大小 {bridge['batch_size']}，调度器 {bridge.get('scheduler') or '未启用'}。",
                f"\n原模型在拟合区 {bridge['probe_rows']} 个样本上完成试步。损失 {bridge['loss']:.6g}，参数梯度范数 {bridge['gradient_norm']:.5g}。试步模型已丢弃。",
            ]
        lines += [
            "\n| 实测位置 | 类型 | 样本形状 | 直接参数 |",
            "| --- | --- | --- | ---: |",
            *[
                f"| `{row['name']}` | {row['type']} | {' × '.join(map(str, row['shape']))} | {row['parameters']} |"
                for row in bridge["layers"]
            ],
            "\n接管记录保留生成的绑定与拟合区统计。原始工程、检查点和训练后的数值权重仅保留在本地。",
        ]
        if bridge.get("review"):
            lines += ["\n**Agent 绑定复核**　" + bridge["review"]]
    if initial := lab.get("initial_scale"):
        lines += [
            f"\n拟合区初值前向观察，隐藏层标准差 {initial['hidden_std']:.5g}，输出标准差 {initial['output_std']:.5g}，隐藏层零值比例 {initial['hidden_zero_fraction']:.2%}。"
        ]
    for t in trials(r):
        p = t["plan"]
        if p.get("observation_only"):
            lines += [f"\n## {t['id']} · {p['title']}\n",*inquiry_section(t),"\n"+t.get("analysis","")]
            continue
        lines += [
            f"\n## {t['id']} · {p['title']}\n",
            f"{p['unit_id']} {p['unit_title']} → {p['method_id']} {p['method_title']}。",
            "\n来源定位　" + p["source"],
        ]
        lines += inquiry_section(t)
        if p.get("site"):
            lines += [
                f"\n**干预位置**　`{p['site']}` · {p['mode']}",
                "\n**数学依据**　" + p["principle"],
                "\n**算法改动**　" + p["invention"],
            ]
        if "calibration" in p:
            use = (
                "直接使用所引算子"
                if p["source_use"] == "operator"
                else "借鉴原理，未直接实现所引算子"
            )
            lines += [
                f"\n**迁移登记**　{use}。组件校准 {p['calibration_rows']} 行。前提独立使用拟合区前 {lab['takeover']['probe_rows']} 行。"
            ]
        if p.get("condition_on_input"):
            lines += ["\n激活组件使用该层输出和同次前向的输入 f(h, x)。"]
        if "counterexample_expected" in p:
            lines += [f"\n登记反例预期值　{p['counterexample_expected']:.9g}"]
        if w := p.get("synthetic_check"):
            lines += ["\n合成张量验算（只核对前提，不代表真实模型满足条件）"]
            if "example_value" in w:
                lines += [
                    f"\n正例 {w['example']} 得 {w['example_value']:.9g}，反例 {w['counterexample']} 得 {w['counterexample_value']:.9g}。"
                ]
            if w.get("issue"):
                lines += ["\n" + w["issue"]]
        if p.get("counterexample"):
            lines += ["\n**前提反例**　" + p["counterexample"]]
            score = lab.get("training", {}).get(t["id"], {}).get("counterexample_value")
            if score is not None:
                lines += [f"\n合成反例代入同一函数得到 {score:.7g}，落在判据外。"]
        if p.get("record_status") == "model_reviewed_draft":
            lines += ["\n此研究卡经过机器复审，待人工审阅。"]
        if t.get("from"):
            lines += [f"\n复用 {t['from']} 的同一实现及协议，只替换目标批次。"]
        for k, label in [
            ("reason", "选择动机"),
            ("claim", "假设"),
            ("alternative", "竞争解释"),
            ("prediction", "预测"),
            ("math", "数学构造"),
            ("adaptation", "迁移"),
            ("prerequisite", "前提"),
            ("baseline", "基线"),
            ("control", "机制对照"),
            ("limit", "适用范围"),
        ]:
            lines += [f"\n**{label}**　{p[k]}"]
        lines += [
            f"\n前提测量　{p['probe']} {p['operator']} {p['threshold']}。{t['pilot']}",
            f"\n指标　{p['metric']}，要求三项损失优势的校正区间下界均大于 {p['margin']}。",
            "\n### 编程与审阅\n",
        ]
        for a in t["attempts"]:
            lines += [f"- 版本 {a['version']} · {a['status']}　{a['review']}"]
            if a["error"] and a["error"] != a["review"]:
                lines += ["  - " + a["error"]]
        if tr := lab.get("training", {}).get(t["id"]):
            lines += [f"\n### 配对训练 · {tr['device']} · {tr['parameters']:,} 参数"]
            if tr.get("native"):
                lines += _native_training(tr)
            else:
                s = tr["schedule"]
                description = f"全批次 {tr['epochs']} 步"
                if "update_norm" in tr:
                    description = f"{tr['epochs']} 轮，新增 {tr['component_parameters']} 个参数。候选原权重变化范数 {tr['update_norm']:.6g}。初值为公共模型探查批次，末轮为按样本加权的训练中均值"
                lines += [
                    f"\n{s['optimizer']}，学习率 {s['lr']}，{description}。下表为拟合区基础损失（{tr['objective']}），不含附加项。",
                    "\n| 实验臂 | 初始 | 末轮 |",
                    "| --- | ---: | ---: |",
                ]
                for k, v in tr["curves"].items():
                    lines += [f"| {k} | {v[0]:.7g} | {v[-1]:.7g} |"]
            lines += [
                f"\n初始干预项三方向导数的最大归一化误差 {tr['gradient_error']:.3g}，梯度范数下界 {tr['min_gradient']:.3g}。"
                + (
                    "独立实现复用同一原工程入口。"
                    if tr.get("native")
                    else "独立实现共用同一训练器。"
                )
            ]
        if audit := t["audit"]:
            lines += [
                f"\n### 独立审计 · {audit['validity']} / {audit['direction'] if audit['direction'] is not None else '未赋值'} / {audit['level'] or '未赋值'}",
                "\n" + audit["summary"],
            ]
            if audit["scores"]:
                if "top1" in audit:
                    accuracy=audit["top1"]
                    lines.append(f"\nTop-1　单视图 {accuracy['baseline']:.3%}，双视图 {accuracy['control']:.3%}，干预 {accuracy['candidate']:.3%}。")
                lines += [
                    "\n| 对照 | 损失 | 相对优势 | 校正区间 |",
                    "| --- | ---: | ---: | --- |",
                    f"| 候选 | {audit['scores']['candidate']:.7g} | — | — |",
                ]
                for item in audit["comparisons"]:
                    k = item["against"]
                    lines += [
                        f"| {k} | {audit['scores'][k]:.7g} | {item['delta']:+.6g} | [{item['low']:+.6g}, {item['high']:+.6g}] |"
                    ]
                lines += ["\n平台参照　" + audit["reference"]]
            lines += [""] + [f"- {c['name']}　{c['detail']}" for c in audit["checks"]]
        if t["analysis"]:
            lines += [
                "\n### 模型解读\n",
                t["analysis"],
                "\n" + t.get("alternative", ""),
            ]
            if t.get("next_question"):
                lines += ["\n后续问题　" + t["next_question"]]
        lines += ["\n归档文件　" + "、".join(f"`{n}`" for n in t["files"])]
    lines += [
        "\n## 复核\n",
        (
            "将证据包解压后运行 `python -m tools.check_open_study <目录>`。"
            "常规自带数据需另加 `--input <原始 NPZ>`。预训练读出档案已附已评分部分的标签。复核读取保存的数值输出，不运行模型或生成程序。"
            "公开共享前请核对问题、来源摘录和逐行预测的披露范围。"
        ),
    ]
    return "\n".join(lines) + "\n"

def task_report(r):
    lab=r["lab"]
    card=r.get("card") or {}
    lines=[f"# {r['title']}",r['question'],r.get('conclusion') or r['summary'],
       "## 实验范围",card.get('description','尚未完成数据准备。'),
       f"研究模型 {r['model']} · {r['usage']['requests']} 次调用 · {r['usage']['tokens']} token",
       f"主指标 {lab['metric']} · 训练 {r['resources']['epochs']} 轮 · 种子 {r['seed']}",
       " · ".join(f"{role} {n}" for role,n in card.get('splits',{}).items()),
       "同一诊断批次按独立分组配对，主指标与附加约束同时校正。跨轮数据不同，不根据两轮均值之差判定改进。",
       "预言测量由方案作者提供。方向符合只能支持探索，不能确证机制。单种子结果不代表跨训练稳定性。"]
    if r.get('research',{}).get('exploration_only'):
        lines.append('仅作探索，既有分区不再用于新主张的独立确认。')
    for t in trials(r):
        p=t['plan']
        lines.extend([f"## {t['id']} · {p['title']}",p['diagnosis'],p['alternative'],p['procedure'],p['controls'],p['prediction'],p['witness']])
        for source in t['task_study']['sources']:
            lines.append(f"- {source['id']} {source['title']} · {source['role']}")
        a=t.get('audit') or {}
        if a:
            lines.extend([a['summary'],t['task_study'].get('observed','')])
            if a.get('by_arm'):
                rows=a['by_arm']
                keys=list(rows['candidate'])
                lines.extend(["| 实验臂 | "+" | ".join(keys)+" |","| --- |"+" ---: |"*len(keys)])
                for arm,values in rows.items():
                    lines.append("| "+arm+" | "+" | ".join(f"{values[k]:.6g}" for k in keys)+" |")
                if a.get('goal_progress'):
                    lines.append(a['goal_progress']['detail'])
                lines.append(" · ".join(c['detail'] for c in a['checks']))
        lines.extend([t.get('analysis',''),t.get('next_question','')])
    return "\n\n".join(lines)

