"""Read-only, offline audit of an OpenLab run directory or extracted evidence bundle.

Run from the project: python -m tools.check_open_study RUN_DIR [--input original.npz]
The checker never imports or runs the submitted program. It verifies the saved
contract, reconstitutes rows from the original data and rescores existing predictions.
It cannot prove that those predictions were produced by the recorded code.
For exploratory fit probes, only aggregate values are available. The reader
checks their arithmetic and provenance, never counting them as scored trials.
"""

import json
from argparse import ArgumentParser
from datetime import datetime
from math import isclose
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from autorerep.openlab import measure
from autorerep.openlab.training import native_inputs, valid_coverage


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def split_rows(run, card, parts):
    """Reconstruct disjoint evaluation panels independently of the workflow."""
    diag = parts.pop("diagnosis")
    groups = (
        [np.nonzero(diag["y"] == i)[0] for i in range(card["n_classes"])]
        if card["n_classes"]
        else [np.arange(len(diag["index"]))]
    )
    minimum = 30 if card["task"] == "geometry" else 12
    count = max(
        1, min(run["rounds"], len(diag["index"]) // minimum, min(map(len, groups)))
    )
    for i, slices in enumerate(
        zip(*(np.array_split(group, count) for group in groups)), 1
    ):
        indices = np.sort(np.concatenate(slices))
        parts[f"diagnosis-{i}"] = {k: v[indices] for k, v in diag.items()}
    return count


def require(condition, description):
    if not condition:
        raise ValueError(description)


PROBE_ARMS = ("candidate", "control", "a_only", "b_only")


def probe_verdict(observation, bridge, *, workspace=False):
    """Check aggregate changes on the fit probe, without inferring sample losses."""
    expected = observation["expected"]
    arms = (
        PROBE_ARMS[:2]
        if workspace and len(observation["contributions"]) == 1
        else PROBE_ARMS
    )
    require(
        expected in arms or (workspace and expected == "baseline"),
        "未登记有效的机制预测",
    )
    m = observation["measurements"]
    if m == {}:
        require(observation["error"].strip(), "未能测量的探查应保留原因")
        return "unavailable"
    require(observation["probe_code"].strip(), "缺少探查程序")
    require(
        m["site"]
        == observation["site"]
        in {layer["name"] for layer in bridge["layers"]}
        and m["target"] == ("input" if bridge["reconstruct_input"] else "project"),
        "探查位置或监督目标与工程绑定不符",
    )
    require(
        type(m["rows"]) is int and m["rows"] == bridge["probe_rows"] >= 2,
        "探查样本数不符",
    )
    require(set(m["arms"]) == set(arms), "探查臂与来源数量不符")

    def pair(values):
        require(
            isinstance(values, list) and len(values) == 2,
            "探查须分别保留前后两半的观测",
        )
        return values

    def finite(*values):
        require(
            all(type(v) in (int, float) and np.isfinite(v) for v in values),
            "探查观测须为有限实数",
        )

    finite(m["baseline_loss"], *pair(m["baseline_halves"]))
    fit = bridge["fit_signals"]
    finite(fit["loss"])
    require(
        fit["scope"] == "fit_train_prefix"
        and m["rows"] == fit["rows"]
        and m["target"] == fit["target"]
        and isclose(m["baseline_loss"], fit["loss"], rel_tol=1e-8, abs_tol=1e-12),
        "探查与原工程训练后拟合区的基线不一致",
    )
    require(
        m["replay_steps"] == bridge["native_trace"]["steps"] > 0, "原工程重演步数不符"
    )
    gaps = m["separation"]
    finite(*gaps.values())
    require(set(gaps) == set(arms[1:]) and min(gaps.values()) >= 0, "探查臂分离量不符")
    # The project's loss may be nonlinear. A half-batch loss need not
    # contribute half the full loss. Compare each observed contrast directly.
    gains = {"baseline": (0.0, 0.0, 0.0)}
    for arm, data in m["arms"].items():
        finite(
            data["loss"],
            data["benefit"],
            data["relative_shift"],
            data["output_rms"],
            data["first_order_benefit"],
            *pair(data["half_benefits"]),
        )
        require(
            data["relative_shift"] >= 0 and data["output_rms"] >= 0, "探查范数不能为负"
        )
        require(
            np.isclose(
                m["baseline_loss"] - data["loss"],
                data["benefit"],
                atol=1e-12,
                rtol=1e-10,
            ),
            arm + " 的探查损失与优势不一致",
        )
        gains[arm] = (m["baseline_loss"] - data["loss"], *data["half_benefits"])

    def dominates(left, right):
        return all(a > b for a, b in zip(left, right))

    predicted = gains.pop(expected)
    if all(dominates(predicted, other) for other in gains.values()):
        return "consistent"
    if any(dominates(other, predicted) for other in gains.values()):
        return "contradicted"
    return "mixed"


def verify_witness(inquiry, plan, layers):
    """Check the recorded synthetic examples. No submitted expression is executed."""
    attempts = inquiry["witness_attempts"]
    last = attempts[-1]
    witness = plan["synthetic_check"]
    require(witness == last["check"], "已登记的正反例与最后一次验算不符")
    note = last["note"]
    for name, field in (
        ("example", "example"),
        ("counterexample", "counterexample"),
        ("expression", "probe"),
        ("operator", "operator"),
        ("threshold", "threshold"),
        ("expected", "counterexample_expected"),
    ):
        require(witness[name] == note[field], "正反例或生成式登记不一致")
    require(
        witness["shape"] == layers[plan["site"]]
        and all(
            note[k] == plan[k]
            for k in (
                "operator",
                "threshold",
                "counterexample_expected",
                "metric",
                "margin",
            )
        ),
        "合成测量与正式前提不符",
    )
    if witness.get("issue"):
        require(
            inquiry["action"] == "abandon", "未通过正反例验证的草案不能转入正式试验"
        )
        return
    yes, no = witness["example_value"], witness["counterexample_value"]
    bound = plan["threshold"]
    require(
        inquiry["action"] == "retain"
        and all(
            type(v) in (float, int) and np.isfinite(v)
            for v in (yes, no, bound, witness["expected"])
        )
        and plan["operator"] in (">=", "<=")
        and (no < bound <= yes if plan["operator"] == ">=" else no > bound >= yes)
        and np.isclose(no, witness["expected"], atol=1e-12, rtol=1e-7),
        "正反例未区分前提或反例预报不符",
    )


def verify_workspace(q, key, bridge):
    """Cross-reference the hypothesis graph and tool log. These are never trials."""
    from autorerep.openlab.inquiry import facts

    fit = bridge["fit_signals"]
    lines = facts(fit)
    sites = {a["name"] for a in bridge["layers"]}
    branches = {f"H{i}": h for i, h in enumerate(q["hypotheses"], 1)}
    for name, h in branches.items():
        require(
            h["id"] == name
            and h["site"] in sites
            and set(h["parents"]) <= {f"E{i}" for i in range(1, int(key[1:]))}
            and len(set(h["evidence"])) >= 2
            and set(h["evidence"]) <= set(range(len(lines))),
            "假设、前驱或拟合依据无效",
        )
    active = branches[q["active_hypothesis"]]
    require(
        q["diagnosis"] == active["claim"]
        and q["evidence"] == [lines[i] for i in active["evidence"]],
        "当前假设与实测依据不符",
    )
    probes = [*q["history"]] if q.get("no_probe") else [*q["history"], q]
    if not q.get("no_probe"):
        require(q["active_hypothesis"] == f"H{q['hypothesis']}", "已选方案与假设不符")
    seen = 0
    latest = None
    for i, item in enumerate(q["workspace"]):
        tool, out = item["tool"], item["result"]
        initial = item.get("phase") == "initial"
        if initial:
            first = q["workspace"][0]
            require(
                (
                    i == 0
                    or (
                        i == 1
                        and first.get("phase") == "initial"
                        and not first["result"]
                        and first.get("error")
                    )
                )
                and tool == "observe"
                and item["hypothesis"] == ""
                and (bool(out) or item.get("error")),
                "前置观测顺序不符",
            )
        else:
            h = branches[item["hypothesis"]]
        if tool == "probe":
            if not item["code"]:
                require(
                    out == {}
                    and item.get("error", "").startswith("模型未返回可执行的登记内容"),
                    "未通过语法审查的草案不能包含测量值",
                )
                continue
            require(seen < len(probes), "实测探查未登记到探查记录")
            record = probes[seen]
            seen += 1
            require(
                record["workspace_version"] == 1
                and record["measurements"] == out
                and record["site"] == item["site"]
                and record["probe_code"] == item["code"]
                and item["hypothesis"] == f"H{record['hypothesis']}"
                and record["evidence"] == [lines[i] for i in h["evidence"]]
                and record["diagnosis"] == h["claim"],
                "探查顺序、结果或依据与工作区不一致",
            )
        elif tool == "patch" and out:
            names = item.get("sites") or [item["site"]]
            require(out["scope"] == fit["scope"] == "fit_train_prefix"
                    and out["rows"] == fit["rows"] and out["sites"] == names and set(names) <= sites
                    and len(out["tests"]) == len(names) + int(len(names) > 1),
                    "双向替换位置、拟合前缀或联合测试不一致")
            for pair in out["tests"]:
                for direction, start in (("forward", "contrast_loss"), ("reverse", "baseline_loss")):
                    m=pair[direction]
                    require(isclose(m["benefit"],out[start]-m["loss"],abs_tol=1e-10)
                            and isclose(m["advantage"],m["control_loss"]-m["loss"],abs_tol=1e-10),
                            "双向替换收益或等范对照差额不一致")
        elif tool in ("observe", "dynamics") and out:
            require(
                out["scope"] == fit["scope"] == "fit_train_prefix"
                and out["rows"] == fit["rows"]
                and out["site"] == item["site"] in sites
                and out.get("role", "fit") == "fit"
                and not set(out).intersection(
                    {"scored", "eligible", "scores", "validity", "level", "direction"}
                ),
                "工作区数值调查只能使用拟合前缀",
            )
            if tool == "observe":
                require(
                    out["target"] == fit["target"]
                    and out["replay_steps"] == bridge["native_trace"]["steps"]
                    and isclose(
                        out["baseline_loss"], fit["loss"], rel_tol=1e-8, abs_tol=1e-12
                    )
                    and 1 <= len(out["values"]) <= 24
                    and all(
                        type(v) in (float, int) and np.isfinite(v)
                        for v in out["values"].values()
                    ),
                    "拟合观测的前缀或统计值不符",
                )
            else:
                latest = out
                steps = out["steps"]
                base = out["arms"]["baseline"]["loss"]
                require(
                    steps >= 1
                    and 0 <= out["warmup"] <= bridge["native_trace"]["steps"] - steps
                    and out["mode"] in ("activation", "objective", "gradient")
                    and len(out["arms"]) == 3
                    and set(out["arms"]) <= {"baseline", *PROBE_ARMS},
                    "训练分叉的更新次数、干预或对照不符",
                )
                for arm in out["arms"].values():
                    require(
                        [pt["step"] for pt in arm["trajectory"]]
                        == list(range(1, steps + 1))
                        and isclose(arm["benefit"], base - arm["loss"], abs_tol=1e-12)
                        and isclose(
                            arm["learned_benefit"],
                            base - arm["without_operator_loss"],
                            abs_tol=1e-12,
                        ),
                        "训练分叉的步序或原始损失差额不符",
                    )
    require(
        seen == len(probes) and q.get("dynamics") == latest,
        "遗漏工作区探查或训练分叉记录",
    )


def verify_lessons(run, t):
    """Cross-task lessons are context only, never holdout evidence or local parents."""
    q, a = t["inquiry"], t["audit"]
    memories = q["memories"]
    require(not run.get("memory_off") or not memories, "本任务已禁用外部记忆")
    for lesson in memories:
        require(
            lesson["task"] == run["card"]["task"]
            and lesson["source"] != run["id"]
            and lesson["trial"].startswith("E")
            and lesson["trial"][1:].isdigit()
            and lesson["level"] != "A"
            and (not run.get("cohort") or lesson.get("cohort") != run["cohort"]),
            "历史经验跨任务类型、来自本轮同组或引用了留出结果",
        )
    if run["status"] == "completed" or t.get("lesson"):
        from autorerep.graph import qualified

        state = (
            "supported"
            if qualified(a)
            else ("limited" if a["validity"] == "V" else "unresolved")
        )
        if run.get("engine_version")=="1.0":
            state={"consistent":"exploratory","contradicted":"contradicted"}.get(q.get("verdict"),"unresolved")
            from autorerep.openlab.continuity import result
            require(t["effect"]==result(t), "性能证据与诊断不符")
        require(
            any(
                h["id"] == q["active_hypothesis"] and h["status"] == state
                for h in q["hypotheses"]
            ),
            "当前假设状态与诊断判定不一致",
        )
    if lesson := t.get("lesson"):
        bridge, plan = run["lab"]["takeover"], t["plan"]
        scope = f"{run['card']['task']} · {bridge['optimizer']} · {plan['site']}"
        require(
            lesson["source"] == run["id"]
            and lesson["trial"] == t["id"]
            and lesson["scope"] == scope
            and lesson["method"] == plan["method_id"]
            and lesson["model"] == bridge.get("model", "")
            and lesson["task"] == run["card"]["task"]
            and lesson["cohort"] == run.get("cohort", "")
            and lesson["status"] == a["validity"]
            and lesson["level"] == a["level"]
            and lesson["direction"] == a["direction"],
            "记录的经验与诊断范围或结果不符",
        )


def verify_inquiry(root, key, t, lab):
    """Trace every fit-only attempt to its recorded unit and positive method edge."""
    inquiry = t.get("inquiry")
    if key == "T1":
        # A selected plan may carry its E history. Never reclassify this as a T observation.
        if inquiry is not None:
            source = next((x for x in lab["trials"] if x["id"] == t["from"]), None)
            require(
                source and inquiry == source.get("inquiry"),
                "留出试验改变了诊断阶段的探查记录",
            )
        return None
    path = root / f"{key}.inquiry.json"
    if inquiry is None and not path.exists() and path.name not in t.get("files", []):
        return None
    require(
        isinstance(inquiry, dict) and read(path) == inquiry, "探查存档与运行记录不一致"
    )
    workspace = "workspace_version" in inquiry
    if workspace:
        require(
            type(inquiry["workspace_version"]) is int
            and inquiry["workspace_version"] == 1,
            "未知的科研工作区版本",
        )
        verify_workspace(inquiry, key, lab["takeover"])
    plan = t["plan"]
    observation = workspace and plan.get("observation_only") is True
    sources = read(root / f"{key}.source.json")
    history = inquiry.get("history", [])
    require(
        isinstance(history, list) and not any(h.get("history") for h in history),
        "探查修订记录不可嵌套",
    )
    results = []
    previous = None
    for record in [*history, inquiry]:
        require(
            all(
                not {"eligible", "scores", "validity", "level", "direction", "scored"}
                & part.keys()
                and part.get("role", "fit") == "fit"
                for part in (record, record["measurements"])
            ),
            "拟合区探查不可包含正式审计判定或使用评估分区",
        )
        if observation and record is inquiry:
            require(
                not record["contributions"]
                and record.get("no_probe") is True
                and not plan["unit_id"]
                and not plan["method_id"]
                and plan["mode"] == "observation",
                "纯诊断不能登记为正式干预",
            )
        else:
            require(record["contributions"], "缺少单元贡献来源")
        if workspace:
            terms = record["contributions"]
            require(
                len(terms) <= 2
                and len({x["unit_id"] for x in terms}) == len(terms)
                and len({x["method_id"] for x in terms}) == len(terms),
                "工作区来源数量或组合不符",
            )
        for term in record["contributions"]:
            uid, mid = term["unit_id"], term["method_id"]
            unit, method = sources["units"][uid], sources["methods"][mid]
            require(
                unit.get("id", uid) == uid
                and method.get("id", mid) == mid
                and term["unit_title"] == unit["title"]
                and term["method_title"] == method["title"]
                and term["role"].strip()
                and any(
                    edge["id"] == mid
                    and edge["title"] == method["title"]
                    and edge["evidence"].strip()
                    for edge in unit["methods"]
                ),
                "研究贡献与精读单元或方法来源不符",
            )
        if workspace and record.get("no_probe"):
            require(
                record is inquiry
                and record["measurements"] == {}
                and record["verdict"] == "unavailable"
                and not record.get("equations")
                and not record.get("probe_code")
                and record["action"] == ("abandon" if observation else "revise")
                and record["formal_control"] == "redesign"
                and not plan.get("from_probe"),
                "未实测方案不能冒用探查结果",
            )
            continue
        predicted = datetime.fromisoformat(record["predicted_at"])
        measured = datetime.fromisoformat(record["measured_at"])
        require(
            predicted <= measured and (previous is None or previous <= predicted),
            "探查预测、测量与修订时间顺序不符",
        )
        previous = measured
        if record.get("equations") and ("formal_control" in record or workspace):
            from autorerep.openlab.inquiry import Sketch, SingleSketch, compile_sketch

            cls = (
                SingleSketch
                if workspace and len(record["contributions"]) == 1
                else Sketch
            )
            if workspace:
                require(
                    set(record["equations"]) == set(cls.model_fields),
                    "逐样本公式与来源数量不符",
                )

            require(
                compile_sketch(cls.model_validate(record["equations"]))
                == record["probe_code"],
                "逐样本数学式与探查程序不一致",
            )
        if workspace and record["measurements"]:
            require(record.get("equations"), "缺少实测算式")
        verdict = probe_verdict(record, lab["takeover"], workspace=workspace)
        require(record["verdict"] == verdict, "探查预测与各臂观测或两半一致性不符")
        require(
            record["action"] in ("retain", "revise", "abandon")
            and (record is inquiry or record["action"] == "revise"),
            "探查决策与后续修订不符",
        )
        results.append(
            {"site": record["site"], "expected": record["expected"], "verdict": verdict}
        )
    if workspace or "formal_control" in inquiry:
        from autorerep.openlab.inquiry import facts, transfer

        if not workspace:
            require(
                inquiry.get("candidate_arm", "candidate") == "candidate",
                "旧版组合候选不可替换",
            )
        if not observation:
            require(
                (
                    workspace
                    or len({p["unit_id"] for p in inquiry["contributions"]}) == 2
                )
                and plan["contributions"] == inquiry["contributions"],
                "贡献来源与正式草案不符",
            )
        require(
            len(inquiry["evidence"]) >= 2
            and set(inquiry["evidence"]) <= set(facts(lab["takeover"]["fit_signals"])),
            "病因引用未命中实测信号",
        )
        if workspace and not inquiry.get("no_probe"):
            arms = inquiry["measurements"]["arms"]
            require(
                inquiry["candidate_arm"] in arms
                and inquiry["formal_control"] in arms
                and plan["candidate_arm"] == inquiry["candidate_arm"]
                and inquiry["candidate_arm"] != inquiry["formal_control"],
                "正式候选与对照必须是不同的实测臂",
            )
            verify_witness(
                inquiry,
                plan,
                {row["name"]: row["shape"] for row in lab["takeover"]["layers"]},
            )
            # An unsuccessful witness may have caused the draft to be abandoned.
            # We still check that its recorded equations match the intended transfer.
            fields = transfer(dict(inquiry, action="retain"))
            require(fields, "无法复现登记的探查式")
        else:
            fields = transfer(inquiry)
        require(
            plan.get("from_probe") == (inquiry["formal_control"] if fields else None)
            and all(plan[k] == v for k, v in fields.items()),
            "沿用的层、干预或对照与探查式不符",
        )
    return {"id": key, "role": "fit", "scored": False, "observations": results}


def verify_native_training(bridge, training, epochs, available, validation_rows=0):
    """Allow per-arm early stopping, but verify actual calls and budgets against the trace."""
    ref = bridge["native_trace"]
    require(valid_coverage(ref, allow_legacy=True), "原生探查的训练样本记录不一致")
    fit_input, validation_input = native_inputs(ref)
    if bridge.get("preserve_fit"):
        partitions_match = (available, validation_rows) == (fit_input, validation_input)
    else:
        partitions_match = (
            not validation_rows
            and validation_input > 0
            and available == fit_input + validation_input
        )
    require(
        bridge["native"]
        and training["epochs_budget"] == epochs
        and training["epochs"] == training["native"]["candidate"]["epochs"]
        and partitions_match
        and training["component_parameters"] == 0,
        "原生训练的预算、内验划分或参数量不符",
    )
    for arm in measure.ARMS:
        trace = training["native"][arm]
        curve = np.asarray(training["curves"][arm])
        require(
            1 <= trace["epochs"] <= epochs
            and curve.shape == (trace["epochs"] + 1,)
            and valid_coverage(trace, allow_legacy="fit_input_rows" not in ref)
            and native_inputs(trace) == native_inputs(ref)
            and bridge["entry"] in trace["calls"]
            and min(trace["steps"], trace["backward"], trace["batches"]) > 0
            and len(trace["learning_rates"]) == min(trace["steps"], 10000)
            and np.isfinite(trace["learning_rates"]).all()
            and (
                trace["interventions"] == 0
                if arm == "baseline"
                else trace["interventions"] > 0
            ),
            "原程序调用、干预次数或实际轮数不符 " + arm,
        )


def trial(root, run, card, parts, count, t, key, choice):
    """Read only files named by the format, never a filename supplied by a run."""
    target = key == "T1"
    require(t["id"] == key, "实验顺序或编号与登记不一致")
    if target:
        require(
            choice is not None and t["from"] == choice, "留出实验未关联最优合格诊断"
        )
    source = choice if target else key
    plan = read(root / f"{source}.design.json")
    link = read(root / f"{source}.source.json")
    current = run.get("engine_version") in {"1.0","5.9", "6.0"}
    q = t.get("inquiry") or {}
    workspace = (
        current
        and run.get("use_native")
        and "loss" in run["lab"]["takeover"].get("fit_signals", {})
    )
    require(bool(workspace) == ("workspace_version" in q), "工作区版本与运行版本不符")
    require(t["plan"] == plan, "设计与登记不一致")
    observation = workspace and plan.get("observation_only") is True
    if not observation:
        require(
            link["unit"]["id"] == plan["unit_id"]
            and link["method"]["id"] == plan["method_id"]
            and any(
                m["id"] == plan["method_id"]
                and m["evidence"]
                and plan["source"].startswith(m["evidence"].rstrip("…"))
                for m in link["unit"]["methods"]
            ),
            "设计或引用来源不一致",
        )
    saved = read(root / f"{key}.audit.json")
    require(saved == t["audit"] and saved["id"] == key, "审计文件与运行记录不符")
    if workspace and not target:
        verify_lessons(run, t)
    outputs = root / f"{key}.outputs.npz"
    if workspace and q["action"] == "abandon":
        require(
            not target
            and not outputs.exists()
            and not t["attempts"]
            and saved["level"] is None
            and saved["validity"] == ("U" if observation else "X"),
            "纯诊断或放弃的提案不可进入实测评分",
        )
    if not outputs.exists():
        require(
            not saved["scores"]
            and not saved["eligible"]
            and saved["validity"] in ("X", "U")
            and saved["direction"] is None
            and saved["n"] == 0,
            "缺少已评分实验的原始输出",
        )
        return dict(
            scored=False, validity=saved["validity"], reason="无预测产物，未复算数值"
        )

    p = read(root / f"{key}.protocol.json")
    role = "target" if target else "diagnosis-" + key[1:]
    batch, family = parts[role], 1 if target else count
    require(
        p["id"] == key
        and p["role"] == role
        and p["type"] == ("Intervention" if target else "Hypothesis")
        and p["dataset"] == run["dataset"]
        and p["seed"] == run["seed"]
        and p["plan"] == plan
        and p["family_size"] == family
        and p["replicates"] == measure.replicates(family)
        and p["matched_arms"] == list(measure.ARMS)
        and p["indices"] == batch["index"].tolist(),
        "协议编号、数据角色、种子、对照或检验族不一致",
    )
    require(p["source"] == (choice if target else None), "留出谱系不一致")
    if target:
        prior = read(root / f"{source}.protocol.json")
        require(
            all(
                p[field] == prior[field]
                for field in ("code", "version", "plan", "seed", "probe")
            ),
            "留出试验未复用已选诊断的实现和前提",
        )
        require(
            read(root / "target.started.json")["protocol"] == key,
            "缺少目标评估暴露记录",
        )
    version = p["version"]
    require(isinstance(version, int) and version >= 1, "未知代码版本")
    stem = f"{source}.v{version}"
    code = (root / f"{stem}.py").read_text(encoding="utf8")
    latest = t["attempts"][-1]
    review = read(root / f"{stem}.review.json")
    registered = (
        review == dict(kind="executable_check", code=p["code"], plan=plan)
        if current
        else review["approved"] is True
    )
    require(
        code == p["code"].replace("\r\n", "\n")
        and latest["code"] == p["code"]
        and latest["version"] == version
        and registered,
        "登记代码、版本或代码审阅不一致",
    )
    pilot = read(root / f"{stem}.pilot.result.json")
    first = read(root / f"{stem}.pilot.json")
    require(
        first["role"] == "pilot"
        and first["type"] == "Prerequisite"
        and all(first[key] == p[key] for key in ("code", "seed", "plan")),
        "先导与正式登记不一致",
    )
    require(
        pilot["passed"]
        and pilot["batch_check"]
        and pilot["diagnostics"]["probe"] == p["probe"],
        "先导条件不一致",
    )
    if run["card"].get("version", 1) >= 2:
        agreement = pilot["independent"]
        require(
            agreement["rows"] > 0
            and set(agreement["maximum_error"]) == {*measure.ARMS, "probe"}
            and agreement["source"] == f"{stem}.independent.py"
            and (root / f"{stem}.independent.py").is_file(),
            "缺少独立先导实现或一致性记录",
        )
    with np.load(outputs, allow_pickle=False) as stored:
        raw = {k: stored[k] for k in (*measure.ARMS, "probe")}
        if "width" in plan:
            require(
                all(
                    raw[k].ndim == 2 and raw[k].shape[1] == plan["width"]
                    for k in measure.ARMS
                ),
                "几何输出与登记维数不一致",
            )
        if run["card"].get("trainable"):
            training = read(root / f"{key}.training.json")
            require(
                training == run["lab"]["training"][key]
                and training["schedule"] == plan["schedule"],
                "训练记录与登记不一致",
            )
            if run.get("use_project"):
                bridge = run["lab"]["takeover"]
                if "counterexample" in plan:
                    v = training["counterexample_value"]
                    if "counterexample_expected" in plan:
                        require(
                            np.isclose(
                                v,
                                plan["counterexample_expected"],
                                rtol=1e-7,
                                atol=1e-12,
                            ),
                            "登记反例的数值未复现",
                        )
                    require(
                        np.isfinite(v)
                        and (
                            v < plan["threshold"]
                            if plan["operator"] == ">="
                            else v > plan["threshold"]
                        ),
                        "反例记录未能推翻数学前提",
                    )
                if "calibration" in plan:
                    rows = (
                        native_inputs(bridge["native_trace"])[0]
                        if bridge.get("native")
                        else card["splits"]["fit"]
                    )
                    expected = {"none": 0, "probe": bridge["probe_rows"], "fit": rows}[
                        plan["calibration"]
                    ]
                    require(
                        expected
                        == training["calibration_rows"]
                        == stored["calibration_rows"].item()
                        == plan["calibration_rows"]
                        and (
                            plan.get("design_review", {}).get("approved", True) is True
                            if current
                            else plan["design_review"]["approved"] is True
                        ),
                        "校准范围或修订稿批准记录不符",
                    )
                require(
                    training["site"] == plan["site"]
                    and training["mode"] == plan["mode"]
                    and plan["site"] in {row["name"] for row in bridge["layers"]}
                    and plan["mode"] in {"activation", "objective", "gradient"}
                    and all(
                        plan["schedule"][k] == bridge[k] for k in ("lr", "optimizer")
                    )
                    and bridge["source"].strip().replace("\r\n", "\n") in code
                    and training["parameters"] == bridge["parameters"]
                    and training["objective"] == bridge["objective"]
                    and 0 < training["min_update"] <= training["update_norm"]
                    and training["component_parameters"] >= 0
                    and all(
                        training[k] == stored[k].item()
                        for k in (
                            "min_update",
                            "update_norm",
                            "parameters",
                            "component_parameters",
                        )
                    ),
                    "实测模块、工程绑定或参数更新记录不符",
                )
            epochs = run["card"]["epochs"]
            curves = [np.asarray(training["curves"][k]) for k in measure.ARMS]
            if run.get("use_native"):
                verify_native_training(
                    bridge, training, epochs, card["splits"]["fit"], card["splits"].get("validation", 0)
                )
            else:
                require(
                    all(c.shape == (epochs + 1,) for c in curves),
                    "共享训练器的轨迹长度不符",
                )
            require(
                all(np.isfinite(c).all() for c in curves)
                and np.allclose(
                    [c[0] for c in curves], curves[0][0], atol=1e-12, rtol=1e-12
                )
                and training["losses"] == curves[0].tolist()
                and training["loss_start"] == curves[0][0]
                and training["loss_end"] == curves[0][-1],
                "训练轨迹或三组初始值不一致",
            )
            require(
                0 <= training["gradient_error"] <= 1e-5
                and training["min_gradient"] > 1e-12
                and all(
                    training[k] == stored[k].item()
                    for k in ("gradient_error", "min_gradient")
                ),
                "训练导数记录不一致",
            )
            if run["resources"]["gpu"]:
                require(
                    0 < training["gpu_peak_mb"] <= run["resources"]["gpu_memory_mb"]
                    and training["gpu_peak_mb"] == stored["gpu_peak_mb"].item(),
                    "显存记录不一致",
                )
            if target:
                require(
                    training["curves"] == run["lab"]["training"][source]["curves"],
                    "训练轨迹与诊断臂不同",
                )
    probe = float(raw["probe"].item())
    require(
        plan["operator"] in ("<=", ">=")
        and np.isclose(probe, p["probe"])
        and (
            probe <= plan["threshold"]
            if plan["operator"] == "<="
            else probe >= plan["threshold"]
        ),
        "正式观测与先导条件不一致",
    )
    # No training or prediction call occurs here, including for the holdout.
    fresh = measure.audit(
        raw,
        batch["y"],
        card,
        plan["metric"],
        plan["margin"],
        run["seed"],
        target=target,
        family_size=family,
        X_eval=batch["X"],
    )
    if fresh["validity"] == "X":
        require(
            saved["validity"] == "X"
            and saved["direction"] is None
            and not saved["eligible"]
            and not saved["scores"]
            and not saved["comparisons"]
            and saved["summary"] == fresh["summary"]
            and saved["metric"] == fresh["metric"]
            and saved["n"] == fresh["n"]
            and saved["checks"][2:] == fresh["checks"],
            "无效输出的复核与原记录不符",
        )
        return dict(
            scored=False, validity="X", invalid_reproduced=True, reason=fresh["summary"]
        )
    for field in (
        "validity",
        "direction",
        "level",
        "eligible",
        "metric",
        "n",
        "bootstrap",
        "family_size",
    ):
        require(fresh[field] == saved[field], f"{field} 复算不一致")
    require(
        [c["passed"] for c in saved["checks"]]
        == [True, True] + [c["passed"] for c in fresh["checks"]],
        "审计条件不一致",
    )
    for arm, value in fresh["scores"].items():
        require(
            np.isclose(value, saved["scores"][arm], atol=1e-12, rtol=1e-10),
            f"{arm} 评分不一致",
        )
    require(len(saved["comparisons"]) == len(fresh["comparisons"]), "对照数量不一致")
    for a, b in zip(fresh["comparisons"], saved["comparisons"]):
        require(
            a["against"] == b["against"]
            and all(
                np.isclose(a[f], b[f], atol=1e-12, rtol=1e-10)
                for f in ("delta", "low", "high", "raw_low", "raw_high")
            ),
            "配对差值或置信区间不一致",
        )
    return {
        k: fresh[k]
        for k in ("n", "metric", "scores", "validity", "direction", "level", "eligible")
    } | {"scored": True, "role": role, "reference_low": fresh["comparisons"][-1]["low"], "weakest_low": min(c["low"] for c in fresh["comparisons"])}


ERRORS = (
    OSError,
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    AttributeError,
    BadZipFile,
    EOFError,
    SyntaxError,
    RecursionError,
    OverflowError,
)


def verify_readout(root, run):
    """Replay the frozen post-processing scores, never run generated source."""
    card = run["card"]
    spec = read(root / "registration.json")
    roles = read(root / "roles.json")
    expected = {"fit": 2000, "pilot": 1000, "diagnosis": 3000, "target": 4000}
    require(
        card == read(root / "task-v1.json")
        and card["splits"] == expected
        and card["task"] == "classification"
        and card["n_classes"] == 1000
        and card["reference"] == [0.001] * 1000
        and card["seed"] == run["seed"],
        "检查点任务卡不符",
    )
    require(
        {k: len(v) for k, v in roles.items()} == expected
        and sorted(sum(roles.values(), [])) == list(range(10000)),
        "预登记图像分区不符",
    )
    lab = run["lab"]
    sel = spec["selection"]
    score = sel["holdback"]
    choice = (
        "proposed" if score["scale"] - score["proposed"] > sel["extra_se"] else "scale"
    )
    require(
        sel["passed"]
        and sel["choice"] == choice
        and sel["weights"] == sel["components"][choice]
        and score[choice] < min(score["original"], score["control"]),
        "拟合前提或系数不符",
    )
    require(
        len(lab["trials"]) == 1
        and bool(lab.get("target")) == run["budget"]["holdout_used"],
        "正式诊断或留出使用记录不符",
    )
    checked = []
    for target in [False, True]:
        if target and not lab.get("target"):
            break
        ident, phase = ("T1", "target") if target else ("E1", "diagnosis")
        t = lab["target"] if target else lab["trials"][0]
        if target:
            require(
                t["from"] == "E1"
                and checked[0]["eligible"]
                and (root / "target.started.json").is_file(),
                "没有合格的诊断依据",
            )
        require(
            t["id"] == ident
            and all(t["plan"][k] == v for k, v in spec["plan"].items())
            and t["plan"]["metric"] == "log_loss"
            and t["plan"]["margin"] == 0,
            "登记设计不一致",
        )
        with np.load(root / (ident + ".labels.npz"), allow_pickle=False) as labels:
            y = labels["y"]
            require(
                np.array_equal(labels["ids"], roles[phase])
                and y.shape == (expected[phase],)
                and np.all(np.bincount(y, minlength=1000) == len(y) // 1000),
                "行号或类别计数错误",
            )
        with np.load(root / (ident + ".outputs.npz"), allow_pickle=False) as f:
            pred = {k: f[k] for k in measure.ARMS}
        seed = card["seed"] + (2 if target else 1)
        fresh = measure.audit(pred, y, card, "log_loss", 0.0, seed, target=target)
        fresh.update(
            seed=seed,
            margin=0.0,
            top1={k: float((v.argmax(1) == y).mean()) for k, v in pred.items()},
        )
        require(
            fresh["scores"]
            and fresh == t["audit"] == read(root / (ident + ".audit.json")),
            "逐例预测、对数损失或区间不一致",
        )
        checked.append(dict(id=ident, scored=True, **fresh))
    return dict(
        ok=True,
        errors=[],
        trials=checked,
        recomputed=len(checked),
        unscored=0,
        status=run["status"],
        dataset=run["dataset"],
        scope="复算已存图像预测，未重新加载网络权重。",
    )


def check(root, upload=None, model=None):
    root = Path(root)
    results, issues = [], []
    report = dict(ok=False, trials=results, errors=issues, recomputed=0, unscored=0)
    try:
        run = read(root / "run.json")
        require(run.get("engine") == "openlab", "仅支持 OpenLab 代码实验")
        if run.get("lab", {}).get("kind") == "pretrained":
            return verify_readout(root, run)
        report.update(dataset=run["dataset"], status=run["status"])
        if run["dataset"] == "npz" and upload is None:
            raise ValueError("请通过 --input 指定创建此任务时的原始 NPZ。")
        observe = run.get("brief", {}).get("kind") == "analyze"
        if observe and run.get("use_model") and model is None:
            raise ValueError("请另附 --model 原始检查点。")
        card, parts = measure.prepare(
            run["dataset"],
            run["seed"],
            upload,
            observe=observe,
            checkpoint=model if observe and run.get("use_model") else None,
            historical="split_source" not in run["card"],
        )
        count = split_rows(run, card, parts)
        task = read(root / "task-v1.json")
        require(
            task == run["card"] and count == task["panels"],
            "任务卡或预先分配的诊断轮数不一致",
        )
        for field in (
            "dataset",
            "task",
            "n_features",
            "n_samples",
            "n_classes",
            "metrics",
            "splits",
            "seed",
            "reference",
        ):
            require(card[field] == task[field], f"数据描述不一致 {field}")
        if "duplicate_rows" in task:
            require(
                card["duplicate_rows"] == task["duplicate_rows"], "重复特征行数不一致"
            )
        if "split_source" in task:
            require(card["split_source"] == task["split_source"], "原始分区来源不一致")
        for key, value in card["fit_stats"].items():
            require(
                np.allclose(value, task["fit_stats"][key], atol=1e-12, rtol=1e-10),
                "拟合统计不一致",
            )
        require(
            read(root / "roles.json")
            == {k: p["index"].tolist() for k, p in parts.items()},
            "角色及样本次序与原始数据和种子不符",
        )
        lab = run["lab"]
        if run.get("use_project"):
            bridge = read(root / "takeover.json")
            require(
                bridge == lab["takeover"]
                and task["initial_state"] == "project"
                and bridge["parameters"] >= bridge["trainable"] > 0
                and bridge["gradient_norm"] > 0
                and bridge["checkpoint"] == bool(run["torch_project"].get("checkpoint"))
                and run["resources"]["location"] == "local"
                and run["resources"]["torch"],
                "原工程试步记录与接管信息不一致",
            )
        if (root / "reassessment.json").is_file():
            report["review_note"] = read(root / "reassessment.json")["note"]
        elif lab.get("review_note"):
            report["review_note"] = lab["review_note"]
        candidates = {}
        chosen = None
        records = [(f"E{i}", t) for i, t in enumerate(lab["trials"], 1)]
        if lab["target"]:
            records.append(("T1", lab["target"]))
        for key, item in records:
            try:
                observation = verify_inquiry(root, key, item, lab)
                if observation:
                    report.setdefault("inquiries", []).append(observation)
            except ERRORS as exc:
                issues.append(f"{key} · 拟合区探查记录不一致 · {exc}")
            if not item.get("audit") and run["status"] != "completed":
                results.append(dict(id=key, scored=False, reason="尚未完成审计"))
                continue
            try:
                result = trial(root, run, card, parts, count, item, key, chosen)
                results.append(dict(id=key, consistent=True, **result))
                report["recomputed" if result["scored"] else "unscored"] += 1
                if result.get("eligible"):
                    candidates[key] = result["weakest_low" if run.get("engine_version")=="1.0" else "reference_low"]
                    chosen = max(candidates, key=candidates.get)
            except ERRORS as exc:
                issues.append(f"{key} · {exc}")
                results.append(dict(id=key, consistent=False))
        report["selected"] = chosen
        require(run["status"] == "completed", "任务尚未完成，仅供检查已有材料")
        require(chosen == lab["selected"], "入选实验与合格方案的参照优势下界不一致")
        require(
            bool(lab["target"]) == bool(chosen and run["goal"] == "intervention"),
            "独立留出决策不一致",
        )
        verified = any(
            t["id"] == "T1" and t.get("level") == "A" and t.get("direction") == 1
            for t in results
        )
        require(
            run["validated"] == (["D1"] if verified else []), "干预验证与留出审计不一致"
        )
        require(report["recomputed"] > 0, "没有可复算的实验输出")
        report["ok"] = not issues
        report["invalid_reproduced"] = sum(
            t.get("invalid_reproduced", False) for t in results
        )
    except ERRORS as exc:
        issues.append(str(exc))
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="本机研究目录，或已解压的证据包目录")
    parser.add_argument("--input", type=Path, help="自带 NPZ 任务必须指定原始数据文件")
    parser.add_argument("--model", type=Path, help="只读导入表征时的原始检查点")
    args = parser.parse_args()
    result = check(args.run_dir, args.input, args.model)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    raise SystemExit(0 if result["ok"] else 1)
