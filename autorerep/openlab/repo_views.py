"""Localized presentation, redaction and bounded review extracts for a research run."""

import math
import re

from . import repoexec as fs
from . import taskmetrics

PUBLIC = [
    "hub",
    "study_results",
    "source_protocol",
    "benchmark",
    "id",
    "project",
    "goal",
    "model",
    "status",
    "created_at",
    "updated_at",
    "summary",
    "minutes",
    "gpu",
    "cpus",
    "memory_mb",
    "rounds",
    "route",
    "events",
    "evaluations",
    "conclusion",
    "files",
    "usage",
    "panels",
    "hypothesis_panels",
    "engine",
    "engine_version",
    "title",
    "lab",
    "dataset",
    "intent",
    "brief",
    "question",
    "resources",
    "budget",
    "research_mode",
    "executive_summary",
    "active_hypothesis",
    "max_minutes",
    "finished_at",
    "grounding",
    "hypotheses",
    "routes",
    "evidence",
    "directions",
    "validated",
    "archived",
    "task_cards",
    "prerequisites",
    "locale",
    "stage",
    "round",
    "elapsed",
    "checkpoints",
]


def public_text(value):
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, list):
        return [public_text(v) for v in value]
    if isinstance(value, dict):
        return {k: public_text(v) for k, v in value.items()}
    return value


def benchmark_summary(study):
    """Expose only the matched primary pair after the independent score is complete."""
    b = study["benchmark"]
    row = {k: b.get(k) for k in ("status", "name", "metric", "test_count")}
    result = b.get("result") or {}
    metric = row["metric"]
    if (
        study.get("status") == "completed"
        and not study.get("retired")
        and row["status"] == "scored"
        and metric
        and row["test_count"]
        and result.get("metric") == metric
        and result.get("n") == row["test_count"]
    ):
        pair = {
            arm: (result.get(arm) or {}).get(metric)
            for arm in ("baseline", "candidate")
        }
        if all(type(v) in (float, int) and math.isfinite(v) for v in pair.values()):
            if isinstance(b.get("seed"), int):
                pair["seed"] = b["seed"]
            if b.get("seed_review"):
                pair["development"] = True
                from .seed_panel import display_gain

                mean = display_gain(b["seed_review"])
                if type(mean) in (float, int) and math.isfinite(mean):
                    pair["replication_mean"] = mean
            row["outcome"] = pair
    return row


def display_summary(s):
    """Localize only the executive readout. Keep the research trail in its source language."""
    if s.get("study_results"):
        if s["study_results"].get("status") == "closed" and not s["study_results"].get(
            "final"
        ):
            n = len(s["study_results"]["trials"])
            return {
                "zh": f"已在训练数据上比较 {n} 个候选，未选定提交方案。目标集保持封存，暂无独立测试结论。",
                "en": f"Compared {n} candidates on training data. None selected. The target remains sealed and there is no independent test result.",
                "fr": f"{n} candidats comparés sur les données d’entraînement. Aucun retenu. Le jeu cible reste scellé, sans résultat de test indépendant.",
            }
        check = s["study_results"].get("implementation_review") or {}
        return check.get("summary", s.get("executive_summary", {}))
    benchmark = s.get("benchmark") or {}
    if (
        s.get("status") == "completed"
        and not s.get("retired")
        and benchmark.get("status") == "scored"
        and benchmark.get("seed_review")
    ):
        from .seed_panel import readout

        if summary := readout(benchmark["seed_review"]):
            return summary
    if s.get("status") == "paused" and s.get("pause_reason") == "time_budget":
        minutes = s["minutes"]
        text = s.get("executive_summary", {})
        headlines = {
            "zh": f"本轮 {minutes} 分钟运行时间已用完，进度已保存。",
            "en": f"The {minutes}-minute time budget was reached. Progress saved.",
            "fr": f"Durée de {minutes} minutes atteinte. Progression enregistrée.",
        }
        return {k: (v + "\n\n" + text.get(k, "")).strip() for k, v in headlines.items()}
    if (
        s.get("status") == "running"
        and s.get("benchmark", {}).get("status") == "frozen"
    ):
        n = s["benchmark"]["test_count"]
        return {
            "zh": f"方案已锁定。正在用原测试集的全部 {n:,} 个样本对比原模型和候选方案。",
            "en": f"Candidate frozen. Comparing both predictors on all {n:,} original test examples.",
            "fr": f"Candidat figé. Comparaison sur les {n} exemples du test d’origine.",
        }
    if s.get("status") == "completed" and s.get("project", {}).get("geometry"):
        # Use the scored pixels, never numbers transcribed from exploratory subgroups.
        values = " · ".join(
            f"{item['name']} {item['point'] * 100:.2f} cm / {item['rel']:.2%}"
            for item in s["project"]["geometry"]
        )
        return {
            "zh": f"平均三维点误差 / 深度 AbsRel（首帧定尺度，其余帧统计）\n\n{values}。仅描述这些片段，未进行独立场景验证。",
            "en": f"Mean 3D point error / depth AbsRel after first-view scale calibration\n\n{values}. Descriptive only. No held-out scenes.",
            "fr": f"Erreur 3D moyenne / AbsRel après étalonnage sur la première vue\n\n{values}. Résultats descriptifs sans scène indépendante.",
        }
    if (
        s.get("status") not in ("running", "queued")
        or s.get("lab", {}).get("kind") != "autonomous"
    ):
        return s.get("executive_summary", {})
    n = len(s["commands"])
    h = s.get("active_hypothesis", "")
    if s.get("stage") == "Experiment" and (q := s.get("benchmark", {}).get("inquiry")):
        attempts = len(q["trials"])
        return {
            "zh": f"正在检验 {h} 的设计假设。已完成 {attempts} 个训练集内对照，原测试集保持封存。",
            "en": f"Checking the design for {h}. {attempts} training comparisons completed. The test set remains sealed.",
            "fr": f"Examen du plan de {h}. {attempts} comparaisons sur entraînement. Le test reste scellé.",
        }
    m = len(s["cards"])
    count = len(s["evidence"])
    labels = {
        "Grounding": (
            f"Checking the model, data and training entry. {n} commands recorded.",
            f"正在核对模型、数据划分和训练入口。已记录 {n} 条命令。",
            f"Vérification du modèle, des données et du point d’entrée. {n} commandes consignées.",
        ),
        "Exploration": (
            "Comparing explanations against observed model behavior.",
            "正在依据实测行为比较不同的解释。",
            "Comparaison des explications avec les observations du modèle.",
        ),
        "Method Router": (
            f"Checking assumptions and controls for {h}. {m} method records read.",
            f"正在为 {h} 核对适用前提与对照条件。已读 {m} 条方法记录。",
            f"Examen des hypothèses et contrôles pour {h}. {m} fiches lues.",
        ),
        "Experiment": (
            f"Building and testing the measurement for {h} in the sandbox. {count} formal results recorded.",
            f"正在沙箱中编写并检验 {h} 的测量程序。已登记 {count} 项正式结果。",
            f"Conception et essai de la mesure de {h} dans le bac à sable. {count} résultats enregistrés.",
        ),
        "Evidence Hub": (
            f"Reviewing {count} measured results and deciding what to test next.",
            f"正在复核 {count} 项结果，判断下一项值得检验的问题。",
            f"Examen de {count} résultats et choix de la prochaine expérience.",
        ),
        "Intervention": (
            f"Testing a bounded change for {h} against matched controls.",
            f"正在通过配对对照检验 {h} 对应的有限干预。",
            f"Essai d’une intervention limitée pour {h} avec des témoins appariés.",
        ),
    }
    text = labels.get(s["stage"])
    if not text or s["status"] == "queued":
        text = (
            "Waiting for local execution.",
            "已排队，等待本机执行。",
            "En attente d’exécution locale.",
        )
    return dict(zip(("en", "zh", "fr"), text))


def visible(s):
    view = {**{k: s[k] for k in PUBLIC if k in s}, "retired": s.get("retired", False)}
    if not view["retired"] and (bench := s.get("benchmark")) and bench.get("inquiry"):
        from .fit_diagnostics import transport

        if attribution := transport(bench):
            view["benchmark"] = {**bench, "transfer": attribution}
        if bench["inquiry"].get("executable_math"):
            from .derivation import dependencies

            view["benchmark"] = {
                **view.get("benchmark", bench),
                "dependencies": {
                    row["id"]: dependencies(row["formal"])
                    for row in bench["inquiry"]["trials"]
                    if row.get("formal")
                },
            }
    if s.get("lab", {}).get("kind") == "autonomous":
        from . import findings
        from .cycle import checked_prerequisites
        from .hypothesis import claim_status
        from .research_kernel import can_reopen_selection
        from .research_record import project

        view["research"] = project(s)
        view["can_reopen_selection"] = can_reopen_selection(s)
        view["prerequisites"] = checked_prerequisites(s)
        view["performance"] = findings.performance(s)
        view["evidence"] = [{**e, **findings.panel(e)} for e in s["evidence"]]

        view["hypotheses"] = [
            dict(
                h,
                status=claim_status(h, s["evidence"]),
                performance=findings.aggregate(
                    [e for e in s["evidence"] if e.get("hypothesis") == h["id"]]
                ),
            )
            for h in s["hypotheses"]
        ]
        view["executive_summary"] = display_summary(s)
        if check := (s.get("study_results") or {}).get("implementation_review"):
            view["conclusion"] = check["assessment"]
            view["study_results"] = {
                **s["study_results"],
                "review": check["assessment"],
            }
            if not s.get("hub"):
                view["evidence"] = [
                    {**e, "summary": check["assessment"]} if e["id"] == "I1" else e
                    for e in view["evidence"]
                ]
        card = view.get("grounding") or {}
        if card:
            observations = []
            for o in card["observations"]:
                c = s["commands"][o["command"] - 1]
                observations.append(
                    dict(
                        o,
                        device=c.get("device") if c.get("peak_mb") else "",
                        peak_mb=c.get("peak_mb"),
                    )
                )
            view["grounding"] = dict(card, observations=observations)
    return public_text(view)


def scrub(text):
    text = re.sub(
        r"(?i)[A-Z]:[\\/]Users[\\/][^\\/\r\n]+[\\/]\.autorerep-studio[\\/]",
        "~/",
        str(text),
    )
    text = re.sub(
        r"(?i)\b(?:sk-|ghp_|github_pat_|hf_)[\w-]{14,}", "[redacted]", str(text)
    )
    return re.sub(
        r"(?im)((?:password|secret|api[_-]?key|access[_-]?token|authorization)[\"']?\s*[:=]\s*)[^\n]{6,}",
        r"\1[redacted]",
        text,
    )


def tip(text, n=6000):
    s = scrub(text)
    return s if len(s) <= n else s[: n // 3] + "\n…omitted…\n" + s[-(2 * n // 3) :]


def view_result(e):
    result = {
        k: e[k]
        for k in (
            "id",
            "node",
            "stage",
            "claim",
            "verdict",
            "metric",
            "scores",
            "n",
            "n_groups",
            "descriptive",
            "comparisons",
            "guard_checks",
            "reason",
            "mechanism",
            "prediction_test",
            "mechanism_check",
            "scope_checks",
            "verification_blocked",
            "site_test",
            "reviewed",
            "review",
            "analysis",
        )
        if k in e
    }
    if e.get("guard_checks"):
        result["guard_checks"] = taskmetrics.guard_readings(e)
    return result


def review_material(base, e):
    """Show the analyst the executed changes first, including explicit omissions."""
    paths = set()
    for item in e.get("telemetry", []):
        if item.get("stage") == e["stage"]:
            paths.update(item.get("executed_files") or [])
    patch = fs.diff(base / "original", base / e["id"] / "tree")
    sections = {}
    for chunk in re.split(r"(?m)(?=^--- (?:a/|/dev/null))", patch):
        header = re.search(r"(?m)^\+\+\+ b/(.+)$", chunk)
        if header:
            sections[header[1]] = chunk
    command = e.get("command", "")
    names = sorted(
        sections,
        key=lambda n: (n not in paths, n not in command, not n.endswith(".py"), len(n)),
    )
    chosen = {}
    space = 36000
    incomplete = []
    for name in names:
        if space < 500:
            incomplete.append(name)
            continue
        text = sections[name]
        chosen[name] = tip(text, min(space, 16000))
        if len(text) > min(space, 16000):
            incomplete.append(name)
        space -= len(chosen[name])
    return {
        "command": scrub(command),
        "executed": sorted(paths),
        "changes": chosen,
        "incomplete": incomplete,
    }
