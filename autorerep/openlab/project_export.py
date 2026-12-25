"""Read-only reports and archives. No HTTP, scheduler, or model dependencies."""

import json
import re
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

from ..local import read_json
from . import repoexec as fs
from .repo_views import public_text, scrub, visible


def _registered_files(out, dump, study):
    """Use the exact measured programs, even if the working tree has since changed."""
    results = study["study_results"]
    for trial in results["trials"]:
        key = trial["id"]
        if not re.fullmatch(r"D[1-9][0-9]*", key):
            raise ValueError("Invalid trial ID")
        folder = f"fit/{key}"
        dump(f"{folder}/result.json", trial["result"])
        dump(
            f"{folder}/design.json",
            {k: v for k, v in trial.items() if k not in {"result", "code", "modules"}},
        )
        out.writestr(f"{folder}/candidate.py", scrub(trial["code"]))
        for name, source in trial.get("modules", {}).items():
            path = "/".join(fs.relative_parts(name))
            if not path.endswith(".py") or path.casefold() == "candidate.py":
                raise ValueError("Invalid supporting module")
            out.writestr(f"{folder}/{path}", scrub(source))
    if selected := results.get("selected"):
        dump(
            "selection.json",
            {k: results.get(k) for k in ("selected", "rationale", "forecast")},
        )
        if final := results.get("final"):
            dump("I1/audit.json", {"selected": selected, "result": final})
    if check := results.get("implementation_review"):
        dump("I1/implementation_review.json", check)


def archive(base, study):
    """Export changes and evidence, not working copies, upstream binaries, or evaluation samples."""
    b = BytesIO()
    with ZipFile(b, "w", ZIP_DEFLATED) as out:

        def dump(name, value):
            out.writestr(
                name,
                json.dumps(
                    public_text(value), ensure_ascii=False, indent=2, allow_nan=False
                ),
            )

        record = visible(study)
        dump("study.json", record)
        if (research := record.get("research")) and research["kernel"] == 2:
            dump("hub/research.json", research)
            dump("hub/replay.json", study["inquiry_log"]["timeline"])
            for q in study["inquiry_log"]["comparisons"]:
                dump(f"hub/{q['id']}/protocol.json", q)
        if (base / "research_story.json").is_file():
            from .research_story import read_story

            if story := read_story(base, study):
                dump("research_story.json", story)
        if record.get("hub"):
            dump("hub/decisions.json", record["hub"])
            dump("hub/hypotheses.json", record["hypotheses"])
            dump("hub/evidence.json", record["evidence"])
            dump("hub/routes.json", record["routes"])
            dump("hub/premises.json", record["prerequisites"])
            if protocol := (record.get("study_results") or {}).get("target_protocol"):
                dump("hub/frozen-target.json", protocol)
        if study.get("source_protocol", {}).get("status") == "confirmed":
            registration = dict(study["source_protocol"])
            comparison = registration.pop("comparison", None)
            dump("source_protocol.json", registration)
            if comparison:
                dump("source_comparison.json", comparison)
        if study.get("benchmark"):
            # Preserve the frozen registration, aggregate results and review separately.
            # Never export sample identities, ground truth, model files or predictions.
            if transfer := record["benchmark"].get("transfer"):
                dump("F1/transfer.json", transfer)
            for name in ("registration", "audit", "review", "baseline", "candidate"):
                file = base / "F1" / f"{name}.json"
                if file.is_file():
                    dump(f"F1/{name}.json", read_json(file))
            if (base / "F1" / "registration.json").is_file() and (
                base / "F1" / "checked.py"
            ).is_file():
                out.writestr(
                    "F1/candidate.py", scrub(fs.read(base / "F1", "checked.py"))
                )
            reference = base / "fit_inquiry" / "reference" / "receipts.json"
            runtime = base / "fit_inquiry" / "operator_runtime.py"
            if runtime.is_file() and study["benchmark"].get("inquiry", {}).get(
                "operator_mode"
            ):
                out.writestr(
                    "fit/operator_runtime.py", fs.read(runtime.parent, runtime.name)
                )
            if reference.is_file():
                dump("fit/reference/receipts.json", read_json(reference))
            prospective = base / "fit_inquiry" / "prospective.json"
            if prospective.is_file():
                dump("fit/prospective.json", read_json(prospective))
            for row in study["benchmark"].get("inquiry", {}).get("trials", []):
                key = row["id"]
                if not re.fullmatch(r"D[1-9][0-9]*", key):
                    continue
                trial = base / "fit_inquiry" / key
                for name in ("prediction", "result", "reading", "receipts"):
                    file = trial / f"{name}.json"
                    if file.is_file():
                        dump(f"fit/{key}/{file.name}", read_json(file))
                if (trial / "candidate.py").is_file():
                    out.writestr(
                        f"fit/{key}/candidate.py", scrub(fs.read(trial, "candidate.py"))
                    )
        dump("calls.json", study["calls"])
        dump("sources.json", study["cards"])
        if study.get("lab", {}).get("kind") == "autonomous":
            out.writestr("conclusion.md", report(record))
            if (base / "baseline.json").is_file():
                dump("baseline.json", read_json(base / "baseline.json"))
        else:
            out.writestr("conclusion.md", scrub(study["conclusion"]))
        if record.get("study_results"):
            _registered_files(out, dump, record)
        else:
            _tree_comparisons(out, dump, base, study)
    return b.getvalue()


def _tree_comparisons(out, dump, base, study):
    """Repository comparisons have a tree and protocol for each measurement."""
    out.writestr("changes.diff", scrub(fs.diff(base / "original", base / "work")))
    for e in study.get("evidence", []):
        if e["kind"] != "hypothesis":
            continue
        key = e["id"]
        folder = base / key
        for name in ("protocol.json", "audit.json", "pilot.json"):
            if (folder / name).is_file():
                record = read_json(folder / name)
                if name == "protocol.json":
                    record.pop("ids", None)
                dump(f"{key}/{name}", record)
        if (folder / "tree").is_dir():
            out.writestr(
                f"{key}/changes.diff",
                scrub(fs.diff(base / "original", folder / "tree")),
            )
    for e in study["evaluations"]:
        key = e["id"]
        directory = base / key
        dump(f"{key}/audit.json", read_json(directory / "audit.json"))
        protocol = read_json(directory / "protocol.json")
        protocol.pop("ids", None)
        dump(f"{key}/protocol.json", protocol)
        out.writestr(
            f"{key}/changes.diff",
            scrub(fs.diff(base / "original", directory / "tree")),
        )


def _registered_report(results):
    """Render host measurements independently from model claims and implementation notes."""
    metric, unit = results["metric"], results["unit"]
    gain_unit = "percentage points" if unit == "%" else unit
    sign = 1 if results["higher"] else -1

    def reading(row):
        gain = sign * (row["candidate"] - row["baseline"])
        text = (
            f"{metric} · {row['baseline']:.10g} → {row['candidate']:.10g} {unit} · "
            f"gain {gain:+.6g} {gain_unit} · n = {row['n']} · {row['scope']}"
        )
        if limits := row.get("interval"):
            text += f" · paired 95% interval [{limits[0]:+.6g}, {limits[1]:+.6g}]"
        return text

    yield "## Registered study"
    yield f"{results['model']} · fit {results['train_count']} · evaluation {results['test_count']}"
    yield "The agent worked on registered observations. Positive gains favor the candidate."
    if results.get("reused_benchmark", True):
        yield "This benchmark was used previously. External replication remains untested."
    for trial in results["trials"]:
        yield f"### {trial['id']} · {trial['title']}"
        yield f"{trial['hypothesis']} · " + ", ".join(trial["units"])
        yield trial["formula"]
        yield reading(trial["result"])
        if trial.get("analysis"):
            yield trial["analysis"]
    if selected := results.get("selected"):
        yield f"## Frozen selection · {selected}"
        yield results["rationale"]
        yield "Pre-test forecast — " + results["forecast"]
    if not (target := results.get("final")):
        yield "No target score recorded."
        return
    yield "## Host evaluation · I1"
    yield reading(target)
    if details := target.get("details"):
        yield "```json\n" + json.dumps(details, ensure_ascii=False, indent=2) + "\n```"
    if check := results.get("implementation_review"):
        yield f"## Implementation check · {check['verdict']}"
        yield f"{check['entry']} · {check['signature']}"
        yield check["assessment"]
        yield "### Initial review before checking the code"
        yield check["original_review"]
    elif results.get("review"):
        yield "## Initial review"
        yield results["review"]


def _hub_report(hub):
    yield "## Evidence Decision Hub"
    yield "V = resolved, U = unresolved, X = invalid. D = descriptive, F = functional, A = verified intervention. A performance gain alone does not establish a mechanism."
    for j in hub["decisions"]:
        signal = {1: "support", -1: "limit", 0: "inconclusive"}.get(
            j["direction"], "unassigned"
        )
        yield f"### {j['id']} · {j['hypothesis']} · {j['trial']} · {j['validity']} / {signal} / {j['level'] or '—'}"
        yield j["reason"]
        if j.get("choice"):
            yield " → ".join(
                str(x)
                for x in (
                    j["action"],
                    j["choice"],
                    j.get("next_hypothesis"),
                    j.get("selected"),
                )
                if x
            )
            if j.get("rationale"):
                yield j["rationale"]
        for visit in j.get("revisits", []):
            yield f"Revisited after {visit['after']} · {visit['choice']} · {visit.get('selected') or '—'}"
            yield visit["rationale"]
        for c in j.get("controls", []):
            yield f"Fit-only comparison with {c['reference']} · gain {c.get('gain')} · {c['reason']}"
    if hub.get("reason"):
        yield hub["reason"]


def report(s):
    """Render the same traceable report when a study finishes or reaches its time boundary."""
    lines = [
        "# " + s["title"],
        s["goal"],
        f"{s['model']} · {s['status']} · {s['project']['dataset']}",
        "## Executive summary",
        s.get("executive_summary", {}).get(s.get("locale", "en"))
        or s.get("executive_summary", {}).get("en")
        or s["summary"],
    ]
    if s.get("kernel_version") == 2:
        from .research_record import project

        journal = project(s)
        lines += ["## Questions tested on fit observations", journal["next_question"]]
        for q in journal["comparisons"]:
            lines += [
                f"### {q['id']} · {q['hypothesis']} vs {q['rival']}",
                q["question"],
                f"{q['left']} − {q['right']} ({q['unit']})",
                f"Predictions {q['primary_prediction']} / {q['rival_prediction']}",
                str(q.get("result") or q.get("error") or q["status"]),
                q["consequence"],
            ]
        for item in journal["insights"]:
            lines += [
                f"### {item['id']} · Research lead",
                item["idea"],
                item["limitation"],
                item["next_test"],
            ]
    if protocol := s.get("source_protocol"):
        lines += [
            "## Original experiment",
            (
                f"Source {protocol['origin']} · registration {protocol['status']} · "
                f"split {protocol['inputs']['split_origin']}"
            ),
            "Registration records the intended settings. Independent observations are needed to establish comparability.",
            *protocol.get("warnings", []),
        ]
        for field in protocol["fields"]:
            refs = [
                f"{e['path']}"
                + (f" p.{e['page']}" if e.get("page") else "")
                + f":{e['line']}"
                for e in field["evidence"]
            ]
            lines.append(
                f"- {field['label']} ({field['status']}) — {field['value'] or 'unknown'}"
                + (" · " + field["reason"] if field.get("reason") else "")
                + (" · " + ", ".join(refs) if refs else "")
            )
        if comparison := protocol.get("comparison"):
            lines += [
                "### Comparison with the executed experiment",
                f"Status — {comparison['status']}",
            ]
            if comparison.get("observed"):
                lines.append(
                    "Observed settings — "
                    + ", ".join(f"{k} = {v}" for k, v in comparison["observed"].items())
                )
            if comparison.get("missing"):
                lines.append("Unverified — " + ", ".join(comparison["missing"]))
            for diff in comparison.get("mismatches", []):
                lines.append(
                    f"- {diff['key']} — registered {diff['expected']}, observed {diff['actual']}"
                )
    if benchmark := s.get("benchmark"):
        if (q := benchmark.get("inquiry")) and q["trials"]:
            lines += [
                "## Training-only diagnostics",
                q["scope"],
                "The agent supplied the titles and interpretations. Check them against the recorded counts and executed source in each fit/D folder.",
            ]
            for trial in q["trials"]:
                stats = trial["stats"]
                lines += [
                    f"### {trial['id']} · {trial['title']}",
                    f"Corrected {stats['improved']} · new errors {stats['harmed']} · [Measured source](fit/{trial['id']}/candidate.py)",
                    f"{trial['hypothesis']} · {trial['site']} · {', '.join(trial['cards'])}",
                    trial["diagnosis"],
                    trial["prediction"],
                    trial["rival"],
                    f"{trial['metric']} {trial['direction']} relative to {trial['threshold']} · observed {trial['observed']} · direction met {trial['supported']}",
                    f"Top-1 difference {stats['delta']:+.2%} · class-mix stress [{stats['stress_low']:+.2%}, {stats['stress_high']:+.2%}]",
                    trial.get("interpretation", "Interpretation pending."),
                    trial.get("revision", ""),
                ]
                if op := trial.get("operator"):
                    effect = op["effect"]
                    lines += [
                        "#### Hidden operator and falsification",
                        op["equation"],
                        op["assumptions"],
                        *(f"- {key} · {use}" for key, use in op["unit_links"].items()),
                        f"Prediction {op['prediction']} · checks {op['checks']}",
                        f"Local extrapolation {effect['predicted']} · measured on the same rows {effect['observed']}",
                        f"Reversed {effect['reverse']} · channel permutation {effect['null']}",
                        "Measured on reused training folds. No independent mechanism claim.",
                    ]
            if choice := q.get("selection"):
                lines += [
                    "### Selected design · " + choice["id"],
                    choice["reason"],
                    choice["tradeoff"],
                ]
        lines += [
            "## Original test split",
            f"{benchmark['name']} · {benchmark['status']} · {benchmark['metric']}",
            benchmark.get("policy", ""),
            "This paired performance comparison cannot establish a mechanism.",
        ]
        if candidate := benchmark.get("candidate"):
            lines += [
                candidate["title"],
                candidate["description"],
                candidate["limitations"],
            ]
        if (result := benchmark.get("result")) and benchmark["metric"] == "accuracy":
            lines += [
                (
                    f"Original correct {result['baseline']['correct']}/{result['n']} · "
                    f"candidate correct {result['candidate']['correct']}/{result['n']}"
                ),
                (
                    f"Top-1 change {100 * result['delta']:+.3f} percentage points · "
                    f"95% paired bootstrap interval [{100 * result['low']:+.3f}, {100 * result['high']:+.3f}]"
                ),
            ]
            from .fit_diagnostics import transport

            if review := transport(benchmark):
                lines += [
                    "### Retrospective decomposition",
                    f"Training-fold gain {review['training_delta']:+.2%} · reweighted gain {review['reweighted_delta']:+.2%} · test gain {review['actual_delta']:+.2%}",
                    f"Class-mix effect {review['mix_effect']:+.2%} · residual {review['residual']:+.2%}",
                    review["scope"],
                ]
        elif result:
            lines.append(
                f"{benchmark['metric']} · oriented gain {result['delta']:+.5g} · 95% interval [{result['low']:+.5g}, {result['high']:+.5g}]"
            )
        lines.extend(
            item for item in benchmark.get("limitations", []) if item not in lines
        )
    checkpoint = s.get("project", {}).get("pretrained", {})
    if b := checkpoint.get("baseline"):
        lines += [
            "## Original pretrained model",
            ", ".join(checkpoint["weights"]) + " · " + checkpoint.get("weight_url", ""),
            f"{b['parameters']:,} parameters · {b['device']} · {b['n']} fit examples",
            " · ".join(f"{k} {v:.6g}" for k, v in b["scores"].items()),
            "The fit reference establishes the input pipeline. It is not an independent performance result.",
        ]
    card = s["grounding"]
    if card:
        lines += [
            "## Grounding",
            card["model"]["entry"],
            card["model"]["architecture"],
            card["model"]["checkpoint"],
            card["data"]["unit"],
        ]
        lines += [
            f"**{o['id']} · {o['title']}** (command {o['command']})\n\n{o['finding']}"
            for o in card["observations"]
        ]
    if s["hypotheses"]:
        lines += ["## Competing hypotheses"]
        for h in s["hypotheses"]:
            lines += [
                f"### {h['id']} · {h['site']}",
                h["claim"],
                "Prediction — " + h["prediction"],
                "Falsifier — " + h["falsifier"],
            ]
    if s.get("hub", {}).get("decisions"):
        lines.extend(_hub_report(s["hub"]))
    if results := s.get("study_results"):
        lines.extend(_registered_report(results))
        return public_text("\n\n".join(lines))
    for b in s["routes"]:
        lines += [f"### {b['id']} · {b['hypothesis']}", b["rationale"]]
        for role in ("specialist", "baseline", "confirmation"):
            m = next(
                (
                    x
                    for x in b.get("methods", [])
                    if x["role"] == role and x["method"] == b[role]
                ),
                None,
            )
            lines.append(f"#### {role.title()} · {b[role]}")
            if m:
                lines += [
                    f"{m['unit']} · {m['status']} · {m['support']} · proposed level {m['level']}",
                    m["reason"],
                ]
        for index, control in enumerate(b.get("controls", []), 1):
            lines.append(f"**Control {index}** · {control}")
    lines += [
        "## Host audit",
        "Only scored panels appear here. Failed pilots do not count as measurements.",
    ]
    for e in s["evidence"]:
        from .findings import panel

        signal = panel(e).get("performance")
        lines.append(f"### {e['id']} · {e['hypothesis']}")
        if signal:
            lines += [
                f"**Performance signal · {signal['status']}**  ",
                (
                    f"Signed {signal['metric']} advantage over the scientific rival "
                    f"{signal['effect']:+.5g} [{signal['low']:+.5g}, {signal['high']:+.5g}]. "
                    f"Registered minimum {signal['minimum']:.5g}. Positive favors the specialist."
                ),
                "This comparison alone cannot validate an intervention on the target.",
            ]
        if task := e.get("task_scores"):
            lines += [
                task["scope"],
                " | ".join(
                    f"{name} {value:+.5g}" for name, value in task["gains"].items()
                ),
            ]
        lines += [f"**Formal audit · {e['validity']}**  ", e["summary"]]
        if e.get("checks"):
            lines += [
                "| Contrast | Margin | Lower | Upper |\n|---|---:|---:|---:|\n"
                + "\n".join(
                    f"| {k['name']} | {k['margin']:.5g} | {k['low']:.5g} | {k['high']:.5g} |"
                    for k in e["checks"]
                )
            ]
        if e.get("analysis"):
            lines += ["#### Independent analysis", e["analysis"]]
    lines += [
        "## Intervention verification",
        "Validated directions — " + (", ".join(s["validated"]) or "none"),
        "The target was opened."
        if s["project"]["holdout_used"]
        else "The target remains unopened.",
    ]
    for e in s.get("evaluations", []):
        lines += [f"### {e['id']} · {e['stage']} · {e['metric']}"]
        if e.get("by_arm"):
            lines += [
                "- "
                + arm
                + " — "
                + ", ".join(f"{k} {v:.6g}" for k, v in values.items())
                for arm, values in e["by_arm"].items()
            ]
        for comparison in e.get("comparisons", []):
            lines.append(
                f"Against {comparison['against']} — gain {comparison['delta']:+.5g} "
                f"[{comparison['low']:+.5g}, {comparison['high']:+.5g}]"
            )
        lines.extend([e.get("reason", ""), e.get("analysis", "")])
    if s.get("conclusion"):
        lines += ["## Researcher's interpretation", s["conclusion"]]
    return public_text("\n\n".join(lines))
