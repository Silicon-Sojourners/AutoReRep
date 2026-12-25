"""Cross-check Hub claims against local measurements before publishing a brief."""

import ast
import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .accelerated_review import _GUARD
from .design_audit import design_facts
from .probe_audit import probe_facts
from .repo_views import public_text
from .score_audit import score_facts, score_inputs
from .story_evidence import _numbers, _pick, _reading


class Passage(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    zh: str = Field(min_length=1, description="Natural Simplified Chinese")
    en: str = Field(min_length=1, description="Natural English")
    fr: str = Field(min_length=1, description="Natural French")


class Cited(Passage):
    refs: list[str] = Field(
        min_length=1, description="Exact supporting node keys from the supplied graph"
    )


class Inspection(BaseModel):
    """Choose one grounded research thread. Reference IDs must come from the supplied paths."""

    observation: str = Field(description="One exact O node id")
    design: str = Field(description="One exact D node id linked to the chosen O")

    lines: list[int] = Field(
        default_factory=list,
        max_length=2,
        description="One or two zero-based positions into this O record's readings list, not group numbers.",
    )


class Paragraphs(BaseModel):
    """One language, with a marker for the equation common to all three."""

    model_config = ConfigDict(
        str_strip_whitespace=True, extra="forbid", str_min_length=1
    )
    title: str
    observation: str
    hypothesis: str
    design: str = Field(
        description="Use [eq] exactly once where the expression should appear."
    )
    lesson: str


class Manuscript(Paragraphs):
    equation: str = Field(
        description="One short mathematical expression; omit delimiters."
    )


class Translations(BaseModel):
    zh: Paragraphs
    fr: Paragraphs


class Observation(BaseModel):
    """One measured comparison from the original observation command."""

    text: str = Field(min_length=1)


class Outcome(BaseModel):
    """Separate the scored outcome from the motivation of the researcher."""

    title: str = Field(min_length=1)
    lesson: str = Field(min_length=1)


class Revision(BaseModel):
    """A corrected English paragraph. Supply an equation only when correcting design."""

    text: str = Field(min_length=1)
    equation: str = Field(
        description="Single mathematical expression for design, empty string otherwise."
    )


class Objection(BaseModel):
    section: Literal["title", "observation", "hypothesis", "design", "lesson"]
    quote: str = Field(
        min_length=1, description="Exact contiguous phrase in the offending field."
    )
    refs: list[str] = Field(min_length=1)
    correction: str = Field(
        min_length=1, description="One specific conflicting fact and what to change."
    )


class Proofread(BaseModel):
    """Report only factual defects in the submitted text. Empty if none."""

    errors: list[Objection]


class Source(BaseModel):
    id: str
    basis: Literal[
        "command", "program", "recomputed", "receipt", "record", "unavailable"
    ]
    conflict: bool = False
    baseline: float | None = None
    candidate: float | None = None
    metric: str | None = None
    n: int | None = None


class Review(BaseModel):
    sources: list[Source]
    checks: dict[str, list[dict]]
    revisions: list[list[str]]


def snapshot(folder, s):
    """Inexpensive change check. Never open a target or rescore on GET."""
    trials = s["study_results"]["trials"]
    files = score_inputs(folder, s)
    if not (
        any(t.get("code") for t in trials)
        or s.get("commands")
        or any(row[1] for row in files)
    ):
        return {}
    return {
        "probes": probe_facts(s),
        "designs": design_facts(s, folder),
        "files": files,
        "recorded": {
            "counts": [_pick(x, "id n n_groups") for x in s.get("evidence", [])],
            "scales": [
                _numbers((row.get("details") or {}), "scales")
                for row in [
                    *(t.get("result") or {} for t in trials),
                    s["study_results"].get("final") or {},
                ]
            ],
            "audit": [
                _reading(j.get("audit") or {})
                for j in (s.get("hub") or {}).get("decisions", [])
            ],
            "protocol": _pick(s.get("project") or {}, "higher metric unit"),
        },
    }


def collect(folder, s, state, packet):
    if not state:
        return {}
    rows = {**state["probes"], **state["designs"], **score_facts(folder, s)}
    return public_text(
        {key: value for key, value in rows.items() if key in packet["nodes"]}
    )


def sources(packet, rows):
    checks = []
    for ref, row in rows.items():
        kind = packet["nodes"][ref]["kind"]
        if kind == "observation":
            basis = "command" if row.get("readings") else "unavailable"
        elif kind == "design":
            basis = "program" if row.get("steps") else "unavailable"
        else:
            basis = row.get("basis_key", "record")
        readings = {
            k: row[k]
            for k in ("baseline", "candidate", "metric", "n")
            if k in row
            and not row.get("conflict")
            and basis in ("recomputed", "receipt")
        }
        checks.append(
            Source(id=ref, basis=basis, conflict=row.get("conflict", False), **readings)
        )
    return checks


def authoritative(packet, rows):
    """The reporter does not get superseded observation prose or proposed math as fact."""
    result = {
        k: v
        for k, v in packet.items()
        if k not in {"nodes", "method_checks_not_citations"}
    }
    result["nodes"] = {}
    for ref, node in packet["nodes"].items():
        row = rows.get(ref)
        keep = dict(node)
        if row:
            for key in ("finding", "column_slices", "proposed_formula", "title"):
                keep.pop(key, None)
            keep["primary"] = row
        if node["kind"] == "decision":
            keep.pop("reason", None)
        result["nodes"][ref] = keep
    return result


def paths(packet, rows):
    """Actual trial/decision joins, so the model need not infer identifiers."""
    nodes = packet["nodes"]
    links = []
    for ref, node in nodes.items():
        design = node.get("direction_id")
        if node["kind"] != "evidence" or design not in nodes:
            continue
        h = nodes[design].get("hypothesis")
        if h not in nodes or any(
            rows.get(i, {}).get("conflict") for i in (ref, design)
        ):
            continue
        probes = [
            i
            for i in nodes[h].get("observations", [])
            if i in nodes and not rows.get(i, {}).get("conflict")
        ]
        # An ambiguous negative-log output is still shown in the audit, but prefer
        # a probability-based observation if the same hypothesis has one.
        comparable = [
            i
            for i in probes
            if not any(
                c["code"] == "unnormalized_log"
                for c in rows.get(i, {}).get("checks", [])
            )
        ]
        probes = comparable or probes
        decisions = [k for k, v in nodes.items() if v.get("evidence") == ref]
        links.append(
            {
                "observation_options": probes,
                "hypothesis": [h],
                "design": [design],
                "lesson": [ref, *decisions],
            }
        )
    return links


def diagnostics(rows):
    """Measured facts, not model-generated commentary on the audit."""
    results = {}
    for key, row in rows.items():
        checks = list(row.get("checks", []))
        seg = row.get("segmentation", {})
        if seg.get("largest_baseline_foreground_excess") and not row.get("conflict"):
            checks.append(
                {
                    "code": "foreground_excess",
                    **seg["largest_baseline_foreground_excess"],
                }
            )
        if row.get("fold_gains") and not row.get("conflict"):
            gains = row["fold_gains"]
            checks.append(
                {
                    "code": "paired",
                    "positive": sum(x > 0 for x in gains),
                    "negative": sum(x < 0 for x in gains),
                    "count": len(gains),
                    "guard": row.get("guard_ok"),
                    "interval": row.get("interval"),
                }
            )
        if checks:
            results[key] = checks
    return results


def select(data, paths):
    for link in paths:
        if (
            data.design in link["design"]
            and data.observation in link["observation_options"]
        ):
            return {
                "observation": [data.observation],
                **{k: v for k, v in link.items() if k != "observation_options"},
            }
    raise ValueError("Choose a linked O and D from one of the allowed paths.")


def scope_probe(data, rows):
    origin = rows.get(data.observation, {})
    printed = origin.get("readings", [])
    if len(printed) <= 2:
        return rows
    if not data.lines or not all(0 <= i < len(printed) for i in data.lines):
        raise ValueError(
            f"Select one or two valid line positions between 0 and {len(printed) - 1} in {data.observation}."
        )
    subset = [printed[i] for i in sorted(set(data.lines))]
    return {**rows, data.observation: {**origin, "readings": subset, "limited": True}}


def material(packet, rows, refs):
    record = authoritative(packet, rows)
    keys = {key for ids in refs.values() for key in ids}
    record["nodes"] = {k: v for k, v in record["nodes"].items() if k in keys}
    record["citations"] = refs
    for key in refs["lesson"]:
        node = record["nodes"][key]
        if row := node.get("primary"):
            node["scope_note"] = (
                "Scored frozen candidate on the target. Receipt arithmetic only."
                if node.get("target")
                else "Only training data. No frozen test or target result for this arm."
            )
            row = dict(row)
            guard = _GUARD.get(row.get("metric"))
            if guard and guard in row.get("details", {}):
                row["protected_metric"] = guard
            if row.get("partitions") and row.get("fold_gains"):
                row["fold_count"] = len(row["fold_gains"])
            if row.get("baseline", 0) > 0 and row.get("unit") != "%" and "gain" in row:
                row["relative_gain_percent"] = 100 * row["gain"] / row["baseline"]
            row["auxiliary_changes"] = {
                k: {"baseline": v[0], "candidate": v[1], "change": v[1] - v[0]}
                for k, v in row.get("details", {}).items()
                if isinstance(v, list) and len(v) == 2
            }
            if row.get("interval"):
                lo, hi = row["interval"]
                row["interval_relation"] = (
                    "strictly positive"
                    if lo > 0
                    else "strictly negative"
                    if hi < 0
                    else "includes zero"
                )
            if row.get("fold_gains"):
                row.pop("stable", None)
                row["fold_signs"] = [int(x > 0) - int(x < 0) for x in row["fold_gains"]]
            node["primary"] = row
        if node["kind"] == "decision":
            # A workflow action such as close is not a positive mechanism verdict.
            node.pop("choice", None)
            node.pop("role", None)
            node.pop("audit", None)
            node.pop("controls", None)
    for key in refs["observation"]:
        node = record["nodes"][key]
        if "primary" in node:
            node["primary"] = {
                k: v
                for k, v in node["primary"].items()
                if k not in ("issues", "checks")
            }
            if any(
                c["code"] == "residual_regression" for c in rows[key].get("checks", [])
            ):
                node["primary"]["readings"] = [
                    re.sub(
                        r"^(\d+)\s+slope\s+\[\s*(\S+)\s+([^\s\]]+)\s*\]$",
                        r"Index \1: first coefficient \2, slope \3 (residual regression, not an interval).",
                        line,
                    )
                    for line in node["primary"]["readings"]
                ]

            if any(c["code"] == "aggregation" for c in rows[key].get("checks", [])):
                node["scope_note"] = (
                    "Preliminary output only. Its aggregation differs from the registered scorer. Do not use the official aggregation rule or compare these two numbers."
                )
    record["diagnostics"] = diagnostics(
        {k: v for k, v in rows.items() if k in refs["lesson"]}
    )
    for node in record["nodes"].values():
        if node["kind"] == "hypothesis":
            # Keep the actual conjecture but not embedded, unaudited probe claims.
            node.pop("falsifier", None)
            node.pop("parents", None)
            node.pop("observations", None)
            claim = node.get("claim", "")
            if claim:
                first = re.split(r"(?<=[.!?])\s+|[。；]|:\s+(?=[^:]*\d)", claim, 1)[0]
                node["claim"] = re.sub(r"\([^()]*\d[^()]*\)", "", first).strip()
        if node["kind"] == "design":
            node.pop("parents", None)
            node.pop("units", None)
            node.pop("fit", None)
            if node.get("primary"):
                node["row_mean_equations"] = row_means(node["primary"])
                node["window_inputs"] = list(_window_inputs(node["primary"]))
    return record


def row_means(primary):
    """Render only row reductions on columns already resolved against the layout."""
    equations = []
    for c in primary.get("checks", []):
        if c["code"] != "tail_slice":
            continue
        start, stop = c["start"], c["stop"]
        width = stop - start
        if width <= 0:
            continue
        pattern = rf"\b([XQ])\[:, -{width}:\]\.mean\((?:axis=|dim=)?1[,)]"
        for step in primary.get("steps", []):
            if match := re.search(pattern, step):
                array = match[1]
                equations.append(
                    rf"\bar{{{array}}}_i=\frac{{1}}{{{width}}}\sum_{{j={start}}}^{{{stop - 1}}}{array}_{{i,j}}"
                )
    return list(dict.fromkeys(equations))


def _window_inputs(source):
    """Resolve mixtures of row means through local variable assignments."""
    steps = "\n".join(source.get("steps", []))
    means = {}
    for name, array, width in re.findall(
        r"\b(\w+) ← (\w+)\[:, -(\d+):\]\.mean\((?:axis=|dim=)?1[,)]", steps
    ):
        means[name] = f"mean of last {width} columns of {array}"
    for name, c, left, d, right in re.findall(
        r"\b(\w+) ← ([0-9.]+)·(\w+) \+ ([0-9.]+)·(\w+)(?=\n|$)", steps
    ):
        if left in means and right in means:
            yield f"{name} = {c} times {means[left]} plus {d} times {means[right]}."


def inline(value):
    equation = value.strip("$").strip()
    equation = re.sub(
        r"\b([a-zA-Z])\[([a-zA-Z]),\s*([a-zA-Z])\]",
        r"\1_{\2,\3}",
        equation,
    )
    if len(equation) > 94 or re.search(
        r"[_a-z]{4,}_[a-z]+|\b(?:axis|keepdims|mode|size)\s*=|\[[a-zA-Z0-9 _()-]*[:,]|\swith\s|\+=|;|ₓ",
        equation,
    ):
        raise ValueError(
            "Choose a single symbolic step under 94 characters. For a slice mean use the supplied row_mean_equations verbatim if present. Otherwise choose a different step written as a short scalar formula. No square brackets, code or prose."
        )
    if "$" in equation or not equation:
        raise ValueError("Provide a single equation without delimiters.")
    return equation


def outcome_sources(record):
    """No conjecture, planned operator, pilot scores or alternate scoring rules."""
    citations = record["citations"]
    nodes = record["nodes"]
    operator = nodes[citations["design"][0]]
    sources = {
        "role": operator.get("role"),
        "executed_steps": operator.get("primary", {}).get("steps", []),
        "window_inputs": operator.get("window_inputs", []),
        "protocol": record["protocol"],
        "outcomes": {},
    }
    for key in citations["lesson"]:
        node = nodes[key]
        if node["kind"] == "decision":
            sources["outcomes"][key] = _pick(node, "evidence validity direction level")
            continue
        score = node.get("primary", {})
        result = _pick(
            score,
            "metric scope n unit baseline candidate gain gain_unit protected_metric guard_ok interval_relation",
        )
        for field in ("interval", "fold_signs"):
            if field in score:
                result[field] = score[field]
        result["scope_note"] = node.get("scope_note")
        if guard := score.get("protected_metric"):
            result[guard] = score.get("details", {}).get(guard)
        sources["outcomes"][key] = result
    return sources


def assemble(manuscript, translations, refs):
    equation = inline(manuscript.equation)
    languages = {"en": manuscript, "zh": translations.zh, "fr": translations.fr}
    story = {}
    for key in Paragraphs.model_fields:
        story[key] = {
            lang: getattr(block, key).replace("[eq]", "$" + equation + "$")
            for lang, block in languages.items()
        }
        if key in refs:
            story[key]["refs"] = refs[key]
    return story


def validate_text(text):
    if isinstance(text, Manuscript):
        inline(text.equation)
    if text.design.count("[eq]") != 1:
        raise ValueError("Use the literal placeholder [eq] exactly once in design.")
    if re.search(r"\d[.,]\d|\d\s*%", text.title):
        raise ValueError("Do not give decimals or percentages in the title.")


def check_status(story, packet):
    evidence = [
        packet["nodes"][ref]
        for ref in story["lesson"]["refs"]
        if packet["nodes"][ref]["kind"] == "evidence"
    ]
    text = " ".join(
        story[key][lang] for key in ("title", "lesson") for lang in ("zh", "en", "fr")
    )
    issues = {}
    for key in ("title", "lesson"):
        passage = " ".join(story[key][lang] for lang in ("zh", "en", "fr"))
        if re.search(
            r"held[- ]out (?:\w+ ){0,2}(?:classes|categories|labels|species|breeds)|留出(?:的)?[^，。]{0,5}(?:类别|品种)|classes (?:retenues|laissées de côté)",
            passage,
            re.IGNORECASE,
        ) and not re.search(
            r"(?:class.disjoint|held.out classes|disjoint classes|unseen classes|zero.shot classes)",
            str(packet["protocol"]),
            re.IGNORECASE,
        ):
            issues[key] = (
                "The recorded split does not establish held-out classes. Report only the measured sample split."
            )
    if any(v.get("validity") == "U" for v in evidence) and re.search(
        r"无效|已证实|已证明|\binvalid(?:e|ated)?\b|\bproven\b", text, re.IGNORECASE
    ):
        issues["lesson"] = (
            "U is unresolved. Avoid claiming either invalidity or confirmation."
        )
    if re.search(
        r"calibration (improved|gains)|improve[sd]? (?:both )?.*calibration|校准改善|改善.*校准",
        story["title"]["en"] + " " + story["title"]["zh"],
        re.IGNORECASE,
    ):
        measurements = [v.get("primary", {}).get("details", {}) for v in evidence]
        if not any("calibration" in m or "ece" in m for m in measurements):
            issues["title"] = (
                "Name the actual metrics. A lower loss need not show better calibration."
            )
    if packet["selection"]["target_scored"] and not re.search(
        r"\b(target|test|holdout|held[- ]out)\b", story["lesson"]["en"], re.IGNORECASE
    ):
        issues["lesson"] = (
            "Identify the actual test partition and compare its measurements against its own baseline."
        )
    if not packet["selection"]["target_scored"] and not re.search(
        r"\b(fit|training|cross[- ]fit|out.of.fold)\b",
        story["lesson"]["en"],
        re.IGNORECASE,
    ):
        issues["lesson"] = (
            "State explicitly that the measured result is on training data only."
        )
    if not packet["selection"]["target_scored"] and re.search(
        r"frozen (choice|selection|candidate)|冻结选择|冻结候选", text, re.IGNORECASE
    ):
        issues["lesson"] = (
            "There is no test of a frozen choice here. State only the training comparison."
        )
    if re.search(r"\b[ODEIHKJ]\d+\b", story["hypothesis"]["en"]):
        issues["hypothesis"] = (
            "Remove IDs and preliminary arguments. State only the recorded conjecture and prediction."
        )
    for node in evidence:
        if node.get("primary", {}).get("guard_ok") is False:
            headline = story["title"]["en"]
            if len(headline.split()) > 16:
                issues["title"] = (
                    "Summarize only the measured trade-off in a single short headline under 12 words. Contrast the two outcomes without any proposed cause or implementation detail."
                )
            if re.search(
                r"\b(?:cut|cuts|improve\w*|lower\w*|gain\w*|reduc\w*|rais\w*|better|boost\w*)\b",
                headline,
                re.IGNORECASE,
            ) and not re.search(
                r"\b(?:trade.off|but|while|cost|worse\w*|versus|yet|despite|worsen\w*|sacrif\w*|expense)\b",
                headline,
                re.IGNORECASE,
            ):
                issues["title"] = (
                    "The headline presents only the benefit although the protected outcome failed. Give a concise contrast between the two measured outcomes, explicitly using 'but'. Omit the implementation from this title."
                )
        bounds = node.get("primary", {}).get("interval")
        if bounds:
            lo, hi = bounds
            across = bool(
                re.search(
                    r"区间[^。；]{0,8}(?:未排除|横跨|跨过|包含|涵盖)(?:无增益|零|0)|(?:interval|CI) (?:includes|spans|straddles|crosses|contains) zero|intervalle (?:inclut|contient) (?:zéro|0)",
                    text,
                    re.IGNORECASE,
                )
            )
            away = bool(
                re.search(
                    r"区间[^。；]{0,5}(?:不含|不跨|未跨|排除了|完全为正|完全为负)|(?:interval|CI) (?:excludes zero|is strictly (?:positive|negative))|intervalle (?:exclut|ne contient pas) (?:zéro|0)",
                    text,
                    re.IGNORECASE,
                )
            )
            if (across and not lo <= 0 <= hi) or (away and lo <= 0 <= hi):
                issues["lesson"] = (
                    f"Wrong zero crossing in a translation. Interval is [{lo:g},{hi:g}]. State the result without a double negative."
                )
        gains = node.get("primary", {}).get("fold_gains", [])
        if (
            gains
            and min(gains) > 0
            and re.search(
                r"unstable (?:across|fold)|fold pattern was unstable|折.*不稳定|inconsistent (?:across|fold)",
                text,
                re.IGNORECASE,
            )
        ):
            issues["lesson"] = (
                "All fold signs are positive. A failed guard differs from mixed fold directions."
            )
    return issues


_DECIMAL = re.compile(r"(?<![A-Za-z0-9_.])[-+−]?\d+[.,]\d+(?:[eE][-+]?\d+)?\s*%?")
_MEASURE = re.compile(r"(?<![\w.])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?")


def _attributed(text, measurements, percents=None, *, counts=()):
    for match in _DECIMAL.finditer(text):
        if (
            re.fullmatch(r"\d{1,3},\d{3}", match[0].strip())
            and int(match[0].replace(",", "")) in counts
            and re.match(
                r"\s*(?:samples?|images?|examples?|cases?|instances?|个|例|张|份)",
                text[match.end() :],
                re.IGNORECASE,
            )
        ):
            continue
        token = match.group().strip().replace(",", ".").replace("−", "-")
        raw = token.rstrip("%").strip()
        value = float(raw)
        mantissa, _, exponent = raw.lower().partition("e")
        precision = len(mantissa.split(".")[-1])
        places = precision - int(exponent or 0)
        percent = token.endswith("%")
        pool = percents if percent and percents is not None else measurements
        scales = (1, 100) if percent and percents is None else (1,)
        if not any(
            math.isclose(
                value,
                number * scale,
                rel_tol=0,
                abs_tol=0.50001 * 10 ** min(20, -places),
            )
            for number in pool
            for scale in scales
        ):
            yield token


def _missing_summand(design, rows):
    """Flag a dropped additive operand only on matching named assignments.

    Restrict this to the simple, unambiguous case where the same operands
    occur on both sides of the comparison and all matching sites agree.
    """
    formula = re.search(
        r"\$\s*([a-zA-Z]\w*)\s*(?:=|\\leftarrow|←)([^$]+)\$", design["en"]
    )
    if not formula:
        return
    lhs, rhs = formula.groups()
    rhs = rhs.partition(",")[0]
    symbols = set(re.findall(r"[a-zA-Z]\w*", rhs))
    for ref in design["refs"]:
        terms = []
        for line in rows.get(ref, {}).get("steps", []):
            assignment = re.match(rf"^L\d+: {re.escape(lhs)} ← (.+)$", line)
            if not assignment:
                continue
            try:
                expr = ast.parse(assignment[1].replace("·", "*"), mode="eval").body
            except (SyntaxError, ValueError):
                return
            if not (
                isinstance(expr, ast.BinOp)
                and isinstance(expr.op, (ast.Add, ast.Sub))
                and isinstance(expr.right, ast.Name)
            ):
                return
            operands = {v.id for v in ast.walk(expr.left) if isinstance(v, ast.Name)}
            # A renamed offset (e.g. beta instead of intercept) is not an
            # omission. Only flag a reduction in the number of signed terms.
            signs = sum(isinstance(v, (ast.Add, ast.Sub)) for v in ast.walk(expr))
            if (
                operands
                and operands <= symbols
                and len(re.findall(r"[+−-]", rhs)) < signs
            ):
                terms.append(expr.right.id)
        if terms and len(set(terms)) == 1 and terms[0] not in symbols:
            return (
                f"The {lhs} assignment contains an additional signed term {terms[0]} missing from this equation. "
                "Check the exact expression and the definitions of its inputs. Include all operands, or state a different complete step."
            )


def verify_readings(story, rows):
    """O-node numbers must be recoverable from cited stdout, not from a plan or score."""
    problems = {}
    for key in ("observation", "hypothesis", "design", "lesson"):
        invalid = [
            ref for ref in story[key]["refs"] if rows.get(ref, {}).get("conflict")
        ]
        if invalid:
            problems[key] = (
                f"Unusable primary source: {invalid}. Remove that comparison."
            )
    if defect := _missing_summand(story["design"], rows):
        problems.setdefault("design", defect)
    equation = re.search(r"\$([^$]+)\$", story["design"]["en"])
    if equation:
        try:
            inline(equation[1])
        except ValueError:
            problems["design"] = (
                "Replace the program fragments with one symbolic LaTeX equation. No indexing code or Unicode subscripts."
            )
    if "design" in problems:
        for ref in story["design"]["refs"]:
            for definition in _window_inputs(rows.get(ref, {})):
                problems["design"] += (
                    " State both window lengths explicitly. " + definition
                )
    refs = story["observation"]["refs"]
    probes = [rows[r] for r in refs if r in rows and "readings" in rows[r]]
    if probes and "observation" not in problems:
        for probe in probes:
            if probe.get("limited") and re.search(
                r"\b(?:all|every|remaining|rest of|others|other settings)\b",
                story["observation"]["en"],
                re.IGNORECASE,
            ):
                problems["observation"] = (
                    "Only the supplied rows are in scope. No extrapolation to other rows."
                )
            for fact in probe.get("checks", []):
                if fact["code"] == "aggregation" and re.search(
                    r"\b(?:pool(?:ed|ing)?|post[- ]intervention)\b|汇总像素|合并像素|平滑后|干预后",
                    story["observation"]["en"] + story["observation"]["zh"],
                    re.IGNORECASE,
                ):
                    problems["observation"] = (
                        "Use only the preliminary sample reading. No formal aggregate or post-intervention score was generated in this probe."
                    )
                if fact["code"] == "unnormalized_log" and re.search(
                    r"cross[- ]?entropy|交叉熵|entropie croisée",
                    story["observation"]["zh"]
                    + story["observation"]["en"]
                    + story["observation"]["fr"],
                    re.IGNORECASE,
                ):
                    problems["observation"] = (
                        "Avoid any use of cross-entropy. The score is a raw logarithm."
                    )
        values = [
            float(token)
            for row in probes
            for text in row["readings"]
            for token in _MEASURE.findall(text)
        ]
        unmatched = {
            token
            for lang in ("zh", "en", "fr")
            for token in _attributed(story["observation"][lang], values)
        }
        if unmatched:
            problems["observation"] = (
                f"Numbers absent from the cited probe readings: {sorted(unmatched)}. Use observed values or omit."
            )
    scores = [
        rows[k] for k in story["lesson"]["refs"] if k in rows and "baseline" in rows[k]
    ]
    if scores:
        numbers, percentages = [], []
        for row in scores:
            values = [row[k] for k in ("baseline", "candidate", "gain") if k in row]
            if row.get("unit") == "%":
                percentages.extend(values[:2])
            elif row["baseline"] > 0 and "gain" in row:
                percentages.append(100 * row["gain"] / row["baseline"])
            numbers.extend(values)
            numbers.extend(row.get("interval") or [])
            for name, pair in row.get("details", {}).items():
                if isinstance(pair, list):
                    numbers.extend(pair)
                    if len(pair) == 2:
                        numbers.extend([pair[1] - pair[0], pair[0] - pair[1]])
                    if (
                        name
                        in {
                            "accuracy",
                            "balanced_accuracy",
                            "foreground_iou",
                            "precision_at_1",
                        }
                        and row.get("unit") == "%"
                    ):
                        percentages.extend(pair)
            for k, v in (
                row.get("segmentation", {})
                .get("largest_baseline_foreground_excess", {})
                .items()
            ):
                if k.endswith("_fraction"):
                    numbers.append(v)
                    percentages.append(v * 100)
        absent = {
            token
            for lang in ("en", "fr", "zh")
            for token in _attributed(
                story["lesson"][lang],
                numbers,
                percentages,
                counts=[r.get("n") for r in scores],
            )
        }
        if absent:
            problems["lesson"] = (
                f"Not traceable to this measured pair in that unit: {sorted(absent)}. State the direction qualitatively."
            )
    return problems


def actionable(errors, story, packet):
    """A model preference without a real quotation and an identifiable source is not a veto."""
    messages = {}
    for error in errors:
        block = story[error.section]
        if set(error.refs) <= packet["nodes"].keys() and any(
            error.quote in block[lang] for lang in ("zh", "en", "fr")
        ):
            messages.setdefault(error.section, []).append(
                {
                    "quote": error.quote,
                    "refs": error.refs,
                    "correction": error.correction,
                }
            )
    return messages
