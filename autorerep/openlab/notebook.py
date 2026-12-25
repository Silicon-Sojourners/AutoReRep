"""A model-directed research notebook inside the existing search node. No evaluation data."""

from __future__ import annotations

import ast
import json
import re
from typing import Literal
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, create_model

from ..advisor import ModelUnavailable, compact
from ..local import read_json, save_json, timestamp
from . import inquiry as iq, project, sandbox, takeover
from .scientist import (
    BASE,
    NativeDesign,
    _calibration_rows,
    _links,
    _unit,
    _retrieval_order,
    counterexample_issue,
    history,
    log,
    requested_metric,
    visible_card,
)


class Hypothesis(BaseModel):
    claim: str
    alternative: str
    site: str
    prediction: str
    falsifier: str
    evidence: list[int] = Field(min_length=2)
    parents: list[str] = Field(
        default_factory=list, description="IDs of earlier E records this hypothesis actually uses. Several parents are allowed."
    )


class Agenda(BaseModel):
    hypotheses: list[Hypothesis] = Field(min_length=1, max_length=5)
    queries: list[str] = Field(min_length=1, max_length=5)


class Inspection(BaseModel):
    question: str
    site: str
    code: str


def first_look(agent, run, root, get_fit, base, layers):
    """Measure the signal the model has to learn before speculating about its architecture."""
    prompt = """Design one discriminating measurement of the observed data and model together. Ground your question in the declared axes, supervision and what was actually measured. Compare at least two plausible explanations, predict a difference they would imply and choose the statistic yourself. Report the testable question in English, an actual site and executable Python. Do not assume an explanation in advance.
Implement def observe(model,x,y,h,z,g): on the fit prefix. x is flattened to [rows,features], y is a vector of long class indices or a matrix for continuous targets, z is the raw prediction matrix, h is the selected layer output and g is the loss gradient with respect to h, possibly zero. Distinguish a signal that explains predictions from variation due to nuisance factors. In recovery tasks examine whether prediction errors track observed differences between input and target.
Use torch and math on x.device with double precision. Use reshape for noncontiguous tensors. No NumPy or files. Return a dictionary of up to 20 finite scalar statistics under descriptive English identifiers. Omit individual records, arrays and text."""
    if base.get("mechanism_screen"):
        prompt += """
mechanism_screen is an exploratory scan on the same fit prefix. Read meaning before interpreting ranks. Challenge the closest competing explanations with a separating measurement. You may propose mechanisms outside the scan, compare transformations that preserve different statistics or check whether a discovered partition matches the declared domain. Counterfactuals using y are fit-only observations, never deployable inference procedures. Explore missing signals instead of assuming their values."""
    logbook = []

    def check(p):
        if p.site not in layers:
            return "Choose a real observation site from " + str(list(layers))
        return takeover.mechanism_issue(p.code, observe=True)

    for _ in range(2):
        try:
            p = ask(
                agent,
                run,
                "inspect_signal",
                prompt
                + "\nImplement just the most informative observation. Prefer a short executable function, about 18 lines, with at most eight aggregate scalars. Choose an actual layer name. In recovery tasks x,y,z are flattened matrices [rows,features]. Consider means, covariances or residual decomposition, and omit per-row data.",
                dict(base, attempts=logbook, site_names=list(layers)),
                Inspection,
                check,
            )
        except ModelUnavailable as exc:
            if not str(exc).startswith("模型未返回可执行"):
                raise
            logbook.append(
                dict(
                    tool="observe",
                    phase="initial",
                    hypothesis="",
                    question="初始观测",
                    result={},
                    error=str(exc),
                )
            )
            break
        item = dict(
            p.model_dump(),
            tool="observe",
            phase="initial",
            hypothesis="",
            result={},
            time=timestamp(),
        )
        logbook.append(item)
        try:
            item["result"] = takeover.observe_fit(root, run, get_fit(), p.site, p.code)
            break
        except (ValueError, KeyError, sandbox.SandboxError) as e:
            item["error"] = takeover.safe_error(e)
    return logbook


class Move(BaseModel):
    signal_test: str = Field(
        default="custom",
        description="For a custom mechanism on aligned equal-dimensional recovery pairs, preregister an applicable measurement key or use custom for your own. Explain why it is required by the proposed mechanism.",
    )
    tool: Literal[
        "math",
        "observe",
        "patch",
        "retrieve",
        "probe",
        "dynamics",
        "select",
        "custom",
        "diagnosis",
    ]
    hypothesis: int = Field(ge=1, description="One-based index of the active hypothesis.")
    question: str = Field(description="In one or two English sentences describe what this action resolves or why the experiment is ready for registration.")
    site: str = ""
    sites: list[str] = Field(default_factory=list)
    code: str = Field(
        default="",
        description="Complete Python function for math, observe or custom dynamics. Otherwise leave empty.",
    )
    queries: list[str] = Field(default_factory=list)
    sources: list[int] = Field(
        default_factory=list, description="Integer indices from the method table, primary source first."
    )
    candidate_arm: str = "candidate"
    formal_control: str = "control"
    steps: int = Field(default=4, ge=1)
    mode: Literal["activation", "objective", "gradient"] = "activation"
    warmup: int = Field(default=0, ge=0)


class Experiment(BaseModel):
    site: str
    roles: list[str]
    synthesis: str
    control: str
    prediction: str
    expected: Literal["candidate", "control", "a_only", "b_only", "baseline"]
    equations: iq.SingleSketch


class Combination(Experiment):
    equations: iq.Sketch
    roles: list[str] = Field(
        min_length=2,
        max_length=2,
        description="Exactly one sentence for each of the two sources in selection order.",
    )


def math_workspace(run, code):
    """Symbolic work on synthetic inputs, no project, credentials, data or GPU."""
    tree = ast.parse(code)
    if not any(
        isinstance(n, ast.FunctionDef) and n.name == "calculate" for n in tree.body
    ):
        raise ValueError("Define calculate() and return a JSON-serializable dictionary.")
    body = (
        """import sympy as sp, math, numpy as np, scipy, json
"""
        + code
        + """
def experiment(data,seed):
    result=calculate()
    if not isinstance(result,dict): raise ValueError("calculate must return a dict")
    msg=json.dumps(result,default=str,ensure_ascii=False,allow_nan=False).encode()
    if len(msg)>6000: raise ValueError("summarize within 6000 bytes")
    return dict(answer=np.frombuffer(msg,dtype=np.uint8))
"""
    )
    opts = dict(project.runtime_options(run["resources"]), gpu=False, torch=True)
    answer = sandbox.execute(
        body, {}, run["seed"], resources=opts, timeout=min(45, opts["timeout"])
    )
    result = json.loads(answer["answer"].tobytes().decode())
    if not isinstance(result, dict):
        raise ValueError("The calculation must return a JSON object.")
    return result


def remember(root, run, trial):
    if trial.get("from") or not trial["id"].startswith("E") or not trial.get("audit"):
        return
    p, a = trial["plan"], trial["audit"]
    scope = (
        f"{run['card']['task']} · {run['lab']['takeover']['optimizer']} · {p['site']}"
    )
    lesson = dict(
        source=run["id"],
        trial=trial["id"],
        scope=scope,
        lesson=f"{p['title']}。{a['summary'][:290]} 研究员解释（待复核）{trial['analysis'][:260]}",
        task=run["card"]["task"],
        method=p["method_id"],
        status=a["validity"],
        level=a.get("level"),
        direction=a.get("direction"),
        time=timestamp(),
        cohort=run.get("cohort", ""),
        model=run["lab"]["takeover"].get("model", ""),
    )
    trial["lesson"] = lesson
    if not run.get("memory_off"):
        save_json(
            root.parent.parent / "lessons" / f"{run['id']}-{trial['id']}.json", lesson
        )


def recall(root, run):
    if run.get("memory_off"):
        return []
    earlier = []
    for path in (root.parent.parent / "lessons").glob("*.json"):
        item = read_json(path)
        if (
            item["task"] != run["card"]["task"]
            or item["source"] == run["id"]
            or not item["trial"].startswith("E")
            or (run.get("cohort") and run["cohort"] == item.get("cohort"))
        ):
            continue
        earlier.append(item)
    model = run["lab"]["takeover"].get("model", "")
    return sorted(
        earlier, key=lambda x: (x["model"] == model, x["time"]), reverse=True
    )[:3]


def references(kb, queries, units, methods, options, anchor=None):
    new = []
    for uid in dict.fromkeys(
        ([anchor] if anchor else []) + _retrieval_order(kb, queries)
    ):
        if uid in units:
            continue
        u = _unit(kb, uid)
        if not u or not u["methods"]:
            continue
        units[uid] = u
        for m in u["methods"]:
            mid = m["id"]
            if mid not in methods:
                card = kb.detail(mid)
                methods[mid] = dict(
                    id=mid, title=card["title"], definition=card["content"][:2400]
                )
            options.append([uid, mid])
            new.append([len(options) - 1, uid, u["title"], m["title"]])
    return new


def readings(s, indices):
    ret = []
    for i in indices:
        uid, mid = s["options"][i]
        u, m = s["units"][uid], s["methods"][mid]
        edge = next(x for x in u["methods"] if x["id"] == mid)
        ret.append(
            dict(
                unit_id=uid,
                method_id=mid,
                unit_title=u["title"],
                method_title=m["title"],
                principle=m["definition"][:1050],
                relation=edge["evidence"],
                excerpts=u["excerpts"][:6],
            )
        )
    return ret


def ask(agent, run, stage, prompt, data, schema, validate=None):
    run["interactions"].append(dict(role=stage, round=run["round"], tools=[], calls=[]))
    dialog = [
        SystemMessage(content=BASE + "\n" + prompt),
        HumanMessage(content=compact(data)),
    ]
    return agent.respond(run, dialog, schema, validate)


GUIDE = """You direct an exploratory research session. Choose one Move using the current question, observed signals, data semantics, training dynamics and evidence graph. Write explanations in English. Use the one-based hypothesis number. Describe the difference that would distinguish competing explanations, then choose an informative action or proceed to a formal test. You can revise the current route, revisit an earlier result or design a new measurement. Fit observations do not establish generalization.
math runs def calculate(): without project data on CPU. Use sp (SymPy), np, math and scipy for derivations, counterexamples, optimizer steps or numerical checks. Return a short dictionary. observe accepts a real site and def observe(model,x,y,h,z,g): on the trained model in eval mode over the original fit prefix. x is flattened, y is the target, h the selected layer output, z the raw prediction and g the loss gradient with respect to h. Inputs are batched doubles except long classification y. Use torch, math and predict(model,x). Return up to 24 named finite scalar aggregates. patch can compare representations across one or more named sites. retrieve requests new KB searches via queries.
probe uses one or two real sources, indexed by the zero-based first column of the options table. Specify site and a question about a mechanism and a strong comparison. Read the cards before deriving equations. Combine sources only when each has a distinguishable role. dynamics compares short training trajectories from common initial conditions. Name the effect you expect before seeing outcomes.
select promotes two distinct measured arms of the latest successful probe to the original training process. Fill candidate_arm and formal_control with candidate, control, or, for a combination, a_only or b_only. Choose a competitive control that isolates the mechanism. Explain any expected difference between the pilot and retraining. custom specifies sources and registers a new independently reproducible algorithm, including calibration, regularization, gradient changes or training-only methods. The independent implementer cannot see pilot values. Use diagnosis for an investigative outcome and state the unresolved question.
Choose actions for information gain. Avoid identical tool retries, parameter sweeps without a hypothesis, redundant review or delaying an informative test. If the main uncertainty concerns learning dynamics, a short matched training branch may help."""
GUIDE += """
For an intervention goal, propose a falsifiable change when the evidence gives a plausible route. You do not need to prove the candidate will win before testing it. A meaningful negative outcome is useful. Conclude with diagnosis if the requested output is diagnosis or there is no substantive intervention to test.
Read signal_measurements and the original data axes. Identify information that the model may be failing to exploit, check a competing explanation and choose a site accordingly. For methods using fitted statistics, custom with calibration=fit and fit_inputs(self,x,y) estimates fixed quantities only from training data. Inference may use only the current example and learned state. Do not infer a need for simple scaling from underfitting alone. Separate exploratory evidence from formal paired comparisons.
In observe, create tensors with device=x.device and dtype=x.dtype on CPU or CUDA. Dictionary keys must be valid identifiers. Do not use NumPy, .cpu() or .numpy(). In custom dynamics the unmodified baseline is available, so each proposed arm must make a real change. After a failure inspect the axes and simplify the expression without changing the test."""

DRAFT = """Design a fixed-weight fit-only probe from the mathematical principles in the selected research units and the observed bottleneck. Specify each source's contribution in roles, one English sentence per source. Predict which arm will win, including the possibility that baseline wins. Use a competitive control with comparable scale and information that changes one mechanism. Avoid equivalent transformations, common shifts of all logits or deliberately weakened controls.
equations.terms is a list of Python assignments in dependency order. candidate and control are complete output expressions. For combinations include a_only and b_only. h is one layer output for one example and x is the original flattened input. There is no batch axis. Preserve the shape of h. Use torch, F and math for deterministic, numerically stable, differentiable operations. No target access, other examples, undefined values, hard sorting, randomness, in-place changes or torch.exp on Python scalars."""


def snapshot(s):
    items = []
    for item in s["workspace"]:
        if item["tool"] == "retrieve":
            continue
        out = item["result"]
        if item["tool"] == "dynamics" and out:
            out = dict(
                out,
                arms={
                    name: {k: v for k, v in arm.items() if k != "trajectory"}
                    for name, arm in out["arms"].items()
                },
            )
        items.append(dict(item, result=out))
    return items


def requested_constraints(question, layers, options):
    """Optional exact references. Ordinary free-form goals don't prescribe an operator."""
    fields = dict(
        re.findall(
            r"(?<![\w.])(site|mode|condition_on_input|signal_test)\s*=\s*([A-Za-z0-9_.]+)",
            question,
        )
    )
    if fields.get("site") not in layers:
        fields.pop("site", None)
    if fields.get("mode") not in ("activation", "objective", "gradient"):
        fields.pop("mode", None)
    if fields.get("signal_test") not in options:
        fields.pop("signal_test", None)
    if fields.get("condition_on_input") in ("true", "false"):
        fields["condition_on_input"] = fields["condition_on_input"] == "true"
    else:
        fields.pop("condition_on_input", None)
    match = re.search(r"(?<!\w)paired_blend\s*=\s*(0\.\d+)(?![\d.eE])", question)
    if (
        match
        and 0 < float(match[1]) < 1
        and fields.get("condition_on_input")
        and fields.get("mode") == "activation"
        and "signal_test" in fields
    ):
        fields["paired_blend"] = float(match[1])
    return fields


def investigate(agent, run, root, get_fit, checkpoint, stop):
    lab = run["lab"]
    bridge = lab["takeover"]
    layers = {x["name"]: x["shape"] for x in bridge["layers"]}
    facts = iq.facts(bridge["fit_signals"])
    path = root / "private" / f"E{run['round']}.notebook.json"
    s = (
        read_json(path)
        if path.exists()
        else dict(
            units={},
            methods={},
            options=[],
            workspace=[],
            probes=[],
            memories=recall(root, run),
        )
    )
    metric = lab.get("metric") or requested_metric(run["question"], run["card"])
    margin = lab.get("margin")
    anchor = run.get("unit_id") if run["round"] == 1 else None
    base = dict(
        question=run["question"],
        task=visible_card(run),
        previous=history(run)[-3:],
        observations=dict(enumerate(facts)),
        memories=s["memories"],
        goal=run["goal"],
        metric=metric or run["card"]["metrics"],
        margin=margin,
        next_question=lab.get("next_question"),
    )
    screen = bridge["fit_signals"].get("discovery", {})
    if screen.get("meaning"):
        base["mechanism_screen"] = {k: v for k, v in screen.items() if k != "facts"}

    def save():
        save_json(path, s)
        checkpoint()

    def record(move, result, error="", code=None):
        item = dict(
            tool=move.tool,
            question=move.question,
            hypothesis=f"H{move.hypothesis}",
            site=move.site,
            sites=move.sites,
            code=code or move.code,
            result=result,
            time=timestamp(),
        )
        if error:
            item["error"] = error
        s["workspace"].append(item)
        log(run, move.tool, move.question + (" · " + error if error else ""))

    def retrieve(queries):
        edges = references(
            agent.kb, queries, s["units"], s["methods"], s["options"], anchor
        )
        if not s["options"]:
            raise ModelUnavailable("当前库未检出可追溯方法，请检查知识库或重试。")
        return dict(queries=queries, hits=edges)

    if run["card"]["task"] == "restoration" and not bridge.get("reconstruct_input"):
        if "profile" not in s:
            s["profile"] = signal_profile(bridge, get_fit)
        base["paired_geometry"] = s["profile"]
        base["measurement_options"] = {
            key: analytic_witness(key, run["card"]["n_features"])["prerequisite"]
            for key in (
                "informative_detail",
                "positive_alignment",
                "excess_common_noise",
                "adjacent_coherence",
            )
            if run["card"]["n_features"] >= 2
        }
    declared = base["requested"] = requested_constraints(
        run["question"], layers, base.get("measurement_options", {})
    )
    if "hypotheses" not in s:
        if (
            run["round"] == 1
            and "first_look" not in s
            and "signal_test" not in declared
        ):
            s["first_look"] = first_look(agent, run, root, get_fit, base, layers)
            s["workspace"].extend(s["first_look"])
            log(run, "inspect_signal", s["first_look"][-1]["question"])
            save()
        base["signal_measurements"] = [
            item["result"] for item in s.get("first_look", []) if item.get("result")
        ]
        if not base["signal_measurements"] and "signal_test" not in declared:
            base["missing"] = (
                "There is no successful custom observation yet. Do not cite failed code as a measurement. Use only available observations, mechanism_screen and paired_geometry. Mark other quantities as unmeasured."
            )

        def grounded(agenda):
            for h in agenda.hypotheses:
                if len(set(h.evidence)) < 2 or not set(h.evidence) <= set(
                    range(len(facts))
                ):
                    return (
                        "Each hypothesis must cite at least two distinct zero-based integer indices from observations."
                    )
                if not set(h.parents) <= {x["id"] for x in lab["trials"]}:
                    return "Use only E identifiers actually referenced from earlier rounds in parents. Leave it empty in the first round."
                if h.site not in layers:
                    return "Select site from project.layers by name."

        agenda = ask(
            agent,
            run,
            "diagnose",
            iq.DIAGNOSE
            + (
                "\nCompare the leading mechanisms in mechanism_screen and test how the custom observations challenge or refine their predictions. Cite observation indices. The second half of fit rows remains exploratory. State when explanations are indistinguishable or weak. Separate measurements requiring y from quantities available from x or h at inference."
                if "mechanism_screen" in base
                else ""
            )
            + "\nPropose one to three concise, distinguishable hypotheses. Ground the leading one in available signal_measurements, name the relevant axis and direction, report a discriminating value where available and state residual uncertainty. Avoid generic underfitting as a causal account. Alternatives may involve different layers and interventions. evidence uses observation indices only. Check the signs of differences before describing ordering. Search for the mechanism using mathematical terms. One sentence per field.",
            base,
            Agenda,
            grounded,
        )
        s["hypotheses"] = [
            dict(h.model_dump(), id=f"H{i}", status="open")
            for i, h in enumerate(agenda.hypotheses, 1)
        ]
        record(
            Move(tool="retrieve", hypothesis=1, question="按竞争假设检索研究单元"),
            retrieve(agenda.queries),
        )
        save()

    def context():
        return dict(
            base,
            hypotheses=s["hypotheses"],
            results=snapshot(s),
            options=[
                [i, s["units"][u]["title"], s["methods"][m]["title"]]
                for i, (u, m) in enumerate(s["options"])
            ],
            last_probe=s["probes"][-1] if s["probes"] else None,
            pinned_unit=anchor,
        )

    def allowed(m):
        if m.tool in ("select", "custom") and "signal_test" in declared:
            if m.tool != "custom":
                return (
                    "The user specified a prerequisite. Register it through custom and retain the fit probe as supporting information."
                )
            m.signal_test = declared["signal_test"]
            m.site = declared.get("site", m.site)
        if m.signal_test != "custom" and (
            m.tool != "custom"
            or m.signal_test not in base.get("measurement_options", {})
        ):
            return "Preselect a key from measurement_options only in a custom decision on aligned, same-shape recovery data."
        if m.hypothesis > len(s["hypotheses"]):
            return "Use the integer following H in an existing hypothesis identifier."
        if (
            m.tool in ("observe", "probe", "dynamics")
            and m.site
            and m.site not in layers
        ):
            return "Choose a real site from layers.name."
        if m.tool == "patch" and any(name not in layers for name in m.sites or [m.site or s["hypotheses"][m.hypothesis - 1]["site"]]):
            return "Use actual module names for sites."
        if m.tool in ("probe", "custom"):
            if not (1 <= len(m.sources) <= 2) or not set(m.sources) <= set(
                range(len(s["options"]))
            ):
                return f"sources must be integer indices from the first options column, 0 to {len(s['options']) - 1}. One primary source suffices."
            pairs = [s["options"][i] for i in m.sources]
            if len(pairs) == 2 and (
                pairs[0][0] == pairs[1][0] or pairs[0][1] == pairs[1][1]
            ):
                return f"These choices share a unit or method. Use sources=[{m.sources[0]}] or choose distinct units and methods."
            if anchor and pairs[0][0] != anchor:
                return "Use the explicitly requested unit as primary source."
        if m.tool == "select" or (m.tool == "dynamics" and not m.code):
            if not s["probes"] or not s["probes"][-1]["measurements"]:
                return "No successful preflight is available. Specify custom code, a probe or a custom design."
            arms = s["probes"][-1]["measurements"]["arms"]
            if m.candidate_arm == m.formal_control or not {
                m.candidate_arm,
                m.formal_control,
            } <= set(arms):
                return "Select two distinct measured arms."
            if m.hypothesis != s["probes"][-1]["hypothesis"]:
                return "For a measured design, use its corresponding hypothesis."
            if anchor and m.candidate_arm == "b_only":
                return "The user already specified the primary unit."
        if m.tool in ("math", "observe", "patch") and not m.code:
            return "Supply a complete function in code."
        if m.tool == "retrieve" and not m.queries:
            return "Provide new search terms."
        if m.tool in ("math", "observe", "patch") and any(
            x.get("code") == m.code and x["site"] == m.site and x.get("sites", []) == m.sites for x in s["workspace"]
        ):
            return "An identical action has already run. Use its result to revise your next action."

    while "decision" not in s:
        if stop():
            return None
        if "move" not in s:
            m = ask(
                agent,
                run,
                "inquire",
                GUIDE
                + "\n"
                + takeover.DYNAMICS + "\n" + takeover.PATCH_CONTRACT
                + "\n"
                + DESIGN_HINT
                + (
                    "\nRespect the explicit mathematical constraints in this question. Paired fit statistics in paired_geometry and measurements from the original model are available. When sufficient, select relevant research evidence and register a concise, falsifiable custom design with a competitive control. Probe further when information is missing."
                    if declared
                    else ""
                ),
                context(),
                Move,
                allowed,
            )
            s["move"] = m.model_dump()
            save()
        m = Move.model_validate(s["move"])
        h = s["hypotheses"][m.hypothesis - 1]
        m.site = m.site or h["site"]
        h["status"] = "investigating"
        if m.tool in ("select", "diagnosis", "custom"):
            s["decision"] = s.pop("move")
            save()
            break
        if m.tool == "probe":
            if "pending" not in s:
                cards = readings(s, m.sources)

                def valid(p, cards=cards, m=m):
                    if p.site != m.site:
                        return "Use the selected site."
                    if len(p.roles) != len(cards):
                        return (
                            f"roles must contain {len(cards)} entries, one contribution per source."
                        )
                    if p.expected not in (*iq.arms_for(p.equations), "baseline"):
                        return "Predict an existing arm."
                    if issue := iq.sketch_issue(p.equations):
                        return issue
                    if issue := iq.preflight(
                        run,
                        iq.compile_sketch(p.equations),
                        layers[p.site],
                        iq.arms_for(p.equations),
                    ):
                        return f"The CPU calculation failed before fitting. Single-row h shape: {layers[p.site]}. {issue}"
                    if any(
                        r["site"] == p.site
                        and r["equations"] == p.equations.model_dump()
                        for r in s["probes"]
                    ):
                        return "This expression was already measured. Address the limitation revealed by the earlier test."

                pairing = (
                    "For two sources, define four distinguishable arms with distinct expressions: each source alone, their combination and a competitive alternative. You may revisit a single-source design if the mechanisms cannot be separated."
                    if len(cards) == 2
                    else "For one source, define candidate and control only."
                )
                try:
                    draft = ask(
                        agent,
                        run,
                        "forecast",
                        DRAFT + pairing,
                        dict(
                            base,
                            choice=m.model_dump(),
                            hypothesis=h,
                            shape=layers[m.site],
                            sources=cards,
                            prior_results=snapshot(s),
                        ),
                        Experiment if len(cards) == 1 else Combination,
                        valid,
                    )
                except ModelUnavailable as exc:
                    if not str(exc).startswith("模型未返回可执行"):
                        raise
                    record(m, {}, str(exc))
                    del s["move"]
                    save()
                    continue
                contributions = [
                    dict(
                        {k: v for k, v in c.items() if k.endswith(("_title", "_id"))},
                        role=role,
                    )
                    for c, role in zip(cards, draft.roles)
                ]
                s["pending"] = dict(
                    **draft.model_dump(exclude={"roles"}),
                    contributions=contributions,
                    workspace_version=1,
                    hypothesis=m.hypothesis,
                    predicted_at=timestamp(),
                    action="revise",
                    formal_control="redesign",
                    diagnosis=h["claim"],
                    alternative=h["alternative"],
                    falsifier=h["falsifier"],
                    evidence=[facts[i] for i in h["evidence"]],
                    revision=m.question,
                    probe_code=iq.compile_sketch(draft.equations),
                )
                save()
            p = s["pending"]
            try:
                out = takeover.probe_mechanism(
                    root,
                    run,
                    get_fit(),
                    p["site"],
                    p["probe_code"],
                    arms=iq.arms_for(iq.equation_set(p["equations"])),
                )
            except (ValueError, KeyError, sandbox.SandboxError) as e:
                p["error"] = takeover.safe_error(e)
                out = {}
            p.update(
                measured_at=timestamp(),
                measurements=out,
                verdict=iq.verdict(out, p["expected"]),
            )
            s["probes"].append(s.pop("pending"))
            record(m, out, p.get("error", ""), p["probe_code"])
        else:
            try:
                if m.tool == "retrieve":
                    result = retrieve(m.queries)
                elif m.tool == "math":
                    result = math_workspace(run, m.code)
                elif m.tool == "patch":
                    result = takeover.probe_patch(root, run, get_fit(), m.sites or [m.site], m.code)
                elif m.tool == "observe":
                    result = takeover.observe_fit(root, run, get_fit(), m.site, m.code)
                else:
                    if not m.code:
                        p = s["probes"][-1]
                        m.site, m.code, m.mode = (
                            p["site"],
                            p["probe_code"],
                            "activation",
                        )
                    result = takeover.probe_dynamics(
                        root,
                        run,
                        get_fit(),
                        m.site,
                        m.code,
                        steps=m.steps,
                        arms=(m.candidate_arm, m.formal_control),
                        mode=m.mode,
                        warmup=m.warmup,
                    )
                    s["dynamics"] = result
                record(m, result)
            except (SyntaxError, ValueError, KeyError, sandbox.SandboxError) as e:
                record(m, {}, takeover.safe_error(e))
        del s["move"]
        save()
    return formalize(agent, run, s, base, facts, layers, metric, margin, save)


def formalize(agent, run, s, base, facts, layers, metric, margin, save):
    m = Move.model_validate(s["decision"])
    h = s["hypotheses"][m.hypothesis - 1]
    transfer = m.tool == "select"
    observation = m.tool == "diagnosis"
    if transfer:
        q = dict(
            s["probes"][-1],
            candidate_arm=m.candidate_arm,
            formal_control=m.formal_control,
            action="retain",
            history=s["probes"][:-1],
        )
        actual = iq.transfer(q)
        if not actual:
            raise ValueError("The selected formula differs from the measured implementation.")
    else:
        q = dict(
            diagnosis=h["claim"],
            alternative=h["alternative"],
            falsifier=h["falsifier"],
            evidence=[facts[i] for i in h["evidence"]],
            history=s["probes"],
            site=m.site or h["site"],
            prediction=h["prediction"],
            verdict="unavailable",
            no_probe=True,
            measurements={},
            formal_control="redesign",
            action="abandon" if observation else "revise",
            contributions=[],
            synthesis=m.question,
            control="",
            expected="candidate",
        )
    q.update(
        workspace_version=1,
        observations=facts,
        workspace=s["workspace"],
        memories=s["memories"],
        hypotheses=s["hypotheses"],
        active_hypothesis=h["id"],
        revision=m.question,
    )
    if "dynamics" in s:
        q["dynamics"] = s["dynamics"]
    if s.get("profile"):
        q["signal_profile"] = s["profile"]

    def compatible(p):
        if p.metric not in run["card"]["metrics"] or (metric and p.metric != metric):
            return "Keep the specified primary metric."
        if margin is not None and p.margin != margin:
            return "Preserve the minimum advantage margin from the first round."

    if observation:
        return dict(
            title="诊断观察",
            metric=metric or run["card"]["metrics"][0],
            margin=margin or 0,
            unit_id="",
            method_id="",
            unit_title="",
            method_title="",
            claim=h["claim"],
            mode="observation",
            site=q["site"],
            adaptation=m.question,
            control="",
            observation_only=True,
            inquiry=q,
        ), dict(units=s["units"], methods=s["methods"])
    if transfer:
        payload = iq.transfer_context(run, q, actual, metric, margin)
        record = s.setdefault("witness_attempts", [])

        def test(note):
            if issue := compatible(note):
                return issue
            if record:
                original = record[0]["note"]
                if any(
                    original[k] != getattr(note, k)
                    for k in ("threshold", "operator", "probe", "margin", "metric")
                ) and record[0]["check"].get("synthetic_values"):
                    return "Keep the prerequisite, formula and threshold fixed. Correct the positive and negative examples using computed values. Report failure if no valid construction exists."
            witness = iq.witnesses(run, layers[q["site"]], note)
            record.append(dict(note=note.model_dump(), check=witness))
            save()
            if witness.get("issue"):
                return (
                    "The counterexample check failed. Repair the construction and calculation only. synthetic_values records repeated examples and exact computed scalars."
                    + compact(witness)
                )

        prompt = iq.TRANSFER
        if record:
            payload["previous_witness"] = record[-1]
        if record and not record[-1]["check"].get("issue"):
            note = iq.Transfer.model_validate(record[-1]["note"])
        else:
            try:
                note = ask(agent, run, "formalize", prompt, payload, iq.Transfer, test)
            except ModelUnavailable:
                if not record or not record[-1]["check"].get("issue"):
                    raise
                # Persist the unresolved proposal; never turn an invalid witness into a pass.
                note = iq.Transfer.model_validate(record[-1]["note"])
        plan = NativeDesign(**iq.narrative(note, actual)).model_dump()
        plan.update(
            from_probe=q["formal_control"],
            candidate_arm=q["candidate_arm"],
            synthetic_check=record[-1]["check"],
        )
        q["witness_attempts"] = record
        if plan["synthetic_check"].get("issue"):
            q.update(
                action="abandon",
                revision="未找到可验证的正反例。" + plan["synthetic_check"]["issue"],
            )
    else:
        cards = readings(s, m.sources)
        fixed = analytic_witness(m.signal_test, run["card"]["n_features"])
        if fixed:
            base["selected_measurement"] = {
                k: v for k, v in fixed.items() if k != "code"
            }

        weight = base.get("requested", {}).get("paired_blend")

        def validate(p):
            for field, required in base.get("requested", {}).items():
                if (
                    field not in ("signal_test", "paired_blend")
                    and getattr(p, field) != required
                ):
                    return f"Keep the user-specified {field}={required}."
            if weight and p.calibration != "none":
                return "For this fixed-weight, per-example correction set calibration=none."
            if p.site not in layers:
                return "Select an existing site."
            if (p.unit_id, p.method_id) != (cards[0]["unit_id"], cards[0]["method_id"]):
                return f"Use the selected unit_id={cards[0]['unit_id']} and method_id={cards[0]['method_id']}, not the previous identifiers."
            if p.mode != "activation" and p.condition_on_input:
                return "Only activation permits condition_on_input."
            return compatible(p) or (counterexample_issue(p) if not fixed else "")

        contract = create_model(
            "RegisteredIntervention",
            __base__=NativeDesign,
            unit_id=(Literal[cards[0]["unit_id"]], ...),
            method_id=(Literal[cards[0]["method_id"]], ...),
            metric=(
                Literal[tuple([metric] if metric else run["card"]["metrics"])],
                ...,
            ),
        )
        draft = ask(
            agent,
            run,
            "design",
            takeover.CONTRACT
            + "\n"
            + takeover.NATIVE_CONTRACT
            + "\n"
            + DESIGN_HINT
            + (
                "\nThe user specified a fixed mixture. In math, derive the correction S(x) with all axes, boundary conditions and constants. The system fixes the control as a direct weighted combination of the raw observation and h. The candidate uses S(x) and h with the same weights. Both retain the original model signal. Set calibration=none. S must operate independently per example without labels or learned parameters. Do not add weight fitting or other steps."
                if weight
                else ""
            )
            + (
                "\nHonor the explicit question in requested. If it requires an estimate combining readout and input, justify a fixed scalar from fit signal magnitudes or physical assumptions. The readout output is h and x is two-dimensional, reshaped to match h. Specify per-example axes, boundaries, coefficients and units. Omit the structural change from the control. With calibration=none, do not include any fitting function."
                if base.get("requested")
                else ""
            )
            + (
                "\nThe preregistered selected_measurement supplies the prerequisite and its counterexample. Derive the experiment around that mathematical signal, keeping the criterion unchanged and adding no further prerequisite."
                if fixed
                else ""
            )
            + f"\nSet unit_id to {cards[0]['unit_id']} and method_id to {cards[0]['method_id']}. operator is >= or <=. The measured counterexample must lie strictly on the failing side."
            + "\nDerive a design that an independent researcher can reproduce from observations and the selected sources. Write the substantive contribution of each in principle and invention in order. The default initial margin is zero. Retain the specified primary metric. Define algorithms, constants and a matched control precisely. Choose a prerequisite tied to the intervention mechanism. Use a meaningful reference such as the no-advantage point between commensurate quantities. Never fit a threshold to the measured outcome. Avoid arbitrary cutoffs, tiny denominators, cancellation and tautologies. Calculate the exact result of the same measurement on a simple strict counterexample. Preserve the original training program.",
            dict(
                base,
                choice=m.model_dump(),
                sources=cards,
                results=snapshot(s),
                hypothesis=h,
                required_metric=metric or run["card"]["metrics"],
            ),
            contract,
            validate,
        )
        plan = draft.model_dump()
        if weight:
            plan.update(
                paired_blend=weight,
                math=f"At {plan['site']} reshape x to match h per row. The registered definition is w={weight!r}, candidate=(1-w)*h+w*S(x), control=(1-w)*h+w*x. Apply S exactly once in the candidate only. Define S(x) as follows. "
                + draft.math,
                control=f"Use direct fusion (1-w)*h+w*x with the identical w={weight!r}, omitting only S.",
            )
        if fixed:
            registered = {k: v for k, v in fixed.items() if k != "code"}
            plan.update(registered)
            q["signal_test"] = m.signal_test
            c = Construction(**fixed)
            check = check_construction(run, plan, c)
            q["construction_attempts"] = [dict(c.model_dump(), **check)]
            if check.get("issue"):
                q.update(action="abandon", revision=check["issue"])
        else:
            rehearse(agent, run, plan, q)
        q.update(
            site=draft.site,
            control=plan["control"],
            prediction=draft.prediction,
            synthesis=draft.invention,
        )
        for i, c in enumerate(cards):
            q["contributions"].append(
                dict(
                    {k: v for k, v in c.items() if k.endswith(("_id", "_title"))},
                    role=draft.principle if i == 0 else draft.invention,
                )
            )
    uid, mid = plan["unit_id"], plan["method_id"]
    unit = agent.kb.detail(uid)
    edge = next(m for m in _links(unit) if m["id"] == mid)
    plan.update(
        unit_title=unit["title"],
        method_title=edge["title"],
        relation=edge["type"],
        relation_id=edge["relation_id"],
        paper_id=unit.get("paper_id"),
        record_status=s["units"][uid]["status"],
        source=edge["evidence"],
        anchor=unit.get("facets", {}).get("operation", "")[:170],
        calibration_rows=_calibration_rows(run, plan["calibration"]),
        schedule={k: run["lab"]["takeover"][k] for k in ("optimizer", "lr")},
        contributions=q["contributions"],
        inquiry=q,
    )
    used = [c for r in [q, *q["history"]] for c in r["contributions"]]
    return plan, dict(
        unit=s["units"][uid],
        method=s["methods"][mid],
        units={c["unit_id"]: s["units"][c["unit_id"]] for c in used},
        methods={c["method_id"]: s["methods"][c["method_id"]] for c in used},
    )


class Construction(BaseModel):
    counterexample: str = Field(
        description="Construct a strict counterexample to the same measurement. Specify exact numerical values and return untouched quantities unchanged."
    )
    counterexample_expected: float = Field(allow_inf_nan=False)
    code: str = Field(
        description="Only complete Python definitions of prerequisite(h,z,y,x,g0,w0) and counterexample(h,z,y,x,g0,w0)."
    )


def check_construction(run, plan, c):
    """Numerical rehearsal with synthetic inputs and the runner's own shape rules."""
    from .scientist import _site_contract

    dims = _site_contract(run, plan)
    card = run["card"]
    rows = dims["h_probe"][0]
    width = card["n_features"]
    classes = card.get("n_classes") if card["task"] == "classification" else None
    output = classes or (width if card["task"] == "restoration" else 1)
    w = dims["g0_w0"][1] if dims["g0_w0"] else None
    try:
        tree = ast.parse(c.code)
    except SyntaxError:
        return dict(issue="Repair the Python syntax.")
    # An explicit import of the two modules already provided by the numerical guest is harmless.
    tree.body = [
        n
        for n in tree.body
        if not (
            isinstance(n, ast.Import)
            and all(a.name in {"torch", "math"} and not a.asname for a in n.names)
        )
    ]
    c.code = ast.unparse(tree)
    if (
        len(tree.body) != 2
        or any(
            not isinstance(n, ast.FunctionDef)
            or n.decorator_list
            or len(n.args.args) != 6
            or n.args.defaults
            for n in tree.body
        )
        or {n.name for n in tree.body} != {"prerequisite", "counterexample"}
    ):
        return dict(issue="Define only two functions with six arguments each. torch and math are already imported.")
    body = f"""import torch, math
{c.code}
def experiment(data,seed):
    def t(*size): return torch.randn(size,dtype=torch.float64)
    torch.manual_seed(seed)
    vals=[]
    for _ in range(2):
        x=t({rows},{width})
        y=torch.arange({rows})%{classes or 1} if {bool(classes)} else t({rows},{output})
        g,w=(t(*{w}),t(*{w})) if {bool(w)} else (None,None)
        a=(t(*{dims["h_probe"]}),t({rows},{output}),y,x,g,w)
        b=counterexample(*(None if u is None else u.clone() for u in a))
        if not isinstance(b,tuple) or len(b)!=6: return dict(issue=1)
        for u,v in zip(a,b):
            if u is None and v is None: continue
            if u is None or not torch.is_tensor(v) or v.shape!=u.shape or v.dtype!=u.dtype or v.device!=u.device or not torch.isfinite(v).all():
                return dict(issue=2)
        out=prerequisite(*b)
        if not torch.is_tensor(out) or out.ndim or not out.is_floating_point() or not torch.isfinite(out): return dict(issue=3)
        vals.append(out.item())
    return dict(values=np.asarray(vals))
"""
    try:
        cpu = dict(project.runtime_options(run["resources"]), torch=True, gpu=False)
        out = sandbox.execute(body, {}, run["seed"], resources=cpu)
    except sandbox.SandboxError as exc:
        return dict(issue=takeover.safe_error(exc))
    if "values" not in out:
        return dict(
            issue={
                1: "Return a six-tuple.",
                2: "Preserve shape, dtype, finiteness and None for each quantity.",
                3: "The measurement must return one finite scalar tensor.",
            }.get(int(out.get("issue", 0)), "No reproducible measurement was available.")
        )
    values = out["values"].tolist()
    for v in values:
        if (
            v >= plan["threshold"]
            if plan["operator"] == ">="
            else v <= plan["threshold"]
        ):
            return dict(
                issue="The example did not strictly violate the prerequisite. Change the construction, keeping the prerequisite and threshold unchanged.",
                values=values,
            )
        if abs(v - c.counterexample_expected) > 1e-12 + 1e-7 * abs(
            c.counterexample_expected
        ):
            return dict(
                issue="The computed value differs from the prediction. Check axes and normalization, then revise the prediction using the exact result.",
                values=values,
            )
    return dict(values=values)


def rehearse(agent, run, plan, q):
    """Only a tested construction may be reused. The independent author never gets this code."""
    from .scientist import _site_contract

    attempts = []

    def check(c):
        result = check_construction(run, plan, c)
        attempts.append(dict(c.model_dump(), **result))
        return compact(result) if result.get("issue") else ""

    try:
        c = ask(
            agent,
            run,
            "counterexample",
            """Before registration, implement the original probe and one valid synthetic counterexample in PyTorch. Do not implement the intervention here. Preserve the mathematical definition, direction, threshold and denominator. Return a zero-dimensional floating tensor from prerequisite. Return (h,z,y,x,g0,w0) from counterexample, retaining shape, dtype, device, None and untouched quantities. Construct inputs whose exactly predictable measurement strictly violates the prerequisite. Never branch on the example to fake a measurement. Use torch and math, preferably full_like and zeros_like. Classification y is a long vector. Otherwise y matches z. x and z are flattened matrices. g0 and w0 exist only for gradient and have no sample axis. Two synthetic environments are checked. Use the feedback to repair implementation and expected values without accessing real data.""",
            dict(
                plan=plan,
                site=_site_contract(run, plan),
                task=run["card"]["task"],
                features=run["card"]["n_features"],
                classes=run["card"].get("n_classes"),
            ),
            Construction,
            check,
        )
    except ModelUnavailable as exc:
        if not str(exc).startswith("模型未返回可执行"):
            raise
    else:
        plan.update(
            counterexample=c.counterexample,
            counterexample_expected=c.counterexample_expected,
        )
    q["construction_attempts"] = attempts
    if attempts:
        a = attempts[-1]
        q["workspace"].append(
            dict(
                tool="math",
                hypothesis=q["active_hypothesis"],
                question="登记前合成反例验算 · 两组同形张量",
                code=a["code"],
                result=dict(
                    values=a.get("values", []), expected=a["counterexample_expected"]
                ),
                **({"error": a["issue"]} if a.get("issue") else {}),
            )
        )


def reuse_construction(body, attempts):
    if not attempts or attempts[-1].get("issue"):
        return body
    try:
        tree = ast.parse(body)
    except SyntaxError:
        # Keep the original source intact for the program repair step.
        return body
    keep = [
        n
        for n in tree.body
        if not (
            isinstance(n, ast.FunctionDef)
            and n.name in {"prerequisite", "counterexample"}
        )
    ]
    return (
        ast.unparse(ast.Module(body=keep, type_ignores=[]))
        + "\n\n"
        + attempts[-1]["code"]
        + "\n"
    )


DESIGN_HINT = """For activation, both arms must have a nonzero derivative ∂[f(h,x)−h]/∂h in the pilot. Adding an x-only term, returning h or shifting by a constant fails this check. Do not add a token perturbation to pass it. When predictions combine model output and observed signal, derive a meaningful estimator from the error structure that preserves trainability and original information. Choose a real site. For aligned recovery, distinguish useful from corrupted input information and decide how each should interact with predictions. activation with condition_on_input=true can implement such fusion. Match access to information and mixing strength in the control, varying the mechanism of interest. Avoid an intentionally harmful reversal. For sparse or multi-source inputs consider statistics fitted on training data. Never access targets at inference."""

DESIGN_HINT += """
A prerequisite must test a real dependency of the mechanism. Avoid requiring an untrained network to already possess the ability it is meant to learn. For nonuniform structure, one possible test compares directions estimated on disjoint fit subsets. If d1 and d2 are comparable centered structural statistics, their inner product can be positive for agreement and strictly negative for disagreement. Opposed binary signals may supply a tractable counterexample. Choose a different measurement when appropriate. Use only fit data for the prerequisite, with one criterion.
Where the question specifies competing explanations and a mechanism control, distinguish them at matched sites and calibration. Derive the strength of the proposed effect from relevant fit evidence or a defensible measurement model and explain the expected transfer to unseen examples. Label approximations as assumptions. A brief calculation can check a key identity before committing to the design."""


def signal_profile(bridge, get_fit):
    """Compute aggregate paired geometry on actual training rows, excluding inner validation."""
    import numpy as np
    from ._inner import split_indices

    fit = get_fit()
    train = np.arange(len(fit["y"])) if bridge.get("preserve_fit") else split_indices(fit["y"], False)[0]
    rows = train[: bridge["fit_signals"]["rows"]]
    x, y = [
        np.asarray(fit[k][rows], dtype="float64").reshape(len(rows), -1)
        for k in ("X", "y")
    ]
    if x.shape != y.shape or bridge.get("reconstruct_input"):
        return {}

    def geometry(t):
        energy = np.square(t)
        total = energy.sum()
        if total == 0:
            return dict(energy=0.0)
        return dict(
            energy=float(energy.mean()),
            common_share=float(t.mean(1).dot(t.mean(1)) * t.shape[1] / total),
            peak_to_average=float(energy.max(1).mean() / energy.mean()),
            relative_concentration=float(energy.mean(0).std() / energy.mean()),
            neighbor_inner_ratio=float((t[:, 1:] * t[:, :-1]).sum() / total),
        )

    delta = x - y
    xc = x - x.mean(1, keepdims=True)
    yc = y - y.mean(1, keepdims=True)
    return dict(
        scope="fit_train_prefix",
        rows=len(rows),
        input=geometry(x),
        target=geometry(y),
        error_x_minus_y=geometry(delta),
        centered_cross_moment=float(np.mean(xc * yc)),
        centered_signal_vs_error=float(np.mean(yc**2 - (xc - yc) ** 2)),
        meaning="Energy is mean square. common_share is the fraction along the rowwise constant direction. peak_to_average divides the mean row maximum squared magnitude by overall mean square. relative_concentration is the coefficient of variation of coordinate energies. neighbor_inner_ratio divides the flattened adjacent inner product by total squares, with no implied spatial semantics. centered_cross_moment averages the product of row-centered input and target. centered_signal_vs_error subtracts centered measurement-error energy from centered target energy.",
    )


def analytic_witness(key, n):
    """Fixed experiments on the signal's declared axes, unrelated to validation scores."""
    if n < 2 or key == "custom":
        return None
    premise, expr, example, value = {
        "informative_detail": (
            "Target detail energy exceeds measurement-error detail energy within aligned rows. Relevant when retaining observed detail with a positive contribution.",
            "((y-y.mean(1,keepdim=True)).square()-((x-y)-(x-y).mean(1,keepdim=True)).square()).mean()",
            "x=e, y=0",
            -(n - 1) / (n * n),
        ),
        "positive_alignment": (
            "Row-centered observations and targets have a positive cross moment. Relevant to a positive direction-preserving linear term.",
            "((x-x.mean(1,keepdim=True))*(y-y.mean(1,keepdim=True))).mean()",
            "x=e, y=1-e",
            -(n - 1) / (n * n),
        ),
        "excess_common_noise": (
            "Measurement-error energy along the constant direction exceeds the isotropic reference. Relevant to removing shared drift.",
            "(x-y).mean(1).square().mean()-(x-y).square().mean()/x.shape[1]",
            "x=e, y=1-e" if n == 2 else "x=e, y=f",
            -2 / (n * n) if n > 2 else -0.5,
        ),
        "adjacent_coherence": (
            "Targets have positive coherence between adjacent entries. Relevant to smoothing only where the axis has genuine adjacency semantics.",
            "((y-y.mean(1,keepdim=True))[:,1:]*(y-y.mean(1,keepdim=True))[:,:-1]).mean()",
            "x=e, y=e",
            -1 / (n * n * (n - 1)),
        ),
    }[key]
    code = f"""def prerequisite(h,z,y,x,g0,w0):
    return {expr}
def counterexample(h,z,y,x,g0,w0):
    e=torch.zeros_like(x)
    e[:,0]=1.
    f=torch.zeros_like(x)
    f[:,1]=1.
    return h,z,{"torch.zeros_like(y)" if example.endswith("=0") else example.split("y=")[1]},e,g0,w0"""
    detail = f"Each row has length {n}. Let e and f be the first and second coordinate vectors. Construct {example} per row and leave everything else unchanged."
    return dict(
        prerequisite=premise,
        probe="Evaluate on flattened x,y from the original fit prefix only: " + expr,
        operator=">=",
        threshold=0.0,
        counterexample_expected=value,
        counterexample=detail,
        code=code,
    )


DESIGN_HINT += """
If measurement_options are present, you can preregister one applicable measurement and its analytic counterexample via signal_test when choosing custom. Each tests a directed quantity against zero on the original fit prefix. Select it for relevance, never because it seems likely to pass. Use custom for other prerequisites. Preserve explicitly requested competing mechanisms. Seek an informative matched test with only the exploratory work needed to resolve uncertainty. If a spatial or frequency structure matters, derive its role and use an appropriate transformation of the observations. Explain the contribution of each arm mathematically so a second implementer can reproduce it. Do not calibrate against unrelated random initial predictions."""


def paired_body(agent, run, trial, payload):
    """Implement the declared shared scalar mix. The correction itself is written by the researcher."""
    plan = trial["plan"]
    w = plan["paired_blend"]
    attempts = trial["inquiry"]["construction_attempts"]
    if not attempts or attempts[-1].get("issue"):
        raise ValueError("指定配对前提缺少可执行反例。")
    prompt = """Implement the correction S itself. Return only Python defining def correct(x):. x is flattened [B,n_features]. Restore the documented axes inside the function and flatten the result to [B,n_features]. Apply the same single-row map in vectorized form. No make_component, tests, mixing weights or control code. Do not access the model, h, targets, files or project source. torch and math are available. Retain input shape, device and dtype without modifying x in place."""
    messages = agent.context(run, "code", prompt, payload)
    body = agent.program(run, messages, entry="correct")
    try:
        parsed = ast.parse(body)
        if not any(
            isinstance(n, ast.FunctionDef) and n.name == "correct" for n in parsed.body
        ):
            raise SyntaxError()
        if any(
            not isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))
            for n in parsed.body
        ):
            raise SyntaxError()
    except SyntaxError:
        raise ModelUnavailable(
            "校正函数需要可独立调用的 Python 定义，未进入正式训练。"
        ) from None
    return f"""import torch, math
{body}

class PairedOperator(torch.nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.candidate = arm == "candidate"
    def forward(self,h,x):
        signal = x.reshape(x.shape[0],-1)
        mapped = correct(signal.clone()) if self.candidate else signal
        if mapped.shape!=signal.shape or mapped.dtype!=h.dtype: raise ValueError("Incorrect correction shape or type")
        mapped=mapped.reshape_as(h)
        return (1-{w!r})*h + {w!r}*mapped

def make_component(arm, shape):
    return PairedOperator(arm)
{attempts[-1]["code"]}
"""


def check_pair(run, plan, contract, body):
    """Exercise only synthetic rows before transferring the two arms to the GPU."""
    code = f"""import torch,math
{body}
def experiment(data,seed):
    torch.manual_seed(seed)
    shape={tuple(contract["h_probe"][1:])!r}
    x=torch.randn(5,{run["card"]["n_features"]},dtype=torch.float64)
    h=torch.randn(5,*shape,dtype=torch.float64,requires_grad=True)
    for arm in ("candidate","control"):
        op=make_component(arm,shape).double()
        out=op(h,x.clone())
        if out.shape!=h.shape or not out.isfinite().all(): return dict(issue=1)
        if arm=="control" and not torch.allclose(out,(1-{plan["paired_blend"]!r})*h+{plan["paired_blend"]!r}*x.reshape_as(h),atol=1e-12,rtol=1e-12):return dict(issue=2)
    return dict(issue=0)
"""
    cpu = dict(project.runtime_options(run["resources"]), gpu=False, torch=True)
    try:
        result = sandbox.execute(code, {}, run["seed"], resources=cpu)
    except sandbox.SandboxError as exc:
        raise ModelUnavailable(
            "合成输入上的接口检查未通过。" + takeover.safe_error(exc)
        ) from None
    if int(result.get("issue", 1)):
        raise ModelUnavailable("合成输入上的形状或配对对照不符，未进入正式运行。")
