"""Falsifiable fit-only model hypotheses. Formal trials never consume these measurements."""

from __future__ import annotations

import ast
import math
from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat

from ..local import read_json, save_json, timestamp
from . import project, sandbox, takeover


class Hypothesis(BaseModel):
    diagnosis: str = Field(
        min_length=5,
        description="A falsifiable bottleneck at a named tensor and its predicted direction of effect.",
    )
    alternative: str = Field(min_length=5, description="An alternative mechanism that could produce the same observation.")
    evidence: list[int] = Field(
        min_length=2, max_length=5, description="Cite two to five distinct zero-based observation IDs."
    )
    falsifier: str = Field(
        min_length=5, description="A measurement distinguishing the explanations and a result that would refute the leading one."
    )


class Forecast(BaseModel):
    site: str = Field(description="A layer name from exact_sites. h denotes its output, not its input.")
    pair_choice: int = Field(description="Zero-based entry in the available source pairings.")
    role_a: str = Field(min_length=4, description="The operator from A, its contribution and scope of transfer.")
    role_b: str = Field(min_length=4, description="The operator from B, its contribution and scope of transfer.")
    synthesis: str = Field(
        min_length=5, description="Derive the joint action and individual operators including constants."
    )
    control: str = Field(
        min_length=5, description="Identify the retained quantities, the one changed factor and why this is a credible competitor."
    )
    prediction: str = Field(
        min_length=5,
        description="Predict the loss ordering overall and in each half before execution. State why the order could reverse.",
    )
    expected: Literal["candidate", "a_only", "b_only", "control"]


class Sketch(BaseModel):
    terms: list[str] = Field(
        max_length=12,
        description="Single-example assignment expressions, e.g. t = h.square().mean(). Python only.",
    )
    a_only: str
    b_only: str
    candidate: str
    control: str


class SingleSketch(BaseModel):
    terms: list[str] = Field(default_factory=list, max_length=20)
    candidate: str
    control: str


def arms_for(sketch):
    return ARMS if isinstance(sketch, Sketch) else ("candidate", "control")


def equation_set(data):
    return (
        Sketch if "a_only" in data or "b_only" in data else SingleSketch
    ).model_validate(data)


class Proposal(Forecast):
    equations: Sketch


ARMS = ("a_only", "b_only", "candidate", "control")


def compile_sketch(sketch):
    """Make sample independence structural. Never evaluate generated expressions on the host."""
    lines = []
    for statement in sketch.terms:
        node = ast.parse(statement.strip()).body
        if (
            len(node) != 1
            or not isinstance(node[0], ast.Assign)
            or len(node[0].targets) != 1
            or not isinstance(node[0].targets[0], ast.Name)
            or node[0].targets[0].id in ("h", "x", "arm", "torch", "math", "F")
        ):
            raise ValueError(
                f"Invalid assignment {statement[:100]}. Each item of terms assigns a new variable. Preserve h and x."
            )
        lines.append(ast.unparse(node[0]))
    values = {
        a: ast.unparse(ast.parse(getattr(sketch, a).strip(), mode="eval").body)
        for a in arms_for(sketch)
    }
    if len(set(values.values())) != len(values):
        raise ValueError("Use distinguishable mathematical operations for the candidate and each control.")
    parts = [
        "import torch.nn.functional as F",
        "def transform(arm,h,x):",
        "    def single(h,x):",
    ]
    parts += ["        " + x for x in lines]
    for name, value in values.items():
        parts.append(f"        if arm == '{name}': return {value}")
    parts.append("    return torch.vmap(single)(h,x)")
    code = "\n".join(parts) + "\n"
    if any(
        isinstance(n, ast.Attribute)
        and n.attr in {"sign", "argsort", "argmax", "sort", "svd", "eigh", "topk"}
        for n in ast.walk(ast.parse(code))
    ):
        raise ValueError("Use smooth per-example operators. Avoid sign, sorting and unstable spectral decompositions.")
    if issue := takeover.mechanism_issue(code):
        raise ValueError(issue)
    return code


def sketch_issue(sketch):
    try:
        compile_sketch(sketch)
    except SyntaxError:
        return "Check Python syntax. Supply expressions for the four outputs without assignments or return statements."
    except ValueError as exc:
        return str(exc)


def preflight(run, code, shape, arms=ARMS):
    """Check axes and numerics in a CPU guest without any project, weights or data."""
    body = f"""
import torch
import math
{code}
def experiment(data,seed):
    h = torch.randn(3,*{shape!r},dtype=torch.float64,requires_grad=True)
    x = torch.randn(3,{run["card"]["n_features"]},dtype=h.dtype)
    outputs = []
    for arm in {arms!r}:
        y = transform(arm,h,x)
        if not torch.is_tensor(y) or y.shape!=h.shape or y.dtype!=h.dtype:
            return dict(code=1)
        if not torch.isfinite(y).all():
            return dict(code=2)
        if not y.requires_grad or not torch.isfinite(torch.autograd.grad(y.sum(),h,allow_unused=True)[0]).all():
            return dict(code=3)
        outputs.append(y.detach())
    return dict(code=0)
"""
    resources = dict(project.runtime_options(run["resources"]), torch=True, gpu=False)
    try:
        output = sandbox.execute(body, {}, run["seed"], resources=resources)
        return {
            0: None,
            1: "Output shape or dtype differs from h.",
            2: "Output is not finite.",
            3: "Invalid derivative with respect to h.",
        }[int(output["code"].item())]
    except sandbox.SandboxError as exc:
        return takeover.safe_error(exc)


class Response(BaseModel):
    formal_control: Literal["control", "a_only", "b_only", "redesign"] = Field(
        description="Which strong comparison to retrain against the exact combination. Use redesign only if there is no testable combination."
    )
    revision: str = Field(min_length=6)
    action: Literal["retain", "revise", "abandon"]


DIAGNOSE = """Start with the observed task and available evidence. Derive an independently falsifiable explanation of model behavior before proposing changes. Distinguish target semantics, what the data can reveal and what the model could plausibly misrepresent. Identify another mechanism with similar symptoms but a different prediction. Cite actual observation IDs and explain which measurement separates the alternatives.
The observations describe fit-only trajectories and a training prefix. Effective rank is the entropy rank of the centered activation covariance, at most min(N-1,D). A low rank or dominant leading component alone is insufficient to establish a bottleneck. Gradients refer to fit loss with respect to layer outputs. scale_derivative is the activation-gradient inner product. A positive value predicts that a small decrease in scale may lower the loss locally. The error tail measures the worst decile's contribution, confidence gap is mean top probability minus accuracy, correction_derivative is the MSE derivative of x+t(z-x) at t=1, and the late slope summarizes up to the last three epochs. Combine distinct signals, revisit unresolved comparisons and do not infer generalization from training error."""

PREDICT = """Turn the grounded discrepancy into a small numerical test. Transfer two distinct operations A and B from inspected units, explaining each assumption and the limits of any analogy. Use cross-layer evidence to select a discriminating site from exact_sites. This particular probe receives h, the already computed output of that site for one example, and x, the corresponding input. The rest of the network is fixed. Avoid relying on hidden state, batch statistics, labels, gradients, model weights or a learned projection absent from the interface.
Predict the effects of A, B and their composition on an explicit observable. The matched control should replace one mathematical signal while retaining competitive strength and comparable computational scale. The four transformations must distinguish mechanisms beyond a scale sweep. Check signs, dimensions and the distinction between a residual branch and the entire output. Predict an ordering against the original network on the full prefix and its halves. State what could falsify it and address prior counterexamples. Put the precise mathematics only in equations, with concise synthesis and control explanations in English."""
SKETCH = """
Implement the prediction as deterministic, differentiable PyTorch expressions for a single example. The host applies vmap. h has h_shape and x has x_shape without a batch dimension. Use h, x, intermediate variables, torch, math and F (torch.nn.functional) on the input device in float64. Each terms item is one assignment. The return expressions a_only, b_only, candidate and control each produce a complete output of the same shape as h. Respect actual axes. A one-dimensional h has no dim=1. Use tensor operations and Python constants with no .item(), mutation, external variables, further model calls, randomness, index reordering, sign, argmax, sorting, SVD or hard truncation. Each transformation needs a nonzero derivative with respect to h."""

JUDGE = """Assess the measured fit-prefix results and decide how to proceed. benefit is original loss minus modified loss. first_order_benefit is a local linear approximation. half_benefits report both halves. separation is the RMS distance of the joint output from alternatives. consistent means the predicted arm won overall and in both halves against the original and all alternatives. contradicted means a consistent rival won. mixed indicates ambiguity. These classifications are exploratory. Neither synergy nor generalization follows from a single win.
Compare signs, magnitude, prediction errors and plausible confounds. Choose retain for testing the original combination, revise when the counterexample suggests a distinguishable repair, or abandon if no falsifiable experiment remains. When selecting formal_control retain the most competitive appropriate single-factor alternative, including A or B alone. Use redesign if the current combination is untestable. Explain how retraining could differ from a fixed-weight probe. Do not promote fit performance to a prerequisite, weaken controls or lower criteria. Give concise support and limitations."""


class Transfer(BaseModel):
    """Formalize the Agent's tested algebra without asking it to copy or re-invent the terms."""

    title: str = Field(description="Name this mechanism without claiming a result.")
    claim: str = Field(description="Name the hypothesized limitation addressed, without implementation details.")
    alternative: str = Field(description="Describe a competitive explanation of the effect. Preserve the existing control.")
    control_rationale: str = Field(
        description="In English, identify the single factor changed between the registered equations and the structure they preserve. Omit the equations."
    )
    prerequisite: str = Field(
        description="State one necessary, falsifiable signal and justify the threshold independently of the outcome."
    )
    probe: str = Field(
        min_length=4, description="A PyTorch scalar expression on one row h. The host averages over rows."
    )
    operator: Literal[">=", "<="]
    threshold: float = Field(allow_inf_nan=False)
    example: list[FiniteFloat] = Field(
        min_length=1, max_length=32, description="Cyclic sequence for h satisfying the criterion."
    )
    counterexample: list[FiniteFloat] = Field(
        min_length=1, max_length=32, description="Cyclic sequence for h strictly violating the criterion."
    )
    counterexample_expected: float = Field(allow_inf_nan=False)
    metric: str
    margin: float = Field(ge=0, allow_inf_nan=False)
    reason: str
    limit: str
    principle: str
    source_use: Literal["analogy", "operator"]


def transfer(record):
    if (
        not record
        or record.get("formal_control", "redesign") == "redesign"
        or record["action"] == "abandon"
        or (record.get("workspace_version") and record["action"] != "retain")
        or not record.get("measurements")
    ):
        return {}
    equations = record["equations"]
    key = record["formal_control"]
    chosen = record.get("candidate_arm", "candidate")
    if (
        chosen == key
        or chosen not in ARMS
        or key not in ARMS
        or chosen not in equations
        or key not in equations
    ):
        return {}
    names = {
        "control": "matched_control",
        "a_only": "a_only",
        "b_only": "b_only",
        "candidate": "combined",
    }

    # Project the symbolic definition onto the two selected arms. Drop unused scratch.
    def refs(text):
        return {
            node.id
            for node in ast.walk(ast.parse(text))
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }

    needed = refs(equations[chosen]) | refs(equations[key])
    terms = []
    for line in reversed(equations["terms"]):
        name = ast.parse(line).body[0].targets[0].id
        if name in needed:
            terms.insert(0, line)
            needed.discard(name)
            needed.update(refs(line))
    if record.get("workspace_version"):
        terms += ["candidate = " + equations[chosen], "control = " + equations[key]]
    else:
        terms += [
            "combined = " + equations["candidate"],
            names[key] + " = " + equations[key],
        ]
    formula = (
        "Work per example. h is a module output without a batch axis. Reductions without specified axes apply to that example only. "
        + "\n".join(terms)
    )
    c = record["contributions"][
        1 if chosen == "b_only" and len(record["contributions"]) > 1 else 0
    ]
    return dict(
        unit_id=c["unit_id"],
        method_id=c["method_id"],
        site=record["site"],
        math=formula,
        mode="activation",
        calibration="none",
        condition_on_input="x" in needed,
        baseline="Use the original training entry and model selection without intervention.",
    )


TRANSFER = """Register a falsifiable hypothesis for the chosen mathematical operator. The project retrains the candidate and matched control from identical initial states. actual_operator.math is the sole authoritative definition and will be archived verbatim. Preserve the selected site, equations and comparator. Explain each source's actual role and identify an analogy as analogy. Keep the qualitative fields short, in English and free from repeated equations or alternative parameter settings.
Derive one structural prerequisite on the initial model's fit prefix, independent of subsequent performance. Justify the sign and measurement units. A matched contrast with a natural null is useful if the mechanism requires it. Reject circular conditions, post hoc thresholds, tautologies and a machine epsilon used as a scientific margin.
probe is a single executable PyTorch expression on one output h with torch available and no batch axis. Return a scalar tensor. The host averages over rows. Avoid assignments, undefined variables, external functions, thresholds, prose or markup inside probe.
Supply finite lists example and counterexample. Each list repeats in row-major order across all coordinates of h, trims to size and is copied to each sample. Both examples must respect the layer domain. The positive example satisfies the condition. The counterexample strictly reverses it, with its exact scalar predicted in advance. Check sparsity, boundary contributions, mean versus sum and zero denominators. These witnesses verify discriminability, not benefit."""


def witnesses(run, shape, note):
    """Check the very same row statistic on both sides before any intervention code."""
    record = dict(
        example=note.example,
        counterexample=note.counterexample,
        shape=shape,
        expression=note.probe,
        operator=note.operator,
        threshold=note.threshold,
        expected=note.counterexample_expected,
    )
    try:
        expr = ast.parse(note.probe.strip(), mode="eval")
        if any(
            isinstance(n, ast.Name) and n.id not in {"torch", "h"}
            for n in ast.walk(expr)
        ):
            return dict(record, issue="Use only a single h row and torch in probe.")
        code = "def transform(arm,h,x):\n    return " + ast.unparse(expr) + "\n"
        if issue := takeover.mechanism_issue(code):
            return dict(record, issue=issue)
    except (ValueError, SyntaxError, RecursionError):
        return dict(record, issue="Supply one single-line PyTorch scalar expression in probe.")
    # Fixed diagnostic inputs. A suggestion is never adopted in place of a failed forecast.
    patterns = [
        note.example,
        note.counterexample,
        [1],
        [0, 1],
        [0, 0, 0, 1],
        [1, -1],
        [1, 3],
        [0.1],
        [0],
    ]
    body = f"""
import torch
{code}
def experiment(data,seed):
    out = []
    for i,pattern in enumerate({patterns!r}):
        n = {math.prod(shape)}
        h = torch.tensor(pattern, dtype=torch.float64).repeat((n+len(pattern)-1)//len(pattern))[:n].reshape({shape!r})
        try:
            z = transform(None,h,None)
            if torch.is_tensor(z) and not z.ndim and z.is_floating_point() and torch.isfinite(z):
                out.append((i,float(z)))
                continue
        except (ValueError,RuntimeError,ZeroDivisionError,IndexError):
            pass
        if i<2:
            return dict(invalid=1)
    return dict(values=torch.tensor(out,dtype=torch.float64))
"""
    resources = dict(project.runtime_options(run["resources"]), torch=True, gpu=False)
    try:
        out = sandbox.execute(body, {}, run["seed"], resources=resources)
    except sandbox.SandboxError as exc:
        return dict(record, issue=takeover.safe_error(exc))
    if "values" not in out:
        return dict(record, issue="probe did not return a finite floating scalar for the synthetic row.")
    rows = [(patterns[int(i)], float(value)) for i, value in out["values"]]
    yes, no = rows[0][1], rows[1][1]
    record.update(example_value=yes, counterexample_value=no)
    bound = note.threshold
    if not (no < bound <= yes if note.operator == ">=" else no > bound >= yes):
        record["issue"] = (
            f"The synthetic positive example {yes:g} must satisfy and the counterexample {no:g} must strictly violate {note.operator} {bound:g}."
        )
    elif abs(no - note.counterexample_expected) > 1e-12 + 1e-7 * abs(
        note.counterexample_expected
    ):
        record["issue"] = (
            f"The same expression yields {no:.12g} for the counterexample, differing from the forecast {note.counterexample_expected:.12g}."
        )
    if record.get("issue"):
        record["synthetic_values"] = rows
    return record


def transfer_context(run, record, actual, metric, margin):
    bridge = run["lab"]["takeover"]
    layer = next(layer for layer in bridge["layers"] if layer["name"] == record["site"])
    return dict(
        question=run["question"],
        actual_operator=actual,
        fit_hypothesis=record["diagnosis"],
        sources=record["contributions"],
        evidence_limit="This mechanism remains a hypothesis. Separate the fixed-model probe from the effect of formal retraining.",
        shape_per_row=layer["shape"],
        module=layer["type"],
        probe_rows=bridge["probe_rows"],
        calibration="none",
        n_features=run["card"]["n_features"],
        task=run["card"]["task"],
        training_target=bridge["fit_signals"]["target"],
        metric=metric or run["card"]["metrics"],
        margin=margin
        if margin is not None
        else "Choose a nonnegative minimum advantage for the first round, default zero. Keep it fixed afterward.",
    )


def narrative(note, actual):
    """The instantiated operator, including its control, has a single authoritative definition."""
    return dict(
        **actual,
        **note.model_dump(
            exclude={"control_rationale", "probe", "example", "counterexample"}
        ),
        probe=f"Evaluate {note.probe.strip()} on each module output h without the batch axis and average the resulting scalars over examples.",
        counterexample=f"Fill each h in row-major order by cycling through {note.counterexample} to match its original size. Leave all other parameters unchanged.",
        control=note.control_rationale,
        prediction=f"After retraining, the candidate should outperform the original model, registered control and host reference on {note.metric}. All three adjusted lower advantage bounds must exceed {note.margin:g}.",
        invention=note.control_rationale,
        adaptation=f"Apply the registered per-example transform for {note.title} to the output of {actual['site']}. Preserve the original training and model selection.",
    )


GUIDE = """Use fit_inquiry as exploratory evidence. If equations are present, they were executed on individual outputs h at site without a batch axis. Review the actual benefits. For direct transfer, preserve the per-example expression, site, activation mode and calibration=none. For a revised mechanism, specify the change and a fresh prediction. Missing observations cannot support an effect. Separate fixed-weight fit probes from the retrained experiment. Do not treat favorable gradients or fit outcomes as formal premises.
Identify each source's computational role, the composition and scope of transfer. Put the primary unit and method IDs in unit_id and method_id, and distinguish an analogy from direct reuse. Test the full candidate against the strongest appropriate single-factor control and the unmodified baseline. Define an independently justified initial signal related to that factor, using quantities available to the actual task with matched units, axes and denominators. Check a strict counterexample analytically. Do not require an untrained model to already have the desired outcome or choose thresholds from observed values."""

CHECK = """Check both source contributions, scope of transfer, required signal, control and numerical witnesses. The negative example should fail the condition. Verify that the same formula can hold on admissible data and strictly fail on the example at the predicted value. Chance agreement for uniform multiclass guessing is one divided by the class count. Remaining uncertainty about effectiveness is not a contradiction."""


def facts(s):
    """References are resolved by the host, never copied from generated text."""

    def line(label, values):
        return (
            label
            + " · "
            + ", ".join(
                f"{k} {v:.5g}" if isinstance(v, float) else f"{k} {v}"
                for k, v in values.items()
                if v is not None
            )
        )

    def labels(data, fields):
        return {v: data.get(k) for k, v in fields.items()}

    results = [
        line(
            "Fit prefix",
            labels(s, dict(rows="rows", loss="loss", gradient_norm="parameter gradient norm")),
        ),
        line(
            "Example errors",
            labels(
                s["errors"],
                dict(
                    mean="mean",
                    median="median",
                    p90="P90",
                    tail_share="tail fraction",
                    error_rate="error rate",
                    confidence_gap="confidence gap",
                    bias="bias",
                    input_mse="input MSE",
                    output_input_rms="output shift RMS",
                    correction_derivative="correction_derivative",
                ),
            ),
        ),
        line(
            "Training trajectory",
            labels(
                s["dynamics"],
                dict(
                    epochs="epochs",
                    steps="updates",
                    first="first epoch",
                    last="last epoch",
                    best="minimum",
                    best_epoch="best epoch",
                    tail_slope="tail slope",
                ),
            ),
        ),
    ]
    for a in s["layers"]:
        v = a.get("scale_derivative")
        fields = labels(
            a,
            dict(
                effective_rank="effective rank",
                rank_ceiling="rank ceiling",
                top_share="leading spectral share",
                zero_share="zero fraction",
                gradient_rms="gradient RMS",
                scale_derivative="scale_derivative",
            ),
        )
        if v is not None:
            fields["first-order local loss descent"] = (
                "increase scale" if v < 0 else "decrease scale" if v > 0 else "no direction"
            )
        results.append(line(a["name"], fields))
    results.extend(s.get("discovery", {}).get("facts", []))
    return results


def verdict(m, expected):
    if not m:
        return "unavailable"
    gains = {name: [a["benefit"], *a["half_benefits"]] for name, a in m["arms"].items()}
    gains["baseline"] = [0, 0, 0]
    selected = gains.pop(expected)
    if all(all(x > y for x, y in zip(selected, row)) for row in gains.values()):
        return "consistent"
    if any(all(x < y for x, y in zip(selected, row)) for row in gains.values()):
        return "contradicted"
    return "mixed"


def diagnosis(agent, run, payload, draft=None):
    values = facts(run["lab"]["takeover"]["fit_signals"])

    def verify(h):
        if not set(h.evidence) <= set(range(len(values))) or len(set(h.evidence)) < 2:
            return "Cite at least two distinct valid observation indices."

    context = dict(
        **payload, observations=dict(enumerate(values)), unverified_draft=draft
    )
    h = agent.respond(
        run,
        agent.context(
            run,
            "diagnose_review" if draft else "diagnose",
            DIAGNOSE
            + (
                "\nIndependently check the draft against the actual observations. A negative scale derivative favors a local increase, a positive one favors a decrease. Effective rank refers to activations. Check comparisons and avoid inferring inadequate capacity from low prefix rank. Return a corrected testable hypothesis and a discriminating observation."
                if draft
                else ""
            ),
            context,
        ),
        Hypothesis,
        verify,
    )
    if not draft:
        # Resolve gradient sign and train/eval errors before retrieval and scheme selection.
        return diagnosis(agent, run, payload, h.model_dump())
    return {
        "initial_diagnosis": draft["diagnosis"],
        **h.model_dump(),
        "evidence": [values[i] for i in dict.fromkeys(h.evidence)],
    }


def summary(record):
    return {
        k: v
        for k, v in record.items()
        if k
        not in (
            "probe_code",
            "history",
            "predicted_at",
            "measured_at",
            "initial_diagnosis",
        )
    }


def explore(agent, run, payload, diagnosis, units, methods, pairs, root, get_fit):
    """Persist each forecast before fitting. Resume a paid probe after an interrupted model call."""
    from .scientist import log

    layers = {a["name"]: a["shape"] for a in run["lab"]["takeover"]["layers"]}
    anchor = payload["first_unit"]

    allowed = [
        (i, j)
        for i, (u, _) in enumerate(pairs)
        for j, (v, _) in enumerate(pairs)
        if u != v and (not anchor or u == anchor)
    ]

    def check(p):
        if (
            history
            and p.equations.model_dump() == history[-1].get("equations")
            and p.site == history[-1]["site"]
        ):
            return "This probe is already recorded. Use the new evidence to propose a different prediction and construction."
        if p.site not in layers:
            return f"Use one exact layer name from {list(layers)}. Received {p.site!r}."
        if not 0 <= p.pair_choice < len(allowed):
            return f"pair_choice must be one integer from 0 to {len(allowed) - 1}."
        if issue := sketch_issue(p.equations):
            return issue
        shape = layers[p.site]
        if problem := preflight(run, compile_sketch(p.equations), shape):
            return f"Single-example h shape is {shape} without a batch axis. CPU shape check failed: {problem}. Use a smooth expression and return the shape of h for every output."

    history = []
    for iteration in range(2):
        path = root / "private" / f"E{run['round']}.forecast-{iteration + 1}.json"
        if path.exists():
            rec = read_json(path)
        else:
            prompt = dict(
                question=payload["question"],
                hypothesis={
                    k: v for k, v in diagnosis.items() if k != "initial_diagnosis"
                },
                pair_options=dict(enumerate(allowed)),
                contributions_available=[
                    (
                        i,
                        uid,
                        units[uid]["title"],
                        mid,
                        methods[mid]["title"],
                        methods[mid]["definition"][:620],
                        next(
                            m["evidence"]
                            for m in units[uid]["methods"]
                            if m["id"] == mid
                        ),
                    )
                    for i, (uid, mid) in enumerate(pairs)
                ],
                prior=[summary(r) for r in history],
                x_shape=[run["card"]["n_features"]],
                exact_sites=layers,
                instruction="pair_choice indexes pair_options. Each entry maps the A and B indices to the leading IDs in contributions_available.",
            )
            p = agent.respond(
                run,
                agent.context(run, "forecast", PREDICT + SKETCH, prompt),
                Proposal,
                check,
            )
            rec = dict(
                **diagnosis,
                **p.model_dump(exclude={"pair_choice", "role_a", "role_b"}),
                contributions=[],
                predicted_at=timestamp(),
            )
            for pair, role in zip(allowed[p.pair_choice], (p.role_a, p.role_b)):
                uid, mid = pairs[pair]
                rec["contributions"].append(
                    dict(
                        unit_id=uid,
                        method_id=mid,
                        unit_title=units[uid]["title"],
                        method_title=methods[mid]["title"],
                        role=role,
                    )
                )
            save_json(path, rec)
        if "measurements" not in rec:
            try:
                if "equations" not in rec:
                    # Old draft: do not invent inaccessible state to fill an incomplete prediction.
                    raise ValueError("The earlier draft did not include executable per-example equations.")
                rec["probe_code"] = compile_sketch(
                    Sketch.model_validate(rec["equations"])
                )
                save_json(path, rec)
                m = takeover.probe_mechanism(
                    root, run, get_fit(), rec["site"], rec["probe_code"]
                )
            except (ValueError, KeyError, sandbox.SandboxError) as exc:
                m = {}
                rec["error"] = (
                    takeover.safe_error(exc)
                    if rec.get("probe_code")
                    else str(exc)[:130]
                )
            rec.update(
                measurements=m,
                measured_at=timestamp(),
                verdict=verdict(m, rec["expected"]),
            )
            save_json(path, rec)
        if "action" not in rec:
            result = agent.respond(
                run,
                agent.context(
                    run,
                    "probe_review",
                    JUDGE,
                    dict(
                        question=run["question"], probe=rec, can_reprobe=iteration == 0
                    ),
                ),
                Response,
            )
            rec.update(result.model_dump())
            if rec["action"] == "retain" and rec["formal_control"] == "redesign":
                rec["action"] = "revise"
            if not rec["measurements"] and not iteration:
                rec["action"] = "revise"
            save_json(path, rec)
        log(
            run,
            "mechanism_probe",
            f"{rec['site']} · {rec['verdict']} · {rec['revision']}",
        )
        if rec["action"] != "revise" or iteration:
            return dict(**rec, history=history)
        history.append(rec)
