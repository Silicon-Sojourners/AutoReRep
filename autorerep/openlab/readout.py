"""Research on immutable multiview scores. Only the fit partition enters search."""

from __future__ import annotations

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from ..advisor import compact
from . import measure, notebook, sandbox
from .discovery import classify_logits
from .scientist import BASE, log


class Question(BaseModel):
    diagnosis: str
    alternative: str
    searches: list[str] = Field(min_length=1, max_length=4)


class Read(BaseModel):
    indices: list[int] = Field(min_length=1, max_length=3)


class Theory(BaseModel):
    source_index: int
    title: str
    reason: str
    claim: str
    prediction: str
    alternative: str
    adaptation: str
    basis_formula: str
    falsifier: str
    limit: str


def features(values):
    """Two-view scores, not labels. All offsets are defined per image."""
    if values.ndim != 3 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("需要逐图像配对的两个视图。")
    left, right = values[:, 0].astype(float), values[:, 1].astype(float)
    z = (left + right) / 2
    return z - z.max(1, keepdims=True), abs(left - right)


def nll(values, y):
    return -log_softmax(values, axis=1)[np.arange(len(y)), y]


def estimate(z, y, d=None):
    """Fit a shared scale and, optionally, the coefficient of the proposed feature."""
    xs = [z] if d is None else [z, d]
    rows = np.arange(len(y))

    def fun(w):
        q = log_softmax(sum(a * b for a, b in zip(w, xs)), axis=1)
        p = np.exp(q)
        p[rows, y] -= 1
        return -q[rows, y].mean(), np.array(
            [np.einsum("ij,ij", p, x) / len(y) for x in xs]
        )

    result = minimize(
        fun,
        np.array([1.0] + [0.0] * (len(xs) - 1)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.05, 8.0)] + [(-8.0, 8.0)] * (len(xs) - 1),
        options={"ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("拟合未收敛。")
    return list(map(float, result.x))


def transform(z, d, weights):
    return weights[0] * z + (weights[1] * d if len(weights) > 1 else 0.0)


def design(agent, r, values, y):
    z, delta = features(values)
    info = classify_logits(z, y, seed=r["seed"])
    info.update(
        mean_view_disagreement=float(delta.mean()),
        different_argmax=float(
            (values[:, 0].argmax(1) != values[:, 1].argmax(1)).mean()
        ),
        original_log_loss=float(nll(values[:, 0].astype(float), y).mean()),
    )
    log(r, "observe", "仅拟合区。分半检验置信度、类别质量偏移，比较翻转前后的一致性。")
    question = notebook.ask(
        agent,
        r,
        "diagnosis",
        "Use measured fit statistics to distinguish global confidence bias, class-specific errors and competition near the top of the ranking. State two plausible explanations and concise mathematical retrieval terms in English. Explain which observation would distinguish the explanations.",
        {"task": r["question"], "fit": info},
        Question,
    )
    catalog = {"units": {}, "methods": {}, "options": []}
    options = notebook.references(
        agent.kb,
        question.searches,
        catalog["units"],
        catalog["methods"],
        catalog["options"],
    )
    if not options:
        raise ValueError("未找到可精读的数学方法。")
    choose = notebook.ask(
        agent,
        r,
        "retrieve",
        "Select the mathematical references most relevant to the observed uncertainty. Use the first integer in each table row for indices.",
        {"diagnosis": question.model_dump(), "knowledge": options},
        Read,
        lambda v: (
            "Use only the listed indices."
            if not set(v.indices) <= set(range(len(options)))
            else ""
        ),
    )
    cards = notebook.readings(catalog, choose.indices)
    log(
        r,
        "retrieve",
        "、".join(question.searches) + " → " + "，".join(c["unit_id"] for c in cards),
    )
    idea = notebook.ask(
        agent,
        r,
        "design",
        """Design a mechanism test for cross-entropy on unseen images with 1,000 classes. The unmodified baseline uses one view. The strong comparison averages logits of the original image and its mirror. This readout benchmark fits βz and βz+γd by convex optimization, comparing them in the second fit half. β is positive and γ may have either sign.
Use measured fit evidence to derive a new per-class feature d. Explain its effect beyond temperature scaling and specify what would falsify the more complex correction. Adapt a mathematical principle from one card and state the limits of the analogy. source_index is zero-based in cards.
z is the two-view mean logit matrix minus its row maximum. u is the absolute elementwise logit difference between views. Give an exact finite [n,1000] expression for d using only z and u within each row. Specify every constant. Exclude copies of z, class-independent shifts, free parameters, truth, row indices, class names and information from other examples.
Write a concise English derivation, without implementation. The title names the hypothesis and does not claim improvement. Do not invent observations.""",
        {"fit": info, "question": question.model_dump(), "cards": cards},
        Theory,
        lambda v: "Choose a valid card index." if not 0 <= v.source_index < len(cards) else "",
    )
    card = cards[idea.source_index]
    plan = idea.model_dump()
    plan.update(
        {k: card[k] for k in ("unit_id", "unit_title", "method_id", "method_title")}
    )
    plan.update(
        source=card["relation"],
        metric="log_loss",
        margin=0.0,
        record_status=catalog["units"][card["unit_id"]].get("status"),
        prerequisite="The map fitted on the first fit half must strictly reduce mean log loss on the second fit half relative to both the original model and the uncalibrated two-view readout. The pilot must be independently reproduced.",
        baseline="Standard center-crop prediction from the original checkpoint.",
        control="Equal-weight mean of original and horizontally mirrored logits from the same checkpoint.",
    )
    return {"plan": plan, "fit": info, "search": question.model_dump(), "cards": cards}


def author(agent, r, formula, independent=False, issue=""):
    stage = "independent_code" if independent else "code"
    r["interactions"].append({"role": stage, "round": 1, "tools": [], "calls": []})
    guide = """Return only def basis(z,u): in Python. np is already available. z,u are float64 [N,1000]. z is the mean of the original and mirrored logits minus the row maximum. u is their absolute difference. Implement the given formula exactly as a finite float64 matrix d of identical shape. Use vectorized independent row operations in NumPy. Do not calibrate, modify the inputs, read other rows or use files, network or randomness."""
    guide += "\nUse keepdims=True for [N,1] row statistics. When the competitor excludes the class itself, obtain the first maximum and then the runner-up with the first position masked. Route those values back to each class without allocating [N,C,C]. Supply complete, executable code."
    return agent.program(
        r,
        [
            SystemMessage(content=BASE + "\n" + guide),
            HumanMessage(content=compact({"formula": formula, "error": issue})),
        ],
        entry="basis",
    )


def basis(source, z, u):
    """A guest sees only the given unlabelled pair. Do not execute generated code on the host."""
    code = (
        source
        + """
def experiment(data,seed):
    z,u=data['z'],data['u']
    blocks=[np.asarray(basis(z[i:i+16],u[i:i+16]),dtype=np.float64)
            for i in range(0,len(z),16)]
    return {'feature':np.concatenate(blocks,axis=0)}
"""
    )
    out = sandbox.execute(code, {"z": z, "u": u}, 0)["feature"]
    if out.shape != z.shape or not np.isfinite(out).all():
        raise ValueError("特征形状或数值不符合登记。")
    return out


def pilot(author_code, independent_code, probe):
    z, u = features(probe)
    d = basis(author_code, z, u)
    other = basis(independent_code, z, u)
    if not np.allclose(d, other, atol=1e-8, rtol=1e-7):
        raise ValueError("两份独立程序对同一公式计算结果不一致。")
    isolated = basis(author_code, z[:1], u[:1])
    if not np.allclose(d[:1], isolated, atol=1e-9, rtol=1e-7):
        raise ValueError("逐张计算与同批计算不一致。")
    if not np.ptp(d, axis=1).max() > 1e-8:
        raise ValueError("构造只产生逐行常数。")
    return float(abs(d - other).max())


def fit_candidate(values, y, d, seed):
    """Choose on the unused half of the fit split. Never use a pilot label."""
    z, _ = features(values)
    a, b = np.array_split(np.random.default_rng(seed).permutation(len(z)), 2)
    scale = estimate(z[a], y[a])
    rich = estimate(z[a], y[a], d[a])
    test = {
        "original": nll(values[b, 0].astype(float), y[b]),
        "control": nll(z[b], y[b]),
        "scale": nll(transform(z[b], d[b], scale), y[b]),
        "proposed": nll(transform(z[b], d[b], rich), y[b]),
    }
    diff = test["scale"] - test["proposed"]
    extra_se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    choice = "proposed" if diff.mean() > extra_se else "scale"
    candidate = test[choice]
    harm = candidate - test["control"]
    # A concrete failure case, from fit rows only, refutes pointwise dominance.
    witness = int(np.argmax(harm))
    return {
        "choice": choice,
        "components": {"scale": scale, "proposed": rich},
        "weights": rich if choice == "proposed" else scale,
        "holdback": {k: float(v.mean()) for k, v in test.items()},
        "extra_se": extra_se,
        "failed_examples": int((harm > 0).sum()),
        "worst_loss_difference": float(harm[witness]),
        "worst_fit_row": int(b[witness]),
        "passed": bool(
            candidate.mean() < min(test["original"].mean(), test["control"].mean())
        ),
    }


def predict(values, source, weights):
    z, u = features(values)
    if len(weights) > 1:
        d = np.concatenate(
            [
                basis(source, a, b)
                for a, b in zip(np.array_split(z, 2), np.array_split(u, 2))
            ]
        )
    else:
        d = None
    return {
        "baseline": softmax(values[:, 0].astype(float), axis=1).astype("f"),
        "control": softmax(z, axis=1).astype("f"),
        "candidate": softmax(transform(z, d, weights), axis=1).astype("f"),
    }


def assess(values, y, source, weights, card, target):
    predictions = predict(values, source, weights)
    seed = card["seed"] + (2 if target else 1)
    audit = measure.audit(predictions, y, card, "log_loss", 0.0, seed, target=target)
    audit.update(
        seed=seed,
        margin=0.0,
        top1={k: float((v.argmax(1) == y).mean()) for k, v in predictions.items()},
    )
    return predictions, audit
