"""Model-assisted tours. Statistics, observations and their rendering stay local."""

from typing import Literal

from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

from .advisor import compact
from .llm import normalize_ai_message
from .local import timestamp


class VisualBrief(BaseModel):
    title: str
    focus: str
    observations: list[str] = Field(
        min_length=1, description="Reference facts keys only. Do not generate numerical values."
    )
    caution: str
    journey: list[str] = Field(
        default_factory=list, description="One to three available tour actions in viewing order."
    )


def destinations(data):
    """A view instruction contains no sample fields. Local controls resolve the subject."""
    actions = {
        "network": {"kind": "network"},
        "neighbors": {"kind": "neighbors"},
        "uncertain": {"kind": "uncertain"},
    }
    for i, layer in enumerate(data["layers"]):
        actions[f"layer{i}"] = {"kind": "layer", "layer": layer["id"]}
        space = layer.get("space") or {}
        if space.get("depth") and space.get("pc3", 0) > 0:
            actions[f"orbit{i}"] = {"kind": "orbit", "layer": layer["id"]}
        if space.get("values"):
            actions[f"channels{i}"] = {"kind": "channels", "layer": layer["id"]}
    if any(s["predicted"] != s["actual"] for s in data["probabilities"]["samples"]):
        actions["errors"] = {"kind": "errors"}
    if data["method"]:
        actions.update({key: {"kind": key} for key in ("impact", "max_shift", "projection", "algorithm")})
        if any(
            npred["predicted"] != npred["after"].index(max(npred["after"]))
            for npred in data["probabilities"]["samples"]
        ):
            actions["flips"] = {"kind": "flips"}
    return actions


def summaries(data):
    layers = [
        {
            k: layer[k]
            for k in ("title", "operation", "dim", "parameters", "variance", "zero_rate", "mean", "std")
        }
        for layer in data["layers"]
    ]
    for summary, layer in zip(layers, data["layers"]):
        space = layer.get("space") or {}
        if space.get("pc3", 0) > 0:
            summary["variance"] = [*summary["variance"], space["pc3"]]
    card = data["card"]
    out = dict(
        model={k: card[k] for k in ("n_classes", "n_features", "input_dim", "parameters", "splits")},
        representation=layers,
        probability={k: data["probabilities"][k] for k in ("accuracy", "confidence", "entropy", "bins")},
    )
    if method := data["method"]:
        out["method"] = {
            k: method[k] for k in ("id", "title", "rank", "width", "energy", "accuracy", "changed")
        }
        out["impact"] = {
            k: method["impact"][k] for k in ("residual_mean", "tv_mean", "tv_p95", "new_errors", "repaired")
        }
    out["neighborhood"] = [
        dict(
            title=l["title"],
            **{k: l["neighborhood"][k] for k in ("agreement", "chance", "overlap", "k", "count", "ties")},
        )
        for l in data["layers"]
    ]
    return out


def visual_facts(data):
    """Render verified observations locally. The model selects keys, never numbers."""
    prob, m = data["probabilities"], data["method"]
    split = data["card"]["splits"]
    facts = {
        "shape": (
            f"Fit, diagnostic and holdout counts are {split['train']}, {split['diagnostic']} "
            f"and {split['target']}. Charts use fit and diagnostic data only."
        ),
        "readout": (
            f"Original diagnostic accuracy is {prob['accuracy']:.2%}. "
            f"Mean top-class probability is {prob['confidence']:.2%}."
        ),
        "uncertainty": f"Mean predictive entropy of the original model is {prob['entropy']:.3f} nat.",
    }
    for i, layer in enumerate(data["layers"]):
        variance = sum(layer["variance"])
        facts[f"layer{i}"] = (
            f"{layer['title']} has {layer['dim']} dimensions. The first two components explain "
            f"{variance:.2%} of fit variance. Diagnostic zero fraction is {layer['zero_rate']:.2%}."
        )
        pc3 = (layer.get("space") or {}).get("pc3")
        if pc3:
            facts[f"layer{i}"] += (
                f" The third component explains {pc3:.2%}, for a total of {variance + pc3:.2%}."
            )
    first, last = (data["layers"][i]["neighborhood"] for i in (0, -1))
    facts["neighbors"] = (
        f"On the same {first['count']} diagnostic records, same-class agreement among {first['k']} neighbors "
        f"is {first['agreement']:.2%} in the first layer and {last['agreement']:.2%} in the last. "
        f"The class-frequency expectation is {first['chance']:.2%}."
    )
    if m:
        impact = m["impact"]
        facts["impact"] = (
            f"Mean relative reconstruction error in the full space is {impact['residual_mean']:.2%}. "
            f"Probability total variation averages {impact['tv_mean']:.3%}, with a 95th percentile of {impact['tv_p95']:.3%}."
        )
        facts["errors"] = (
            f"The transformation introduced {impact['new_errors']} new errors and corrected {impact['repaired']} previous errors."
        )
        facts["change"] = (
            f"{m['title']} retained {m['rank']}/{m['width']} dimensions. Diagnostic accuracy changed from "
            f"{prob['accuracy']:.2%} to {m['accuracy']:.2%}. {m['changed']} predictions changed class."
        )
        facts["energy"] = f"{m['title']} retained {m['energy']:.2%} of the centered representation energy."
    return facts


def visualize(client, data, question):
    stats = summaries(data)
    targets = destinations(data)

    @tool
    def inspect_view(
        view: Literal["model", "representation", "probability", "method", "impact", "neighborhood"],
    ):
        """Read aggregate PCA variance, activation statistics or diagnostic performance for a view. Fractions lie between zero and one."""
        return stats.get(view, {"available": False})

    messages = [
        SystemMessage(
            content="""You guide researchers through AutoReRep visualizations. Use inspect_view first to read one or more views relevant to the question. Explain what a user should inspect and give the most important interpretive limit. Write user-facing text in English regardless of interface language.
You see aggregates only. Do not claim visible clusters, individual behavior, causality or holdout verification. model describes structure, representation summarizes layer activations, probability covers only the original uncompressed model, method.accuracy is post-compression diagnostic accuracy and changed counts changed class predictions.
variance gives explained fit variance for up to three principal components. neighborhood tracks up to 400 common diagnostic cases in the original representation space. overlap measures shared neighbors with the previous layer and ties counts equal-distance boundary cases. impact reports full-space relative reconstruction error and total variation, half the L1 distance between probability vectors. Similar two-dimensional projections alone cannot establish unchanged full-space representations or predictions."""
        ),
        HumanMessage(content=compact(dict(question=question, available=list(stats)))),
    ]
    steps, tokens = [], 0
    response = normalize_ai_message(client.bind_tools([inspect_view]).invoke(messages))
    tokens += (response.usage_metadata or {}).get("total_tokens", 0)
    messages.append(response)
    for call in response.tool_calls:
        view = call["args"].get("view")
        if view in stats:
            steps.append(view)
            result = inspect_view.invoke({"view": view})
        else:
            result = {"available": False}
        messages.append(ToolMessage(content=compact(result), tool_call_id=call["id"]))
    if not steps:
        raise ValueError("模型未读取可用视图，请换一个具体问题重试。")
    facts = visual_facts(data)
    messages.append(
        HumanMessage(
            content="""Return JSON with a brief title and a focus stating what to inspect. Use caution for the limits. Do not reproduce numerical values or infer causality. observations contains one to four keys from facts, including change for compression.
Plan one to three ordered journey actions from the available keys. network shows architecture. For layer index N use layerN for a 2D projection, orbitN for 3D PCA or channelsN for parallel coordinates. Prioritize the requested view. Only the research site allows channel comparison against its reconstructed projection after an experiment. Do not infer individual channel values.
neighbors tracks the same cases across layers. uncertain highlights low confidence, errors original misclassifications, impact full-space distortion, max_shift the largest displayed probability change, flips changed classes, projection the projection matrix and algorithm the steps. The device selects individual cases.
Available keys: """
            + compact(list(targets))
            + ". Research site: "
            + next(
                (
                    f"layer{i}"
                    for i, layer in enumerate(data["layers"])
                    if layer["id"] == data["card"]["site"]
                ),
                "unknown",
            )
            + ". facts="
            + compact(facts)
            + compact(VisualBrief.model_json_schema())
        )
    )
    result = normalize_ai_message(
        client.bind(response_format={"type": "json_object"}).invoke(messages)
    )
    tokens += (result.usage_metadata or {}).get("total_tokens", 0)
    brief = VisualBrief.model_validate_json(
        result.text if isinstance(result.content, list) else result.content
    )
    keys = list(dict.fromkeys(k.removeprefix("facts.") for k in brief.observations))
    if "change" in keys:
        keys.insert(0, keys.pop(keys.index("change")))
    refs = [facts[k] for k in keys if k in facts][:4]
    if not refs:
        raise ValueError("模型未引用有效图表统计。")
    actions = [targets[k] for k in dict.fromkeys(brief.journey) if k in targets][:3]
    return dict(
        **brief.model_dump(exclude={"journey", "observations"}),
        observations=refs,
        actions=actions,
        views=list(dict.fromkeys(steps)),
        usage={"requests": 2, "tokens": tokens},
        time=timestamp(),
        question=question,
    )
