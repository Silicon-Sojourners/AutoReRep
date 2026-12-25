"""Assemble an inspectable paired training experiment. Never execute supplied code in the host."""

from pathlib import Path
from typing import Literal
import numpy as np
from pydantic import BaseModel, Field
from ..local import save_json


class Schedule(BaseModel):
    optimizer: Literal["Adam", "SGD"]
    lr: float = Field(gt=0, le=0.2, allow_inf_nan=False)


CONTRACT = """For this fixed numerical training route all arms initialize identically, take task.epochs full-batch steps with the same optimizer and learning rate, and update all layers. model_shape describes the network. In a single layer h=z. Two layers use a ReLU hidden state and a linear output. checkpoint supplies W0,b0 and possibly W1,b1. declared uses the given shape with seeded initialization. default has 64 hidden units. Use original input scale.
Classification uses mean cross-entropy and softmax predictions. Regression and restoration use elementwise mean squared error and linear outputs. Baseline optimizes only the base loss. Derive distinct differentiable scalar penalty(arm,h,z,y,x) terms for candidate and matched control from an inspected principle. State coefficients, centering, normalization, diagonal inclusion, reduction axes, roots, stability terms and inputs. Only the shared Adam or SGD with PyTorch defaults, zero weight decay and shared lr can vary. Preserve the training and prediction protocol.
initial_scale summarizes observed fit initialization for unit checks. Justify one mechanistically necessary scalar probe on step-zero fit h,z,y,x. Do not copy an observed statistic, infer a guaranteed threshold or use performance. Both penalties need nonzero gradients at the start. Recompute centers, variances and similarities with full differentiation at every step. The host checks total derivatives by central differences. Avoid detach, discontinuous selection, stochastic transforms, cross-step caches and unstable derivatives. Match computational strength while replacing one mechanism. In restoration x, y and z may differ."""
PROGRAM = """Implement only the two registered functions in Python. Return source without Markdown. Use torch and math, including torch.nn.functional. Follow h.device and dtype. Avoid mutation, external data, file access, printing and side effects.
def penalty(arm,h,z,y,x): Return a scalar tensor including all coefficients but excluding the base loss. arm is candidate or control. Keep the full derivative path without detaching or converting to Python numbers.
def prerequisite(h,z,y,x): Return the measured scalar tensor at initialization, before threshold comparison.
x, h and z are float64 matrices of current fit inputs, hidden states and raw linear predictions. For a single layer h=z. Classification y is a zero-based long vector. Other y tensors are float64 [n,d] with d=1 for regression. For restoration x is corrupted and y is clean. Leave training and evaluation to the host."""


def assemble(card, plan=None, body=""):
    if not card.get("epochs"):
        raise ValueError("缺少训练轮次，请提供原始训练配置。")
    config = dict(
        task=card["task"],
        layers=[b for a, b in card.get("model_shape", [])],
        device=card["device"],
        epochs=card["epochs"],
        classes=card["n_classes"],
    )
    if plan is None:
        config["inspect"] = True
    else:
        config.update(Schedule.model_validate(plan["schedule"]).model_dump())
        if "threshold" in plan:
            config.update(operator=plan["operator"], threshold=plan["threshold"])
    driver = Path(__file__).with_name("_train.py").read_text(encoding="utf8")
    return body.strip() + "\n\nCONFIG = " + repr(config) + "\n\n" + driver


def native_inputs(trace):
    """Old traces reported ingress size in fit_rows, without measuring coverage."""
    return (
        trace.get("fit_input_rows", trace.get("fit_rows")),
        trace.get("validation_input_rows", trace.get("validation_rows")),
    )


def valid_coverage(trace, *, allow_legacy=False):
    n, v = native_inputs(trace)
    if type(n) is not int or n <= 0 or type(v) is not int or v < 0:
        return False
    fields = {"fit_input_rows", "validation_input_rows", "fit_coverage", "forward_rows"}
    if not fields.intersection(trace):
        return allow_legacy
    if not fields.issubset(trace) or "fit_rows" not in trace or "validation_rows" in trace:
        return False
    total, seen = trace["forward_rows"], trace["fit_rows"]
    if type(total) is not int or total < max(1, trace.get("batches", 1)):
        return False
    if trace["fit_coverage"] == "unverified":
        return seen is None
    return (
        type(seen) is int and 0 < seen <= min(n, total)
        and trace["fit_coverage"] == ("complete" if seen == n else "partial")
    )


def coverage_summary(trace):
    n, v = native_inputs(trace)
    summary = f"传入训练 {n} 例、内部验证 {v} 例。"
    if valid_coverage(trace) and trace["fit_rows"] is not None:
        summary += f"训练前向累计去重 {trace['fit_rows']}/{n} 例。"
    else:
        summary += "训练覆盖未核实。"
    if "forward_rows" in trace:
        summary += f"训练前向含重复共 {trace['forward_rows']} 行。"
    return summary


def receive(root, r, raw, formal):
    epochs = r["card"]["epochs"]
    curves = raw.pop("curves", None)
    bridge = r.get("lab", {}).get("takeover")
    learned = {k[8:]: raw.pop(k) for k in list(raw) if k.startswith("learned_")}
    if bridge and formal:
        from .takeover import unpack

        learned = unpack(raw)
    if not bridge:
        layers = r["model_shape"] or [
            [r["card"]["n_features"], 64],
            [
                64,
                r["card"]["n_classes"]
                or (
                    1 if r["card"]["task"] == "regression" else r["card"]["n_features"]
                ),
            ],
        ]
        shapes = {
            f"{k}{i}": s
            for i, (a, b) in enumerate(layers)
            for k, s in (("W", (a, b)), ("b", (b,)))
        }
        if {k: v.shape for k, v in learned.items()} != shapes:
            raise ValueError("训练权重或损失轨迹不完整。")
    native = None
    if bridge and bridge.get("native"):
        from .takeover import _read_json

        native = _read_json(raw.pop("native_records"))
        curves = _read_json(raw.pop("native_curves"))
        if len(curves) != 3:
            raise ValueError("未取得三臂原生轨迹。")
        for arm, values in zip(("candidate", "baseline", "control"), curves):
            record = native[arm]
            if not (
                1 <= record["epochs"] == len(values) - 1 <= epochs
                and record["steps"] > 0
                and record["backward"] > 0
                and bridge["entry"] in record["calls"]
                and valid_coverage(record)
                and native_inputs(record) == native_inputs(bridge["native_trace"])
                and (not bridge.get("preserve_fit") or (
                    record["fit_input_rows"] == r["card"]["splits"]["fit"]
                    and record["validation_input_rows"] == r["card"]["splits"].get("validation", 0)
                ))
                and (arm == "baseline" or record["interventions"] > 0)
                and np.isfinite(values).all()
            ):
                raise ValueError("原生训练轨迹与登记不符。")
        curves = [np.asarray(c, dtype=float) for c in curves]
    elif curves is None or curves.shape != (3, epochs + 1):
        raise ValueError("训练权重或损失轨迹不完整。")

    if not np.allclose([c[0] for c in curves], curves[0][0], rtol=1e-12, atol=1e-12):
        raise ValueError("三臂初始损失不一致。")

    def metric(key):
        x = raw.get(key)
        if x is None or x.size != 1 or not np.isfinite(x).all():
            raise ValueError("缺少有限的训练诊断 " + key)
        return float(x.item())

    if metric("min_gradient") <= 1e-12:
        raise ValueError(
            "候选或控制项在初始点梯度退化。检查是否引用冻结的自身、返回常量或定义恒零。"
        )
    if (
        not all(np.isfinite(c).all() for c in curves)
        or not 0 <= metric("gradient_error") <= 1e-5
    ):
        raise ValueError(
            f"干预项导数与中心差分不符（最大归一化误差 {metric('gradient_error'):.5g}，要求不超过 1e-5）。检查硬阈值、极小奇异值、原地修改与数值稳定性。"
        )
    if bridge and (
        metric("min_update") <= 0
        or metric("update_norm") <= 0
        or metric("parameters") != bridge["parameters"]
        or metric("component_parameters") < 0
    ):
        raise ValueError("工程训练未更新原始参数，或参数计数不符。")
    if bridge:
        plan = formal["plan"] if formal else r["lab"]["trials"][-1]["plan"]
        failure = metric("counterexample_value")
        if "counterexample_expected" in plan and not np.isclose(
            failure, plan["counterexample_expected"], rtol=1e-7, atol=1e-12
        ):
            raise ValueError("同形反例的实测值与登记值不一致。核对归一化和边界，不能更换反例或阈值。")
        raw.pop("counterexample_value")
        if (
            failure >= plan["threshold"]
            if plan["operator"] == ">="
            else failure <= plan["threshold"]
        ):
            raise ValueError("登记的反例未能使前提失败。")
        if (
            "calibration_rows" in plan
            and metric("calibration_rows") != plan["calibration_rows"]
        ):
            raise ValueError("校准范围与方案不一致。")
    if not formal:
        return
    name = formal["id"]
    path = root / "training"
    path.mkdir(exist_ok=True)
    # Another invocation on the untouched panel must use the very same trained model.
    if name == "T1":
        with np.load(
            path / (r["lab"]["selected"] + ".npz"), allow_pickle=False
        ) as first:
            if set(first.files) != set(learned) or any(
                not np.array_equal(first[k], v) for k, v in learned.items()
            ):
                raise ValueError("留出验证训练权重与所选诊断模型不一致。")
    np.savez(path / (name + ".npz"), **learned)
    details = dict(
        device=r["card"]["device"],
        parameters=sum(x.size for x in learned.values()),
        epochs=len(curves[0]) - 1,
        loss_start=float(curves[0][0]),
        loss_end=float(curves[0][-1]),
        losses=curves[0].tolist(),
        curves=dict(
            zip(("candidate", "baseline", "control"), [c.tolist() for c in curves])
        ),
        gradient_error=metric("gradient_error"),
        min_gradient=metric("min_gradient"),
        gpu_peak_mb=metric("gpu_peak_mb") if r["resources"]["gpu"] else None,
        objective="mean CE"
        if r["card"]["task"] == "classification"
        else "mean squared error",
        schedule=formal["plan"]["schedule"],
    )
    if bridge:
        details.update(
            parameters=bridge["parameters"],
            calibration_rows=int(metric("calibration_rows")),
            counterexample_value=failure,
            component_parameters=int(metric("component_parameters")),
            objective=bridge["objective"],
            update_norm=metric("update_norm"),
            min_update=metric("min_update"),
            mode=formal["plan"]["mode"],
            site=formal["plan"]["site"],
        )
    if native:
        details.update(native=native, epochs_budget=epochs)
    r["lab"].setdefault("training", {})[name] = details
    summary = name + ".training.json"
    save_json(root / summary, details)
    if summary not in formal["files"]:
        formal["files"].append(summary)
