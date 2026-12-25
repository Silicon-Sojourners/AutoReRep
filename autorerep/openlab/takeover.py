"""Bind actual local project code to the experiment contract. No project imports in the host."""

from __future__ import annotations

import ast
import json
import math
import re
import symtable
from textwrap import indent
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from ..advisor import ModelUnavailable
from ..local import save_json
from ..materials.torch_project import payload
from . import sandbox, project
from .native import NATIVE_CONTRACT as NATIVE_CONTRACT


class Binding(BaseModel):
    entry: str
    recipe: str
    reason: str
    objective: str
    batch_size: int = Field(ge=1, le=65536)
    shuffle: bool
    source: str = Field(min_length=30, max_length=10000)


class Operator(BaseModel):
    site: str
    mode: Literal["activation", "objective", "gradient"]
    calibration: Literal["none", "probe", "fit"]
    source_use: Literal["operator", "analogy"]
    counterexample: str = Field(
        min_length=5,
        description="Provide a finite input of identical shapes that strictly falsifies the exact registered prerequisite. Specify the values and measurement without changing the operator or threshold.",
    )
    principle: str
    invention: str


BIND = """Read the original module declarations, training calls, signatures and input shapes. Produce a minimal Python binding to the original model using allowed_modules. Choose the actual constructor, factory or instance observed in the code. Preserve the initial architecture, widths and configured defaults so subsequent interventions are attributable. Keep unverified assumptions separate from observations.
source may import torch and math and defines four functions:
def build_model(project): Load a project module via project("module.name") and return its original nn.Module. Do not run training or read files here. The host manages seeding, dtype, device and optional strict checkpoint loading.
def predict(model,x): Restore the shape required by the real forward function from float64 [N,n_features] inputs. Return primary raw logits or continuous predictions of shape [N,outputs]. Preserve precision and gradients without softmax, mode changes, no_grad or detach. Select the appropriate item from tuple outputs.
def base_loss(z,y): Return the original differentiable scalar objective. Classification y is a long vector. Continuous targets match z.
def make_optimizer(params): Use the original torch.optim recipe with the provided parameters, actual momentum, learning rate and weight decay. Never invent a missing training recipe or silently simplify one.
If the original project schedules per epoch, define make_scheduler(optimizer,epochs) too. The host calls step once after each epoch. Supply the real batch size and shuffle setting. For full-batch training use the fit size.
Report entry as module.model, name the base loss in objective and explain in English which recipe details are verified and which adaptations are necessary. The same binding serves all arms. Leave evaluation and state management to the host. Repair interface errors without switching projects."""

CONTRACT = """The registered comparison uses the original PyTorch model and training recipe in task.project. Baseline remains unchanged. Candidate and control share the initial state, data order, optimizer and training conditions. Inspect measured layers, training signals and competing explanations before choosing a mechanism. Distinguish output shape without a batch dimension from the actual weights list. Do not assign spatial or temporal meaning to an axis without evidence. Use exact layer names.
Investigate evidence across layers where available. This component API registers a precise insertion site for a controlled comparison. Derive a new mathematical operation or adapt a principle from the inspected sources. Explain the principle, your invention and what evidence would contradict it. Use source_use=operator only when the mathematical core is implemented. Otherwise use analogy. Compare nontrivial formulas with one meaningful difference, comparable strength and matched new parameter counts when applicable.
Mode activation replaces the existing module output h by f(h) during training and inference. Subsequent nonlinearities and residual paths already exist. Preserve shape and independence across examples. Mode objective adds one differentiable scalar f(h,z,y,x) to the original loss, including all coefficients. h is the selected activation, z the raw output, y the training target and x the flattened original batch. Mode gradient transforms each trainable site parameter gradient with ndim>=2 by f(g,w) before the optimizer step. Use the same shape as g, current weights w and no new parameters. Select a site containing trainable matrices for this mode.
Specify numerical constants, shapes, reduction axes, mean denominators and stabilization terms. Require deterministic differentiable behavior with nonzero initial effect in both interventions. Exclude random ablations, evaluation-dependent fitting, hard discrete branches, detached paths, cross-step caches and undeclared hyperparameter searches. Epoch-zero observations measure the same unmodified initialization. Later training curves are sample-weighted base loss without the added term.
Register one task-relevant necessary condition measured on probe_rows fit examples with the initial model in eval mode. Use h,z,y,x and, only for gradient, g0 and w0. These are the gradient of the base loss on that prefix and the corresponding first site matrix. Both are aggregated parameter tensors with matching shapes and no sample dimension. The probe reports a numerical scalar independent of outcomes. Give a justified threshold, scale and direction without tuning to pilot, diagnostic, target or already observed measurements.
Separate three populations. prerequisite sees probe_rows only. forward sees the current batch. Calibration is a single registered step shared by both arms. none defines no calibration function. probe defines calibrate(self,h,z,y,x,g0,w0) on the prefix. fit defines fit_inputs(self,x,y) on the whole training subset without h,z or gradients. Never mix the two. Register fixed constants as buffers. A method may return None when the arm has no calibration to perform.
Provide a finite, admissible same-shape counterexample where the identical inequality strictly fails. Avoid undefined arithmetic, artificial clipping and vacuous conditions. The host runs split isolation, prerequisite testing, derivative checks, training and independent scoring."""

CODE = """Return complete Python source for the registered intervention component only. The external worker owns the original model, training and evaluation. Component imports are torch and math. Use tensor operations without side effects, file access, reflection, subprocesses or network access.
def make_component(arm, shape): Return a torch.nn.Module for arm candidate or control. shape excludes the batch axis. Match plan.mode and site_contract. Activation forward(self,h) returns the same shape, with x as an additional argument only if authorized by the site contract. Objective forward(self,h,z,y,x) returns a scalar additive penalty. Gradient forward(self,g,w) returns a replacement gradient of matching shape. Include the exact registered coefficients and reductions.
def prerequisite(h,z,y,x,g0,w0): Accept all six positional arguments and return the measured scalar torch.Tensor before thresholding. Only gradient mode supplies g0,w0. These are parameter-shaped tensors without a batch dimension, distinct from h. Otherwise both are None.
def counterexample(h,z,y,x,g0,w0): Return a tuple (h2,z2,y2,x2,g02,w02) implementing the registered finite counterexample. Preserve shapes, dtypes, device, unused inputs and None. The host applies the same prerequisite. Do not return a scalar or branch to force a result.
During probing h is [N,*shape], x is two-dimensional and z is [N,outputs]. Classification y is long [N]. Other y matches z. Floating probe data are float64 on their assigned device. Keep the derivative path, avoid randomness, input mutation and printing. Implement both arms."""


def _driver(native=False):
    files = ("_inner.py", "discovery.py", "_signals.py", "_native.py") if native else ("_engine.py",)
    return "\n\n".join(
        Path(__file__).with_name(name).read_text(encoding="utf8") for name in ("_paired.py", *files)
    )


def _cfg(r, bridge):
    card = r["card"]
    if not card.get("epochs"):
        raise ValueError("缺少训练轮次，请提供原始训练配置。")
    return dict(
        task=card["task"],
        device=card["device"],
        epochs=card["epochs"],
        outputs=card["n_classes"] or (1 if card["task"] == "regression" else card["n_features"]),
        objective=bridge["objective"],
        batch_size=bridge["batch_size"],
        shuffle=bridge["shuffle"],
    )


def _program(bridge, cfg, body=""):
    component = ""
    if body:
        # Component helpers live in a separate lexical scope from the original recipe.
        component = (
            "def _component_factory():\n"
            + indent(body.strip(), "    ")
            + "\n    return make_component,prerequisite,counterexample\nmake_component,prerequisite,counterexample = _component_factory()\n"
        )
    native = bridge.get("native", False)
    if native:
        cfg.update(
            model_class=bridge["model_class"],
            entry=bridge["entry"],
            inner=bridge["inner"],
            preserve_fit=bridge.get("preserve_fit", False),
        )
        if cfg.get("inspect"):
            cfg["reconstruct_input"] = bool(bridge.get("reconstruct_input"))
    extra = (
        "_dynamics.py" if cfg.get("short_steps")
        else "counterfactual.py" if cfg.get("patch_sites")
        else None
    )
    return (
        bridge["source"].strip()
        + "\n\n"
        + component
        + "\nCONFIG = "
        + repr(cfg)
        + "\n\n"
        + _driver(native)
        + ("\n\n" + Path(__file__).with_name(extra).read_text("utf8") if extra else "")
    )


def assemble(run, plan, body):
    bridge = run["lab"]["takeover"]
    cfg = _cfg(run, bridge)
    if plan.get("condition_on_input"):
        if not bridge.get("native") or plan["mode"] != "activation":
            raise ValueError("仅原生项目的激活干预可读取本次前向输入。")
        cfg["condition_on_input"] = True
    cfg["max_state"] = _capacity(run)
    cfg["calibration"] = plan["calibration"]
    cfg.update({k: plan[k] for k in ("mode", "site", "operator", "threshold")})
    return _program(bridge, cfg, body)


def _capacity(run):
    card = run["card"]
    rows = max(card["splits"].values())
    outputs = card["n_classes"] or (1 if card["task"] == "regression" else card["n_features"])
    return sandbox.MAX_PROJECT_OUTPUT - 3 * rows * outputs * 8 - 2**20


def _snapshot(root, r):
    private = root / "private"
    snap = private / "project-inputs.npz"
    if not snap.is_file():
        if "takeover" in r["lab"]:
            raise ValueError("缺少原工程快照，不能重新初始化。")
        inputs = payload(private)
        if ("project_weights" in inputs) != bool(r["torch_project"].get("checkpoint")):
            raise ValueError("声明的工程权重与本地文件不一致。")
        loader = Path(__file__).with_name("_modules.py").read_bytes()
        np.savez(snap, loader=np.frombuffer(loader, dtype=np.uint8), **inputs)
    with np.load(snap, allow_pickle=False) as saved:
        inputs = dict(saved)
    if ("project_weights" in inputs) != bool(r["torch_project"].get("checkpoint")):
        raise ValueError("原工程快照权重缺失或多余。")
    return inputs.pop("loader").tobytes().decode("utf8"), inputs


def execute(root, r, source, arrays, *, save_state=False, reconstruct_input=False):
    opts = project.runtime_options(r["resources"])
    if opts["location"] != "local" or not opts["torch"]:
        raise ValueError("工程源码仅可进入本机 PyTorch 容器。")
    loader, staged = _snapshot(root, r)
    inputs = {**arrays, **staged}
    bridge = r.get("lab", {}).get("takeover", {})
    reconstruct_input = reconstruct_input or bridge.get("reconstruct_input")
    if reconstruct_input:
        inputs["y_train"] = inputs["X_train"].copy()
    if r.get("use_native") and r["card"].get("splits", {}).get("validation"):
        with np.load(root / "private" / "validation.npz", allow_pickle=False) as val:
            inputs["X_valid"] = val["X"]
            inputs["y_valid"] = inputs["X_valid"].copy() if reconstruct_input else val["y"]
    if save_state:
        inputs["save_state"] = np.array(1)
    return sandbox.execute(
        loader + "\n\n" + source,
        inputs,
        r["seed"],
        resources=opts,
        project_state=save_state,
    )


PATCH_CONTRACT = """patch tests a fit-prefix counterfactual on the same trained model. Predict what would distinguish alternative mechanisms under repair and reverse corruption. Choose one or several exact observed layer names in sites. In code define def contrast(x): using torch and math. Return a deterministic, interpretable, preferably label-preserving perturbation with the flattened input's shape, dtype and device. Optionally define def project(name,h,other): returning an increment to h. The default other-h swaps the activation with that for the matched input. Operate per example without labels. Separate and joint tests are available. In the joint run later layers see upstream changes.
forward.benefit equals perturbed loss minus repaired loss. reverse.benefit equals original loss minus reverse-patched loss, so damage has negative sign. advantage subtracts the mean equal-norm random-direction control benefit. Check half_benefits and, where applicable, accuracy and margins. State ambiguities when the perturbation is ineffective or predictions conflict. Responses localize the tested effect without proving cause or generalization."""

DYNAMICS = """dynamics replays a short training branch from identical initial parameters, randomness, batches and optimizer state. warmup updates precede branching and steps follow it. Their sum cannot exceed observed updates. Predict measurable changes in base loss, gradients or updates. Interpret only as fit evidence.
observe may perform seeded perturbation and derivative diagnostics. Training transformations must be deterministic and use the supplied dtype and device. Never reset the seed or invent a sample axis for parameters.
Provide the function for your chosen mode only. arm is candidate or control. torch and math are available. For activation use def transform(arm,h,x): returning a same-shape per-example activation, where x is a flattened batch. For objective use def transform(arm,h,z,y,x): returning an additional scalar tensor with y as training targets and z as raw predictions. For gradient use def transform(arm,g,w): returning the same shape for every trainable matrix of at least two dimensions at the selected site. Leave the loop and optimizer to the original training entry.
trajectory.loss measures the current batch base objective, gradient the tensor given to the optimizer and update the actual parameter change. cosine and relative compare direction and difference norms to the same baseline step. Null means unobserved. Final loss uses a fixed fit prefix. benefit is baseline loss minus arm loss. learned_benefit removes the activation operator after training. inference_benefit installs it only at inference on the baseline. interaction_benefit subtracts training-only and inference-only benefit from their joint benefit. activation_rms measures change after removing the operator, output_rms measures change with it installed."""


class SketchError(ValueError):
    """A local authoring diagnostic, independent of the project and raw data."""


def mechanism_issue(body, *, observe=False, mode="activation", patch=False):
    """Validate the numerical sketch before starting a guest."""
    try:
        tree = ast.parse(body)
        symbols = symtable.symtable(body, "transform", "exec")
    except SyntaxError as exc:
        return f"Python syntax error in probe on line {exc.lineno}, column {exc.offset}. {exc.msg[:100]}"
    functions = [s for s in tree.body if isinstance(s, ast.FunctionDef)]
    name = "observe" if observe else "transform"
    args = {
        "activation": "arm,h,x",
        "objective": "arm,h,z,y,x",
        "gradient": "arm,g,w",
    }.get(mode)
    if observe:
        args = "model,x,y,h,z,g"
    if patch:
        name, args = "contrast", "x"
    if not args:
        return "Choose activation, objective or gradient."
    signatures = {name: args}
    if patch and len(functions) > 1:
        signatures["project"] = "name,h,other"
    if len(functions) != len(signatures) or {fn.name for fn in functions} != signatures.keys():
        if patch:
            return "Define contrast(x) and optionally project(name,h,other)."
        return f"Define exactly one top-level function {name}({args})."
    for fn in functions:
        args = signatures[fn.name]
        if (
            [a.arg for a in fn.args.args] != args.split(",")
            or fn.args.posonlyargs
            or fn.args.kwonlyargs
            or fn.args.kwarg
            or fn.args.vararg
            or fn.args.defaults
            or fn.decorator_list
            or any(not isinstance(s, (ast.Import, ast.ImportFrom, ast.FunctionDef)) for s in tree.body)
        ):
            return f"At the top level provide only imports and def {fn.name}({args}) without decorators or extra parameters."
    forbidden = {
        "load",
        "save",
        "open",
        "from_file",
        "hub",
        "ops",
        "serialization",
        "package",
        "os",
        "sys",
        "set_grad_enabled",
        "set_default_device",
        "seed",
        "initial_seed",
        "use_deterministic_algorithms",
    }
    if not observe:
        forbidden.update(
            {
                "manual_seed",
                "backward",
                "rand",
                "randn",
                "rand_like",
                "randn_like",
                "randperm",
                "randint",
                "bernoulli",
            }
        )
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.ClassDef)):
            return "A probe cannot define classes or reference external variables."
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = (
                [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
            )
            if any(m not in {"math", "torch", "torch.nn.functional"} for m in modules) or (
                isinstance(node, ast.ImportFrom) and (node.level or node.module == "torch")
            ):
                return f"Unsupported import on line {node.lineno}. Use import torch, import torch.nn.functional as F or import math. Do not import numpy."
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_") or node.attr in forbidden
        ):
            reason = (
                "Use reproducible tensor operations on the fit prefix in observe."
                if observe
                else "Branching and measured operators require determinism. No random draws, reseeding or backward calls. Restrict randomized exploration to observe."
            )
            return f"Unsupported {node.attr[:60]} on line {node.lineno}. {reason}"
    allowed = {
        "torch",
        "math",
        "range",
        "int",
        "float",
        "len",
        "min",
        "max",
        "abs",
        "sum",
        "zip",
        "tuple",
        "list",
        "enumerate",
        "round",
        "bool",
        "dict",
        "isinstance",
    }
    if observe:
        allowed.update({"predict", "sorted", "any", "all", "map", "str", "set", "slice"})
    allowed.update(s.get_name() for s in symbols.get_symbols() if s.is_imported())
    stack = [symbols]
    while stack:
        table = stack.pop()
        for s in table.get_symbols():
            if s.is_global() and s.is_referenced() and s.get_name() not in allowed:
                if observe:
                    return f"Unavailable variable {s.get_name()}. Use the six function arguments, torch, math and predict(model,x)."
                return f"Unavailable variable {s.get_name()}. Use {args}, torch, math and local calculations only."
        stack.extend(table.get_children())
    return ""


_ARMS = ("candidate", "control", "a_only", "b_only")
_PAIR_FAILURES = {
    "unpaired initial model state": "初始参数或缓冲区不匹配",
    "unpaired warmup": "预热后的参数或缓冲区不匹配",
    "different training minibatches": "训练输入或批次顺序不同",
    "different minibatch targets": "训练目标或顺序不同",
    "unpaired RNG": "随机状态不同",
    "unpaired optimizer": "优化器、学习率或初态不同",
    "unpaired steps": "原工程提前结束或分支更新数不一致",
    "unpaired batches by step": "每次优化器更新的训练批次数或目标批次数不同",
    "unpaired batches": "前向或目标批次数不同",
}


def _fit_tool(root, r, fit, site, body, kind, arms=(), steps=0, warmup=0, mode="activation", sites=()):
    bridge = r["lab"]["takeover"]
    signals = bridge.get("fit_signals", {})
    if not bridge.get("native") or "loss" not in signals or signals["rows"] < 2:
        raise SketchError("缺少原工程训练后拟合信号或可分半的训练样本。")
    if not set(sites or (site,)) <= {layer["name"] for layer in bridge["layers"]}:
        raise SketchError("数值探针只能使用已观测到的原工程层。")
    if issue := mechanism_issue(body, observe=kind == "observation", mode=mode, patch=kind == "patch"):
        raise SketchError(issue)
    if kind in ("mechanism", "dynamics") and (not arms or not set(arms) <= set(_ARMS)):
        raise SketchError("请选择 candidate、control、a_only、b_only 中的非空子集。")
    cfg = dict(
        **_cfg(r, bridge),
        inspect=True,
        mechanism_site=site,
        sketch=body,
        arms=tuple(a for a in _ARMS if a in arms),
        observe=kind == "observation",
    )
    if kind == "patch":
        cfg["patch_sites"] = tuple(sites)
    if kind == "dynamics":
        if type(steps) is not int or steps < 1:
            raise SketchError("训练步数应为正整数。")
        available = bridge["native_trace"]["steps"]
        if type(warmup) is not int or not 0 <= warmup < available:
            raise SketchError(f"warmup 需为 0 到 {available - 1} 之间的整数。")
        cfg.update(
            short_steps=min(steps, available - warmup),
            warmup=warmup,
            mode=mode,
            condition_on_input=mode == "activation",
            trace_bytes=r["resources"]["memory_mb"] * 1024**2 // 4,
        )
    try:
        raw = execute(root, r, _program(bridge, cfg), {"X_train": fit["X"], "y_train": fit["y"]})
    except sandbox.SandboxError as exc:
        if kind == "dynamics":
            for word, problem in _PAIR_FAILURES.items():
                if word in str(exc):
                    raise SketchError("训练分叉无法配对，" + problem + "。") from None
        raise
    result = _read_json(raw[kind])
    if kind != "dynamics" and (
        result["replay_steps"] != bridge["native_trace"]["steps"]
        or result["rows"] != signals["rows"]
        or result["target"] != signals["target"]
        or not math.isclose(result["baseline_loss"], signals["loss"], rel_tol=1e-8, abs_tol=1e-12)
    ):
        raise SketchError("原工程重演与初次试运行的训练步数、拟合样本或实测损失不一致。")
    return dict(**result, peak_mb=float(raw.get("gpu_peak_mb", 0.0)))


def probe_mechanism(root, r, fit, site, body, arms=_ARMS):
    """Replay exactly one native fit. All chosen sketches use its returned state."""
    return _fit_tool(root, r, fit, site, body, "mechanism", arms)


def observe_fit(root, r, fit, site, body):
    """Evaluate an Agent-authored measurement on the trained inner-fit prefix only."""
    return _fit_tool(root, r, fit, site, body, "observation")


def probe_patch(root, r, fit, sites, body):
    """Run paired activation interventions after a single unchanged native fit."""
    if not sites or isinstance(sites, str) or len(set(sites)) != len(sites):
        raise SketchError("sites 应为互不重复的实测层名列表，至少选择一层。")
    return _fit_tool(root, r, fit, sites[0], body, "patch", sites=sites)


def probe_dynamics(
    root, r, fit, site, body, steps=5, arms=("candidate", "control"), *, mode="activation", warmup=0
):
    """Matched replays of the original entry, optionally branching after warmup."""
    return _fit_tool(root, r, fit, site, body, "dynamics", arms, steps, warmup, mode)


def _bindings_valid(b, names=None):
    try:
        tree = ast.parse(b.source)
    except SyntaxError:
        return "source must contain valid Python function definitions."
    fns = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    missing = {"build_model", "predict", "base_loss", "make_optimizer"} - fns
    if missing:
        return "Add the missing functions: " + str(sorted(missing))
    if any(not isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef)) for n in tree.body):
        return "Only imports and binding functions are allowed at the top level."
    if any(
        isinstance(c, ast.Attribute)
        and c.attr in {"eval", "train", "no_grad", "detach", "inference_mode"}
        for c in ast.walk(tree)
    ):
        return "The host controls mode and gradients. Remove train/eval/no_grad/detach from predict."
    modules = [
        c
        for c in ast.walk(tree)
        if isinstance(c, ast.Call) and getattr(c.func, "id", None) == "project"
    ]
    if not modules:
        return "Load the original project through project('actual_module_name')."
    issues = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imports = [alias.name for alias in n.names]
        elif isinstance(n, ast.ImportFrom):
            imports = [n.module or ""]
        else:
            continue
        if any(m.split(".")[0] not in {"torch", "math"} for m in imports):
            issues.append("Only import torch or math. Load original modules via project().")
            break
    if names and any(
        len(c.args) != 1 or getattr(c.args[0], "value", None) not in names for c in modules
    ):
        issues.append(
            "Use a literal module name from the manifest in project(). Do not construct or invent package names. Available modules and classes: "
            + str(names)
        )
    if any(
        isinstance(c, ast.Attribute)
        and c.attr in {"float32", "float16", "bfloat16", "half", "float"}
        for c in ast.walk(tree)
    ):
        issues.append("Inputs and the model are float64. Remove downcasts.")
    return " ".join(issues)


def safe_error(exc):
    # Never send an arbitrary traceback or value from a project to the remote model.
    text = str(exc)
    if isinstance(exc, SketchError):
        return text[:300]
    for phrase, hint in (
        (
            "size mismatch",
            "Matrix or vector inner dimensions disagree. Gradients and weights have no batch axis. Align rowwise and global reductions.",
        ),
        ("mat1 and mat2 shapes", "Check inner dimensions and weight orientation. Parameter gradients have the same shape as the corresponding weights."),
        ("same device", "Device mismatch. Use the input device and dtype for each new tensor."),
        ("same dtype", "Precision mismatch. Keep the input dtype for new tensors."),
        ("Observation must return", "observe must return a dictionary of one to 24 named finite scalars."),
        ("Patch requires", "contrast returns a same-shaped modified input per example. project returns a same-shaped increment per example. Preserve precision and device."),
        ("Patch unchanged", "All inputs remained identical. Construct a discriminating perturbation."),
        ("Patch site", "The layer must run exactly once in each forward pass with the same output shape and a leading batch axis."),
        (
            "Invalid dynamics sketch",
            "Preserve device and precision in branch operators. Return a zero-dimensional tensor for an extra objective or a same-shaped tensor otherwise.",
        ),
        ("depends on other samples", "The per-example operator differed between splits. Check reductions and dependence on batch size."),
        (
            "Native: short training did not execute",
            "The original training path did not use the selected intervention. Check mode, trainable matrices and gradient paths.",
        ),
    ):
        if phrase in text:
            return hint
    for field in (
        "gradient_error",
        "min_gradient",
        "probe",
        "update_norm",
        "min_update",
        "candidate",
        "baseline",
        "control",
    ):
        if field + ": return only finite" in text:
            return field + " has non-finite values. Check division by zero, unstable decompositions and singular gradients. Keep all criteria unchanged."
    if isinstance(exc, SyntaxError):
        return "SyntaxError"
    error = re.search(r"(?:experiment\.py:\d+ )?(?:[A-Za-z]+Error|[A-Za-z]+Exception)", text)
    if error:
        shape = re.findall(r"(?:\[|\()\d{1,6}(?:[, x]+\d{1,6}){1,6}(?:\]|\))", text)
        return error.group() + " " + ", ".join(shape[:4])
    return "Execution failed. Check the model and the input-output contract."


def _read_json(array):
    if array.dtype != np.uint8 or array.ndim != 1 or array.size > 2**20:
        raise ValueError("Invalid project record")
    return json.loads(array.tobytes().decode("utf8"))


def bind(job, r):
    from .scientist import log, Review

    if r.get("use_native"):
        from .native import bind_native

        return bind_native(job, r)
    fit = job.parts("fit")
    args = {"X_train": fit["X"], "y_train": fit["y"]}
    folder = job.root / "projects"
    context = dict(
        question=r["question"],
        task={
            k: r["card"][k]
            for k in ["task", "n_features", "n_classes", "splits", "device", "epochs"]
        },
        summary=r["torch_project"],
        failures=[],
    )
    names = {m["module"]: [c["name"] for c in m["classes"]] for m in r["torch_project"]["modules"]}
    context["allowed_modules"] = names
    start = 1 + len(list(folder.glob("binding-v*.py")))
    for i in range(start, start + 3):
        messages = job.agent.context(r, "bind_project", BIND, context)
        binding = job.agent.respond(r, messages, Binding, lambda b: _bindings_valid(b, names))
        bridge = binding.model_dump()
        (folder / f"binding-v{i}.py").write_text(bridge["source"], encoding="utf8")
        try:
            raw = execute(
                job.root,
                r,
                _program(bridge, dict(**_cfg(r, bridge), inspect=True)),
                args,
            )
            trace = _read_json(raw["trace"])
            if trace["parameters"] <= 0 or not trace["layers"]:
                raise ValueError("未观察到真实可训练模块")
        except (sandbox.SandboxError, ValueError, KeyError) as exc:
            error = safe_error(exc)
            context["failures"].append(dict(binding=bridge, error=error))
            log(r, "repair_binding", f"第 {i} 次工程探查未通过。{error}")
            continue
        if trace["state_bytes"] > _capacity(r):
            raise ModelUnavailable("原工程完整数值状态与预测合计超过 256 MiB，未进入评分。")
        verify = job.agent.context(
            r,
            "review_binding",
            """Review the binding against the original source and the successful trial trace. Check actual entry, shapes, outputs, primary loss, optimizer and scheduling. Confirm that no unsupported architecture change occurred. Identify concrete mismatches with the affected expression. Approve faithful bindings without judging any future intervention.""",
            dict(
                task=context["task"],
                question=r["question"],
                project=r["torch_project"],
                binding=bridge,
                trace={k: v for k, v in trace.items() if k != "layers"},
            ),
        )
        verdict = job.agent.respond(r, verify, Review)
        log(r, "review_binding", verdict.finding)
        if not verdict.approved:
            error = verdict.finding
            context["failures"].append(dict(binding=bridge, error=error))
            continue
        report = {
            **bridge,
            **trace,
            "review": verdict.finding,
            "checkpoint": bool(r["torch_project"].get("checkpoint")),
            "attempts": i,
        }
        r["lab"]["takeover"] = report
        log(
            r,
            "bind_project",
            f"{trace['model']} · {trace['parameters']:,} 个参数 · {len(trace['layers'])} 个实际前向位置。原训练损失已完成反向和优化器试步。",
        )
        save_json(job.root / "takeover.json", report)
        (folder / "training-driver.py").write_text(_driver(), encoding="utf8")
        job.ws.save(r)
        return
    raise ModelUnavailable("未能在隔离环境中接通原工程。未替换模型或进入评分。" + error)


def unpack(raw):
    fields = _read_json(raw.pop("state_fields"))
    buf = raw.pop("state_bytes")
    if not isinstance(fields, dict) or not fields or buf.dtype != np.uint8 or buf.ndim != 1:
        raise ValueError("无法读取工程检查点。")
    learned = {}
    offset = 0
    for key, (kind, shape) in fields.items():
        if (
            key in {"file", "allow_pickle"}
            or not re.fullmatch(r"[\w.-]+", key)
            or not re.fullmatch(r"\|[biu]1|[<>][fiu][248]", kind)
        ):
            raise ValueError("不支持的工程权重字段。")
        if (
            not isinstance(shape, list)
            or len(shape) > 32
            or any(type(n) is not int or not 0 <= n <= 2**31 - 1 for n in shape)
        ):
            raise ValueError("工程检查点形状无效。")
        size = math.prod(shape) * np.dtype(kind).itemsize
        if offset + size > buf.nbytes:
            raise ValueError("工程检查点缺失。")
        a = np.frombuffer(buf[offset : offset + size], dtype=kind).reshape(shape)
        if not np.isfinite(a).all():
            raise ValueError("工程检查点非有限。")
        learned[key] = a
        offset += size
    if offset != buf.nbytes:
        raise ValueError("工程检查点存在额外字段。")
    return learned
