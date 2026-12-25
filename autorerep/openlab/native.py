"""Delegate training to the imported project's own entry. No project imports on host."""

from __future__ import annotations

import ast
import json
import re
from typing import Annotated
from pydantic import BaseModel, Field

from ..advisor import ModelUnavailable
from ..local import save_json
from ..materials.torch_project import sources, project_path, _name, _signature
from . import sandbox
from .training import coverage_summary

COVERAGE = """fit_input_rows and validation_input_rows count supplied rows only. Full-fit calibration uses all fit_input_rows.
forward_rows includes repeated training forwards across epochs. fit_rows counts distinct input rows matched exactly to those forwards, not necessarily optimizer updates. A partial match can reflect the original sampler, drop_last or early stopping. Unverified coverage, including older traces without fit_coverage, cannot establish how many distinct rows reached the model. Preserve the author's sampler and loading choices."""

NATIVE_CONTRACT = """Native training overrides the shared-loop details. The original entry owns loading, batching, training, scheduling, validation and selection. Epochs are a ceiling with original early stopping. Use the registered training and validation partitions, separate from diagnostics and holdout. Initial probes, prerequisites, numerical derivatives, fit calibration and evaluation use double precision. Training preserves the author's precision, including AMP. Follow input dtype and device and check overflow. The existing optimizer groups are fixed, so components in this interface introduce no new trainable parameters. An objective augments a supported base loss (cross-entropy, MSE, NLL, BCEWithLogits or L1) without assuming cross-step labels. Gradient transforms run immediately before optimizer.step. Loss observations may instead capture the actual backward input when the base loss is not visible. Calibrate only on the registered training set. Check gradient scale and optimizer behavior before attributing a change."""

NATIVE_CONTRACT += "\n" + COVERAGE

BIND = """Read the supplied PyTorch project signatures, entry point, execution trace, control flow and data shapes. Determine what the project actually does and the highest original training entry that is executable with the supplied data. Prefer the original main when feasible. If it requires missing assets, downloads, external splits or hidden labels, invoke the original complete training function. Preserve data loading, Dataset, collate, internal validation, optimizer factory, scheduler, model selection and mixed precision. Explain every necessary substitution in reason. Treat entry hints as evidence. Set entry to the invoked module.function or module.Class.method, model_class to the short name of the actual outer network and batch_size and shuffle to real settings.
source is a Python binding with optional torch, numpy and math imports and exactly three functions:
def run_project(project,d): Import original modules through project("literal.module.name"). d.x and d.y contain every training row in order. d.valid_x and d.valid_y contain only the original validation partition and are empty when absent. Never resplit, subsample, mix roles or replace missing inputs with fabricated ones. x is float32 [N,features]. Classification y is an int64 vector, regression y a float32 vector and restoration y shaped as x. d.device is cuda or cpu. d.epochs, d.seed and d.classes are integers. d.root is a temporary path string. d.argv(*args) sets the original command line. d.json("config.json", config) and d.npz("name.npz", X=d.x, y=d.y) return local paths. Adapt only data ingress. Preserve the original loader, defaults, optimizer, model selection, schedule, worker configuration and d.epochs. Use the author's own configuration or required values from d. Never guess absent settings. Return the trained model or None if an original main creates it internally and trains it in place. The host observes the calls and loads authorized initial weights. Do not recreate training loops, insert interventions or perform evaluation here.
def predict(model,x): Restore the expected input shape from a float64 [N,features] tensor. Call the model and select the primary raw logits or continuous predictions as [N,outputs]. Keep precision, device, gradients and model mode unchanged. Never repeat preprocessing already performed. Avoid softmax, detaching or cached training data.
def base_loss(z,y): Return a differentiable scalar using the original primary objective. Classification targets are long vectors, otherwise y has the shape of z. This is a probe only.
Report the base loss in objective and the observed integration boundary in recipe and reason, in English. Respect the original defaults. Repair integration faults using measured errors. Do not replace the author's model or train function. In this binding source, project modules are accessed via project rather than Python imports. Do not write loops, manual optimizer steps or hooks."""


class NativeBinding(BaseModel):
    entry: str
    reconstruct_input: bool = Field(
        description="Default false. Paired restoration uses d.x and the supplied clean d.y. Use true only for explicitly requested unsupervised self-reconstruction. In that case clean targets are withheld even from probes and calibration."
    )
    model_class: Annotated[str, Field(pattern=r"^[A-Za-z_]\w*$")]
    recipe: str
    reason: str
    objective: str
    batch_size: int = Field(ge=1, le=65536)
    shuffle: bool
    source: str = Field(min_length=30, max_length=12000)


def flow(folder, hint):
    """Structural summary only. No source lines, private literals or local paths."""
    entries = {}
    details = []
    for path, source in sources(project_path(folder)).items():
        module = path[:-3].replace("/", ".").removesuffix(".__init__")
        tree = ast.parse(source)
        entries[module] = []
        members = [("", n) for n in tree.body if isinstance(n, ast.FunctionDef)]
        for cls in tree.body:
            if isinstance(cls, ast.ClassDef):
                members.extend((cls.name + ".", n) for n in cls.body if isinstance(n, ast.FunctionDef))
        for owner, node in members:
            entries[module].append(owner + node.name)
            calls = []
            for n in ast.walk(node):
                if isinstance(n, ast.Call):
                    fn = _name(n.func)
                    if fn:
                        calls.append(
                            (
                                n.lineno,
                                fn[:90]
                                + (
                                    "(" + ",".join(k.arg for k in n.keywords if k.arg) + ")"
                                    if n.keywords
                                    else ""
                                ),
                            )
                        )
                elif isinstance(n, ast.For):
                    calls.append((n.lineno, "for " + _name(n.target) + " in " + _name(n.iter)))
                elif isinstance(n, ast.Return):
                    calls.append((n.lineno, "return " + _name(n.value)))
            focus = bool(
                re.search(
                    "train|fit|loader|main|dataset|collate|build_model|forward|validate|__getitem__|__iter__|optimize|epoch|step",
                    node.name,
                    re.I,
                )
            )
            if focus or node.name in hint:
                steps = " > ".join(name for _, name in sorted(calls) if name)
                details.append(
                    (
                        0 if node.name in hint else 2 if node.name == "forward" else 1,
                        module + "." + owner + _signature(node) + "  " + steps[:1800],
                    )
                )
    return entries, "\n".join(line for _, line in sorted(details))[:13000]


def _ingress_issue(fn):
    """Inspect only the generated bridge. Sampling and tuning belong to the author's files."""
    data = fn.args.args[1].arg
    inputs = {f"{data}.{k}" for k in ("x", "y", "valid_x", "valid_y")}
    settings = {
        "lr", "learning_rate", "weight_decay", "momentum", "batch_size", "shuffle",
        "num_workers", "drop_last", "epochs", "max_epochs", "seed", "patience",
    }
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and _name(node.value) in inputs:
            inputs.update(t.id for t in node.targets if isinstance(t, ast.Name))
    for node in ast.walk(fn):
        if isinstance(node, ast.Subscript) and _name(node.value) in inputs:
            axis = node.slice.elts[0] if isinstance(node.slice, ast.Tuple) else node.slice
            if not (isinstance(axis, ast.Slice) and not any((axis.lower, axis.upper, axis.step))):
                return "Forward the entire original partition in its original order. Remove bridge row selection."
        if isinstance(node, ast.Call) and _name(node.func).rsplit(".", 1)[-1] in {
            "Subset", "random_split", "train_test_split", "randperm", "choice", "permutation", "sample",
        }:
            return "Only the original training project can sample or reorder rows."
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            if _name(node) in inputs or node.attr in settings:
                return "Keep original data and training settings unchanged."
        if isinstance(node, ast.keyword) and node.arg in settings and isinstance(node.value, ast.Constant):
            return "Do not hard-code " + node.arg + ". Use the author's configuration or a registered argument."
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if getattr(key, "value", None) in settings and isinstance(value, ast.Constant):
                    return "Do not replace training settings in a generated configuration."
    return ""


def check(b, entries):
    try:
        tree = ast.parse(b.source)
    except SyntaxError:
        return "Fix the Python syntax."
    mod = next(
        (
            m
            for m in entries
            if b.entry.removeprefix(m + ".") in entries[m] and b.entry.startswith(m + ".")
        ),
        None,
    )
    if mod is None:
        return "entry must be the fully qualified original function or method that is actually called, including its module path."
    required = {"run_project": 2, "predict": 2, "base_loss": 2}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and required.pop(node.name, None) == len(node.args.args):
            continue
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            return "Provide the three required top-level functions with their exact signatures and imports only."
    if required:
        return "A required function is missing."
    entry = next(n for n in tree.body if getattr(n, "name", "") == "run_project")
    if issue := _ingress_issue(entry):
        return issue
    prediction = next(n for n in tree.body if getattr(n, "name", "") == "predict")
    for node in ast.walk(prediction):
        if isinstance(node, ast.Attribute) and node.attr in {
            "eval",
            "train",
            "detach",
            "cpu",
            "numpy",
            "no_grad",
            "asarray",
            "float",
            "float32",
            "softmax",
            "inference_mode",
        }:
            return f"predict cannot call {node.attr}. Reshape the supplied float64 tensor, call model and select the primary output. The host controls dtype, device, gradients and mode."
    modules = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [n.module or ""] if isinstance(n, ast.ImportFrom) else [a.name for a in n.names]
            if any(m.split(".")[0] not in ("torch", "numpy", "math") for m in names):
                return f"Unsupported imports {names}. Access original modules via project with the full literal module name. Only torch, math and numpy imports are permitted in this binding."
        if (
            isinstance(n, (ast.For, ast.While, ast.AsyncFor))
            or isinstance(n, ast.Attribute)
            and n.attr in {"backward", "step", "zero_grad", "register_forward_hook", "manual_seed"}
        ):
            return f"Unsupported {getattr(n, 'attr', type(n).__name__)} on line {n.lineno}. Call the original training entry point. Remove binding loops and torch.manual_seed. The host sets the seed."
        if isinstance(n, ast.Call) and _name(n.func) == "project":
            modules.append(getattr(n.args[0], "value", None) if n.args else None)
    if mod not in modules or any(m not in entries for m in modules):
        return "Import the declared entry module directly with project('module_name') using a name from the manifest."
    return ""


def explain(exc, known):
    # Only share whitelisted diagnostics and already public structural symbols.
    from .takeover import safe_error

    value = str(exc)
    if m := re.search(r"Native: ([A-Za-z ._-]+)", value):
        return m.group(1)[:120]
    if m := re.search(r"(?:No module named |argument |has no attribute |name )'([\w.]+)'", value):
        if m.group(1) in known:
            return safe_error(exc) + " " + m.group(1)
    if "required positional argument" in value:
        fields = [k for k in re.findall(r"'([A-Za-z_]\w*)'", value) if k in known]
        if any(k.startswith("test_") for k in fields) or "'test_" in value:
            return "This wrapper requires independent test assets which are unavailable. Use the original loader, model class and full training function directly, following the entry clues."
        if fields:
            return "Missing required arguments of the original function: " + ", ".join(fields[:8])
    if "has no attribute 'astype'" in value:
        return "The loader takes NumPy arrays. Preserve the array types of d.x and d.y."
    if m := re.search(
        r"size of tensor a \((\d+)\) must match the size of tensor b \((\d+)\) at non-singleton dimension (\d+)",
        value,
    ):
        return (
            f"Tensor axis {m[3]} conflicts ({m[1]} versus {m[2]}). Check actual shapes. h has a batch dimension, whereas g0 and w0 use parameter axes. If the model restores spatial shape internally and flattens its output, supply the expected two-dimensional training inputs and targets."
        )
    if "Registered counterexample did not falsify prerequisite" in value:
        return "The same-shape counterexample still satisfies the prerequisite. Check equality, numerical cancellation and the registered equation. Preserve the threshold."
    if "counterexample requires same-shape" in value:
        return "The counterexample must retain dtype, shape, device and None positions with finite values."
    if "deterministic" in value:
        return "The program used a nondeterministic operator. Preserve determinism and keep audit checks enabled."
    return safe_error(exc)


def target_check(binding, task, unlabelled):
    if task == "restoration" and unlabelled and not binding.reconstruct_input:
        return "The user excludes clean targets. Register reconstruct_input=true in the binding."
    if binding.reconstruct_input:
        if task != "restoration":
            return "Only same-width reconstruction can use input as target."
        if not unlabelled:
            return "This task is paired supervision. Use the supplied inputs and targets without substituting self-reconstruction."
    fn = next(n for n in ast.parse(binding.source).body if getattr(n, "name", None) == "run_project")
    supplied = {_name(n) for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
    data = fn.args.args[1].arg
    if data + ".x" not in supplied:
        return "Pass the registered complete data matrix to the original program."
    if not binding.reconstruct_input and data + ".y" not in supplied:
        return "Use d.y as the supervised target for the original program. Do not substitute d.x."
    return ""


def bind_native(job, r):
    from .scientist import log, Review
    from . import takeover

    if r.get("dataset") == "npz" and r["card"].get("split_source") != "supplied":
        raise ValueError("原生工程接管需要明确的原始数据划分，请改用原分区工作台或补充分区。")
    if not r["card"].get("epochs"):
        raise ValueError("缺少原工程训练轮次。")
    fit = job.parts("fit")
    validation = job.parts("validation")["index"].tolist() if r["card"]["splits"].get("validation") else []
    folder = job.root / "projects"
    hint = r.get("native_entry", "")
    entries, paths = flow(job.root / "private", hint)
    # Extract the specifically requested symbols, preserving class factories and loader signatures.
    targets = []
    shapes = re.findall(r"\[N((?:,\s*\d+)+)\]", hint)
    for name, text in sources(project_path(job.root / "private")).items():
        module = name[:-3].replace("/", ".").removesuffix(".__init__")
        for n in ast.parse(text).body:
            if isinstance(n, ast.ClassDef) and n.name in hint:
                ctor = next(
                    (
                        _signature(a)
                        for a in n.body
                        if isinstance(a, ast.FunctionDef) and a.name == "__init__"
                    ),
                    "",
                )
                targets.append(f"project('{module}').{n.name}  constructor: {ctor}")
            if isinstance(n, ast.FunctionDef) and n.name in hint and module in hint:
                targets.append(f"project('{module}').{_signature(n)}")
    scope = hint + " " + r.get("brief", {}).get("scope", "") + " " + r["question"]
    unlabelled = bool(
        re.search(
            r"无监督自重建|含噪输入.{0,15}训练目标|reconstruct_input\s*=\s*true|unsupervised reconstruction|干净.{1,10}仅.{0,8}评分",
            scope,
            re.I,
        )
    )
    if r.get("training_target", "auto") != "auto":
        unlabelled = r["training_target"] == "input"
    requirements = dict(
        supervision="训练目标就是输入，必须 reconstruct_input=true，不能用外部干净标签。"
        if unlabelled
        else "监督任务的输入 d.x 与目标 d.y 已分别提供，使用原工程真实目标。配对去噪时前者为受损图，后者为干净图。",
        explicit_symbols=targets,
        reshape=[f"原项目张量需要 [-1{dims}]，仅在加载器和模型未做形状处理时 reshape" for dims in shapes],
        data_access="Only .py files are supplied, without external assets or caches. If a higher-level factory requires missing files, invoke the actual model, loader and complete training entry directly.",
    )
    context = dict(
        scope=r.get("brief", {}).get("scope", r["question"]),
        entry_hint=hint,
        task={k: r["card"][k] for k in ("task", "device", "epochs", "n_features", "n_classes")},
        inner_train=len(fit["index"]),
        inner_validation=len(validation),
        project=r["torch_project"],
        entries=entries,
        control_flow=paths,
        failures=[],
    )
    start = 1 + len(list(folder.glob("binding-v*.py")))
    # Carry forward the last safe diagnosis if the user resumes an unfinished binding.
    if start > 1:
        previous = job.root / "private" / f"native-error-{start - 1}.json"
        if previous.is_file():
            raw_error = json.loads(previous.read_text(encoding="utf8"))["error"]
            context["resume_issue"] = explain(
                ValueError(raw_error), json.dumps(context, ensure_ascii=False)
            )
            context["previous_binding"] = (folder / f"binding-v{start - 1}.py").read_text(encoding="utf8")
    for i in range(start, start + 4):
        msg = job.agent.context(
            r,
            "bind_project",
            BIND,
            dict(
                **context,
                important=dict(
                    entry_hint=hint,
                    boundary=requirements,
                    reminder="Prefer the indicated original entry and supply its required arguments. Delegate the training loop to the author. predict forwards the given double tensor without NumPy conversion, casting, eval or no_grad.",
                ),
            ),
        )

        def validate(x, version=i):
            reason = check(x, entries)
            if not reason:
                reason = target_check(x, r["card"]["task"], unlabelled)
            if not reason and any(
                old["binding"]["source"].strip() == x.source.strip() for old in context["failures"]
            ):
                reason = "请针对上次故障修正原程序接口，不可原样再发。" + context["failures"][-1]["error"]

            if reason:
                save_json(
                    job.root / "private" / f"native-preflight-{version}.json",
                    dict(error=reason, binding=x.model_dump()),
                )
            return reason

        b = job.agent.respond(r, msg, NativeBinding, validate)
        bridge = dict(**b.model_dump(), native=True, inner=len(validation), preserve_fit=True)
        (folder / f"binding-v{i}.py").write_text(b.source, encoding="utf8")
        code = takeover._program(bridge, dict(**takeover._cfg(r, bridge), inspect=True))
        try:
            raw = takeover.execute(
                job.root,
                r,
                code,
                {"X_train": fit["X"], "y_train": fit["y"]},
                reconstruct_input=b.reconstruct_input,
            )
            trace = takeover._read_json(raw["trace"])
            if (
                trace["native_trace"].get("loss_target") == "input"
                and not b.reconstruct_input
                and r["card"]["task"] not in {"classification", "regression"}
            ):
                raise ValueError(
                    "Native: training label matched input. use supplied targets in supervised projects"
                )
            if trace["state_bytes"] > takeover._capacity(r):
                raise ModelUnavailable("原工程完整状态超出数值传输预算。")
            projection = takeover._read_json(raw["projection"])
        except (sandbox.SandboxError, ValueError, KeyError) as exc:
            error = explain(exc, json.dumps(context, ensure_ascii=False))
            if any(prev["binding"]["source"] == b.source for prev in context["failures"]):
                raise ModelUnavailable("重复提交未修正的入口，已暂停并保留原始故障。" + error)
            context["failures"].append(dict(binding=bridge, error=error))
            # Keep local diagnostics outside the shareable report and model context.
            save_json(
                job.root / "private" / f"native-error-{i}.json",
                dict(error=str(exc)[:460]),
            )
            log(r, "repair_binding", f"原生训练探查第 {i} 次。{error}")
            job.ws.save(r)
            continue
        review = job.agent.context(
            r,
            "review_binding",
            """Audit the original training binding only. approved means that the binding faithfully executes the intended training route. No intervention, diagnostic outcome or holdout result exists at this point. Verify the entry, model, shapes, primary loss, original loader, optimizer, selection logic and stated substitutions. The host provides complete fit data and the original validation rows when supplied. It never derives a validation subset, limits training to the registered budget and evaluates probes in double precision.
A static call path does not guarantee execution. Only observed.native_trace.invoked establishes observed calls. scheduler_steps refers to observed standard scheduler calls and checkpoint_restores to actual weight restores. A short run can leave the learning rate unchanged. Null telemetry means unknown. Flag only concrete discrepancies between the implementation, signatures and observed execution. Point to the affected statement and necessary repair. Otherwise approve. Write a concise English finding without evaluating scientific merit."""
            + "\n" + COVERAGE,
            dict(
                **{k: v for k, v in context.items() if k not in {"scope", "failures"}},
                scope=r.get("brief", {}).get("scope", ""),
                binding=bridge,
                boundary=requirements,
                question="现在只判断是否忠实接管原始项目。尚未设计干预，不能以无诊断或留出作为拒绝依据。",
                observed={k: v for k, v in trace.items() if k != "layers"},
            ),
        )
        verdict = job.agent.respond(r, review, Review)
        save_json(
            job.root / "private" / f"entry-review-{i}.json",
            dict(binding=bridge, observed=trace, review=verdict.model_dump()),
        )
        log(r, "review_binding", verdict.finding)
        if not verdict.approved:
            error = verdict.finding
            context["failures"].append(dict(binding=bridge, error=error))
            continue
        report = {
            **bridge,
            **trace,
            "review": verdict.finding,
            "projection": projection,
            "attempts": i,
            "checkpoint": bool(r["torch_project"].get("checkpoint")),
        }
        r["lab"]["takeover"] = report
        save_json(job.root / "takeover.json", report)
        save_json(
            job.root / "private" / "native-split.json",
            dict(
                train=fit["index"].tolist(),
                validation=validation,
            ),
        )
        (folder / "training-driver.py").write_text(takeover._driver(True), encoding="utf8")
        log(
            r,
            "bind_project",
            f"{b.entry} · {trace['model']} · 原程序实测 {trace['native_trace']['steps']} 次优化器更新。"
            + coverage_summary(trace["native_trace"]),
        )
        job.ws.save(r)
        return
    raise ModelUnavailable("原生入口尚未接通，未切换为统一训练循环。" + error)
