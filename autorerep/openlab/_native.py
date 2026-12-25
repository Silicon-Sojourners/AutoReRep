"""Guest-only observation and intervention for unmodified PyTorch entry points.

The imported entry owns all training steps. The harness observes calls and
attaches to the selected model at its first invocation, even if it is private
to main(). Only the author's training and optional validation labels enter.
"""

import importlib
import os
import sys
import tempfile
import inspect
from pathlib import Path
from contextlib import contextmanager, ExitStack
from types import SimpleNamespace
from unittest.mock import patch
import torch.nn.functional as functional
from torch.utils.data import DataLoader
from torch.optim.optimizer import register_optimizer_step_pre_hook

import copy
import json
import numpy as np
import torch
from torch import nn
from typing import TYPE_CHECKING

# The worker concatenates these sources. Imports here describe the bindings
# supplied by its selected driver, without importing the project on the host.
if TYPE_CHECKING:
    from ._guest_contract import CONFIG, make_component, run_project
    from ._modules import read_project_state
    from ._inner import split_indices
    from ._paired import (_check_operator, _differentiate, _json_array, _layers,
                          _loss, _pack, _predict, _prerequisite, _seed_run, _tensor_out, _trace)
    from ._signals import _fit_signals, _mechanism_probe, _observation, _patch_probe
    from ._dynamics import _dynamics


class _FailedCondition(Exception):
    pass


@contextmanager
def _original_files(files):
    # Each arm gets its own working directory, module globals, argv and output files.
    with tempfile.TemporaryDirectory() as root:
        previous, argv = os.getcwd(), sys.argv
        for name, text in files.items():
            target = Path(root, name)
            if not target.resolve().is_relative_to(root) or target.suffix != ".py":
                raise ValueError("Invalid module path")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf8")
        os.chdir(root)
        sys.path.insert(0, root)
        sys.argv = ["project"]
        try:

            def project(name):
                module = importlib.import_module(name)
                if not str(getattr(module, "__file__", None)).startswith(root + "/"):
                    raise ImportError("Module is not in project")
                return module

            yield root, project
        finally:
            sys.argv = argv
            os.chdir(previous)
            sys.path.remove(root)
            for name, mod in list(sys.modules.items()):
                if str(getattr(mod, "__file__", None)).startswith(root + "/"):
                    sys.modules.pop(name, None)


def _argv(*args):
    sys.argv = ["project", *map(str, args)]


def _json_config(filename, config):
    if Path(filename).name != filename or not filename.endswith(".json"):
        raise ValueError("Invalid config name")
    Path(filename).write_text(json.dumps(config, allow_nan=False))
    return os.path.abspath(filename)


def _npz(filename, **arrays):
    name = filename
    if Path(name).name != name or not name.endswith(".npz"):
        raise ValueError("Invalid local archive name")
    np.savez(name, **arrays)
    return os.path.abspath(name)


def _projection(h, name, y):
    # Exact sample Gram decomposition on the fit probe only. Do not upload points.
    h = h.detach().double().flatten(1)
    h = h - h.mean(0)
    vals, basis = torch.linalg.eigh((h @ h.T).cpu())
    top = vals.flip(0)[:3].clamp_min(0)
    return dict(
        layer=name,
        points=(basis.flip(1)[:, :3] * top.sqrt()).tolist(),
        variance=(top / vals.clamp_min(0).sum().clamp_min(1e-20)).tolist(),
        labels=y.tolist() if CONFIG["task"] == "classification" else [],
    )


def _tensor_inputs(value):
    if isinstance(value, torch.Tensor):
        yield value.detach()
    elif isinstance(value, (tuple, list, dict)):
        for v in value.values() if isinstance(value, dict) else value:
            yield from _tensor_inputs(v)


def _fit_coverage(original, batches):
    """Match observed training forwards to unique ingress rows, without touching the loader."""
    forward_rows = sum(len(args[0]) for args in batches)
    unknown = dict(fit_coverage="unverified", fit_rows=None, forward_rows=forward_rows)
    if not batches or any(len(args) != 1 for args in batches):
        return unknown
    # The author's bridge receives float32 features. Compare whole rows by
    # sorting their bytes and checking both bounds. No sampler replay, no IDs
    # injected into the data, and no row values are exported to the host.
    source = np.ascontiguousarray(original, dtype=np.float32).reshape(len(original), -1)
    width = source.shape[1]
    row_type = np.dtype((np.void, width * source.itemsize))
    rows = source.view(row_type).ravel()
    order = np.argsort(rows, kind="stable")
    seen = np.zeros(len(rows), dtype=bool)
    for (tensor,) in batches:
        if (tensor.layout != torch.strided or tensor.dtype not in (torch.float32, torch.float64)
                or tensor.numel() != len(tensor) * width):
            return unknown
        values = tensor.detach().contiguous().numpy().reshape(len(tensor), width)
        features = values.astype(np.float32, copy=False)
        if tensor.dtype == torch.float64 and not np.array_equal(features, values):
            return unknown
        keys = features.view(row_type).ravel()
        left = np.searchsorted(rows, keys, side="left", sorter=order)
        right = np.searchsorted(rows, keys, side="right", sorter=order)
        if np.any(right - left != 1):
            # Transformed or duplicated rows cannot establish example identity.
            return unknown
        seen[order[left]] = True
    return dict(
        fit_coverage="complete" if seen.all() else "partial",
        fit_rows=int(seen.sum()),
        forward_rows=forward_rows,
    )


class NativeRun:
    def __init__(self, data, seed, arm, pair, root, initial):
        self.arm, self.pair, self.root, self.initial = arm, pair, root, initial
        self.model = self.op = self.site = None
        self.h = self.inputs = None
        self.device = CONFIG["device"]
        self.inspect = CONFIG.get("inspect")
        self.mode = None if self.inspect or arm == "baseline" else CONFIG["mode"]
        self.events = dict(
            calls=[],
            loaders=[],
            steps=0,
            backward=0,
            batches=0,
            learning_rates=[],
            amp=False,
            scheduler=None,
            epochs=0,
            workers=0,
        )
        self.losses = {}
        self.epoch = 0
        self.in_probe = False
        self.interventions = 0
        self.hooks = []
        self.loss_calls = 0
        self.pending_loss = False
        self.last_batch = 0
        self.trace = {}
        self.calls = set()
        self.loaders = {}
        self.data = data
        tx, ty = data["X_train"], data["y_train"]
        if CONFIG.get("preserve_fit"):
            vx, vy = data.get("X_valid", tx[:0]), data.get("y_valid", ty[:0])
        else:
            # Only a replay of a registered legacy binding may derive validation from fit.
            train, valid = split_indices(ty, CONFIG["task"] == "classification")
            vx, vy = tx[valid], ty[valid]
            tx, ty = tx[train], ty[train]
        if len(vx) != CONFIG["inner"] or len(vy) != len(vx):
            raise ValueError("Native: internal split mismatch")
        self.fit_source = tx
        self.events.update(fit_input_rows=len(tx), validation_input_rows=len(vx))
        dtype = np.int64 if CONFIG["task"] == "classification" else np.float32
        self.d = SimpleNamespace(
            x=tx.astype(np.float32),
            y=ty.astype(dtype),
            valid_x=vx.astype(np.float32),
            valid_y=vy.astype(dtype),
            seed=seed,
            device=self.device,
            epochs=CONFIG["epochs"],
            classes=CONFIG["outputs"],
            root=root,
            argv=_argv,
            npz=_npz,
            json=_json_config,
        )
        self.x = torch.as_tensor(tx, dtype=torch.float64, device=self.device)
        self.y = torch.as_tensor(ty, device=self.device)
        if dtype != np.int64:
            self.y = self.y.double().reshape(len(tx), -1)
        self.n = min(64, len(tx), CONFIG["batch_size"])
        self.training = False

    def stack(self):
        # Require the registered entry on the stack of real training events.
        frame = sys._getframe(1)
        stack = []
        while frame:
            if frame.f_code.co_filename.startswith(self.root + "/"):
                name = frame.f_globals["__name__"] + "." + frame.f_code.co_qualname
                stack.append(name)
                e = frame.f_locals.get("epoch")
                if type(e) is int:
                    self.current_epoch = e
            frame = frame.f_back
        for name in reversed(stack):
            if name not in self.calls:
                self.events["calls"].append(name)
                self.calls.add(name)
        return CONFIG["entry"] in stack

    def survey(self, base, x, y):
        sample = {}
        diagnostics = {}

        def ratio(a, b):
            return round((a / b.clamp_min(1e-25)).item(), 6)

        def keep(name, h):
            # Only aggregate diagnostics are sent to the planner. Preserve tensor axes.
            if h.numel() <= 4_000_000 and h.shape[0] > 1:
                power = h.square().mean()
                var = h.var(dim=0, correction=0).mean()
                fact = {
                    "between_row_variation": ratio(var, power),
                    "zero_fraction": round((h == 0).double().mean().item(), 5),
                }
                if h.ndim in (3, 4) and h.size(-1) > 1:
                    fact["last_axis_diff_to_energy"] = ratio(
                        h.diff(dim=-1).square().mean(), 2 * power
                    )
                if h.ndim == 4 and h.size(-2) > 1:
                    fact["penultimate_diff_to_energy"] = ratio(
                        h.diff(dim=-2).square().mean(), 2 * power
                    )
                if CONFIG["task"] == "classification" and len(y) > len(y.unique()):
                    residual = sum(
                        (g - g.mean(0)).square().sum() for g in (h[y == c] for c in y.unique())
                    )
                    fact["within_class_share"] = ratio(residual, h.numel() * var)
                diagnostics[name] = fact
            # Prefer the last non-trivial hidden representation over final logits.
            if h[0].numel() > CONFIG["outputs"] and h.numel() <= 4_000_000:
                sample.update(name=name, h=h.detach().clone())

        layers, z = _layers(base, x, keep)
        if not layers:
            raise ValueError("Native: no eligible batch-first modules")
        for layer in layers:
            if layer["name"] in diagnostics:
                layer["signal"] = diagnostics[layer["name"]]
        self.projection = _projection(sample.get("h", z), sample.get("name", "output"), y)
        loss = _loss(_predict(base, x), y)
        grads = torch.autograd.grad(
            loss, [p for p in base.parameters() if p.requires_grad], allow_unused=True
        )
        norm = sum(g.square().sum() for g in grads if g is not None).sqrt().item()
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Native: zero probe gradient")
        self.trace.update(
            model=type(base).__name__,
            module=type(base).__module__,
            objective=CONFIG["objective"],
            parameters=sum(p.numel() for p in base.parameters()),
            trainable=sum(p.numel() for p in base.parameters() if p.requires_grad),
            state_bytes=sum(v.numel() * v.element_size() for v in base.state_dict().values()),
            layers=layers,
            probe_rows=len(x),
            loss=loss.item(),
            gradient_norm=norm,
            output_std=z.std(correction=0).item(),
            output_mean_square=z.square().mean().item(),
        )

    def prepare(self, model):
        if self.initial is not None:
            model.load_state_dict(self.initial, strict=True)
        self.model = model
        if next(model.parameters()).device.type != self.device:
            raise ValueError("Native: wrong model device")
        self.origin = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if "origin" not in self.pair:
            self.pair["origin"] = self.origin
        else:
            first = self.pair["origin"]
            if first.keys() != self.origin.keys() or any(
                not torch.equal(first[k], v) for k, v in self.origin.items()
            ):
                raise ValueError("Native: unpaired initial model state")
        if CONFIG.get("short_steps"):
            return  # Short replays need no separate model copy or initial survey.
        self.in_probe = True
        with (
            torch.random.fork_rng(devices=[0] if self.device == "cuda" else []),
            torch.autocast(self.device, enabled=False),
            torch.enable_grad(),
        ):
            base = copy.deepcopy(model).eval().double()
            x, y = self.x[: self.n], self.y[: self.n]
            if self.inspect:
                self.survey(base, x, y)
            else:
                self.prepare_operator(base, x, y)
        self.in_probe = False

    def prepare_operator(self, base, x, y):
        site = base.get_submodule(CONFIG["site"])
        if CONFIG.get("condition_on_input") and self.mode == "activation":

            def aligned(model, args, kwargs):
                values = list(_tensor_inputs((args, kwargs)))
                if len(values) != 1 or not torch.equal(values[0].flatten(1), x):
                    raise ValueError("Native: probe and model inputs must align")

            with base.register_forward_pre_hook(aligned, with_kwargs=True):
                h, z = _trace(base, x, site)
        else:
            h, z = _trace(base, x, site)
        scalar = _loss(z, y)
        self.start = scalar.item()
        if self.mode is None:
            return
        g = w = None
        if self.mode == "gradient":
            w = next(p for p in site.parameters() if p.requires_grad and p.ndim >= 2)
            g = torch.autograd.grad(scalar, w, retain_graph=True)[0]

        def inputs():
            return tuple(a.detach().clone() if a is not None else None for a in (h, z, y, x, g, w))

        self.value, self.failed = _prerequisite(CONFIG, inputs)
        if self.failed is None:
            raise _FailedCondition()
        op = make_component(self.arm, tuple(h.shape[1:])).to(
            device=self.device, dtype=torch.float64
        )
        if any(p.requires_grad for p in op.parameters()):
            raise ValueError("Native: do not add trainable parameters")
        cal = CONFIG["calibration"]
        if hasattr(op, "calibrate") != (cal == "probe") or hasattr(op, "fit_inputs") != (
            cal == "fit"
        ):
            raise ValueError("Native: invalid calibration")
        with torch.no_grad():
            if cal == "probe":
                op.calibrate(*inputs())
            if cal == "fit":
                op.fit_inputs(self.x.clone(), self.y.clone())
        if CONFIG.get("condition_on_input"):
            # x is a fixed covariate. Only the intervention derivative w.r.t.
            # the selected activation can count as a training signal.
            component = copy.deepcopy(op)
            self.err, self.norm = _differentiate(lambda a: component(a, x.clone()) - a, [h])
        else:
            self.err, self.norm = _check_operator(
                op, self.mode, h, z, y, x, list(site.parameters())
            )
        self.op = op
        self.site = self.model.get_submodule(CONFIG["site"])
        if self.mode in {"objective", "activation"}:
            self.hooks.append(self.site.register_forward_hook(self.intervene))

    def intervene(self, layer, args, out):
        h = _tensor_out(out)
        if self.mode == "objective":
            self.h = h.clone()
            return
        self.op.train(self.model.training)
        with torch.autocast(self.device, enabled=False):
            # Compute the registered operator in the same precision as its independent probe.
            if CONFIG.get("condition_on_input"):
                if self.current_input.shape[0] != h.shape[0]:
                    raise ValueError("Native: input and activation batches do not match")
                result = self.op(h.double(), self.current_input.clone()).to(h.dtype)
            else:
                result = self.op(h.double()).to(h.dtype)
        if result.shape != h.shape:
            raise ValueError("Native: activation shape mismatch")
        if self.training:
            self.interventions += 1
        if isinstance(out, tuple):
            return (result, *out[1:])
        if isinstance(out, list):
            return [result, *out[1:]]
        return result

    def before(self, model, args, kwargs):
        if self.in_probe or type(model).__name__ != CONFIG["model_class"]:
            return
        if self.model is None:
            if not model.training or not torch.is_grad_enabled():
                raise ValueError("Native: first forward must be training")
            self.prepare(model)
        if model is not self.model:
            return
        if CONFIG.get("condition_on_input") and (
            self.mode == "activation" or CONFIG.get("short_steps")
        ):
            tensors = list(_tensor_inputs((args, kwargs)))
            if len(tensors) != 1 or not tensors[0].is_floating_point():
                raise ValueError("Native: input conditioning requires one floating point tensor")
            self.current_input = tensors[0].flatten(1).double().clone()
            if self.current_input.size(1) != self.x.size(1):
                raise ValueError("Native: covariate width mismatch")
        self.training = model.training and torch.is_grad_enabled()
        if not self.training:
            return
        self.current_epoch = None
        if not self.stack():
            raise ValueError("Native: model forward outside registered entry")
        inputs = list(_tensor_inputs((args, kwargs)))
        if not inputs:
            raise ValueError("Native: no tensor inputs to model")
        self.inputs = inputs[0]
        self.last_batch = len(self.inputs)
        pos = self.events["batches"]
        previous = self.pair["batches"]
        if pos < len(previous):
            if len(inputs) != len(previous[pos]) or any(
                not torch.equal(a.cpu(), b) for a, b in zip(inputs, previous[pos])
            ):
                raise ValueError("Native: different training minibatches across arms")
        else:
            self.pair["bytes"] += sum(t.numel() * t.element_size() for t in inputs)
            if self.pair["bytes"] > 512 * 1024**2:
                raise ValueError("Native: paired input trace exceeds memory allowance")
            previous.append([t.cpu().clone() for t in inputs])
        self.events["batches"] += 1
        self.events["amp"] |= torch.is_autocast_enabled(self.device)
        self.pending_loss = True
        if self.current_epoch is not None:
            self.epoch_labels = getattr(self, "epoch_labels", {})
            self.epoch = self.epoch_labels.setdefault(
                self.current_epoch, len(self.epoch_labels) + 1
            )
        elif not self.loaders:
            self.epoch = pos + 1
        if self.epoch > CONFIG["epochs"]:
            raise ValueError("Native: original entry exceeded epoch budget")

    def match_target(self, target):
        seen = self.pair["targets"]
        if self.loss_calls < len(seen):
            if not torch.equal(target.detach().cpu(), seen[self.loss_calls]):
                raise ValueError("Native: different minibatch targets across arms")
        else:
            self.pair["bytes"] += target.numel() * target.element_size()
            if self.pair["bytes"] > 512 * 1024**2:
                raise ValueError("Native: paired target trace exceeds memory allowance")
            seen.append(target.detach().cpu().clone())
        if self.inputs.shape == target.shape and torch.equal(target, self.inputs):
            self.events["loss_target"] = "input"
        else:
            self.events.setdefault("loss_target", "project target")

    def objective(self, fn):
        def wrapped(input, target, *args, **kwargs):
            value = fn(input, target, *args, **kwargs)
            if (
                not self.in_probe
                and self.training
                and self.pending_loss
                and value.ndim == 0
                and torch.is_grad_enabled()
            ):
                self.pending_loss = False
                self.match_target(target)
                self.loss_calls += 1
                self.record(value)
                if self.mode == "objective":
                    x = self.inputs.reshape(len(input), -1)
                    y = (
                        target
                        if CONFIG["task"] == "classification"
                        else target.double().reshape(len(input), -1)
                    )
                    with torch.autocast(self.device, enabled=False):
                        extra = self.op(
                            self.h.double(),
                            input.double().reshape(len(input), -1),
                            y,
                            x.double(),
                        )
                    if extra.ndim:
                        raise ValueError("Native: invalid additional objective")
                    value = value + extra.to(value.dtype)
                    self.interventions += 1
            return value

        return wrapped

    def record(self, value):
        self.losses.setdefault(max(self.epoch, 1), []).append(
            (float(value.detach()), self.last_batch)
        )

    def update(self, opt, args, kwargs):
        if not self.stack():
            return
        owned = {id(p) for p in self.model.parameters()} if self.model else set()
        params = {id(p) for group in opt.param_groups for p in group["params"]}
        if not owned.intersection(params):
            return
        rate = float(opt.param_groups[0]["lr"])
        if self.events["steps"] == 0:
            self.trace.update(
                lr=float(opt.param_groups[0].get("initial_lr", rate)),
                optimizer=type(opt).__name__,
            )
        self.events["steps"] += 1
        self.events["learning_rates"].append(rate)
        if self.mode == "gradient":
            with torch.no_grad():
                for p in self.site.parameters():
                    if id(p) in params and p.grad is not None and p.ndim >= 2:
                        new = self.op(p.grad.double(), p.double())
                        if new.shape != p.shape:
                            raise ValueError("Native: wrong gradient shape")
                        p.grad.copy_(new)
                        self.interventions += 1

    def entry_calls(self, frame, event, arg):
        # Record invoked Python functions only, including branches within the original project.
        if (
            event == "call"
            and frame.f_code.co_flags & inspect.CO_OPTIMIZED
            and not self.in_probe
            and frame.f_code.co_filename.startswith(self.root + "/")
        ):
            key = frame.f_globals.get("__name__", "") + "." + frame.f_code.co_qualname
            if (
                len(self.events["invoked"]) < 200
                and key not in self.events["invoked"]
                and "<" not in key
            ):
                self.events["invoked"].append(key)
        return None

    def instrument(self, scope):
        self.events["invoked"] = []
        if self.inspect and not CONFIG.get("short_steps"):
            scope.callback(sys.settrace, sys.gettrace())
            sys.settrace(self.entry_calls)

        # Record actual steps, even for a Trainer attribute and an unchanged LR.
        def observe_scheduler(step):
            def wrapped(scheduler, *args, **kwargs):
                result = step(scheduler, *args, **kwargs)
                if self.events["steps"] and self.stack():
                    self.events["scheduler"] = type(scheduler).__name__
                    self.events["scheduler_steps"] = self.events.get("scheduler_steps", 0) + 1
                return result

            return wrapped

        for cls in (
            torch.optim.lr_scheduler.LRScheduler,
            torch.optim.lr_scheduler.ReduceLROnPlateau,
        ):
            scope.enter_context(patch.object(cls, "step", observe_scheduler(cls.step)))
        original_load = nn.Module.load_state_dict

        def record_reload(model, state_dict, *args, **kwargs):
            result = original_load(model, state_dict, *args, **kwargs)
            if model is self.model and self.events["steps"] > 0:
                self.events["checkpoint_restores"] = self.events.get("checkpoint_restores", 0) + 1
                for item in sys._getframe(1).f_locals.values():
                    if (
                        getattr(type(item), "__dataclass_fields__", None)
                        and getattr(item, "best_state_dict", None) is state_dict
                        and type(getattr(item, "best_epoch", None)) is int
                    ):
                        self.events["best_epoch"] = item.best_epoch
            return result

        scope.enter_context(patch.object(nn.Module, "load_state_dict", record_reload))

        old_init, old_iter, old_backward = (
            DataLoader.__init__,
            DataLoader.__iter__,
            torch.Tensor.backward,
        )

        def loader(dl, *args, **kwargs):
            if CONFIG.get("preserve_fit"):
                old_init(dl, *args, **kwargs)
                self.events["workers"] = max(self.events["workers"], dl.num_workers)
            else:
                # Match the recorded single-process setting of old bindings on replay.
                params = inspect.signature(old_init).bind(dl, *args, **kwargs)
                params.arguments.update(
                    num_workers=0, persistent_workers=False, prefetch_factor=None,
                    multiprocessing_context=None, timeout=0,
                )
                old_init(*params.args, **params.kwargs)
            self.stack()
            name = f"{type(dl.dataset).__name__} · {type(dl.sampler).__name__} · {getattr(dl.collate_fn, '__name__', type(dl.collate_fn).__name__)} · {dl.batch_size} · drop_last={dl.drop_last}"
            if name not in self.events["loaders"]:
                self.events["loaders"].append(name)

        def iteration(dl):
            self.loaders[dl] = self.loaders.get(dl, 0) + 1
            if self.model is None or self.model.training:
                self.epoch = self.loaders[dl]
            return old_iter(dl)

        def backward(tensor, *args, **kwargs):
            if self.training and not self.in_probe and self.stack():
                self.events["backward"] += 1
                if self.pending_loss and tensor.ndim == 0:
                    self.record(tensor)
                    self.pending_loss = False
            return old_backward(tensor, *args, **kwargs)

        scope.enter_context(patch.object(DataLoader, "__init__", loader))
        scope.enter_context(patch.object(DataLoader, "__iter__", iteration))
        scope.enter_context(patch.object(torch.Tensor, "backward", backward))
        for name in (
            "cross_entropy",
            "mse_loss",
            "l1_loss",
            "nll_loss",
            "binary_cross_entropy_with_logits",
        ):
            scope.enter_context(
                patch.object(functional, name, self.objective(getattr(functional, name)))
            )
        # A global PyTorch pre-hook omits keyword arguments. Observe both argument
        # forms before the first dispatch, without changing module state or hooks.
        call = nn.Module._call_impl

        def observe(model, *args, **kwargs):
            self.before(model, args, kwargs)
            return call(model, *args, **kwargs)

        scope.enter_context(patch.object(nn.Module, "_call_impl", observe))
        self.hooks.append(register_optimizer_step_pre_hook(self.update))
        scope.callback(lambda: [h.remove() for h in self.hooks])

    def run(self, project):
        with ExitStack() as scope:
            self.instrument(scope)
            model = run_project(project, self.d)
            if (
                self.model is None
                or not self.events["steps"]
                or not self.events["backward"]
                or not self.losses
            ):
                raise ValueError("Native: missing native model or optimizer updates")
            if model is not None and model is not self.model:
                raise ValueError("Native: return the same trained model or None")
            if self.mode and not self.interventions:
                raise ValueError("Native: intervention did not run")
            if self.mode == "objective" and self.interventions != self.events["backward"]:
                raise ValueError("Native: objective and backward count mismatch")
            if not torch.are_deterministic_algorithms_enabled():
                raise ValueError("Native: deterministic settings changed")
            self.training = False
            batches = self.pair["batches"][: self.events["batches"]]
            self.events.update(_fit_coverage(self.fit_source, batches))
            self.events["epochs"] = len(self.losses)
            self.events["interventions"] = self.interventions
            self.events["loss_calls"] = self.loss_calls
            self.events["learning_rates"] = self.events["learning_rates"][:10000]
            self.curve = [
                sum(v * n for v, n in group) / sum(n for v, n in group)
                for group in self.losses.values()
            ]
            self.delta = (
                sum(
                    (p.detach().cpu().double() - self.origin[k].double()).square().sum()
                    for k, p in self.model.named_parameters()
                )
                .sqrt()
                .item()
            )
            if self.delta <= 0 or len(self.curve) > CONFIG["epochs"]:
                raise ValueError("Native: original weights did not change or budget exceeded")
            self.trace.update(
                native_trace=self.events,
                scheduler=self.events["scheduler"],
                train_curve=self.curve,
            )
            if not self.inspect:
                if self.arm == "candidate" and "save_state" in self.data:
                    self.packed = _pack(self.model, self.op)
                self.model.to(self.device).eval().double()
                test = torch.as_tensor(self.data["X_eval"], device=self.device, dtype=torch.float64)
                preds = []
                with torch.no_grad():
                    for rows in test.split(CONFIG["batch_size"]):
                        z = _predict(self.model, rows)
                        if CONFIG["task"] == "classification":
                            z = z.softmax(1)
                        if CONFIG["task"] == "regression":
                            z = z.flatten()
                        preds.append(z.cpu())
                self.prediction = torch.cat(preds).numpy()


def experiment(data, seed):
    files = json.loads(data["project_files"].tobytes().decode())
    state = read_project_state(data)
    pair = dict(batches=[], targets=[], bytes=0)
    if CONFIG.get("short_steps"):
        return dict(dynamics=_json_array(_dynamics(files, data, seed, pair, state)))
    result, records, curves, updates, errors, norms = {}, {}, [], [], [], []
    for arm in ("baseline",) if CONFIG.get("inspect") else ("candidate", "baseline", "control"):
        _seed_run(seed)
        with _original_files(files) as (root, project):
            run = NativeRun(data, seed, arm, pair, root, state)
            try:
                run.run(project)
            except _FailedCondition:
                if arm != "candidate":
                    raise ValueError("Native: inconsistent prerequisite")
                return dict(probe=run.value)
            if CONFIG.get("inspect"):
                # The original entry has finished and its instrumentation is off.
                # Neither the training trajectory nor the scoring path is touched.
                if CONFIG.get("observe") or CONFIG.get("patch_sites"):
                    inspected = run
                    break
                if CONFIG.get("mechanism_site"):
                    return dict(mechanism=_json_array(_mechanism_probe(run)))
                try:
                    run.trace["fit_signals"] = _fit_signals(run)
                except (RuntimeError, ValueError, TypeError) as exc:
                    # An optional diagnostic must not invalidate a real training trace.
                    run.trace["fit_signals"] = dict(unavailable=type(exc).__name__)
                return dict(trace=_json_array(run.trace), projection=_json_array(run.projection))
            if run.mode:
                errors.append(run.err)
                norms.append(run.norm)
                if arm == "candidate":
                    result.update(
                        probe=run.value,
                        counterexample_value=run.failed,
                        calibration_rows={"fit": len(run.x), "none": 0, "probe": run.n}[
                            CONFIG["calibration"]
                        ],
                        parameters=sum(p.numel() for p in run.model.parameters()),
                        component_parameters=0,
                    )
                    if "save_state" in data:
                        result.update(run.packed)
                elif run.value != result["probe"]:
                    raise ValueError("Native: inconsistent prerequisite")
            records[arm] = run.events
            updates.append(run.delta)
            curves.append([run.start, *run.curve])
            result[arm] = run.prediction
            del run
    if CONFIG.get("inspect") and CONFIG.get("patch_sites"):
        return dict(patch=_json_array(_patch_probe(inspected, seed)))
    if CONFIG.get("inspect") and CONFIG.get("observe"):
        # The project's temporary files have been removed before the observation.
        return dict(observation=_json_array(_observation(inspected, seed)))
    return dict(
        **result,
        native_records=_json_array(records),
        native_curves=_json_array(curves),
        gradient_error=max(errors),
        min_gradient=min(norms),
        update_norm=updates[0],
        min_update=min(updates),
    )
