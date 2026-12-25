"""Guest-only short replays. The project's entry still owns every optimizer step."""

from torch.optim.optimizer import register_optimizer_step_post_hook

import copy
import math
import random
from contextlib import ExitStack
import numpy as np
import torch
from torch import nn
from typing import TYPE_CHECKING

# The worker concatenates these sources. Imports here describe the bindings
# supplied by its selected driver, without importing the project on the host.
if TYPE_CHECKING:
    from ._guest_contract import CONFIG, run_project
    from ._native import NativeRun, _original_files
    from ._paired import _loss, _seed_run, _trace
    from ._signals import _fit_context


class _PrefixEnd(BaseException):
    """Leave the project immediately AFTER the requested optimizer step."""


def _same_state(left, right):
    if type(left) is not type(right):
        return False
    if torch.is_tensor(left):
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return np.array_equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same_state(left[k], v) for k, v in right.items()
        )
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_same_state(x, y) for x, y in zip(left, right))
    return left == right


def _direction(vector, ref, label):
    length = torch.linalg.vector_norm(vector, dtype=torch.float64).item()
    values = {label + "_norm": length, label + "_cosine": None, label + "_relative": None}
    if ref is not None:
        scale = torch.linalg.vector_norm(ref, dtype=torch.float64).item()
        values[label + "_cosine"] = (
            max(-1.0, min(1.0, torch.dot(vector.double(), ref.double()).item() / (length * scale)))
            if length and scale
            else None
        )
        values[label + "_relative"] = (
            torch.linalg.vector_norm(vector - ref, dtype=torch.float64).item() / scale
            if scale
            else None
        )
    return values


class _Sketch(nn.Module):
    def __init__(self, arm):
        super().__init__()
        ns = {"torch": torch, "math": math}
        exec(compile(CONFIG["sketch"], "sketch.py", "exec"), ns)
        self.fn, self.arm = ns["transform"], arm

    def forward(self, h, *args):
        value = self.fn(self.arm, h.clone(), *(v.clone() for v in args))
        shape = () if CONFIG["mode"] == "objective" else h.shape
        if (
            not torch.is_tensor(value)
            or value.shape != shape
            or value.dtype != h.dtype
            or value.device != h.device
        ):
            raise ValueError("Invalid dynamics sketch output shape, dtype or device")
        if not torch.isfinite(value).all():
            raise ValueError("Nonfinite dynamics sketch")
        return value


def _snapshot_state(value):
    """Retain no GPU references or aliases to mutable optimizer buffers."""
    if isinstance(value, dict):
        return {k: _snapshot_state(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_snapshot_state(v) for v in value)
    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    return copy.deepcopy(value)


class _ShortRun(NativeRun):
    def fork(self):
        # First actual training forward after the common prefix, after any epoch-end actions.
        if CONFIG["warmup"]:
            self.match("warmup", 0, _snapshot_state(self.model.state_dict()))
            for i, opt in enumerate(self.optimizers):
                self.match("optimizer fork", i, _snapshot_state(opt.state_dict()))
        self.site = self.model.get_submodule(CONFIG["mechanism_site"])
        self.forked = True
        self.backward_at_fork = self.events["backward"]
        if self.arm != "baseline":
            self.mode = CONFIG["mode"]
            self.op = _Sketch(self.arm)
            if self.mode in {"activation", "objective"}:
                self.hooks.append(self.site.register_forward_hook(self.intervene))

    def match(self, category, n, state):
        records = self.pair.setdefault(category, [])
        if self.arm == "baseline":
            records.append(state)
        elif n >= len(records) or not _same_state(records[n], state):
            raise ValueError("Native: unpaired " + category)

    def before(self, model, args, kwargs):
        pos = self.events["batches"]
        super().before(model, args, kwargs)
        if self.events["batches"] != pos:
            if not self.forked and self.events["steps"] == CONFIG["warmup"]:
                self.fork()
            self.match(
                "RNG",
                pos,
                (
                    random.getstate(),
                    np.random.get_state(),
                    torch.get_rng_state(),
                    torch.cuda.get_rng_state() if self.device == "cuda" else None,
                ),
            )

    def record(self, value):
        if self.forked:
            self.total += float(value.detach()) * self.last_batch
            self.count += self.last_batch

    def vector(self, gradient=False):
        def get(p):
            if gradient:
                if p.grad is None:
                    return torch.zeros(p.numel(), dtype=p.dtype, device="cpu")
                p = p.grad.to_dense() if p.grad.is_sparse else p.grad
            return p.detach().cpu().flatten()

        vec = torch.cat([get(p) for p in self.model.parameters() if p.requires_grad])
        return vec if vec.dtype == torch.float64 else vec.float()

    def update(self, opt, args, kwargs):
        i = self.events["steps"]
        super().update(opt, args, kwargs)
        if i == self.events["steps"]:
            return
        if opt not in self.optimizers:
            names = {id(p): name for name, p in self.model.named_parameters()}
            groups = [[names.get(id(p)) for p in g["params"]] for g in opt.param_groups]
            initial = (groups, _snapshot_state(opt.state_dict()))
            self.match("optimizer initial", len(self.optimizers), initial)
            self.optimizers.append(opt)
        rates = [float(group["lr"]) for group in opt.param_groups]
        self.match("optimizer", i, (type(opt).__name__, self.optimizers.index(opt), rates))
        self.match("batches by step", i, (self.events["batches"], self.loss_calls))
        if not self.forked:
            return
        self.before_step = self.vector()
        if i == CONFIG["warmup"]:
            self.start = self.before_step
        self.gradient = self.vector(gradient=True)
        self.pending = opt

    def post(self, opt, args, kwargs):
        if opt is not self.pending:
            return
        self.pending = None
        step = self.events["steps"] - CONFIG["warmup"]
        delta = self.vector() - self.before_step
        references = self.pair.setdefault("vectors", {})
        # Large models keep exact first/last comparisons and all intermediate norms.
        limit = CONFIG["trace_bytes"] // max(1, 2 * delta.numel() * delta.element_size())
        if self.arm == "baseline" and (step <= max(1, limit - 1) or step == CONFIG["short_steps"]):
            references[step] = (delta, self.gradient)
        update, gradient = references.get(step, (None, None))
        self.trajectory.append(
            dict(
                step=step,
                lr=self.events["learning_rates"][-1],
                loss=self.total / self.count if self.count else None,
                **_direction(delta, update, "update"),
                **_direction(self.gradient, gradient, "gradient"),
            )
        )
        self.total = self.count = 0
        if step == CONFIG["short_steps"]:
            self.match(
                "RNG at cutoff",
                0,
                (
                    random.getstate(),
                    np.random.get_state(),
                    torch.get_rng_state(),
                    torch.cuda.get_rng_state() if self.device == "cuda" else None,
                ),
            )
            self.cutoff = self.vector()
            raise _PrefixEnd()

    def prefix(self, project):
        self.total = self.count = 0
        self.pending = None
        self.forked = False
        self.trajectory, self.optimizers = [], []
        with ExitStack() as scope:
            self.instrument(scope)
            self.hooks.append(register_optimizer_step_post_hook(self.post))
            try:
                run_project(project, self.d)
            except _PrefixEnd:
                pass
            else:
                raise ValueError("Native: unpaired steps")
        backward = self.events["backward"] - self.backward_at_fork
        if not backward or self.arm != "baseline" and not self.interventions:
            raise ValueError("Native: short training did not execute")
        if self.mode == "objective" and self.interventions != backward:
            raise ValueError("Native: objective and backward count mismatch")
        if not torch.equal(self.vector(), self.cutoff):
            raise ValueError("Native: unpaired steps after termination")
        if self.events["batches"] != len(self.pair["RNG"]) or self.loss_calls != len(
            self.pair["targets"]
        ):
            raise ValueError("Native: unpaired batches")
        if not torch.are_deterministic_algorithms_enabled():
            raise ValueError("Native: deterministic settings changed")
        self.optimizers.clear()
        total_delta = self.cutoff - self.start
        ref = self.pair.setdefault("final_update", total_delta)
        model, x, y, _ = _fit_context(self)

        def with_operator(operator, h):
            changed = operator(h, x)
            halves = torch.cat([operator(a, b) for a, b in zip(h.chunk(2), x.chunk(2))])
            if not torch.allclose(changed, halves, rtol=1e-8, atol=1e-10):
                raise ValueError("Activation depends on other samples")
            _, z = _trace(model, x, self.site, lambda _: changed.clone())
            return z

        with torch.no_grad():
            h, raw = _trace(model, x, self.site)
            # Use the actual matched *baseline* weights for the missing cell
            # of the 2 x 2 design. No extra training or checkpoint transfer.
            if CONFIG["mode"] == "activation" and self.arm == "baseline":
                self.pair["inference"] = {
                    arm: _loss(with_operator(_Sketch(arm), h), y).item()
                    for arm in CONFIG["arms"]
                }
            output = with_operator(self.op, h) if self.mode == "activation" else raw
            loss, raw_loss = _loss(output, y).item(), _loss(raw, y).item()
            base, base_h, base_z = self.pair.setdefault("final", (loss, h.cpu(), raw.cpu()))
            inference = self.pair.get("inference", {}).get(self.arm, base)
        return dict(
            trajectory=self.trajectory,
            loss=loss,
            benefit=base - loss,
            without_operator_loss=raw_loss,
            learned_benefit=base - raw_loss,
            inference_only_loss=inference,
            inference_benefit=base - inference,
            interaction_benefit=(raw_loss - loss) - (base - inference),
            activation_rms=(h.cpu() - base_h).square().mean().sqrt().item(),
            output_rms=(output.cpu() - base_z).square().mean().sqrt().item(),
            **_direction(total_delta, ref, "update"),
        )


def _dynamics(files, data, seed, pair, state):
    results = {}
    for arm in ("baseline", *CONFIG["arms"]):
        _seed_run(seed)
        with _original_files(files) as (root, project):
            run = _ShortRun(data, seed, arm, pair, root, state)
            results[arm] = run.prefix(project)
            rows = run.n
            del run
    return dict(
        scope="fit_train_prefix",
        site=CONFIG["mechanism_site"],
        rows=rows,
        steps=CONFIG["short_steps"],
        arms=results,
        warmup=CONFIG["warmup"],
        mode=CONFIG["mode"],
        batches=len(pair["batches"]),
        target_batches=len(pair["targets"]),
        optimizer=pair["optimizer"][0][0],
    )
