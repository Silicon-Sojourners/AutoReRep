"""Guest-only observations on the returned baseline, never a validation panel.

The native training entry has already returned and all its observation hooks
have been removed. Only the inner training prefix reaches these measurements.
"""

import math

import json
from contextlib import ExitStack
import numpy as np
import torch
from typing import TYPE_CHECKING

# The worker concatenates these sources. Imports here describe the bindings
# supplied by its selected driver, without importing the project on the host.
if TYPE_CHECKING:
    from ._guest_contract import CONFIG
    from ._paired import _loss, _predict, _tensor_out, _trace
    from .discovery import classify_logits, paired_structure
    from .counterfactual import patch_effects


def _fit_context(run):
    x, y = run.x[: run.n], run.y[: run.n]
    model = run.model.to(run.device).eval().double()
    return model, x, y, "input" if CONFIG.get("reconstruct_input") else "project"


def _error_structure(x, y, z):
    if CONFIG["task"] == "classification":
        losses = torch.nn.functional.cross_entropy(z, y, reduction="none")
        confidence, choice = z.softmax(1).max(1)
        accuracy = (choice == y).double().mean().item()
        summary = dict(
            metric="log_loss",
            error_rate=1 - accuracy,
            confidence_gap=confidence.mean().item() - accuracy,
        )
    else:
        error = z - y
        losses = error.square().mean(1)
        summary = dict(
            metric="mse", bias=error.mean().item(), target_mean=y.mean().item()
        )
        if CONFIG["task"] == "restoration":
            shift = z - x
            summary.update(
                input_mse=(x - y).square().mean().item(),
                output_input_rms=shift.square().mean().sqrt().item(),
                # d MSE(x + t(z-x), y)/dt at the unaltered t=1.
                correction_derivative=2 * (error * shift).mean().item(),
            )
    total = losses.sum().item()
    return dict(
        **summary,
        mean=losses.mean().item(),
        median=losses.quantile(0.5).item(),
        p90=losses.quantile(0.9).item(),
        tail_share=losses.topk(math.ceil(len(losses) / 10)).values.sum().item() / total
        if total
        else None,
    )


def _spectrum(h, name):
    # The nonzero eigenvalues of the smaller sample Gram matrix are those of
    # the centered feature scatter matrix. Retain no sample vectors.
    rows = h.flatten(1)
    centered = rows - rows.mean(0)
    gram = centered @ centered.T
    eigen = torch.linalg.eigvalsh(gram.cpu()).clamp_min(0)
    positive = eigen[eigen > 0]
    rank, top = 0.0, None
    if len(positive):
        probabilities = positive / positive.sum()
        rank = float(torch.exp(-(probabilities * probabilities.log()).sum()))
        top = float(probabilities[-1])
    return dict(
        name=name,
        shape=list(h.shape[1:]),
        effective_rank=rank,
        rank_ceiling=min(len(h) - 1, rows.shape[1]),
        top_share=top,
        zero_share=(h == 0).double().mean().item(),
        gradient_rms=None,
        scale_derivative=None,
    )


def _fit_signals(run):
    model, x, y, target = _fit_context(run)
    layers, curve = [], run.curve
    # Even on a large backbone, keep a bounded, evenly spaced layer sample.
    sites = run.trace["layers"]
    sizes = [math.prod(row["shape"]) * len(x) for row in sites]
    eligible = [i for i, size in enumerate(sizes) if 0 < size <= 4_000_000]
    selected = [
        eligible[i]
        for i in np.linspace(0, len(eligible) - 1, min(16, len(eligible)), dtype=int)
    ]
    remaining = 16_000_000

    def observe(name):
        def capture(layer, inputs, output):
            value = _tensor_out(output)
            # In-place activations may overwrite a previous layer immediately.
            h = value.detach().double().clone()
            record = _spectrum(h, name)
            layers.append(record)

            def backward(gradient):
                g = gradient.detach().double()
                record["gradient_rms"] = g.square().mean().sqrt().item()
                record["scale_derivative"] = (g * h).sum().item()

            if value.requires_grad:
                value.register_hook(backward)

        return capture

    with ExitStack() as handles:
        for i in reversed(selected):
            if sizes[i] <= remaining:
                remaining -= sizes[i]
                name = sites[i]["name"]
                handles.enter_context(
                    model.get_submodule(name).register_forward_hook(observe(name))
                )
        z = _predict(model, x)
        loss = _loss(z, y)
        params = [p for p in model.parameters() if p.requires_grad]
        gradients = torch.autograd.grad(loss, params, allow_unused=True)
        norm = math.sqrt(
            sum(g.square().sum().item() for g in gradients if g is not None)
        )
    tail = curve[-3:]
    report = dict(
        scope="fit_train_prefix",
        rows=len(x),
        target=target,
        loss=loss.item(),
        gradient_norm=norm,
        layers=layers,
        errors=_error_structure(x, y, z.detach()),
        dynamics=dict(
            steps=run.events["steps"],
            epochs=len(curve),
            first=curve[0],
            last=curve[-1],
            best=min(curve),
            best_epoch=curve.index(min(curve)) + 1,
            tail_slope=(tail[-1] - tail[0]) / (len(tail) - 1)
            if len(tail) > 1
            else None,
        ),
    )
    # Use the exact fitted prefix and returned logits. No replay, validation
    # cases, hidden targets or extra GPU steps are needed for this screen.
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if CONFIG["task"] == "classification":
                discovery = classify_logits(
                    z.detach().cpu().numpy(), y.cpu().numpy(), seed=run.d.seed
                )
            elif CONFIG["task"] == "restoration" and target == "project":
                discovery = paired_structure(
                    x.cpu().numpy(), y.cpu().numpy(), seed=run.d.seed
                )
            else:
                discovery = None
            if discovery:
                json.dumps(discovery, allow_nan=False)
                report["discovery"] = discovery
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        report["discovery"] = dict(status="unavailable", reason=type(exc).__name__)
    json.dumps(report, allow_nan=False)
    return report


def _observation(run, seed):
    """Run researcher-authored measurements on the inner training prefix only."""
    model, x, y, target = _fit_context(run)
    x, y = x.clone(), y.clone()
    model.zero_grad(set_to_none=True)
    name = CONFIG["mechanism_site"]
    activations = []

    def watch(a):
        h = a.clone().requires_grad_()
        activations.append(h)
        return h.clone()

    _, z = _trace(model, x, model.get_submodule(name), watch)
    loss = _loss(z, y)
    g = torch.autograd.grad(loss, activations, retain_graph=True)[0]
    namespace = {"torch": torch, "math": math, "predict": _predict}
    exec(compile(CONFIG["sketch"], "observe.py", "exec"), namespace)
    # Tensor factories in the researcher's snippet (eye, arange, etc.) default to
    # the measured model's device. This context never wraps the training program.
    with (
        torch.random.fork_rng(devices=[0] if run.device == "cuda" else []),
        torch.device(x.device),
    ):
        torch.manual_seed(seed)
        output = namespace["observe"](model, x, y, activations[0], z, g)
    if not isinstance(output, dict) or not 1 <= len(output) <= 24:
        raise ValueError("Observation must return a dictionary of 1 to 24 scalars")
    values = {}
    for key, item in output.items():
        if not isinstance(key, str) or not key.isidentifier() or len(key) > 64:
            raise ValueError("Observation keys must be identifiers")
        if torch.is_tensor(item) and item.ndim == 0:
            item = item.item()
        if type(item) not in (float, int, bool) or not math.isfinite(item):
            raise ValueError("Observation must return finite scalar measurements")
        values[key] = float(item)
    return dict(
        scope="fit_train_prefix",
        site=name,
        rows=len(x),
        target=target,
        baseline_loss=loss.item(),
        replay_steps=run.events["steps"],
        values=values,
    )


def _mechanism_probe(run):
    """Compare label-free activation transforms on the same fitted network."""
    model, x, y, target = _fit_context(run)
    name = CONFIG["mechanism_site"]
    site = model.get_submodule(name)
    # Isolate sketch names from the original model, its targets and the driver.
    namespace = {"torch": torch, "math": math}
    exec(compile(CONFIG["sketch"], "sketch.py", "exec"), namespace)
    transform = namespace["transform"]
    offsets = []

    def identity(a):
        offsets.append(torch.zeros_like(a, requires_grad=True))
        return a + offsets[0]

    h, z = _trace(model, x, site, identity)
    baseline = _loss(z, y)
    gradient = torch.autograd.grad(baseline, offsets)[0]
    h, z = h.detach(), z.detach()

    def halves(out):
        return [_loss(a, b).item() for a, b in zip(out.chunk(2), y.chunk(2))]

    def rms(t):
        return t.square().mean().sqrt().item()

    base_halves = halves(z)
    records, separation = {}, {}
    with torch.no_grad():
        for arm in CONFIG.get("arms", ("candidate", "control", "a_only", "b_only")):

            def apply(activation, inputs):
                proposal = transform(arm, activation.clone(), inputs.clone())
                if (
                    not torch.is_tensor(proposal)
                    or proposal.shape != activation.shape
                    or proposal.dtype != activation.dtype
                    or proposal.device != activation.device
                    or not torch.isfinite(proposal).all()
                ):
                    raise ValueError(
                        "Mechanism probe requires a finite same-shape and dtype tensor"
                    )
                return proposal

            # Isolate the operator's Jacobian from the change in the downstream
            # gradient at the new point. No second training run or weight update.
            with torch.enable_grad():
                original = h.detach().requires_grad_()
                proposal = apply(original, x)
                moved = proposal.detach().requires_grad_()
                before, output = _trace(model, x, site, lambda _: moved.clone())
                downstream = torch.autograd.grad(_loss(output, y), moved)[0]
                pullback = (
                    torch.autograd.grad(proposal, original, downstream, allow_unused=True)[0]
                    if proposal.requires_grad else None
                )
                if pullback is None:
                    pullback = torch.zeros_like(original)
                changed, output = proposal.detach(), output.detach()
            parts = torch.cat([apply(a, b) for a, b in zip(h.chunk(2), x.chunk(2))])
            if not torch.allclose(changed, parts, rtol=1e-8, atol=1e-10):
                raise ValueError(
                    "Mechanism probe depends on other samples or batch size"
                )
            if not torch.equal(before, h):
                raise ValueError("Mechanism probe did not replay a fixed hidden state")
            shift = changed - h
            loss = _loss(output, y).item()
            records[arm] = dict(
                loss=loss,
                benefit=baseline.item() - loss,
                relative_shift=shift.norm().item() / max(h.norm().item(), 1e-15),
                output_rms=rms(output - z),
                first_order_benefit=-(gradient * shift).sum().item(),
                first_order_residual=baseline.item() - loss + (gradient * shift).sum().item(),
                downstream_gradient_change_rms=rms(downstream - gradient),
                jacobian_gradient_change_rms=rms(pullback - downstream),
                gradient_change_rms=rms(pullback - gradient),
                half_benefits=[
                    initial - new for initial, new in zip(base_halves, halves(output))
                ],
            )
            if arm == "candidate":
                candidate = output.clone()
            elif "candidate" in records:
                separation[arm] = rms(output - candidate)
    return dict(
        site=name,
        rows=len(x),
        target=target,
        baseline_loss=baseline.item(),
        baseline_halves=base_halves,
        arms=records,
        separation=separation,
        replay_steps=run.events["steps"],
    )


def _patch_probe(run, seed):
    """OpenLab guest binding. Only the native training prefix reaches the tool."""
    model, x, y, target = _fit_context(run)
    namespace = {"torch": torch, "math": math}
    exec(compile(CONFIG["sketch"], "patch.py", "exec"), namespace)

    def score(z):
        metrics = dict(
            loss=_loss(z, y),
            head=_loss(z.chunk(2)[0], y.chunk(2)[0]),
            tail=_loss(z.chunk(2)[1], y.chunk(2)[1]),
        )
        if CONFIG["task"] == "classification":
            true = z.gather(1, y[:, None])
            other = z.scatter(1, y[:, None], -torch.inf).amax(1, keepdim=True)
            metrics.update(
                accuracy=(z.argmax(1) == y).double().mean(),
                margin=(true - other).mean(),
            )
        else:
            metrics.update(mae=(z - y).abs().mean())
        return metrics

    with torch.device(x.device):
        report = patch_effects(
            model,
            x,
            namespace["contrast"],
            CONFIG["patch_sites"],
            _predict,
            score,
            seed,
            namespace.get("project"),
        )
    for side, reference in (("forward", "contrast"), ("reverse", "baseline")):
        start = report[reference]
        for test in report["tests"]:
            record = test[side]
            values = record["metrics"]
            record["half_benefits"] = [
                start[k] - values.pop(k) for k in ("head", "tail")
            ]
            for key in ("head", "tail"):
                record["control_metrics"].pop(key)
        for key in ("head", "tail"):
            start.pop(key)
    return dict(
        **report,
        scope="fit_train_prefix",
        site=CONFIG["mechanism_site"],
        target=target,
        replay_steps=run.events["steps"],
    )
