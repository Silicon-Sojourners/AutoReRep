"""Shared guest-only paired runner. Source is archived verbatim with each study.
The project supplies its own network. The researcher writes the binding and component.
"""

import copy
import json
import random
import numpy as np
import torch

from typing import TYPE_CHECKING

# The worker concatenates these sources. Imports here describe the bindings
# supplied by its selected driver, without importing the project on the host.
if TYPE_CHECKING:
    from ._guest_contract import CONFIG, base_loss, predict, prerequisite, counterexample


def _seed_run(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _json_array(value):
    return np.frombuffer(json.dumps(value, allow_nan=False).encode("utf8"), dtype=np.uint8)


def _tensor_out(output):
    return output[0] if isinstance(output, (tuple, list)) and output else output


def _predict(model, x):
    z = predict(model, x)
    expected = (len(x), CONFIG["outputs"])
    if not isinstance(z, torch.Tensor) or z.shape != expected:
        raise ValueError(f"predict must return raw tensor {expected}")
    return z


def _loss(z, y):
    value = base_loss(z, y)
    if not isinstance(value, torch.Tensor) or value.ndim or not torch.isfinite(value):
        raise ValueError("base_loss must return a finite scalar")
    return value


def _layers(model, x, observer=None):
    # Trace execution order, including nested blocks, without model-specific rules.
    rows = {}

    def watcher(name):
        def collect(layer, args, out):
            h = _tensor_out(out)
            if isinstance(h, torch.Tensor) and h.is_floating_point() and h.ndim >= 2 and len(h) == len(x):
                if name not in rows:
                    rows[name] = dict(
                        name=name,
                        type=type(layer).__name__,
                        shape=list(h.shape[1:]),
                        parameters=sum(p.numel() for p in layer.parameters(recurse=False)),
                        calls=0,
                        weights={
                            k: list(p.shape)
                            for k, p in layer.named_parameters()
                            if p.requires_grad and p.ndim >= 2
                        },
                        mean=h.detach().mean().item(),
                        std=h.detach().std(correction=0).item(),
                    )
                rows[name]["calls"] += 1
                if observer:
                    observer(name, h)

        return collect

    handles = [m.register_forward_hook(watcher(name)) for name, m in model.named_modules() if name]
    model.eval()
    with torch.no_grad():
        z = _predict(model, x)
    for hook in handles:
        hook.remove()
    return [r for r in rows.values() if r["calls"] == 1], z


def _trace(model, x, site, transform=None):
    seen = []

    def intervene(layer, args, out):
        h = _tensor_out(out)
        seen.append(h.clone())
        if transform is not None:
            value = transform(h)
            if not isinstance(value, torch.Tensor) or value.shape != h.shape:
                raise ValueError("activation must preserve shape")
            if isinstance(out, tuple):
                return (value, *out[1:])
            if isinstance(out, list):
                return [value, *out[1:]]
            return value

    handle = site.register_forward_hook(intervene)
    try:
        z = _predict(model, x)
    finally:
        handle.remove()
    if len(seen) != 1:
        raise ValueError("site must execute exactly once per forward call")
    return seen[0], z


def _differentiate(function, inputs):
    # Check the proposed contribution (not the identity) in three independent directions.
    args = [a.detach().clone().requires_grad_() for a in inputs]
    value = function(*args)
    projection = torch.randn_like(value) if value.ndim else torch.ones_like(value)
    grads = torch.autograd.grad((value * projection).sum(), args, allow_unused=True)
    norm = sum(g.square().sum() for g in grads if g is not None).sqrt()
    errors = []
    with torch.no_grad():
        for _ in range(3):
            directions = [torch.randn_like(a) for a in args]
            exact = sum((d * g).sum() for d, g in zip(directions, grads) if g is not None)

            def displaced(step):
                return function(*[a + step * d for a, d in zip(args, directions)])

            fd = ((displaced(1e-6) - displaced(-1e-6)) * projection).sum() / 2e-6
            errors.append(((fd - exact).abs() / (1 + fd.abs() + exact.abs())).item())
    return max(errors), norm.item()


def _check_operator(op, mode, h, z, y, x, params):
    component = copy.deepcopy(op)
    if mode == "activation":
        return _differentiate(lambda a: component(a) - a, [h])
    if mode == "objective":
        return _differentiate(lambda a, b: component(a, b, y, x), [h, z])
    matrices = [p for p in params if p.requires_grad and p.ndim >= 2]
    gradients = torch.autograd.grad(_loss(z, y), matrices)
    checks = [_differentiate(lambda a, b: component(a, b) - a, [g, w]) for g, w in zip(gradients, matrices)]
    return max(e for e, n in checks), min(n for e, n in checks)


def _pack(model, component):
    # Only raw numeric states leave the container. No pickle or arbitrary objects.
    arrays = {
        **model.state_dict(),
        **{"__component__." + k: v for k, v in component.state_dict().items()},
    }
    fields = {}
    buf = bytearray()
    for key, value in arrays.items():
        a = value.detach().contiguous().cpu().numpy()
        if a.dtype.kind not in "buif" or not np.isfinite(a).all():
            raise ValueError("Nonfinite checkpoint")
        fields[key] = [a.dtype.str, list(a.shape)]
        buf.extend(a.tobytes())
    return dict(state_fields=_json_array(fields), state_bytes=np.frombuffer(buf, dtype=np.uint8))


def _prerequisite(cfg, probe_inputs):
    with torch.no_grad():
        value = prerequisite(*probe_inputs()).item()
    passed = value >= cfg["threshold"] if cfg["operator"] == ">=" else value <= cfg["threshold"]
    if not passed:
        return value, None
    # A positive prerequisite must be falsifiable by the registered numeric example.
    with torch.no_grad():
        original = probe_inputs()
        example = counterexample(*probe_inputs())
        if not isinstance(example, tuple) or len(example) != 6:
            raise ValueError("counterexample must return a six-tuple")
        for a, b in zip(original, example):
            if a is None and b is None:
                continue
            if (
                a is None
                or not torch.is_tensor(b)
                or b.shape != a.shape
                or b.dtype != a.dtype
                or b.device != a.device
                or not torch.isfinite(b).all()
            ):
                raise ValueError("counterexample requires same-shape finite tensors")
        failure = prerequisite(*example).item()
        if not np.isfinite(failure) or (
            failure >= cfg["threshold"] if cfg["operator"] == ">=" else failure <= cfg["threshold"]
        ):
            raise ValueError("Registered counterexample did not falsify prerequisite")
    return value, failure
