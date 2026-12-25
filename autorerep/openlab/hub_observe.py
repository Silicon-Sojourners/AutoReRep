"""Targeted, repeatable fit observations. Only guest code imports torch."""

import inspect
from uuid import uuid4

import numpy as np

from ..local import read_json
from . import repojudge


def _trace(model, args, kwargs, site, call, slot):
    """Run inside the guest. Track one real call through operations to tensor outputs."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves
    from torch.utils.weak import WeakIdKeyDictionary

    def tensors(value):
        return [x for x in tree_leaves(value) if isinstance(x, torch.Tensor)]

    def vector(leaves):
        return torch.cat(
            [x.detach().reshape(-1).double().cpu() for x in leaves]
        ).numpy()

    class Path(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            downstream = any(x in lineage for x in tensors((args, kwargs)))
            result = func(*args, **(kwargs or {}))
            if downstream:
                for x in tensors(result):
                    lineage[x] = True
            return result

    def select(module, inputs, output):
        nonlocal count, activation
        count += 1
        if count != call:
            return
        x = tensors(output)[slot]
        activation = x.detach().cpu().clone()
        lineage[x] = True

    def identity(module, inputs, output):
        nonlocal count
        count += 1
        if count == call:
            # Exercise replacement at the same output slot, not another module call.
            from torch.utils._pytree import tree_flatten, tree_unflatten

            leaves, spec = tree_flatten(output)
            i = [i for i, v in enumerate(leaves) if isinstance(v, torch.Tensor)][slot]
            leaves[i] = leaves[i].clone()
            return tree_unflatten(leaves, spec)

    target = model.get_submodule(site)
    lineage = WeakIdKeyDictionary()
    count, activation = 0, None
    if model.training:
        raise ValueError("Use model.eval() and deterministic input preprocessing.")
    with torch.no_grad():
        plain = vector(tensors(model(*args, **kwargs)))
        handle = target.register_forward_hook(select)
        try:
            with Path():
                leaves = tensors(model(*args, **kwargs))
        finally:
            handle.remove()
        if activation is None:
            raise ValueError("Selected invocation was never reached.")
        affected = [i for i, x in enumerate(leaves) if x in lineage]
        if not affected:
            raise ValueError(
                "No tensor data path observed from selected call to returned output."
            )
        traced = vector(leaves)
        calls, count = count, 0
        handle = target.register_forward_hook(identity)
        try:
            noop = vector(tensors(model(*args, **kwargs)))
        finally:
            handle.remove()
        if calls != count:
            raise ValueError("Invocation count changed during the identity check.")
    return {
        "values": activation.double().numpy(),
        "plain": plain,
        "traced": traced,
        "noop": noop,
        "calls": calls,
        "endpoints": affected,
    }


def observation_command(plan, setup):
    """The user's program only runs through the existing isolated fit shell."""
    tag = "ARR_" + uuid4().hex
    capture = "dict(values=values)"
    source = ""
    if plan["observation_type"] == "torch":
        source = inspect.getsource(_trace)
        capture = (
            "_trace(model, args, globals().get('kwargs', {}), "
            f"{plan['site']!r}, {plan['call']}, {plan['slot']})"
        )
    return f"""python - <<'{tag}'
{setup}
import numpy as _np, os as _os
{source}
_record = {capture}
_np.savez(_os.environ['ARR_PROBE'], keys=keys, **_record)
print("Fit observation", _np.shape(_record['values']))
{tag}"""


def assess_site(base, path):
    """Compare saved arrays at identical fit row IDs. No model or target access."""
    from .hub_probes import _reduce

    plan = read_json(path / "protocol.json")
    torch_trace = plan["observation_type"] == "torch"
    fields = {"values", "keys"}
    if torch_trace:
        fields.update({"plain", "traced", "noop", "calls", "endpoints"})
    data = repojudge._arrays(path / "reading.npz", measurements=fields)
    if set(data) != fields:
        raise ValueError("Incomplete observation archive.")
    keys, x = data["keys"], data["values"]
    if (
        keys.ndim != 1
        or keys.dtype.kind not in "iu"
        or len(np.unique(keys)) != len(keys)
        or len(plan["axes"]) != x.ndim
        or not x.ndim
        or x.shape[0] != len(keys)
    ):
        raise ValueError(
            "Require distinct fit row indices, a leading row axis and one axis name per dimension."
        )
    with np.load(base / "explore/fit.npz", allow_pickle=False) as fit:
        n = len(fit["y"])
        if keys.min() < 0 or keys.max() >= n:
            raise ValueError("An observation key is outside the fit rows.")
        groups = fit["groups"][keys] if "groups" in fit else None
    facts = {
        "shape": list(x.shape),
        "value": _reduce(x.astype(float), plan["reduction"], groups),
        "rows": len(keys),
        "artifact": (path / "reading.npz").relative_to(base).as_posix(),
    }
    if not np.isfinite(facts["value"]):
        raise ValueError("Nonfinite fit statistic.")
    if torch_trace:
        if not np.array_equal(data["plain"], data["traced"]):
            raise ValueError(
                "Observation changed the model output. Repair instrumentation or stochastic inference."
            )
        if not np.array_equal(data["plain"], data["noop"]):
            raise ValueError(
                "Identity replacement changed the output. The site is unsafe for this operation."
            )
        calls = int(data["calls"].item())
        if calls < plan["call"]:
            raise ValueError("Requested call not reached in the model.")
        facts.update(
            calls=calls, endpoints=data["endpoints"].tolist(), unchanged=True, noop=True
        )
    if paired := plan.get("paired_artifact"):
        other = base / paired
        previous = read_json(other.parent / "protocol.json")
        with np.load(other, allow_pickle=False) as saved:
            if (
                not np.array_equal(keys, saved["keys"])
                or previous["preprocessing"] != plan["preprocessing"]
            ):
                raise ValueError(
                    "Pairing requires identical ordered fit rows and preprocessing."
                )
            facts["pairing"] = "same_rows"
            if (
                plan["axes"] == previous["axes"]
                and plan["unit"] == previous["unit"]
                and x.shape == saved["values"].shape
            ):
                delta = x.astype(float) - saved["values"]
                facts["paired_mean_difference"] = float(np.mean(delta))
                if not np.isfinite(facts["paired_mean_difference"]):
                    raise ValueError("Nonfinite paired statistic.")
    return facts
