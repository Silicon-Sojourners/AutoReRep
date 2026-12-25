"""Paired interventions on a live PyTorch model, independent of task and trainer.

Standalone callers provide the model's forward path and an aggregate scorer.
OpenLab embeds this module in the isolated guest only for a requested probe.
"""

import math
from contextlib import ExitStack


def patch_effects(model, inputs, contrast, sites, predict, score, seed, project=None):
    """Measure each site and their joint effect on matched original/altered rows.

    contrast(x) returns altered inputs. project(name, current, donor) returns
    the displacement to apply. Only score(output) has to understand the task.
    It should return a dictionary of aggregate scalars with a lower-is-better
    'loss'. Control directions have the same per-row norm at *each* site as
    the realized intervention, even when a prior patch already changed it.
    """
    import torch

    if not sites or isinstance(sites, str) or len(set(sites)) != len(sites):
        raise ValueError("Patch site names must be unique and nonempty")
    modules = {name: model.get_submodule(name) for name in sites}
    n = len(inputs)

    def paired(fn, *args):
        ref = args[0]

        def apply(tensors):
            value = fn(*(a.clone() for a in tensors))
            if (
                not torch.is_tensor(value)
                or value.shape != tensors[0].shape
                or value.dtype != ref.dtype
                or value.device != ref.device
                or not torch.isfinite(value).all()
            ):
                raise ValueError(
                    "Patch requires finite tensors with unchanged shape, dtype and device"
                )
            return value

        full = apply(args)
        if n > 1:
            halves = torch.cat([apply(xs) for xs in zip(*(a.chunk(2) for a in args))])
            if not torch.allclose(full, halves):
                raise ValueError("Patch depends on other samples")
        return full

    def measure(x, names, update):
        seen = set()

        def hook(name):
            def change(module, args, out):
                h = out[0] if isinstance(out, (tuple, list)) else out
                if (
                    name in seen
                    or not torch.is_tensor(h)
                    or not h.is_floating_point()
                    or h.ndim < 2
                    or len(h) != n
                ):
                    raise ValueError(
                        "Patch site must emit one batch-first tensor per call"
                    )
                seen.add(name)
                value = update(name, h)
                if value is None:
                    return
                if isinstance(out, tuple):
                    if hasattr(out, "_fields"):
                        return type(out)(value, *out[1:])
                    return (value, *out[1:])
                if isinstance(out, list):
                    return [value, *out[1:]]
                return value

            return change

        with ExitStack() as hooks:
            for name in names:
                hooks.enter_context(modules[name].register_forward_hook(hook(name)))
            output = predict(model, x.clone())
        if seen != set(names):
            raise ValueError("Patch site missing in replay")
        metrics = {k: float(v) for k, v in score(output).items()}
        if "loss" not in metrics or not all(math.isfinite(v) for v in metrics.values()):
            raise ValueError("Expected a finite loss and scalar metrics")
        return metrics

    def capture(x):
        cache = {}

        def remember(name, h):
            cache[name] = h.clone()

        return measure(x, sites, remember), cache

    def direction(x, names, start, donor):
        sizes, norms = {}, {}

        def transfer(name, h):
            other = donor[name]
            if other.shape != h.shape:
                raise ValueError("Patch site changed shape")
            if project is None:
                changed = other.clone()
            else:
                changed = h + paired(lambda a, b: project(name, a, b), h, other)
            sizes[name] = h.numel()
            norms[name] = (changed - h).flatten(1).double().norm(dim=1, keepdim=True)
            return changed

        result = measure(x, names, transfer)

        def control(sign):
            # Antithetic pair cancels accidental first-order alignment. Use an
            # isolated generator and common directions across related tests.
            def change(name, h):
                gen = torch.Generator(device=h.device).manual_seed(
                    seed + sites.index(name)
                )
                v = torch.randn(
                    (n, h[0].numel()),
                    generator=gen,
                    dtype=torch.float64,
                    device=h.device,
                )
                matched = v * (
                    sign * norms[name] / v.norm(dim=1, keepdim=True).clamp_min(1e-30)
                )
                return h + matched.reshape_as(h).to(h.dtype)

            return measure(x, names, change)

        plus, minus = control(1), control(-1)
        controls = {k: (plus[k] + minus[k]) / 2 for k in result}
        rms = {k: (norms[k].square().sum().item() / sizes[k]) ** 0.5 for k in names}
        return {
            "loss": result["loss"],
            "benefit": start["loss"] - result["loss"],
            "control_loss": controls["loss"],
            "control_benefit": start["loss"] - controls["loss"],
            "advantage": controls["loss"] - result["loss"],
            "control_losses": [plus["loss"], minus["loss"]],
            "shift_rms": (
                sum(rms[k] ** 2 * sizes[k] for k in names) / sum(sizes.values())
            )
            ** 0.5,
            "by_site_rms": rms,
            "metrics": result,
            "control_metrics": controls,
        }

    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            altered = paired(contrast, inputs)
            if torch.equal(inputs, altered):
                raise ValueError("Patch unchanged inputs")
            original, source = capture(inputs)
            modified, dest = capture(altered)
            tests = []
            groups = [[name] for name in sites]
            if len(sites) > 1:
                groups.append(list(sites))
            for names in groups:
                tests.append(
                    {
                        "sites": names,
                        "forward": direction(altered, names, modified, source),
                        "reverse": direction(inputs, names, original, dest),
                    }
                )
            return {
                "rows": n,
                "sites": list(sites),
                "baseline_loss": original["loss"],
                "contrast_loss": modified["loss"],
                "baseline": original,
                "contrast": modified,
                "tests": tests,
                "changed_rows": int((inputs != altered).reshape(n, -1).any(1).sum()),
                "control": "antithetic_gaussian_per_row_per_site",
            }
    finally:
        for module, training in modes:
            module.training = training
