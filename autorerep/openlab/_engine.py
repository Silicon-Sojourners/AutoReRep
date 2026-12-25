"""Shared-loop variant only. Appended after _paired.py."""

import copy
import torch
from torch import nn
from typing import TYPE_CHECKING

# The worker concatenates these sources. Imports here describe the bindings
# supplied by its selected driver, without importing the project on the host.
if TYPE_CHECKING:
    from ._guest_contract import CONFIG, build_model, make_component, make_optimizer
    from ._modules import load_project
    from ._paired import (_check_operator, _json_array, _layers, _loss, _pack,
                          _predict, _prerequisite, _seed_run, _trace)


def _base_model(data, seed):
    # Import exclusively from the staged source tree inside a fresh Linux container.
    project_import, state = load_project(data)
    import types

    produced = []

    class ProjectView:
        def __init__(self, module):
            self.module = module

        def __getattr__(self, attr):
            value = getattr(self.module, attr)
            if isinstance(value, types.ModuleType) and str(getattr(value, "__file__", "")).startswith(
                "<project>/"
            ):
                return ProjectView(value)
            if isinstance(value, nn.Module):
                produced.append(value)
            elif callable(value) and not getattr(value, "__module__", "").startswith("torch."):

                def factory(*args, **kwargs):
                    result = value(*args, **kwargs)
                    if isinstance(result, nn.Module):
                        produced.append(result)
                    return result

                return factory
            return value

    def project(name):
        return ProjectView(project_import(name))

    _seed_run(seed)
    model = build_model(project)
    if not isinstance(model, nn.Module) or not any(model is value for value in produced):
        raise ValueError("build_model must construct the imported project model using project(module)")
    if state is not None:
        model.load_state_dict(state, strict=True)
    model = model.to(device=CONFIG["device"], dtype=torch.float64)
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("No trainable project parameters")
    return model


def _optimizer(model, component=None):
    args = list(model.parameters())
    if component is not None:
        args += list(component.parameters())
    params = [p for p in args if p.requires_grad]
    opt = make_optimizer(params)
    if not isinstance(opt, torch.optim.Optimizer) or {id(p) for p in params} != {
        id(p) for g in opt.param_groups for p in g["params"]
    }:
        raise ValueError("make_optimizer must optimize the supplied trainable parameters")
    return opt


def _scheduler(opt):
    factory = globals().get("make_scheduler")
    return factory(opt, CONFIG["epochs"]) if factory else None


def _survey(model, x, y, seed):
    layers, z = _layers(model, x)
    # A real optimizer dry step on a disposable model verifies the complete binding.
    model.train()
    opt = _optimizer(model)
    schedule = _scheduler(opt)
    opt.zero_grad(set_to_none=True)
    initial = _loss(_predict(model, x), y)
    initial.backward()
    gradient = sum(p.grad.detach().square().sum() for p in model.parameters() if p.grad is not None)
    if not torch.is_tensor(gradient) or not torch.isfinite(gradient) or gradient <= 0:
        raise ValueError("Project loss did not backpropagate a finite nonzero gradient")
    opt.step()
    if schedule is not None:
        schedule.step()
    if not layers:
        raise ValueError("No unambiguous batch-first module was traced")
    report = dict(
        model=type(model).__name__,
        module=type(model).__module__,
        scheduler=type(schedule).__name__ if schedule is not None else None,
        objective=CONFIG["objective"],
        optimizer=type(opt).__name__,
        lr=opt.param_groups[0].get("initial_lr", opt.param_groups[0]["lr"]),
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        state_bytes=sum(v.numel() * v.element_size() for v in model.state_dict().values()),
        layers=layers,
        probe_rows=len(x),
        loss=initial.item(),
        gradient_norm=gradient.sqrt().item(),
        output_std=z.std(correction=0).item(),
        output_mean_square=z.square().mean().item(),
    )
    return {"trace": _json_array(report)}


def _batches(n, size, step, seed, shuffle=True):
    order = (
        torch.randperm(n, generator=torch.Generator().manual_seed(seed + step + 1))
        if shuffle
        else torch.arange(n)
    )
    return order.split(size)


def experiment(data, seed):
    cfg = CONFIG
    device = cfg["device"]
    classification = cfg["task"] == "classification"
    x = torch.as_tensor(data["X_train"], device=device, dtype=torch.float64)
    y = torch.as_tensor(
        data["y_train"],
        device=device,
        dtype=torch.long if classification else torch.float64,
    )
    if not classification:
        y = y.reshape(len(x), -1)
    base = _base_model(data, seed)
    size = min(len(x), cfg["batch_size"])
    count = min(size, 64)
    if cfg.get("inspect"):
        return _survey(base, x[:count], y[:count], seed)
    name, mode = cfg["site"], cfg["mode"]
    base.eval()
    h0, z0 = _trace(base, x[:count], base.get_submodule(name))
    scalar = _loss(z0, y[:count])
    initial = scalar.item()
    g0, w0 = None, None
    if mode == "gradient":
        weight = next(p for p in base.get_submodule(name).parameters() if p.requires_grad and p.ndim >= 2)
        g0 = torch.autograd.grad(scalar, weight)[0].detach().clone()
        w0 = weight.detach().clone()

    def probe_inputs():
        return tuple(
            a.detach().clone() if a is not None else None for a in (h0, z0, y[:count], x[:count], g0, w0)
        )

    value, failure = _prerequisite(cfg, probe_inputs)
    result = {"probe": value}
    if failure is None:
        return result
    test = torch.as_tensor(data["X_eval"], device=device, dtype=torch.float64)
    errors, norms, curves, updates = [], [], [], []
    counts = []
    for arm in ("candidate", "baseline", "control"):
        _seed_run(seed)
        model = copy.deepcopy(base)
        site = model.get_submodule(name)
        op = None
        if arm != "baseline":
            op = make_component(arm, tuple(h0.shape[1:])).to(device=device, dtype=torch.float64)
            if not isinstance(op, nn.Module):
                raise TypeError("make_component must return nn.Module")
            calibration = cfg["calibration"]
            if hasattr(op, "calibrate") != (calibration == "probe") or hasattr(op, "fit_inputs") != (
                calibration == "fit"
            ):
                raise ValueError(
                    "Component calibration must match plan: none, calibrate for probe, fit_inputs for full fit."
                )
            with torch.no_grad():
                if calibration == "probe":
                    op.calibrate(*probe_inputs())
                elif calibration == "fit":
                    op.fit_inputs(x.clone(), y.clone())
            counts.append(sum(p.numel() for p in op.parameters()))
            if mode == "gradient" and counts[-1]:
                raise ValueError("A gradient transformation must not have trainable parameters")
            h, z = _trace(model, x[:count], site)
            err, norm = _check_operator(op, mode, h, z, y[:count], x[:count], list(site.parameters()))
            errors.append(err)
            norms.append(norm)
        if arm == "candidate" and cfg.get("max_state") is not None:
            nbytes = sum(a.numel() * a.element_size() for m in (model, op) for a in m.state_dict().values())
            if nbytes > cfg["max_state"]:
                raise ValueError("Checkpoint and outputs exceed numeric transfer budget")
        opt = _optimizer(model, op)
        schedule = _scheduler(opt)
        curve = [initial]
        for step in range(cfg["epochs"]):
            model.train()
            if op is not None:
                op.train()
            weighted = []
            for bid, indices in enumerate(_batches(len(x), size, step, seed, cfg["shuffle"])):
                _seed_run((seed + step * len(x) + bid) % (2**32))
                xb, yb = x[indices], y[indices]
                opt.zero_grad(set_to_none=True)
                if op is not None and mode in {"activation", "objective"}:
                    h, z = _trace(model, xb, site, op if mode == "activation" else None)
                else:
                    z = _predict(model, xb)
                loss = _loss(z, yb)
                weighted.append(loss.detach() * len(indices))
                if op is not None and mode == "objective":
                    extra = op(h, z, yb, xb)
                    if extra.ndim:
                        raise ValueError("objective must be scalar")
                    loss = loss + extra
                loss.backward()
                if op is not None and mode == "gradient":
                    with torch.no_grad():
                        for p in site.parameters():
                            if p.grad is not None and p.ndim >= 2:
                                value = op(p.grad, p)
                                if value.shape != p.grad.shape:
                                    raise ValueError("gradient must preserve shape")
                                p.grad.copy_(value)
                opt.step()
            if schedule is not None:
                schedule.step()
            curve.append(torch.stack(weighted).sum().item() / len(x))
        curves.append(curve)
        model.eval()
        if op is not None:
            op.eval()
        with torch.no_grad():
            updates.append(
                sum((p - q).square().sum() for p, q in zip(model.parameters(), base.parameters()))
                .sqrt()
                .item()
            )
            predictions = []
            for v in test.split(size):
                pred = (
                    _trace(model, v, site, op)[1]
                    if op is not None and mode == "activation"
                    else _predict(model, v)
                )
                if classification:
                    pred = pred.softmax(dim=1)
                if cfg["task"] == "regression":
                    pred = pred.flatten()
                predictions.append(pred.cpu())
            result[arm] = torch.cat(predictions).numpy()
            if arm == "candidate" and "save_state" in data:
                result.update(_pack(model, op))
    if counts[0] != counts[1]:
        raise ValueError("Unmatched parameter counts for candidate and control")
    return dict(
        **result,
        counterexample_value=failure,
        calibration_rows={"none": 0, "probe": count, "fit": len(x)}[cfg["calibration"]],
        curves=curves,
        gradient_error=max(errors),
        min_gradient=min(norms),
        update_norm=updates[0],
        min_update=min(updates),
        component_parameters=counts[0],
        parameters=sum(p.numel() for p in base.parameters()),
    )
