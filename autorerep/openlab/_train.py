# Shared paired training driver, appended to the model's two loss functions in the sandbox.
import torch
from torch import nn

from typing import TYPE_CHECKING

# The worker concatenates these sources. Imports here describe the bindings
# supplied by its selected driver, without importing the project on the host.
if TYPE_CHECKING:
    from ._guest_contract import CONFIG, penalty, prerequisite


def derivative(arm, h, z, y, x):
    # Probe the actual function on its inputs, independently of the model Jacobian.
    args = [a.detach().clone().requires_grad_() for a in (h, z)]
    term = penalty(arm, *args, y, x)
    grads = torch.autograd.grad(term, args, allow_unused=True)
    norm = sum(g.square().sum() for g in grads if g is not None).sqrt()
    errors = []
    for _ in range(3):
        # Unit RMS per coordinate, to avoid vanishing differences in large batches.
        direction = [torch.randn_like(a) for a in args]
        exact = sum((g * d).sum() for g, d in zip(grads, direction) if g is not None)
        with torch.no_grad():

            def shifted(delta):
                return penalty(arm, *[a + delta * d for a, d in zip(args, direction)], y, x)

            approx = (shifted(1e-6) - shifted(-1e-6)) / 2e-6
            errors.append((approx - exact).abs() / (1 + exact.abs() + approx.abs()))
    return torch.stack(errors).max(), norm


def experiment(data, seed):
    c = CONFIG
    device = c["device"]
    classification = c["task"] == "classification"

    def tensor(v, dtype=torch.float64):
        return torch.tensor(v, device=device, dtype=dtype)

    x, test = tensor(data["X_train"]), tensor(data["X_eval"])
    y = (
        tensor(data["y_train"], torch.long)
        if classification
        else tensor(data["y_train"]).reshape(len(x), -1)
    )
    width = c["classes"] if classification else y.shape[1]
    layers = [x.shape[1]] + (c["layers"] or [64, width])
    if "W0" in data:
        layers = [x.shape[1], data["W0"].shape[1]] + ([width] if "W1" in data else [])
    output, curves, errors, norms = {}, [], [], []
    for arm in ("candidate", "baseline", "control"):
        torch.manual_seed(seed)
        model = nn.ModuleList(
            nn.Linear(a, b, dtype=torch.float64, device=device) for a, b in zip(layers, layers[1:])
        )
        with torch.no_grad():
            if "W0" in data:
                for i, layer in enumerate(model):
                    layer.weight.copy_(tensor(data[f"W{i}"]).T)
                    layer.bias.copy_(tensor(data[f"b{i}"]).reshape(-1))

        def forward(v):
            h = model[0](v)
            if len(model) == 1:
                return h, h
            h = torch.relu(h)
            return h, model[1](h)

        if arm == "candidate":
            with torch.no_grad():
                h, z = forward(x)
                if c.get("inspect"):
                    return dict(
                        hidden_mean_square=h.square().mean().item(),
                        hidden_std=h.std(correction=0).item(),
                        output_mean_square=z.square().mean().item(),
                        output_std=z.std(correction=0).item(),
                        output_within_row_variance=z.var(1, correction=0).mean().item(),
                        hidden_zero_fraction=(h == 0).double().mean().item(),
                    )
                value = prerequisite(h, z, y, x).item()
                output["probe"] = value
                if "threshold" in c:
                    passed = value >= c["threshold"] if c["operator"] == ">=" else value <= c["threshold"]
                    if not passed:
                        return output
        opt = getattr(torch.optim, c["optimizer"])(model.parameters(), lr=c["lr"], foreach=False)
        trajectory = []
        for step in range(c["epochs"] + 1):
            opt.zero_grad(set_to_none=True)
            h, z = forward(x)
            if step == 0:
                if arm != "baseline":
                    err, norm = derivative(arm, h, z, y, x)
                    errors.append(err)
                    norms.append(norm)
            base = nn.functional.cross_entropy(z, y) if classification else nn.functional.mse_loss(z, y)
            trajectory.append(base.detach())
            if step == c["epochs"]:
                break
            loss = base if arm == "baseline" else base + penalty(arm, h, z, y, x)
            loss.backward()
            opt.step()
        curves.append(torch.stack(trajectory))
        with torch.no_grad():
            pred = forward(test)[1]
            if classification:
                pred = pred.softmax(dim=1)
            if c["task"] == "regression":
                pred = pred.flatten()
            output[arm] = pred.cpu().numpy()
            if arm == "candidate":
                for i, layer in enumerate(model):
                    output[f"learned_W{i}"] = layer.weight.detach().T.cpu().numpy()
                    output[f"learned_b{i}"] = layer.bias.detach().cpu().numpy()
    output["curves"] = torch.stack(curves).cpu().numpy()
    output["gradient_error"] = torch.stack(errors).max().item()
    output["min_gradient"] = torch.stack(norms).min().item()
    return output
