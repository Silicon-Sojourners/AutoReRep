"""Benchmark training programs executed only inside the existing torch sandbox.

The host runs the original and the reference separately from generated interventions.
Interventions can introduce modules, losses, optimizers and gradient hooks.
"""

import math  # noqa: F401 - available to generated modules
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

# Late-bound by the sandbox when this source is assembled for an experiment.
intervene = optimizer = loss_fn = localize = witness = None
ARMS = globals().get("ARMS", ())
TASK = globals().get("TASK", "")
EPOCHS = globals().get("EPOCHS", 0)

D = "cuda" if torch.cuda.is_available() else "cpu"


class Base(nn.Module):
    def __init__(self, task, text_dim=0):
        super().__init__()
        self.task = task
        if task == "classification":
            self.body = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.SiLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                nn.SiLU(),
                nn.MaxPool2d(2),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(1568, 10))
        elif task == "pointcloud":
            self.body = nn.Sequential(
                nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 64), nn.SiLU()
            )
            self.head = nn.Linear(64, 40)
        elif task == "graph":
            self.body = nn.Sequential(
                nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU()
            )
            self.head = nn.Linear(32, 2)
        elif task == "forecasting":
            self.body = nn.Sequential(nn.Flatten(), nn.Linear(504, 64), nn.GELU())
            self.head = nn.Linear(64, 24)
        elif task in ("restoration", "segmentation"):
            self.body = nn.Sequential(
                nn.Conv2d(3, 24, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(24, 24, 3, padding=1),
                nn.SiLU(),
            )
            self.head = nn.Conv2d(24, 3 if task == "restoration" else 1, 3, padding=1)
        elif task == "readout":
            self.body, self.head = nn.Identity(), nn.Linear(1, 1, bias=False)
            self.head.weight.data.fill_(1.0)
        else:
            self.body = nn.Sequential(
                nn.Conv2d(3, 16, 5, 2, 2),
                nn.SiLU(),
                nn.Conv2d(16, 32, 3, 2, 1),
                nn.SiLU(),
                nn.AvgPool2d(4),
                nn.Flatten(),
            )
            self.head = nn.Linear(512, 32 if task == "retrieval" else 5)
            if task == "retrieval":
                self.text = nn.Linear(text_dim, 32)

    def forward(self, x, text=None):
        if self.task == "forecasting":
            return self.head(self.body(x / 20)) * 10 + x[:, -1, -1:]
        if self.task == "graph":
            a, features = x[:, :, :28], x[:, :, 28:]
            mask = features.sum(-1, keepdim=True)
            neighbors = (features + a @ features) / (1 + a.sum(-1, keepdim=True))
            return self.head(
                (self.body(neighbors) * mask).sum(1) / mask.sum(1).clamp_min(1)
            )
        if self.task == "readout":
            return self.head(self.body(x.mean(1)).unsqueeze(-1)).squeeze(-1)
        h = self.body(x)
        if self.task == "pointcloud":
            h = h.amax(1)
        z = self.head(h)
        if self.task == "retrieval":
            return 12 * F.normalize(z, dim=-1) @ F.normalize(self.text(text), dim=-1).T
        if self.task == "restoration":
            return x + z
        if self.task == "segmentation":
            return z[:, 0]
        if self.task == "detection":
            c, r, s = z.sigmoid().split([2, 2, 1], 1)
            return torch.cat([(c - r / 2).clamp(0, 1), (c + r / 2).clamp(0, 1), s], 1)[
                :, None, :
            ]
        return z


def objective(task, prediction, y):
    if task in ("classification", "pointcloud", "graph", "readout"):
        return F.cross_entropy(prediction, y.long())
    if task == "detection":
        area = (y[:, :, 2:4] - y[:, :, :2]).prod(-1) * y[:, :, 4]
        main = y[torch.arange(len(y)), area.argmax(1)]
        return F.l1_loss(prediction[:, 0, :4], main[:, :4]) + F.binary_cross_entropy(
            prediction[:, 0, 4], main[:, 4]
        )
    if task == "retrieval":
        ids = torch.arange(len(y), device=y.device)
        return (
            F.cross_entropy(prediction, ids) + F.cross_entropy(prediction.T, ids)
        ) / 2
    if task == "segmentation":
        return F.binary_cross_entropy_with_logits(prediction, y.float())
    return F.l1_loss(prediction, y.float())


def decode(task, z):
    if task in ("classification", "pointcloud", "graph", "readout"):
        return z.softmax(-1)
    if task == "restoration":
        return z.clamp(0, 1)
    if task == "segmentation":
        return z.sigmoid()
    return z


def inspect_forward(model, x, y, text, task):
    seen, handles = {}, []
    for key, module in model.named_modules():
        if not key or list(module.children()):
            continue

        def capture(m, inputs, out, k=key):
            if torch.is_tensor(out) and out.requires_grad:
                seen[k] = out
                out.retain_grad()

        handles.append(module.register_forward_hook(capture))
    model.eval()
    model.zero_grad(set_to_none=True)
    z = model(x, text)
    loss = objective(task, z, y)
    loss.backward()
    for h in handles:
        h.remove()
    items = {}
    for k, v in list(seen.items())[:15]:
        a = v.detach().flatten(1).float()
        a = a - a.mean(0)
        ev = torch.linalg.eigvalsh((a @ a.T).double()).clamp_min(0)
        p = ev / ev.sum().clamp_min(1e-12)
        items["layer_" + k.replace(".", "_")] = np.array(
            [
                *v.shape[1:],
                float((a * a).mean().sqrt()),
                float((-torch.special.xlogy(p, p).sum()).exp())
                if ev.sum() > 0
                else 0.0,
                float(v.grad.square().mean().sqrt()) if v.grad is not None else 0.0,
            ]
        )
    return items


def fit_arm(data, seed, task, arm, epochs):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    x, y, xq = [torch.as_tensor(data[k], device=D).float() for k in ("x", "y", "query")]
    text = torch.as_tensor(data["text"], device=D).float() if "text" in data else None
    aux = torch.as_tensor(data["aux"], device=D).float() if "aux" in data else None
    net = Base(task, 0 if text is None else text.shape[-1]).to(D)
    if arm in ("candidate", "control"):
        net = intervene(net, x, y, text, arm).to(D)
    if arm == "reference":
        if task == "forecasting":
            return dict(pred=xq[:, -24:, -1].cpu().numpy())
        if task == "restoration":
            return dict(pred=xq.cpu().numpy())
        if task == "readout":
            return dict(pred=xq[:, 0].softmax(-1).cpu().numpy())
    extra = arm in ("candidate", "control")
    opt = (
        optimizer(net)
        if extra and callable(optimizer)
        else torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    )
    order = torch.Generator().manual_seed(seed)
    trajectory = []
    for epoch in range(epochs):
        net.train()
        costs = []
        for idx in torch.randperm(len(x), generator=order).split(32):
            idx = idx.to(D)
            b = x[idx]
            z = net(b, text[idx] if text is not None else None)
            loss = objective(task, z, y[idx])
            if extra and callable(loss_fn):
                loss = loss_fn(net, b, y[idx], z, loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            costs.append(
                [
                    float(loss.detach()),
                    float(
                        sum(
                            p.grad.square().sum()
                            for p in net.parameters()
                            if p.grad is not None
                        ).sqrt()
                    ),
                ]
            )
            opt.step()
        trajectory.append(np.mean(costs, 0))
    net.eval()
    if arm == "localize":
        return localize(net, x[:32], y[:32], None if text is None else text[:32], seed)
    out = {
        "trajectory": np.asarray(trajectory),
        "parameters": sum(v.numel() for v in net.parameters()),
    }
    if arm == "baseline":
        out.update(
            inspect_forward(
                net, x[:32], y[:32], None if text is None else text[:32], task
            )
        )
    with torch.no_grad():
        pred = net(xq, aux)
        out["pred"] = decode(task, pred).detach().cpu().numpy().copy()
        if extra and task == "retrieval":
            idx = torch.arange(len(xq) - 1, -1, -1, device=D)
            cols = torch.arange(len(xq), device=D).roll(2)
            if not torch.allclose(
                net(xq[idx], aux[cols]), pred[idx][:, cols], rtol=2e-4, atol=2e-5
            ):
                raise ValueError(
                    "Retrieval outputs must follow both independent permutations."
                )
        if extra and len(xq) > 2 and task != "retrieval":
            split = torch.cat([net(v, None) for v in xq.chunk(2)])
            if not torch.allclose(split, pred, rtol=2e-4, atol=2e-5):
                raise ValueError("Prediction depends on evaluation batch composition.")
        if extra:
            measured = witness(
                net, xq.clone(), None if aux is None else aux.clone(), pred.clone()
            )
            if measured.shape != (len(xq),):
                raise ValueError("witness must return exactly [N]")
            out["signal"] = measured.float().cpu().numpy()
    return out


def experiment(data, seed):
    out = {}
    for arm in ARMS:
        values = fit_arm(
            data, seed + (9109 if arm == "reference" else 0), TASK, arm, EPOCHS
        )
        out.update(
            {arm if k == "pred" else arm + "_" + k: v for k, v in values.items()}
        )
    return out
