"""Executed only inside the original project's offline PyTorch container."""

import re
import traceback

import numpy as np
import torch


def _shape(t):
    if torch.is_tensor(t):
        return f"{list(t.shape)} {t.dtype}"
    if isinstance(t, np.ndarray):
        return f"{list(t.shape)} {t.dtype.name}"
    return ""


def matmul_conflict(message):
    """Use dimensions actually reported by the backend, never guess the operands."""
    matrix = re.search(
        r"shapes cannot be multiplied \((\d+)x(\d+) and (\d+)x(\d+)\)", message
    )
    if matrix:
        m, k, j, n = matrix.groups()
        return f"Matmul [{m},{k}] @ [{j},{n}] has inner dimensions {k} != {j}."
    for pattern in (
        r"size mismatch, got input \(\d+\), mat \(\d+x(\d+)\), vec \((\d+)\)",
        r"batch2 tensor to be: \[\d+, (\d+)\] but got: \[\d+, (\d+)\]",
        r"inconsistent tensor size, expected tensor \[(\d+)\] and src \[(\d+)\]",
        r"matmul: .*\(size (\d+) is different from (\d+)\)",
    ):
        match = re.search(pattern, message)
        if match and match[1] != match[2]:
            return f"Contracted dimensions disagree: {match[1]} != {match[2]}."
    return ""


def _invoke(fn, *args):
    try:
        return fn(*args)
    except Exception as exc:  # noqa: BLE001 - suppress arbitrary candidate error payloads
        # Report shapes only. The exception, source and dictionary keys may contain data.
        frames = [
            (f, line)
            for f, line in traceback.walk_tb(exc.__traceback__)
            if re.search(
                r"(?:^|[/\\])(?:candidate|math_witness)\.py$", f.f_code.co_filename
            )
        ]
        evidence = []
        for frame, line in reversed(frames):
            evidence.append(f"{frame.f_code.co_filename.split('/')[-1]}:{line}")
            local = frame.f_locals
            for name, item in local.items():
                if info := _shape(item):
                    evidence.append(f"{name}={info}")
            for name, item in local.items():
                if type(item) is dict:
                    for key, value in item.items():
                        if info := _shape(value):
                            known = (
                                type(key) is str
                                and key.isidentifier()
                                and key in frame.f_code.co_consts
                            )
                            evidence.append(f"{name}[{key if known else '?'}]={info}")
                        if len(evidence) >= 24:
                            break
        conflict = matmul_conflict(str(exc))
        if conflict:
            conflict += " Row vectors [N,D] @ [D,K] -> [N,K]."
        raise RuntimeError(
            f"{getattr(fn, '__name__', 'operator')} {type(exc).__name__}. {' '.join(evidence)[:1100]} "
            f"{conflict} Return displacement in the original activation shape."
        ) from None


def _differential(model, module, before, support, reference, device):
    """Local centered score pullback for a row-separable, tensor-to-logit suffix."""
    result = None
    with torch.enable_grad():
        for i in range(0, len(support), 32):
            x = torch.as_tensor(support[i : i + 32], device=device, dtype=torch.float32)
            leaves = []

            def track(t, leaves=leaves):
                if not torch.is_tensor(t) or t.ndim != 2:
                    raise ValueError(
                        "Logit derivatives need a two-dimensional activation."
                    )
                leaves.append(t.detach().requires_grad_(True))
                return leaves[-1]

            hook = (
                module.register_forward_pre_hook(
                    lambda m, args: (track(args[0]), *args[1:])
                )
                if before
                else module.register_forward_hook(lambda m, args, z: track(z))
            )
            try:
                scores = model(x)
            finally:
                hook.remove()
            p = torch.as_tensor(
                reference[i : i + len(x)], device=device, dtype=torch.float32
            )
            if (
                len(leaves) != 1
                or scores.shape != p.shape
                or not torch.allclose(
                    scores.float().softmax(1), p, atol=2e-5, rtol=2e-4
                )
            ):
                raise ValueError(
                    "The traced logits do not represent the supplied predictor."
                )
            centered = scores - scores.mean(1, keepdim=True)
            gradients = [
                torch.autograd.grad(
                    centered[:, k].sum(), leaves[0], retain_graph=k + 1 < scores.size(1)
                )[0]
                for k in range(scores.size(1))
            ]
            part = torch.stack(gradients, 1).float()
            if result is None:
                result = part.new_empty((len(support), *part.shape[1:]))
            result[i : i + len(part)] = part
    return result


def intervention(
    model,
    predictor,
    program,
    site,
    support,
    labels,
    batch_size,
    seed,
    *,
    local=False,
    pullback=False,
    witness=None,
):
    """Fit on unchanged activations. Each query passes once through the original predictor."""
    before = site.endswith(" (input)")
    name = site.removesuffix(" (input)")
    module = dict(model.named_modules())["" if name == "<root>" else name]

    def forward(x, apply):
        rows = []

        def replace(t):
            if not torch.is_tensor(t) or t.ndim < 2 or not t.is_floating_point():
                raise ValueError("Choose a module with a floating-point batch tensor.")
            rows.append(len(t))
            return apply(t)

        def change(out):
            if isinstance(out, (list, tuple)):
                parts = (replace(out[0]), *out[1:])
                if hasattr(out, "_fields"):
                    return type(out)(*parts)
                return type(out)(parts)
            return replace(out)

        hook = (
            module.register_forward_pre_hook(lambda m, args: change(args))
            if before
            else module.register_forward_hook(lambda m, args, out: change(out))
        )
        try:
            p = np.asarray(predictor(model, x))
        finally:
            hook.remove()
        if sum(rows) != len(x):
            raise ValueError(
                "Select a site with one activation per example on this path."
            )
        return p

    features = []

    def capture(h):
        features.append(h.detach().float().clone())
        return h

    prob = np.concatenate(
        [
            forward(support[i : i + batch_size], capture)
            for i in range(0, len(support), batch_size)
        ]
    )
    device = features[0].device
    # Fixed label-blind reference activations for fit-only neighborhood probes.
    # Keep them off the device while the operator fits. No such cache at scoring.
    gallery = torch.cat([v.cpu() for v in features]) if local else None
    # Provide read-only-in-effect copies, never the original network or any query image.
    buffers = {k: v.detach().clone() for k, v in model.named_buffers() if v.ndim <= 2}
    if pullback:
        buffers.update(
            {"param:" + k: v.detach().clone() for k, v in model.named_parameters()}
        )
        buffers["support_logits"] = torch.cat(
            [
                model(
                    torch.as_tensor(
                        support[i : i + batch_size], device=device, dtype=torch.float32
                    )
                ).detach()
                for i in range(0, len(support), batch_size)
            ]
        )
        if any(
            "logit_jacobian" in fn.__code__.co_consts
            for fn in (
                *vars(program).values(),
                *(vars(witness).values() if witness else ()),
            )
            if hasattr(fn, "__code__")
        ):
            buffers["logit_jacobian"] = _differential(
                model, module, before, support, prob, device
            )
    if witness and witness.independent_fit:
        expected_state = _invoke(
            witness.fit_operator,
            torch.cat(features),
            torch.tensor(prob, device=device, dtype=torch.float32),
            torch.tensor(labels, device=device, dtype=torch.long),
            {k: v.clone() for k, v in buffers.items()},
        )
    state = _invoke(
        program.fit_operator,
        torch.cat(features),
        torch.as_tensor(prob, device=device, dtype=torch.float32),
        torch.as_tensor(labels, device=device, dtype=torch.long),
        buffers,
    )
    features.clear()
    del buffers

    certify = witness is not None and hasattr(witness, "certificate")
    if certify:
        # Hold fitted coefficients fixed. Evaluate the derivative and finite
        # difference in double precision even when the edit itself is float32.
        from torch.utils._pytree import tree_map

        expected_state = tree_map(
            lambda t: t.double() if torch.is_tensor(t) and t.is_floating_point() else t,
            expected_state,
        )

    def single_delta(row, *, reference=False):
        # Keep the backbone batched but do not expose neighboring queries
        # to a reduction (e.g. a median) inside the proposed intervention.
        fn = witness if reference else program
        fitted = expected_state if reference and witness.independent_fit else state
        value = _invoke(
            fn.displacement,
            fitted,
            row.double().clone() if reference and certify else row.clone(),
        )
        if (
            not torch.is_tensor(value)
            or value.shape != row.shape
            or not value.is_floating_point()
        ):
            raise ValueError(
                f"displacement must return a floating tensor with h shape {_shape(row)}. "
                f"Received {_shape(value) or 'a non-tensor'}."
            )
        return value.to(row)

    # vmap gives the operator a singleton query dimension, as in single_delta.
    # Fall back for data-dependent control flow or operators without a batching rule.
    map_enabled = {False: len(support) >= 4096, True: len(support) >= 4096}

    def can_fallback(exc):
        message = str(exc.__context__ or exc).lower()
        return any(
            token in message
            for token in (
                "vmap",
                "batchedtensor",
                "batching rule",
                "data-dependent",
                "item()",
            )
        )

    def solve(rows, reference=False):
        if map_enabled[reference] and hasattr(torch, "vmap"):
            try:

                def apply(row):
                    return single_delta(row.unsqueeze(0), reference=reference).squeeze(
                        0
                    )

                return torch.vmap(apply, randomness="error")(rows)
            except (RuntimeError, NotImplementedError) as exc:
                if not can_fallback(exc):
                    raise
                map_enabled[reference] = False
        return torch.cat(
            [single_delta(row, reference=reference) for row in rows.split(1)]
        )

    def run(
        x,
        dose=1.0,
        shuffled=False,
        shared=None,
        *,
        neighbors=None,
        shift=0.0,
        compare=None,
    ):
        geometry = []
        start = 0

        def modify(h):
            nonlocal start
            a = h.detach().float()
            if neighbors is not None:
                if gallery is None:
                    raise ValueError("Local probes only use a training complement.")
                anchor = gallery[neighbors[start : start + len(a)]].to(a)
                start += len(a)
                a = (a + shift * (a - anchor)).to(h).float()
                if dose == 0:
                    geometry.append(torch.zeros(len(a), 2, device=a.device))
                    return a.to(h)
            if shared is not None and len(geometry) < len(shared):
                original, d = shared[len(geometry)]
                if not torch.equal(original, a):
                    raise ValueError(
                        "Activation changed between probes. Choose a deterministic site."
                    )
            else:
                d = solve(a)
                if shared is not None:
                    shared.append((a.clone(), d))
            if not torch.isfinite(d).all():
                raise ValueError("Nonfinite displacement.")
            if compare is not None:
                ref = solve(a, reference=True)
                if not torch.isfinite(ref).all():
                    raise ValueError("Nonfinite mathematical witness.")
                # Keep only lengths. No labels or cross-query operations in either program.
                lengths = torch.stack(
                    [v.flatten(1).norm(dim=1) for v in (a, d, ref, d - ref, d + ref)],
                    dim=1,
                )
                if certify:

                    def evidence(x, delta):
                        return _invoke(
                            witness.certificate,
                            expected_state,
                            x.unsqueeze(0),
                            delta.unsqueeze(0),
                        )

                    try:
                        proof = torch.vmap(evidence, randomness="error")(a, d)
                    except (RuntimeError, NotImplementedError) as exc:
                        if not can_fallback(exc):
                            raise
                        proof = torch.stack(
                            [evidence(x, delta) for x, delta in zip(a, d, strict=True)]
                        )
                    if not torch.isfinite(proof).all():
                        raise ValueError(
                            "Nonfinite potential or derivative. Check domain and norm at zero."
                        )
                    lengths = torch.cat((lengths.double(), proof), dim=1)
                compare.append(lengths.detach().cpu().numpy())
            if shuffled:
                # Same channel permutation across rows and batches. Norm matched per row.
                axis = 1 if d.ndim >= 4 else d.ndim - 1
                rng = torch.Generator().manual_seed(seed)
                width = d.shape[axis]
                if width < 2:
                    raise ValueError("Select a site with two or more channels.")
                order = torch.randperm(width, generator=rng)
                if torch.equal(order, torch.arange(width)):
                    order = order.roll(1)
                d = d.index_select(axis, order.to(device))
            geometry.append(
                torch.stack([t.flatten(1).norm(dim=1) for t in (a, d)], dim=1)
            )
            return (a + dose * d).to(h)

        p = forward(x, modify)
        return p, torch.cat(geometry).cpu().numpy()

    return run
