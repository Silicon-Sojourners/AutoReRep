"""Exploratory model criticism on fit rows. No run or file access."""

import numpy as np


def classify_logits(logits, labels, *, seed=0):
    """Explore scale and class-specific errors on separate halves of fit rows.
    Aggregate only. The original model may already have seen both halves.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    if z.ndim != 2 or z.shape[1] < 2 or y.shape != (len(z),):
        raise ValueError("Expected logits [rows, classes] and labels [rows].")
    n, c = z.shape
    if (
        not np.isfinite(z).all()
        or not np.isfinite(y).all()
        or np.any((y < 0) | (y >= c) | (y != np.floor(y)))
    ):
        raise ValueError("Expected finite logits and integer class indices.")
    y = y.astype(np.int64)
    out = {"scope": "fit_only", "rows": n, "classes": c}
    if n < 8:
        return dict(out, status="insufficient")

    def rnd(x):
        return round(float(x), 7)

    def prob(x):
        e = np.exp(x - x.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def nll(x, target):
        a = x - x.max(1, keepdims=True)
        return np.log(np.exp(a).sum(1)) - a[np.arange(len(x)), target]

    first, second = np.array_split(np.random.default_rng(seed).permutation(n), 2)
    a, b = z[first], z[second]
    ya, yb = y[first], y[second]
    # Positive inverse temperature minimizes convex calibration loss.
    beta = 1.0
    if np.max(np.ptp(a, axis=1)) > 0:
        left, right = 1 / 64, 64
        az = a - a.max(1, keepdims=True)
        truth = az[np.arange(len(first)), ya].mean()
        for _ in range(26):
            m = (left + right) / 2
            if (az * prob(az * m)).sum(1).mean() > truth:
                right = m
            else:
                left = m
        beta = (left + right) / 2

    def offset(values):
        expected = prob(values).sum(0)
        count = np.bincount(ya, minlength=c)
        return np.log((count + 0.5) / (expected + 0.5))

    bias, residual = offset(a), offset(beta * a)
    original = nll(b, yb)
    temp = nll(beta * b, yb)
    reverse = nll(b / beta, yb)
    shift = nll(b + bias, yb)
    joint = nll(beta * b + residual, yb)

    def contrast(d):
        mean = d.mean()
        se = d.std(ddof=1) / np.sqrt(len(d))
        mark = "unclear"
        if abs(mean) > max(2 * se, 1e-10):
            mark = "lower" if mean > 0 else "higher"
        return {"gain": rnd(mean), "se": rnd(se), "loss": mark}

    p = prob(z)
    pred = p.argmax(1)
    correct = pred == y
    conf = p.max(1)
    mistake = ~correct
    rivals = []
    if mistake.any():
        pair, count = np.unique(y[mistake] * c + pred[mistake], return_counts=True)
        for i in np.argsort(-count)[:3]:
            if count[i] >= 2:
                rivals.append([int(pair[i] // c), int(pair[i] % c), int(count[i])])
    excess = p.mean(0) - np.bincount(y, minlength=c) / n
    over = [[int(j), rnd(excess[j])] for j in np.argsort(-abs(excess))[:3]]
    confidence = []
    for ids in np.array_split(np.argsort(conf), 3):
        confidence.append([len(ids), rnd(conf[ids].mean()), rnd(correct[ids].mean())])
    contrasts = {
        "scale": contrast(original - temp),
        "opposite_scale": contrast(original - reverse),
        "class_shift": contrast(original - shift),
        "shift_after_scale_vs_scale": contrast(temp - joint),
        "scale_vs_shift": contrast(shift - temp),
    }
    facts = [
        f"Split fit rows. The first {len(first)} estimate inverse temperature β={beta:.5g}. On the other {len(second)}, cross-entropy reduction is {contrasts['scale']['gain']:.5g} ± {contrasts['scale']['se']:.4g} (SE), versus {contrasts['opposite_scale']['gain']:.5g} in the opposite direction. Rankings are unchanged.",
        f"Class shift. Second-half fit cross-entropy reduction is {contrasts['class_shift']['gain']:.5g} ± {contrasts['class_shift']['se']:.4g} (SE). Additional reduction after temperature scaling is {contrasts['shift_after_scale_vs_scale']['gain']:.5g}.",
    ]
    return dict(
        out,
        facts=facts,
        accuracy=rnd(correct.mean()),
        mean_log_loss=rnd(nll(z, y).mean()),
        confidence_minus_accuracy=rnd(conf.mean() - correct.mean()),
        confidence_thirds_n_conf_acc=confidence,
        errors_true_pred_count=rivals,
        largest_pred_minus_label_mass=over,
        fit_split=list(map(len, (first, second))),
        inverse_temperature=rnd(beta),
        boundary=bool(beta < 1 / 64 + 1e-6 or beta > 64 - 1e-6),
        log_loss_contrasts=contrasts,
        meaning="Fit rows are randomly split in half. The first half estimates β>0 and class offsets log((true count + 0.5)/(predicted mass + 0.5)). "
        "The second half compares per-example cross-entropy advantages of βz, z/β and z + offset against raw z. vs denotes the named comparator. "
        "Positive gain means lower loss. se is the paired standard error of the mean. A 2se flag is exploratory only. Positive temperature scaling preserves class rank. "
        "Class offsets can reflect sampling variation. These are neither independent validation nor causal proof.",
    )


def _paired_score(error, estimate, null_estimate):
    """Per-row reduction in error energy. Never pool dependent coordinates as rows."""

    def relative(target, guess):
        den = np.square(target).sum(1)
        shift = ((2 * target - guess) * guess).sum(1)
        return np.divide(shift, den, out=np.zeros_like(den), where=den > 0)

    scores = relative(error, estimate)
    control = relative(error, null_estimate)
    return _contrast(scores, control)


def _contrast(scores, control):
    def se(v):
        return v.std(ddof=1) / np.sqrt(len(v))

    advantage = scores - control
    direction = scores.mean() > max(3 * se(scores), 1e-9)
    distinct = advantage.mean() > max(3 * se(advantage), 1e-9)
    return {
        "gain": round(float(scores.mean()), 6),
        "se": round(float(se(scores)), 6),
        "null": round(float(control.mean()), 6),
        "gap_se": round(float(se(advantage)), 6),
        "clue": bool(direction and distinct),
    }


def _blocks(array, width, step):
    return (
        array.reshape(len(array), -1, width, step)
        .transpose(0, 1, 3, 2)
        .reshape(len(array), -1, width)
    )


def _pattern(blocks):
    """Estimate shared direction, without guessing a Fourier frequency or sign."""
    matrix = blocks.reshape(-1, blocks.shape[-1])
    # Use the smaller covariance. For large matrices a few power iterations
    # avoid creating either of the quadratic arrays.
    if matrix.shape[1] <= 96:
        v = np.linalg.eigh(np.einsum("ni,nj->ij", matrix, matrix))[1][:, -1]
    elif len(matrix) <= 96:
        left = np.linalg.eigh(np.einsum("in,jn->ij", matrix, matrix))[1][:, -1]
        v = np.einsum("i,ij->j", left, matrix)
    else:
        v = matrix[np.argmax(np.square(matrix).sum(1))]
        for _ in range(6):
            weights = np.einsum("ij,j->i", matrix, v)
            v = np.einsum("i,ij->j", weights, matrix)
            v = v / (np.linalg.norm(v) or 1.0)
    if v[np.argmax(abs(v))] < 0:
        v = -v
    return v * (np.sqrt(len(v)) / (np.linalg.norm(v) or 1.0))


def _direction(y, spec):
    if spec["kind"] == "template":
        return spec["vector"]
    if spec["kind"] == "lag":
        return np.roll(y, spec["lag"], axis=-1) - y
    if spec["kind"] == "quadratic":
        return y**2
    return y


def _predict_missing(d, basis):
    """Predict a missing error coordinate from the *other* coordinates in its block.

    For rank-one least squares, the residual off coordinate t equals the
    ordinary residual divided by (1 - leverage[t]). At unit leverage there is
    no remaining information, so predict zero instead.
    """
    energy = (basis * basis).sum(-1, keepdims=True)
    dot = (d * basis).sum(-1, keepdims=True)
    scale = np.divide(dot, energy, out=np.zeros_like(dot), where=energy > 0)
    leverage = np.divide(basis**2, energy, out=np.zeros_like(basis), where=energy > 0)
    prediction = np.divide(
        scale * basis - leverage * d,
        1 - leverage,
        out=np.zeros_like(d),
        where=leverage < 1 - 1e-8,
    )
    return prediction, scale


def _layouts(d):
    yield d, 1
    for width in range(5, min(d, 513)):
        if d % width == 0:
            yield width, 1
            yield width, d // width


def _learn_candidates(d, y):
    """Search layouts on the first panel only. Keep one per family."""
    winners = {}
    for width, step in _layouts(d.shape[1]):
        e, t = _blocks(d, width, step), _blocks(y, width, step)
        # Project onto all circular differences with FFTs. Squaring before
        # aggregation keeps effects with opposite amplitudes from cancelling.
        spectrum = np.fft.rfft(t)
        corr = np.fft.irfft(np.fft.rfft(e) * spectrum.conj(), n=width)
        auto = np.fft.irfft(abs(spectrum) ** 2, n=width)
        den = 2 * (auto[..., :1] - auto)
        projection = np.divide(
            (corr - corr[..., :1]) ** 2,
            den,
            out=np.zeros_like(den),
            where=den > np.abs(auto[..., :1]) * 1e-12,
        )
        lag = 1 + int(np.argmax(projection.sum((0, 1))[1:]))
        if lag > width // 2:
            lag -= width
        for spec in (
            {"kind": "template"},
            {"kind": "linear"},
            {"kind": "quadratic"},
            {"kind": "lag", "lag": lag},
        ):
            # Free templates can memorize the largest flattened axis. Estimate
            # them on disjoint rows even inside the layout search panel.
            if spec["kind"] == "template":
                left, right = np.array_split(e, 2)
                directions = [(left, _pattern(right)), (right, _pattern(left))]
            else:
                directions = [(e, _direction(t, spec))]
            gain = 0.0
            for part, v in directions:
                prediction, _ = _predict_missing(part, v)
                gain += (prediction * (2 * part - prediction)).sum()
            gain /= np.square(e).sum() or 1.0
            kind = spec["kind"]
            # Equal explanatory power favors fewer sample-specific coefficients.
            if kind not in winners or gain > winners[kind]["search_gain"] + 1e-9:
                winners[kind] = dict(
                    spec, width=width, step=step, search_gain=float(gain)
                )
    chosen = winners["template"]
    chosen["vector"] = _pattern(_blocks(d, chosen["width"], chosen["step"]))
    return winners


def _input_basis(x, spec):
    """The measurement operator must also make a prediction without a target."""
    t = _blocks(x, spec["width"], spec["step"])
    v = _direction(t, spec)
    if spec["kind"] == "template":
        # Orthogonal projection onto the discovered unit-RMS direction.
        v = (t * v).mean(-1, keepdims=True) * v
    return v


def _learn_proxy(spec, inputs, discrepancies):
    basis = _input_basis(inputs, spec)
    d = _blocks(discrepancies, spec["width"], spec["step"])
    return (basis * d).sum() / (np.square(basis).sum() or 1.0)


def _review_candidate(spec, x, d, y, signs):
    width, step = spec["width"], spec["step"]
    e = _blocks(d, width, step)
    basis = _direction(_blocks(y, width, step), spec)
    prediction, scale = _predict_missing(e, basis)
    # Shuffling signs of the other coordinates preserves all marginal squares.
    s = _blocks(signs, width, step)
    shuffled, _ = _predict_missing(e * s, basis)
    score = _paired_score(
        e.reshape(d.shape), prediction.reshape(d.shape), (shuffled * s).reshape(d.shape)
    )
    proxy = spec["weight"] * _input_basis(x, spec)
    gain = (proxy * (2 * e - proxy)).mean((1, 2))
    result = dict(
        kind=spec["kind"],
        width=width,
        step=step,
        amplitude_mean=round(float(scale.mean()), 6),
        amplitude_sd=round(float(scale.std()), 6),
        input_only={
            "weight": round(float(spec["weight"]), 7),
            "mse_gain": float(gain.mean()),
            "mse_se": float(gain.std(ddof=1) / np.sqrt(len(gain))),
        },
        **score,
    )
    if spec["kind"] == "lag":
        result["lag"] = spec["lag"]
    if spec["kind"] == "template":
        fft = abs(np.fft.fft(basis)) ** 2
        k = int(np.argmax(fft[: width // 2 + 1]))
        concentration = fft[k] if (2 * k) % width == 0 else (fft[k] + fft[-k])
        result.update(
            peak_bin=k,
            peak_share=round(float(concentration / (fft.sum() or 1.0)), 5),
            adjacent_cosine=round(float(basis.dot(np.roll(basis, 1)) / width), 5),
        )
    return result


def paired_structure(inputs, targets, *, seed=0):
    """Find regularity in measured discrepancies without a task name or axis labels."""
    x, y = (np.asarray(a, dtype=np.float64) for a in (inputs, targets))
    if (
        x.ndim != 2
        or x.shape != y.shape
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected two matching finite [row, coordinate] arrays")
    n, d = x.shape
    out = {"scope": "fit_only", "rows": n, "coordinates": d}
    if n < 8 or d < 5:
        return dict(out, status="insufficient")
    delta = x - y
    if not delta.any():
        return dict(out, status="no_discrepancy")
    rng = np.random.default_rng(seed)
    first, second = np.array_split(rng.permutation(n), 2)
    # No measurements from the second panel are used for layout, lag or template selection.
    selected = _learn_candidates(delta[first], y[first])
    for spec in selected.values():
        spec["weight"] = _learn_proxy(spec, x[first], delta[first])
    e = delta[second]
    signs = rng.choice([-1.0, 1.0], size=e.shape)
    candidates = [
        _review_candidate(v, x[second], e, y[second], signs) for v in selected.values()
    ]
    fixed = delta[first].mean(0)
    candidates.append(dict(kind="fixed", **_paired_score(e, fixed, fixed * signs)))
    candidates.sort(key=lambda c: -c["gain"])

    # Are a few coordinates carrying disproportionate energy? Distinguish
    # recurring locations from rare events with a cross-panel support control.
    k = int(np.ceil(d * 0.01))

    def concentration(r):
        sq = r**2
        den = sq.sum(1)
        top = np.argpartition(sq, -k)[:, -k:]
        return np.take_along_axis(sq, top, axis=1).sum(1) / np.where(
            den == 0, 1.0, den
        ), top

    tail, locs = concentration(e)
    null, _ = concentration(rng.standard_normal(e.shape))
    _, fit_locs = concentration(delta[first])
    counts = np.bincount(fit_locs.ravel(), minlength=d)
    recurring = np.argpartition(counts, -k)[-k:]
    support = float(np.isin(locs, recurring).mean())
    sparse = dict(
        top_k=k,
        same_support=round(support, 6),
        chance=round(k / d, 6),
        **_contrast(tail, null),
    )
    clues = [c["kind"] for c in candidates if c["clue"]]
    if sparse["clue"]:
        clues.append("concentrated")
    facts = []
    names = {
        "fixed": "constant offset across examples",
        "linear": "proportional to the reference",
        "quadratic": "proportional to the squared reference",
        "lag": "circular shift difference",
        "template": "shared leading direction",
    }
    for v in candidates:
        axis = f"width {v['width']}, step {v['step']}" if "width" in v else "coordinate-wise"
        if "lag" in v:
            axis += f", lag {v['lag']}"
        if "peak_bin" in v:
            axis += f", dominant bin {v['peak_bin']} accounts for {v['peak_share']:.1%}"
        line = f"Split fit rows. {names[v['kind']]} ({axis}) reduces masked error prediction energy by {v['gain']:.2%} with SE {v['se']:.2%}, compared to {v['null']:.2%} for the random-sign control."
        if "input_only" in v:
            p = v["input_only"]
            line += f" Correcting from inputs alone reduces MSE by {p['mse_gain']:.4g} ± {p['mse_se']:.3g} (SE)."
        facts.append(line)
    facts.append(
        f"Second fit half. The top {k} squared coordinate errors account for {sparse['gain']:.2%}, compared with {sparse['null']:.2%} under white Gaussian noise. Support overlap with the first half is {support:.2%}, versus {k / d:.2%} expected by chance."
    )
    return dict(
        out,
        fit_split=[len(first), len(second)],
        candidates=candidates,
        facts=facts,
        tail=sparse,
        clues=clues,
        status="exploratory" if clues else "unresolved",
        meaning="Use the first fit half to find block width, within-block stride step and shape on flattened sequences. "
        "In the second fit half mask one coordinate of d=x−y at a time. Estimate a coefficient a per row and block from the remaining d to predict that coordinate. "
        "template denotes d≈a·v with learned leading direction v normalized to unit RMS. peak_bin gives the dominant cycle count over the width. "
        "linear denotes a·y, quadratic denotes a·y², lag denotes a·(roll(y,lag)−y), and fixed uses the first-half coordinate mean. "
        "gain is the mean per-row reduction in error energy relative to zero prediction. null randomly flips the remaining error signs. se and gap_se are computed over rows. "
        "input_only distinguishes observability from correctability. Fit a shared weight by least squares on the first half. In the second half use only x to predict x−weight·B(x). "
        "B projects x on v or substitutes x for y in the directions above. mse_gain measures MSE reduction relative to raw observations, with standard error mse_se. "
        "In tail alone, gain is the fraction contributed by the top k squares. null uses same-size white Gaussian noise. same_support is overlap of the strongest positions across halves. "
        "clue is exploratory, requiring gains over zero and the control by more than three standard errors. Multiple explanations are possible. This is not independent validation. "
        "Do not assume physical meaning for flattened axes or read y or d during inference.",
    )
