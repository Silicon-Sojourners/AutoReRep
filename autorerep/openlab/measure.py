"""Private outcomes and independent measurements for agent-authored Python trials.

The experiment supplies per-sample outputs only. The host, never the generated
program, owns splits, ground truth, a simple reference, contrasts and decisions.
"""

from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn import datasets
from threadpoolctl import threadpool_limits

from ..experiments.partitions import declared_indices, source_seed


DATASETS = {
    "wine": dict(
        title="Wine · 葡萄酒",
        task="classification",
        description="178 例，13 项化学指标，3 个品种，量纲不同。",
    ),
    "breast_cancer": dict(
        title="乳腺肿瘤特征",
        task="classification",
        description="569 例，30 项形态特征，二分类。仅用于算法研究。",
    ),
    "iris": dict(
        title="Iris · 鸢尾花", task="classification", description="150 例，4 项花萼与花瓣尺寸，3 类。"
    ),
    "digits": dict(
        title="Digits · 手写分类",
        task="classification",
        description="1,797 幅 8×8 灰度图，按行展平至 64 维，像素范围 [0,1]，10 类。",
    ),
    "diabetes": dict(
        title="Diabetes · 连续值回归",
        task="regression",
        description="442 例，10 项数值特征，预测连续响应。仅用于算法研究。",
    ),
    "digits_noise": dict(
        title="Digits · 图像去噪",
        task="restoration",
        description="1,797 幅 8×8 图像，按行展平。输入为叠加标准差 0.25 高斯噪声并裁到 [0,1] 的像素，输出为干净图像。",
    ),
    "digits_geometry": dict(
        title="Digits · 流形几何",
        task="geometry",
        description="1,797 幅展平的 8×8 手写图像，无标签。比较低维嵌入保留原始像素空间结构的程度。",
    ),
    "npz": dict(
        title="本地 NPZ",
        task="auto",
        description="提供特征 X、任务 task、原始分区和种子。除无标签几何分析外还需目标 y。",
    ),
}
METRICS = {
    "classification": ["log_loss", "brier", "error_rate"],
    "regression": ["mse", "mae"],
    "restoration": ["mse", "mae"],
    "geometry": ["neighbor_loss", "distance_stress"],
}
ARMS = ("candidate", "baseline", "control")
ROLES = ("fit", "pilot", "diagnosis", "target")
REPLICATES = 4096
INPUT_BYTES = 128 * 1024**2 - 4096
OUTPUT_BYTES = 32 * 1024**2 - 4096


def replicates(family_size: int) -> int:
    """Number of paired draws recorded before outcomes are visible."""
    if type(family_size) is not int or family_size < 1:
        raise ValueError("检验族必须事先指定正整数轮数。")
    return min(REPLICATES * family_size, 65536)


def _source(dataset, seed, upload, *, historical=False):
    if dataset not in DATASETS:
        raise ValueError("未找到这份数据。")
    task = DATASETS[dataset]["task"]
    if dataset == "npz":
        if upload is None:
            raise ValueError("请选择本地 NPZ。")
        with np.load(upload, allow_pickle=False) as f:
            if ("X" in f) == ("Z" in f):
                raise ValueError("请提供一份特征矩阵 X 或 Z。")
            x = f["X" if "X" in f else "Z"]
            if "task" in f:
                task = str(f["task"].item()).strip().lower()
            if task != "geometry" and "y" not in f:
                raise ValueError("缺少目标 y。")
            y = x if task == "geometry" else f["y"]
        if task == "auto":
            if not historical:
                raise ValueError("请在原始 NPZ 中明确 task，不能从标签分布猜测任务类型。")
            if y.ndim == 2 and y.shape == x.shape and x.shape[1] > 1:
                task = "restoration"
            elif y.ndim and y.dtype.kind in "fiu" and len(np.unique(y)) > len(y) // 4:
                task = "regression"
            else:
                task = "classification"
        if task not in METRICS:
            raise ValueError("task 可选 classification、regression、restoration 或 geometry。")
    elif dataset.startswith("digits"):
        x, y = datasets.load_digits(return_X_y=True)
        x = x / 16.0
        if task == "restoration":
            noise = np.random.default_rng([seed, 73]).normal(0.0, 0.25, x.shape)
            x, y = np.clip(x + noise, 0.0, 1.0), x
        elif task == "geometry":
            y = x
    else:
        x, y = getattr(datasets, "load_" + dataset)(return_X_y=True)
    return x, y, task


def _parts(x, y, task, seed):
    """Shuffle each stratum once. Reserve each row for exactly one data role."""
    rng = np.random.default_rng(seed)
    strata = [np.arange(len(x))]
    if task == "classification":
        strata = np.split(np.argsort(y), np.cumsum(np.bincount(y))[:-1])
    assignments = {name: [] for name in ROLES}
    for indices in strata:
        n = len(indices)
        if n < 4:
            raise ValueError("四个数据角色需要各自的观测。分类时每类至少四行。")
        pilot, test = max(1, round(0.1 * n)), max(1, round(0.2 * n))
        cuts = [n - pilot - 2 * test, n - 2 * test, n - test]
        for name, ids in zip(ROLES, np.split(rng.permutation(indices), cuts)):
            assignments[name].append(ids)
    parts = {}
    for name, pieces in assignments.items():
        ids = rng.permutation(np.concatenate(pieces))
        parts[name] = dict(index=ids, X=x[ids], y=y[ids])
    return parts


def _duplicate_rows(x):
    """Count repeat observations beyond the first, ignoring labels and signed zero."""
    # Treat each row as one sortable item, even for very wide embeddings.
    rows = np.array(x, copy=True, order="C")
    if rows.dtype.kind == "f":
        rows[rows == 0] = 0.0
    values = rows.view(np.dtype((np.void, rows.strides[0]))).ravel()
    values.sort()
    return int(np.count_nonzero(values[1:] == values[:-1]))


def prepare(dataset: str, seed: int, upload: Path | None = None, *, observe=False, checkpoint=None,
            historical=False):
    x, y, task = _source(dataset, seed, upload, historical=historical)
    if x.ndim != 2 or not x.shape[1] or x.dtype.kind not in "buif" or not np.isfinite(x).all():
        raise ValueError("输入 X 必须是有限实数矩阵 [样本数, 特征数]。")
    if y.ndim == 2 and y.shape[1] == 1 and task in ("classification", "regression"):
        y = y.ravel()
    if y.shape != (x.shape if task in ("restoration", "geometry") else (len(x),)):
        raise ValueError("分类和回归要求每行一个目标，重建任务的目标矩阵须与输入同形状。")
    if not (task == "classification" and y.dtype.kind in "US") and (
        y.dtype.kind not in "buif" or not np.isfinite(y).all()
    ):
        raise ValueError("请提供有限数值目标。")
    classes = 0
    if task == "classification":
        labels, y = np.unique(y, return_inverse=True)
        classes = len(labels)
        if classes < 2:
            raise ValueError("分类至少需要两个类别。")
    if task == "geometry" and (x.shape[1] < 2 or round(0.2 * len(x)) < 6):
        raise ValueError("几何检验的诊断集需要至少两个锚点。请提供至少 28 行、2 维数据。")
    if x.size * 8 > 2 * INPUT_BYTES:
        raise ValueError("特征矩阵过大，请缩小输入或预先提取表征。")
    assigned = None
    if dataset == "npz" and not historical:
        seed = source_seed(upload, seed)
        assigned = declared_indices(upload, len(x), ROLES, optional=("validation",))
        if assigned is None:
            raise ValueError("请提供原始分区 fit、pilot、diagnosis、target，或使用保留原分区的工程工作台。")
    x = x.astype(float, copy=False)
    if not classes:
        y = y.astype(float, copy=False)
    if assigned is None:
        parts = _parts(x, y, task, seed)
    else:
        parts = {name: dict(index=ids, X=x[ids], y=y[ids]) for name, ids in assigned.items()}
        if classes and len(np.unique(parts["fit"]["y"])) != classes:
            raise ValueError("原拟合区未覆盖全部类别，当前闭集分类流程无法使用该划分。")
        if task == "geometry" and len(parts["diagnosis"]["X"]) < 6:
            raise ValueError("几何检验需要至少 6 个独立诊断样本。")
    if observe:
        # Keep the original material split. The hidden view is computed row by row, without fitting.
        if checkpoint is not None:
            from ..materials.imports import ordered_weights

            layers = ordered_weights(checkpoint, x.shape[1])
            W, b = layers[0]
            relu = len(layers) > 1
            if x.shape[0] * W.shape[1] * 8 > 2 * INPUT_BYTES:
                raise ValueError("表征矩阵过大。")
            x = x @ W + b
            if relu:
                x = np.maximum(0.0, x)
        if x.shape[1] < 2 or len(parts["diagnosis"]["X"]) < 6:
            raise ValueError("表征分析至少需要2维及6个诊断样本。")
        for part in parts.values():
            part["X"] = part["y"] = np.asarray(x[part["index"]], dtype=float)
        task = "geometry"
        classes = 0
    train, truth = parts["fit"]["X"], parts["fit"]["y"]
    n_eval = max(len(parts[k]["X"]) for k in ROLES[1:])
    input_bytes = train.nbytes + n_eval * x.shape[1] * 8 + (0 if task == "geometry" else truth.nbytes)
    if "validation" in parts:
        input_bytes += parts["validation"]["X"].nbytes + parts["validation"]["y"].nbytes
    output_width = {"classification": classes, "regression": 1, "restoration": x.shape[1], "geometry": 1}[
        task
    ]
    if input_bytes > INPUT_BYTES or 3 * n_eval * output_width * 8 > OUTPUT_BYTES:
        raise ValueError("预计超出隔离运行环境的输入或输出容量，请减少样本、特征或类别数。")
    with threadpool_limits(1):
        # Describe only the fit split. Large uploads use a labelled rank probe.
        probe = train[:1024, :1024]
        rank = np.linalg.matrix_rank(probe - probe.mean(0))
    spreads = train.std(axis=0)
    stats = dict(
        centered_rank=int(rank),
        rank_probe=list(probe.shape),
        constant_columns=int((spreads == 0).sum()),
        mean_std=float(spreads.mean()),
        minimum=float(train.min()),
        maximum=float(train.max()),
    )
    if classes:
        stats["class_counts"] = np.bincount(truth, minlength=classes).tolist()
    elif task != "geometry":
        stats["response_std"] = float(truth.std())
    if task == "geometry":
        # The independently sampled reference is a features × width matrix on the host.
        stats["max_width"] = min(
            x.shape[1] - 1, OUTPUT_BYTES // (3 * n_eval * 8), INPUT_BYTES // (8 * x.shape[1])
        )
    reference = (
        (np.bincount(truth) / len(truth)).tolist()
        if classes
        else (truth.mean(axis=0).tolist() if task != "geometry" else None)
    )
    return dict(
        dataset=dataset,
        description=DATASETS[dataset]["description"],
        task=task,
        n_features=x.shape[1],
        n_classes=classes,
        n_samples=len(x),
        metrics=METRICS[task],
        split_source="supplied" if assigned is not None else "generated",
        splits={k: len(v["X"]) for k, v in parts.items()},
        fit_stats=stats,
        reference=reference,
        seed=seed,
        duplicate_rows=_duplicate_rows(x),
    ), parts


def _scoring_arms(outputs, task):
    arms = {k: np.asarray(outputs[k], dtype=float) for k in ARMS}
    if task == "classification":
        # Row-sum tolerance is for rounding only. Extra probability mass must
        # never improve log loss or turn a copy into an independent control.
        arms = {k: p / p.sum(1, keepdims=True) for k, p in arms.items()}
    return arms


def validate(outputs, y, card):
    """Reject incomplete or mislabeled output before any outcome is inspected."""
    task, n = card["task"], len(y)
    shape = (n, card["n_classes"]) if task == "classification" else y.shape
    for name in ARMS:
        value = np.asarray(outputs.get(name))
        if task == "geometry" and name == "candidate":
            limit = card.get("fit_stats", {}).get("max_width", card["n_features"] - 1)
            if value.ndim != 2 or not 1 <= value.shape[1] <= limit:
                raise ValueError(f"几何任务请返回三个相同宽度的低维坐标矩阵，维数应在 1 到 {limit} 之间。")
            shape = (n, value.shape[1])
        if value.shape != shape or value.dtype.kind not in "buif" or not np.isfinite(value).all():
            raise ValueError(f"{name} 需要形状为 {shape} 的有限数值数组，收到 {value.shape}。")
        if task == "classification":
            if (
                (value < 0).any()
                or (value > 1).any()
                or np.any(np.abs(value.astype(float).sum(1) - 1) > 1e-6)
            ):
                raise ValueError(f"{name} 需要 [0,1] 内的概率，逐行之和与 1 之差不得超过 1e-6。")
    arms = _scoring_arms(outputs, task)
    for i, name in enumerate(ARMS):
        for other in ARMS[:i]:
            if task == "classification":
                dtypes = [np.asarray(outputs[k]).dtype for k in (name, other)]
                eps = max([np.finfo(float).eps] + [np.finfo(d).eps for d in dtypes if d.kind == "f"])
                same = np.allclose(arms[other], arms[name], atol=0, rtol=4 * eps)
            else:
                same = np.array_equal(arms[other], arms[name])
            if same:
                raise ValueError(f"{name} 和 {other} 的评分输入等价，无法区分两种操作。")


def _loss(p, y, metric):
    if metric == "log_loss":
        return -np.log(np.maximum(p[np.arange(len(y)), y], 1e-15))
    if metric == "error_rate":
        return (np.argmax(p, axis=1) != y).astype(float)
    if metric == "brier":
        residual = p.copy()
        residual[np.arange(len(y)), y] -= 1
        return np.square(residual).sum(1)
    residual = p - y
    loss = np.square(residual) if metric == "mse" else np.abs(residual)
    # One loss per image. Pixels are not independent experimental units.
    return loss.mean(axis=1) if loss.ndim == 2 else loss


def _geometry(arms, x, metric, seed):
    """Conditional query losses against a fixed anchor bank, never pair-as-sample."""
    cut = min(256, len(x) // 3)
    k = min(5, cut // 2)
    if not k:
        raise ValueError("几何检验需要足够的独立锚点。")
    d = arms["candidate"].shape[1]
    arms["reference"] = x @ np.random.default_rng([seed, 91]).normal(size=(x.shape[1], d)) / np.sqrt(d)

    def scale(z):
        anchors = z[:cut]
        # RMS distance of distinct anchor pairs in this space, computed in O(n*d).
        scale = np.sqrt(2 * np.square(anchors - anchors.mean(axis=0)).sum() / (cut - 1))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("锚点坐标退化，无法度量几何结构。")
        return scale

    def compare(z, factor, start):
        return cdist(z[start : start + 1024], z[:cut]) / factor

    original_scale = scale(x)
    factors = {name: scale(z) for name, z in arms.items()}
    result = {name: np.empty(len(x) - cut) for name in arms}
    for i in range(cut, len(x), 1024):
        original = compare(x, original_scale, i)
        if metric == "neighbor_loss":
            top = np.argsort(original, kind="stable")[:, :k]
        for name, z in arms.items():
            other = compare(z, factors[name], i)
            if metric == "neighbor_loss":
                near = np.argsort(other, kind="stable")[:, :k]
                loss = 1 - (near[:, :, None] == top[:, None, :]).any(axis=2).mean(axis=1)
            else:
                loss = np.linalg.norm(original - other, axis=1) / np.linalg.norm(original, axis=1)
            result[name][i - cut : i - cut + len(loss)] = loss
    return result


def _contrasts(losses, seed, family_size):
    """Preserve pairing and budget the error probability before each new fold."""
    keys = ["baseline", "control", "reference"]
    diffs = np.column_stack([losses[k] - losses["candidate"] for k in keys])
    n = len(diffs)
    # Keep about 34 draws per tail before the cap; use the same draws for the
    # unadjusted 95% summaries. Only the simultaneous intervals drive decisions.
    means = np.empty((replicates(family_size), len(keys)))
    batch = max(1, 150_000 // n)
    rng = np.random.default_rng([seed, 29])
    for start in range(0, len(means), batch):
        chunk = means[start : start + batch]
        chunk[:] = diffs[rng.integers(n, size=(len(chunk), n))].mean(axis=1)
    tail = 0.025 / (len(keys) * family_size)
    bounds = np.quantile(means, [tail, 1 - tail, 0.025, 0.975], axis=0)
    return [
        dict(
            against=name,
            delta=float(delta),
            low=float(low),
            high=float(high),
            raw_low=float(raw_low),
            raw_high=float(raw_high),
        )
        for name, delta, low, high, raw_low, raw_high in zip(keys, diffs.mean(axis=0), *bounds)
    ]


def paired_losses(outputs, y, card, metric, X_eval):
    """Identical scoring path for independent audit and local visual inspection."""
    task = card["task"]
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        arms = _scoring_arms(outputs, task)
        if task == "geometry":
            losses = _geometry(arms, y, metric, card["seed"])
            reference = "同维高斯随机投影"
        else:
            if task == "restoration" and X_eval is not None:
                if X_eval.shape != y.shape:
                    raise ValueError("原始输入与重建目标形状不同。")
                arms["reference"], reference = X_eval, "未处理输入"
            else:
                arms["reference"] = np.broadcast_to(
                    np.asarray(card["reference"], dtype=float), arms["candidate"].shape
                )
                reference = "拟合集类别频率" if task == "classification" else "拟合集目标均值"
            losses = {key: _loss(value, y, metric) for key, value in arms.items()}
        if not all(np.isfinite(v).all() for v in losses.values()):
            raise ValueError("复算得到非有限损失。")
    return losses, reference


def audit(
    outputs: dict,
    y: np.ndarray,
    card: dict,
    metric: str,
    margin: float,
    seed: int,
    *,
    target=False,
    X_eval=None,
    family_size=1,
):
    """Measure a frozen test independently from raw arrays, without executing agent code."""
    task = card["task"]
    geometry = task == "geometry"
    names = dict(baseline="基线", control="对照", reference="平台参照")
    try:
        validate(outputs, y, card)
        if metric not in METRICS[task] or not np.isfinite(margin) or margin < 0:
            raise ValueError("指标或最小优势超出统计契约。")
        if geometry and target:
            raise ValueError("几何诊断只支持描述性主张，不适用于干预。")
        losses, reference = paired_losses(outputs, y, card, metric, X_eval)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            scores = {k: float(v.mean()) for k, v in losses.items()}
            contrasts = _contrasts(losses, seed, family_size)
    except (ValueError, FloatingPointError, IndexError, KeyError) as exc:
        return dict(
            validity="X",
            level=None,
            direction=None,
            eligible=False,
            scores={},
            comparisons=[],
            checks=[dict(name="数值契约", passed=False, detail=str(exc))],
            n=len(y),
            metric=metric,
            family_size=family_size,
            summary=f"数值审计无效。{exc}",
        )
    n = len(losses["candidate"])
    coverage = task != "classification" or np.unique(y).size == card["n_classes"]
    info = f"{n} 个评分单位。"
    if geometry:
        info += f"另有 {len(y) - n} 个固定锚点，坐标维数 {outputs['candidate'].shape[1]}。"
    if task == "classification":
        info += "各类均有观测。" if coverage else "评估集缺少类别。"
    checks = [dict(name="配对样本支持", passed=bool(n > 1 and coverage), detail=info)]
    for c in contrasts:
        checks.append(
            dict(
                name="优于" + names[c["against"]],
                passed=c["low"] > margin,
                detail=f"损失优势 {c['delta']:+.5g}，{family_size} 轮 × 3 项对照校正的 95% 区间 "
                f"[{c['low']:+.5g}, {c['high']:+.5g}]，要求下界 > {margin:g}。",
            )
        )
    if not checks[0]["passed"]:
        direction, decision = None, "配对样本或类别覆盖不足。"
    elif all(c["passed"] for c in checks):
        direction, decision = 1, "三项对照均达到预设优势。"
    elif any(c["high"] < margin for c in contrasts):
        direction, decision = -1, "至少一项区间整体低于预设优势，限制本次主张。"
    else:
        direction, decision = None, "有对比无法区分或区间覆盖阈值，结论未决。"
    level = None if direction is None else "D" if geometry else "A" if target else "F"
    detail = "仅描述给定锚点与嵌入下的结构。" if geometry else ""
    return dict(
        validity="U" if direction is None else "V",
        direction=direction,
        level=level,
        eligible=direction == 1 and level == "F",
        checks=checks,
        scores=scores,
        n=n,
        metric=metric,
        comparisons=contrasts,
        reference=reference,
        family_size=family_size,
        bootstrap=replicates(family_size),
        summary=f"{'留出' if target else '诊断'}集 {n} 个评分单位，主方法 {metric} {scores['candidate']:.5g}，"
        f"相对基线的损失优势 {contrasts[0]['delta']:+.5g}。{decision}{detail}",
    )
