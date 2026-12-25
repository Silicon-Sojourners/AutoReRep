"""The auditor reads plans, arrays and the original checkpoint, never model prose."""

import json
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits

from ..knowledge.cards import CARDS
from .engine import _raw, stem, verify


def _interval(values, p):
    # The same paired row draws for each contrast, bounded memory for large NPZs.
    n = len(values)
    rng = np.random.default_rng(p["seed"] + 2)
    means = np.empty(p["bootstrap"])
    batch = max(1, 1_000_000 // n)
    for start in range(0, len(means), batch):
        group = means[start:start + batch]
        draws = rng.integers(n, size=(len(group), n))
        group[:] = values[draws].mean(1)
    return np.quantile(means, [.025, .975])


def distribution(raw):
    """Descriptive class diagnostics, with no new admission criterion."""
    y = raw["truth"]
    count = raw["original"].shape[1]
    main = raw["specialist"].argmax(1)
    orig = raw["original"].argmax(1)
    actual = np.bincount(y, minlength=count)
    predicted = np.bincount(main, minlength=count)

    def recalls(pred):
        hits = np.bincount(y[y == pred], minlength=count)
        return [float(100 * h / n) if n else None for h, n in zip(hits, actual)]

    before, after = recalls(orig), recalls(main)
    counts = Counter((int(a), int(b)) for a, b in zip(y, main) if a != b)
    return dict(classes=[dict(label=i, actual=int(actual[i]), predicted=int(predicted[i]),
                              recall=after[i], original_recall=before[i]) for i in range(count)],
                missing=np.flatnonzero(predicted == 0).tolist(),
                top_confusions=[dict(actual=a, predicted=b, count=n) for (a, b), n in counts.most_common(5)])


def _statistics(raw, p):
    y = raw["truth"]
    n = len(y)
    metrics, checks, comparisons = [], [], []
    losses, accuracy = {}, {}
    for key, label in [
        ("original", "原模型"), ("specialist", "主方法"), ("baseline", "基线"),
        ("confirmation", "复核"), ("random", "随机对照"), ("permuted", "置换对照"),
        ("permuted_confirmation", "复核置换对照"),
    ]:
        if key not in raw:
            continue
        # For the random conditions first average the repeated losses within
        # each matched sample; repeats are not independent observations.
        logits = raw[key].reshape(-1, n, raw[key].shape[-1])
        losses[key] = -log_softmax(logits, axis=-1)[:, np.arange(n), y].mean(0)
        accuracy[key] = (logits.argmax(-1) == y).mean(0)
        metrics.extend([
            dict(name=label + "准确率", value=float(accuracy[key].mean() * 100), unit="%"),
            dict(name=label + "交叉熵", value=float(losses[key].mean()), unit="nat"),
        ])

    majority = np.bincount(y).max() / n
    adequate = bool(min(accuracy["original"].mean(), accuracy["baseline"].mean()) > majority)
    checks.append(dict(name="读出与基线有效", passed=adequate,
                       detail=f"原模型与基线准确率须高于多数类比例 {majority:.2%}。"))
    results = []

    def compare(name, values, unit="nat", margin=0.):
        low, high = _interval(values, p)
        delta = float(values.mean())
        passed = bool(low >= margin if unit == "pp" else low > 0)
        failed = bool(high < margin if unit == "pp" else high <= 0)
        if unit == "nat" and not np.any(values):
            results.append("tie")
        else:
            results.append("pass" if passed else "fail" if failed else "uncertain")
        comparisons.append(dict(name=name, delta=delta, low=float(low), high=float(high), unit=unit))
        checks.append(dict(name=name, passed=passed,
                           detail=f"差值 {delta:+.4f} {unit}，95% 区间 [{low:+.4f}, {high:+.4f}]。"))

    compare("主方法较基线", losses["baseline"] - losses["specialist"])
    compare("主方法较随机", losses["random"] - losses["specialist"])
    compare("复核较随机", losses["random"] - losses["confirmation"])
    role = "specialist" if CARDS[p["methods"]["specialist"]].supervised else "confirmation"
    compare("监督方法较标签置换", losses["permuted"] - losses[role])
    if "permuted_confirmation" in raw:
        compare("复核较标签置换", losses["permuted_confirmation"] - losses["confirmation"])
    compare("准确率较原模型", (accuracy["specialist"] - accuracy["original"]) * 100,
            "pp", -p["margin_pp"])
    target = p["kind"] == "intervention"
    validity, level = "V", "F"
    if not adequate or n < 20 or np.unique(y).size != raw["original"].shape[1]:
        validity, direction, level = "U", None, None
        finding = "评估样本、类别覆盖或直接基线的区分能力不足，暂缓判断。"
    elif "fail" in results:
        direction = -1
        finding = "至少一项对比的区间支持相反方向或超出性能损失上限，需限制原假设。"
    elif "uncertain" in results:
        validity, direction, level = "U", None, None
        finding = "至少一项差值区间跨过判据，尚不能确认该压缩方向。"
    elif "tie" in results:
        direction = 0
        finding = "至少一组对比的逐样本损失完全相同，无法区分两种操作。"
    else:
        direction = 1
        level = "A" if target else "F"
        finding = ("独立留出试验达到预设对照及准确率要求。" if target else
                   "诊断集支持该压缩方向，具备独立留出试验条件。")
    summary = (f"{'留出' if target else '诊断'}集 {n} 例，保留 {p['rank']}/{p['width']} 维。"
               f"主方法准确率 {accuracy['specialist'].mean():.2%}，"
               f"相对基线的交叉熵优势 {comparisons[0]['delta']:+.4f} nat。{finding}")
    return dict(validity=validity, direction=direction, level=level,
                eligible=direction == 1 and not target, summary=summary,
                checks=checks, metrics=metrics, comparisons=comparisons, distribution=distribution(raw))


def recompute(root, protocol):
    """Recompute projections and controls from the saved training split before inference."""
    root, p = Path(root), protocol
    base = stem(p)
    try:
        frozen = json.loads((root / (base + ".json")).read_text(encoding="utf-8"))
        verify(root, p)
        if frozen != p:
            raise ValueError("执行记录与预先登记的协议不一致。")
        with threadpool_limits(1), np.load(root / (base + ".npz")) as stored:
            raw = _raw(root, p)
            if set(stored.files) != set(raw):
                raise ValueError("原始记录缺少预测、样本或对照。")
            for key, value in raw.items():
                saved = stored[key]
                if (saved.shape != value.shape or saved.dtype != value.dtype or
                        not np.isfinite(saved).all() or
                        not np.allclose(saved, value, rtol=1e-9, atol=1e-10)):
                    raise ValueError(f"{key} 与检查点、样本或已登记操作不符。")
                raw[key] = saved
            result = _statistics(raw, p)
    except (OSError, ValueError, KeyError, BadZipFile, EOFError) as exc:
        result = dict(validity="X", direction=None, level=None, eligible=False,
                      summary=f"原始产物未通过独立复算。{exc}", comparisons=[], metrics=[],
                      checks=[dict(name="复算协议与原始产物", passed=False, detail=str(exc))])
    result.update({k: p[k] for k in ("methods", "seed", "rank", "site", "round_id", "kind")})
    return result


def audit(root, protocol):
    result = recompute(root, protocol)
    path = Path(root) / (stem(protocol) + ".audit.json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
