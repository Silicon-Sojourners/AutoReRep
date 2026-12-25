"""Project index. Keep direction, validation scope and formal support distinct."""

from math import isfinite
from statistics import fmean

from .findings import performance


def _number(x):
    return type(x) in (float, int) and isfinite(x)


def project_result(study):
    unknown = {"status": "unknown", "basis": "none"}
    if study.get("status") != "completed" or study.get("retired"):
        return unknown
    registered = study.get("study_results") or {}
    if registered and (result := registered.get("final")):
        delta = (result["candidate"] - result["baseline"]) * (
            1 if registered["higher"] else -1
        )
        return {
            "status": "positive" if delta > 0 else "negative" if delta < 0 else "flat",
            "basis": "test",
            "metric": registered["metric"],
            "unit": registered["unit"],
            "delta": delta,
            "baseline": result["baseline"],
            "candidate": result["candidate"],
            **(
                {"low": result["interval"][0], "high": result["interval"][1]}
                if result.get("interval")
                else {}
            ),
        }
    protocol = study.get("source_protocol") or {}
    comparable = (
        (protocol.get("coverage") or {}).get("status") != "unverified"
        and (protocol.get("comparison") or {}).get("status") != "mismatch"
    )
    bench = study.get("benchmark") or {}
    if not bench:
        if study.get("validated"):
            return {"status": "supported" if comparable else "positive", "basis": "holdout"}
        signal = performance(study) if study.get("project") else {}
        if signal.get("status") in {"supported", "promising"}:
            return {"status": "positive", "basis": "probe"}
        return unknown

    pair = bench.get("result") or {}
    metric = bench.get("metric")
    if (
        bench.get("status") != "scored"
        or not metric
        or not bench.get("test_count")
        or pair.get("metric") != metric
        or pair.get("n") != bench["test_count"]
    ):
        return unknown
    review = bench.get("seed_review")
    if review is not None or (study.get("source_protocol") or {}).get("seed_panel"):
        # The first score is a development readout. Never use it as a fallback.
        review = review or {}
        result = review.get("replication") or {}
        rows = [r for r in review.get("rows", []) if r.get("role") == "replication"]
        count = len(rows)
        seeds = {r.get("seed") for r in rows}
        expected = ((study.get("source_protocol") or {}).get("seed_panel") or {}).get(
            "replication"
        )
        if (
            not review.get("same_program")
            or count < 2
            or count != result.get("n")
            or len(seeds) != count
            or None in seeds
            or (expected and set(expected) != seeds)
            or any(
                r.get("n") != pair["n"]
                or not all(
                    _number(r.get(k)) for k in ("baseline", "candidate", "delta", "low")
                )
                for r in rows
            )
        ):
            return unknown
        from .seed_panel import display_gain

        delta = display_gain(review) if metric == "accuracy" else result.get("mean")
        positive = sum(r["delta"] > 0 for r in rows)
        if (
            not _number(delta)
            or abs(fmean(r["delta"] for r in rows) - delta) > 1e-10
            or positive != result.get("positive")
        ):
            return unknown
        baseline, candidate = (
            fmean(r[k] for r in rows) for k in ("baseline", "candidate")
        )
        basis = "replication"
        # A family decision, when available, belongs to the separate post-study audit.
        p = (study.get("family_review") or {}).get("holm_p")
        eligible = result.get("all_supported") and all(r["low"] > 0 for r in rows)
    else:
        result = pair
        basis = "test"
        delta = result.get("delta")
        count = 1
        positive = int(_number(delta) and delta > 0)
        baseline, candidate = (
            (pair.get(k) or {}).get(metric) for k in ("baseline", "candidate")
        )
        p = result.get("p_value")
        eligible = True
    low, high = result.get("low"), result.get("high")
    if (
        not all(_number(x) for x in (low, high, delta, baseline, candidate))
        or low > high
    ):
        return unknown
    if metric == "accuracy" and abs(candidate - baseline - delta) > 1e-10:
        return unknown
    status = "negative" if delta < 0 else "flat"
    if delta > 0:
        supported = comparable and eligible and low > 0 and _number(p) and 0 <= p <= 0.05
        status = "supported" if supported else "positive"
    return dict(
        status=status,
        basis=basis,
        delta=delta,
        low=low,
        high=high,
        metric=metric,
        baseline=baseline,
        candidate=candidate,
        n_seeds=count,
        positive_seeds=positive,
    )
