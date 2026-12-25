"""Paired training seeds for an existing frozen benchmark, using the normal operator runtime."""

from shutil import copyfile

import numpy as np

from ..local import save_json
from . import benchmark_score as scoring
from . import repoexec


def initialize(s, base, source):
    plan = s["source_protocol"]["seed_panel"]
    dev, rep = plan["development"], plan["replication"]
    if (
        len(dev) < 2
        or len(rep) < 2
        or dev[0] != s["seed"]
        or any(type(k) is not int or not 0 <= k < 2**32 for k in dev + rep)
        or len(set(dev + rep)) != len(dev + rep)
    ):
        raise ValueError(
            "Require separate development and replication seed lists, starting with the primary seed."
        )
    q = s["benchmark"].get("inquiry") or {}
    if not q.get("executable_math"):
        raise ValueError(
            "The seed panel needs an accuracy benchmark with operator measurements."
        )
    folds = np.load(base / "fit_inquiry/folds.npy", allow_pickle=False)
    bank = base / "private" / "replicas"
    repoexec.prepare(source / "replicas", bank)
    for seed in dev + rep:
        for i in [-1, *np.unique(folds)] if seed in dev else [-1]:
            slot = bank / f"{seed}-{i}"
            included = np.load(slot / "rows.npy", allow_pickle=False)
            if not np.array_equal(included, np.flatnonzero(folds != i)):
                raise ValueError(
                    "Checkpoint training rows do not match the registered fold complement."
                )
            if set(repoexec.tree(slot)) == {"rows.npy"}:
                raise ValueError("Missing replica checkpoint.")
    primary = bank / f"{dev[0]}--1"
    if not all(
        scoring._identical(primary / p, base / "weights" / p)
        for p in repoexec.tree(base / "weights")
    ):
        raise ValueError("Primary replica and original predictor disagree.")
    q["development_seeds"] = dev
    if s["source_protocol"].get("backbone"):
        q["direction_validation"] = True
        q["decision_transfer"] = True
    q["scope"] = (
        "Start with each complete training checkpoint on all original training examples. "
        "Full-fit measurements describe the trained model, including possible memorization. "
        "Remove the query fold from operator fitting, then also from checkpoint training, "
        "on exactly the same examples. Only the latter is out of fold. Neither is a test. "
        "Replication checkpoints and evaluation data remain sealed."
    )
    if (source / "preview.npz").is_file():
        copyfile(source / "preview.npz", base / "private/preview.npz")


def weights(agent, seed, fold):
    s = agent.s
    plan = s["source_protocol"]["seed_panel"]
    if fold == -1 and s["benchmark"]["inquiry"].get("full_training"):
        if seed not in plan["development"]:
            raise ValueError(
                "Full training observations use development checkpoints only."
            )
        slot = agent.base / "private/replicas" / f"{seed}--1"
        rows = np.load(slot / "rows.npy", allow_pickle=False)
        if not np.array_equal(rows, np.arange(s["benchmark"]["train_count"])):
            raise ValueError(
                "Full checkpoint does not cover the original training rows."
            )
        return slot
    if fold is not None:
        if seed not in plan["development"] or fold not in range(
            s["benchmark"]["inquiry"]["folds"]
        ):
            raise ValueError("Only development folds may be used during selection.")
    elif (
        s["benchmark"]["status"] != "frozen"
        or seed not in plan["development"] + plan["replication"]
    ):
        raise ValueError("Unseen checkpoints are reserved for one frozen program.")
    return (
        agent.base / "private/replicas" / f"{seed}-{fold if fold is not None else -1}"
    )


def training_record(folder, seeds):
    """Preserve sample identities. Do not pool repeated predictions as extra rows."""
    rows = []
    fixes = []
    harms = []
    expected = None
    for i, seed in enumerate(seeds):
        root = folder / f"seed-{seed}" if i else folder
        with (
            np.load(root / "paired.npz", allow_pickle=False) as p,
            np.load(root / "operator.npz", allow_pickle=False) as op,
        ):
            identity = [p[k] for k in ("truth", "groups", "folds")]
            if expected is not None and not all(
                np.array_equal(a, b) for a, b in zip(identity, expected, strict=True)
            ):
                raise ValueError(
                    "Checkpoints were not evaluated on identical examples and folds."
                )
            expected = identity
            y = p["truth"]
            a, c = p["baseline"], p["candidate"]
            ok = a.argmax(1) == y
            now = c.argmax(1) == y
            fixes.append(~ok & now)
            harms.append(ok & ~now)

            def gain(matrix, y=y, ok=ok):
                return float(((matrix.argmax(1) == y).astype(int) - ok).mean())

            def loss(matrix, y=y):
                return float(
                    -np.log(np.clip(matrix[np.arange(len(y)), y], 1e-12, 1)).mean()
                )

            rows.append(
                {
                    "seed": seed,
                    "delta": gain(c),
                    "improved": int(fixes[-1].sum()),
                    "harmed": int(harms[-1].sum()),
                    "loss_delta": loss(c) - loss(a),
                    "reverse": gain(op["reverse"]),
                    "null": gain(op["null"]),
                }
            )
    delta = np.array([r["delta"] for r in rows])
    return {
        "rows": rows,
        "worst": float(delta.min()),
        "mean": float(delta.mean()),
        "positive": int((delta > 0).sum()),
        "shared_fixes": int(np.logical_and.reduce(fixes).sum()),
        "shared_harms": int(np.logical_and.reduce(harms).sum()),
        "conflicting": int(
            (np.logical_or.reduce(fixes) & np.logical_or.reduce(harms)).sum()
        ),
        "beats_controls": sum(t["delta"] > max(t["null"], t["reverse"]) for t in rows),
    }


def _error_path(y, before, after, plus, minus):
    """Signed log odds to the strongest rival, using *training fold* labels only."""
    valid = np.logical_and.reduce(
        [(p > 0).all(1) for p in (before, after, plus, minus)]
    )
    wrong = before.argmax(1) != y
    ids = np.flatnonzero(valid & wrong)

    def margin(p):
        z = np.log(p[ids].astype(float))
        truth = z[np.arange(len(z)), y[ids]].copy()
        z[np.arange(len(z)), y[ids]] = -np.inf
        return truth - z.max(1)

    m = margin(before)
    shift = margin(after) - m
    slope = (margin(plus) - margin(minus)) / 0.2
    # Ignore log-odds differences at floating-point noise scale.
    improved = np.zeros(len(y), bool)
    improved[ids] = shift > 1e-6
    return (
        {
            "errors": int(wrong.sum()),
            "resolved": len(ids),
            "toward_truth": int(improved.sum()),
            "away_from_truth": int((shift < -1e-6).sum()),
            "locally_closing": int((slope > 1e-6).sum()),
            "local_sign_reversed": int(((slope > 1e-6) & (shift < -1e-6)).sum()),
            "median_gap_change": float(np.median(shift)) if len(ids) else None,
        },
        wrong,
        improved,
    )


def diagnosis(folder, seeds, prediction):
    """Separate fidelity, potential to close an error margin, and changed decisions."""
    from .equation_checks import check_rows

    rows = []
    common_errors = []
    toward = []
    for i, seed in enumerate(seeds):
        root = folder / f"seed-{seed}" if i else folder
        with (
            np.load(root / "paired.npz", allow_pickle=False) as p,
            np.load(root / "operator.npz", allow_pickle=False) as op,
        ):
            a = p["baseline"]
            geometry = op["geometry"]
            effects, wrong, improved = _error_path(
                p["truth"], a, p["candidate"], op["plus"], op["minus"]
            )
            common_errors.append(wrong)
            toward.append(improved)
            h, d = geometry.astype(float).T
            with np.errstate(over="ignore"):
                ratios = d[h > 0] / h[h > 0]
            ratios = ratios[np.isfinite(ratios)]
            median = float(np.median(ratios)) if ratios.size else None
            band = prediction.get("shift_band")
            checks = check_rows(prediction.get("constraints", {}), a, geometry)
            rows.append(
                {
                    "seed": seed,
                    **effects,
                    "median_shift": median,
                    "median_in_band": band[0] <= median <= band[1]
                    if band and median is not None
                    else None,
                    "row_violations": {c["rule"]: c["violations"] for c in checks},
                    "unobserved": [
                        c["rule"] for c in checks if c["verdict"] == "unobserved"
                    ],
                }
            )
    return {
        "rows": rows,
        "common_errors": int(np.logical_and.reduce(common_errors).sum()),
        "consistently_closer": int(np.logical_and.reduce(toward).sum()),
        "scope": "Training-fold errors only. True class log odds against the strongest rival. Central slope at ±0.1, actual margin change at unit dose. Positive movement need not correct a decision. Zero probabilities excluded from margins, never from scoring.",
    }


def compare_trials(rows):
    """Offer failure modes and revision evidence without selecting on the model's behalf."""
    choices = []
    axes = {}
    for t in rows:
        if not (record := t.get("seed_evidence")):
            continue
        seeds = record["rows"]
        axes[t["id"]] = {
            s["seed"]: (
                s["delta"],
                s["delta"] - max(s["null"], s["reverse"]),
                -s["loss_delta"],
                -s["harmed"],
            )
            for s in seeds
        }
        f = t.get("consistency", {}).get("implementation", {})
        choices.append(
            {
                "id": t["id"],
                "worst": record["worst"],
                "mean": record["mean"],
                "beats_controls": record["beats_controls"],
                "positive": record["positive"],
                "loss_worse": sum(r["loss_delta"] > 0 for r in seeds),
                "shared_harms": record["shared_harms"],
                "shared_fixes": record["shared_fixes"],
                "worst_control_gap": min(v[1] for v in axes[t["id"]].values()),
                "untouched_decisions": all(
                    not s["improved"] and not s["harmed"] for s in seeds
                ),
                "conflicting": record["conflicting"],
                "inspect": [a["kind"] for a in f.get("findings", [])],
            }
        )
        if training := t.get("full_training"):
            choices[-1]["full_train_gain"] = training["mean"]
            choices[-1]["full_train_common_errors"] = training["shared_errors"]
            choices[-1]["full_train_shared_harms"] = training["shared_harms"]
            if contrast := t.get("support_contrast"):
                choices[-1]["same_checkpoint_excluded_gain"] = contrast["mean"]
                choices[-1]["support_gap"] = contrast["support_gap"]
                choices[-1]["checkpoint_gap"] = contrast["checkpoint_gap"]
        if path := t.get("error_path"):
            choices[-1].update(
                consistently_closer=path["consistently_closer"],
                common_errors=path["common_errors"],
                scale_misses=[
                    x["seed"] for x in path["rows"] if x["median_in_band"] is False
                ],
                row_misses=[
                    x["seed"] for x in path["rows"] if any(x["row_violations"].values())
                ],
            )
    for choice in choices:
        values = axes[choice["id"]]
        choice["dominated_by"] = []
        for key, other in axes.items():
            if key == choice["id"] or other.keys() != values.keys():
                continue
            diff = np.array([other[k] for k in values]) - np.array(
                list(values.values())
            )
            if np.all(diff >= 0) and np.any(diff > 0):
                choice["dominated_by"].append(key)
    return choices


def average_interval(diff, groups):
    """Average on each test identity first. Sample image groups, not seed × image rows."""
    _, inv = np.unique(groups, return_inverse=True)
    totals = np.bincount(inv, weights=np.mean(diff, axis=0))
    count = np.bincount(inv)
    rng = np.random.default_rng(17)
    batch = max(1, min(100, 300000 // len(totals)))
    samples = []
    for start in range(0, 10000, batch):
        ids = rng.integers(
            0, len(totals), size=(min(batch, 10000 - start), len(totals))
        )
        samples.extend(totals[ids].sum(1) / count[ids].sum(1))
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def summarize(plan, records, differences, groups):
    dev, rep = plan["development"], plan["replication"]
    rows = []
    for seed in dev + rep:
        r = records[seed]
        if (
            len(differences[seed]) != len(groups)
            or abs(float(differences[seed].mean()) - r["delta"]) > 1e-12
        ):
            raise ValueError("Replica outcomes disagree with their paired effects.")
        a, c = r["baseline"], r["candidate"]
        rows.append(
            dict(
                seed=seed,
                role="development" if seed in dev else "replication",
                baseline=a["accuracy"],
                candidate=c["accuracy"],
                loss_delta=c["log_loss"] - a["log_loss"],
                macro_f1_delta=c["macro_f1"] - a["macro_f1"],
                **{
                    k: r[k]
                    for k in (
                        "n",
                        "improved",
                        "harmed",
                        "delta",
                        "low",
                        "high",
                        "p_value",
                    )
                },
            )
        )
    changes = np.stack([differences[seed] for seed in rep])
    low, high = average_interval(changes, groups)
    effects = changes.mean(1)
    p = [records[seed]["p_value"] for seed in rep]
    replication = {
        "n": len(rep),
        "mean": float(effects.mean()),
        "low": low,
        "high": high,
        "minimum": float(effects.min()),
        "positive": int((effects > 0).sum()),
        "all_supported": low > 0 and all(records[k]["low"] > 0 for k in rep),
        "intersection_p": max(p) if None not in p else None,
        "shared_fixes": int((changes > 0).all(0).sum()),
        "shared_harms": int((changes < 0).all(0).sum()),
        "conflicts": int(((changes > 0).any(0) & (changes < 0).any(0)).sum()),
    }
    return {
        "rows": rows,
        "replication": replication,
        "same_program": True,
        "scope": "Fixed procedure across initializations, refitted state on identical labels. Intervals resample test groups, conditional on these seeds. No causal claim.",
    }


def display_gain(panel):
    """On equal-sized accuracy panels, sum the integer differences before division."""
    average = (panel.get("replication") or {}).get("mean")
    rows = [r for r in panel.get("rows", []) if r.get("role") == "replication"]
    if not rows or not isinstance(average, (int, float)):
        return average
    n = rows[0].get("n")
    if not isinstance(n, int) or n <= 0 or any(
        r.get("n") != n or not all(type(r.get(k)) is int for k in ("improved", "harmed"))
        for r in rows
    ):
        return average
    paired = sum(r["improved"] - r["harmed"] for r in rows) / (n * len(rows))
    return paired if abs(average - paired) < 1e-14 else average


def readout(panel):
    """Keep training-fold numbers out of the localized test result. Preserve the original review."""
    report = panel.get("replication") or {}
    rows = [r for r in panel.get("rows", []) if r.get("role") == "replication"]
    n = len(rows)
    if n < 2 or n != report.get("n") or not panel.get("same_program"):
        return None
    values = " / ".join(str(r["improved"] - r["harmed"]) for r in rows)
    seeds = " / ".join(str(r["seed"]) for r in rows)

    def points(value):
        return "0" if value == 0 else f"{100 * value:+.4f}"

    avg = points(display_gain(panel))
    interval = f"[{points(report['low'])}, {points(report['high'])}]"
    loss = sum(r["loss_delta"] for r in rows) / n
    cost = "0" if loss == 0 else f"{loss:+.5f}"
    return {
        "zh": f"{n} 个验证种子在完整测试集上的 Top-1 平均变化为 {avg} 个百分点，配对 95% 区间为 {interval}。种子 {seeds} 的正确数净变化依次为 {values}，平均对数损失变化为 {cost}。",
        "en": f"Across {n} replication seeds, mean full-test Top-1 changed by {avg} pp (paired 95% interval {interval}). Net correct counts changed by {values} for seeds {seeds}. Mean log loss changed by {cost}.",
        "fr": f"Sur {n} graines de réplication, variation moyenne du Top-1 sur le test complet de {avg} point(s) (intervalle apparié à 95 % {interval}). Variations nettes de {values} prédictions correctes pour les graines {seeds}. Variation de la perte logarithmique moyenne de {cost}.",
    }


def evaluate_replicas(agent, tree, root, data, fit, idx, primary):
    """One selection, one private evaluation per seed. Never return partial outcomes to the agent."""
    plan = agent.s["source_protocol"]["seed_panel"]
    primary_seed = agent.s["seed"]
    records, differences = {}, {}
    paired = []
    report_geometry = (
        bool(agent.s["source_protocol"].get("backbone")) and data["X"].ndim == 2
    )
    for seed in plan["development"] + plan["replication"]:
        if seed == primary_seed:
            folder = root
            records[seed] = primary
        else:
            folder = root / f"seed-{seed}"
            folder.mkdir(exist_ok=True)
            records[seed] = scoring.score_pair(
                agent, tree, folder, data, fit, idx, replica=seed
            )
        with np.load(folder / "raw.npz", allow_pickle=False) as z:
            y = data["y"][idx]
            if not (
                np.array_equal(z["ids"], idx)
                and np.array_equal(y, z["truth"])
                and np.array_equal(z["groups"], data["groups"][idx])
            ):
                raise ValueError("Inconsistent test identities between replicas.")
            differences[seed] = (z["candidate"].argmax(1) == y).astype(int) - (
                z["baseline"].argmax(1) == y
            )
            if report_geometry and seed in plan["replication"]:
                paired.append((z["baseline"], z["candidate"]))
    panel = summarize(plan, records, differences, data["groups"][idx])
    if paired:
        # Sealed until all arms are finished. Cohorts inform interpretation only.
        from .repair_cohorts import opposition, outcomes

        base, edited = (np.stack(rows) for rows in zip(*paired, strict=True))
        flags = opposition(
            data["X"][fit], data["y"][fit], data["groups"][fit], data["X"][idx], base
        )
        panel["repair_cohorts"] = outcomes(flags, data["y"][idx], base, edited)
    save_json(root / "seed_review.json", panel)
    return panel
