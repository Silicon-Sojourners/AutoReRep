"""Protocol and host audit for arbitrary, paired hypothesis measurements."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..local import read_json, save_json, timestamp
from . import repoexec, repojudge, site_test
from .cycle import claim, hypothesis, switch

KEYS = ("specialist", "confirmation", "baseline", "control")
PREDICTIONS = (*KEYS, "control_reference")
SCORING = ("measured", "neg_mse", "neg_mae", "neg_log_loss", "miou", "psnr", "accuracy")
BOOTSTRAP_CELLS = 2_000_000  # 16 MB of float64 draws, or one column if larger.
DEGENERACY_HELP = (
    " Provide separate observed measurements. Trace both code paths and the "
    "paired reference. A failed perturbation or inseparable readout requires "
    "redesign or rerouting. Never manufacture diversity with jitter or rescaling."
)


def row_scores(y, prediction, scoring):
    """Higher is better for all three arms. Labels stay on the host."""
    n = len(y)
    p = prediction.astype(float, copy=False)
    if not p.ndim or len(p) != n or not np.isfinite(p).all():
        raise ValueError("Predictions must be finite and aligned per example.")
    if scoring in ("neg_log_loss", "accuracy"):
        if (
            y.ndim != 1
            or y.dtype.kind not in "iu"
            or p.ndim != 2
            or p.shape[1] < 2
            or y.min() < 0
            or y.max() >= p.shape[1]
            or p.min() < 0
            or p.max() > 1
            or np.max(np.abs(p.sum(1) - 1)) > 1e-6
        ):
            raise ValueError(
                "Submit normalized [N,C] class probabilities for " + scoring + "."
            )
        if scoring == "accuracy":
            return (p.argmax(1) == y).astype(float)
        return np.log(np.maximum(p[np.arange(n), y] / p.sum(1), 1e-15))
    if p.shape != y.shape:
        raise ValueError("Each prediction must match the response shape.")
    if scoring == "psnr":
        if (
            y.ndim not in (3, 4)
            or min(y.shape[-2:]) < 11
            or y.min() < 0
            or y.max() > 1
            or p.min() < 0
            or p.max() > 1
        ):
            raise ValueError(
                "PSNR requires normalized images in [0,1] at least 11 by 11."
            )
        return -10 * np.log10(
            np.maximum(np.square(p - y).reshape(n, -1).mean(1), 1e-12)
        )
    if scoring == "miou":
        if (
            not (y.ndim == 3 or (y.ndim == 4 and y.shape[1] == 1))
            or not np.isin(y, [0, 1]).all()
            or p.min() < 0
            or p.max() > 1
        ):
            raise ValueError(
                "Submit foreground probabilities in [0,1] for binary masks."
            )
        actual = y.reshape(n, -1).astype(bool)
        mask = p.reshape(n, -1) >= 0.5
        counts = np.column_stack([(actual & mask).sum(1), (~actual & ~mask).sum(1)])
        union = actual.shape[1] - counts[:, ::-1]
        return (counts / np.maximum(union, 1)).sum(1) / (union > 0).sum(1)
    if scoring not in ("neg_mse", "neg_mae"):
        raise ValueError("Unknown host scoring rule.")
    error = (p - y).reshape(n, -1)
    return -(np.square(error) if scoring == "neg_mse" else np.abs(error)).mean(1)


def score_predictions(outputs, y, k, scoring):
    """Preserve the signed contrast of each control and its paired reference."""
    if set(outputs) != set(PREDICTIONS):
        raise ValueError(
            "Expected specialist, confirmation, baseline, control and control_reference."
        )
    shape = outputs["specialist"].shape
    if not shape or shape[0] != len(y):
        raise ValueError(
            f"Predictions must be finite and aligned per example. specialist shape {shape}, "
            f"expected first dimension {len(y)}. Predict every row of /data/query.npz, "
            "not the training split, a dry-run subset, a fixed-size buffer or padded rows."
        )
    if (
        k == 1
        and shape
        and all(
            outputs[name].shape == (len(y), 1, *shape[1:])
            for name in ("control", "control_reference")
        )
    ):
        # A single registered pair may still have an explicit control axis.
        outputs = dict(
            outputs,
            control=outputs["control"][:, 0],
            control_reference=outputs["control_reference"][:, 0],
        )
    for name, x in outputs.items():
        expected = (
            (len(y), k, *shape[1:]) if k > 1 and name.startswith("control") else shape
        )
        if x.shape != expected:
            raise ValueError(f"{name}: expected {expected}, received {x.shape}.")
    scores = {name: row_scores(y, outputs[name], scoring) for name in KEYS[:3]}

    def contrast(a, b):
        return row_scores(y, a, scoring) - row_scores(y, b, scoring)

    ctrl, ref = outputs["control"], outputs["control_reference"]
    scores["control"] = (
        contrast(ctrl, ref)
        if k == 1
        else np.column_stack([contrast(ctrl[:, j], ref[:, j]) for j in range(k)])
    )
    if reason := degeneracy(scores):
        raise ValueError(reason + DEGENERACY_HELP)
    for j in range(k):
        a, b = (ctrl, ref) if k == 1 else (ctrl[:, j], ref[:, j])
        if np.allclose(a, b, rtol=1e-5, atol=1e-6):
            raise ValueError(
                f"control_{j + 1} copies its reference within the existing pairing tolerance. "
                "Rounding variation cannot distinguish the arms. Check whether an operation like "
                "averaging after a permutation has no effect." + DEGENERACY_HELP
            )
    return scores


def verify_scores(path, p, raw):
    """Rebuild only the scores of this previously assessed panel."""
    scoring = p.get("scoring", "measured")
    if scoring == "measured":
        return
    with np.load(path, allow_pickle=False) as saved:
        if p.get("site_test") and not np.array_equal(
            saved[site_test.TRACE], raw[site_test.TRACE]
        ):
            raise ValueError(
                "The activation record differs from the frozen measurements."
            )
        values = {name: saved[name] for name in PREDICTIONS}
        fresh = score_predictions(
            values, saved["truth"], len(p["bundle"]["controls"]), scoring
        )
    if any(not np.array_equal(raw[name], fresh[name]) for name in KEYS):
        raise ValueError("The recorded predictions differ from the frozen scores.")


def degeneracy(raw):
    """Exact affine copies (including sign changes) carry no independent signal."""
    scaled = []
    vectors = [(k, raw[k]) for k in KEYS[:3]]
    vectors.extend(
        (f"control_{j + 1}", v)
        for j, v in enumerate(raw["control"].reshape(len(raw["specialist"]), -1).T)
    )
    for name, values in vectors:
        if not np.isfinite(values).all():
            return f"{name} is non-finite."
        centered = values.astype(float) - values[0]
        span = np.max(np.abs(centered))
        if span == 0:
            return f"{name} is constant."
        direction = centered / span
        for prior, v, original in scaled:
            if np.array_equal(original, values):
                return f"{name} copies {prior}."
            if (
                len(values) >= 3
                and min(np.max(np.abs(v - direction)), np.max(np.abs(v + direction)))
                <= 1e-7
            ):
                return f"{name} is an affine copy of {prior}."
        scaled.append((name, direction, values))
    return ""


def measurements(path, n, k):
    raw = repojudge._arrays(path, measurements=KEYS)
    return _measured(raw, n, k)


def _measured(raw, n, k):
    if set(raw) != set(KEYS):
        raise ValueError(
            "Expected exactly specialist, confirmation, baseline and control in predictions.npz."
        )
    for key, x in raw.items():
        expected = (n, k) if key == "control" and k > 1 else (n,)
        if x.shape != expected and not (key == "control" and x.shape == (n, k)):
            raise ValueError(f"{key}: expected {expected}, received {x.shape}.")
        raw[key] = x.astype(float)
    if reason := degeneracy(raw):
        raise ValueError(reason + DEGENERACY_HELP)
    return raw


def intervals(margins, tail):
    """Same paired group draws for every column without a quadratic draw matrix."""
    n, width = margins.shape
    draws = max(20000, int(np.ceil(10 / tail)))
    columns = max(1, BOOTSTRAP_CELLS // draws)
    batch = max(1, 250000 // n)
    probabilities = np.full(n, 1 / n)
    bounds = np.empty((2, width))
    for left in range(0, width, columns):
        # Restart the identical stream for each column block. Small audits use one block.
        rng = np.random.default_rng(17)
        block = margins[:, left : left + columns]
        values = np.empty((draws, block.shape[1]))
        for start in range(0, draws, batch):
            part = values[start : start + batch]
            part[:] = rng.multinomial(n, probabilities, size=len(part)) @ block / n
        bounds[:, left : left + columns] = np.quantile(
            values, [tail, 1 - tail], axis=0, overwrite_input=True
        )
    return bounds[0], bounds[1], draws


def paired_table(raw, groups, p):
    """Use identical group weights, signed margins and column order in design and audit."""
    _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    idx = idx.reshape(-1)
    n = len(counts)

    def mean(x):
        return np.bincount(idx, weights=x) / counts

    grouped = {k: mean(raw[k]) for k in KEYS[:3]}
    controls = raw["control"].reshape(len(idx), -1)
    grouped["control"] = np.column_stack([mean(col) for col in controls.T])
    if raw["control"].ndim == 1:
        grouped["control"] = grouped["control"][:, 0]
    sp, cf, base = [grouped[k] for k in KEYS[:3]]
    columns = [
        sp - p["specialist_min"],
        cf - p["confirmation_min"],
        base - p["baseline_min"],
        sp - base - p["increment"],
    ]
    names = ["specialist", "confirmation", "baseline", "increment"]
    for j, v in enumerate(grouped["control"].reshape(n, -1).T):
        columns.extend([p["control_tolerance"] - v, p["control_tolerance"] + v])
        names.extend([f"control_{j + 1}_upper", f"control_{j + 1}_lower"])
    return grouped, names, np.stack(columns, axis=1)


def audit(raw, groups, p):
    """All thresholds are frozen. No model generated branch labels enter this calculation."""
    if p.get("site_test"):
        return _functional_audit(raw, groups, p)
    grouped, names, M = paired_table(raw, groups, p)
    n = len(M)
    tail = 0.025 / (p["family"] * len(names))
    lo, hi, draws = intervals(M, tail)
    band = p.get("neutral_band", 0.0)
    directions = [0, 1, 3]
    checks = [
        {
            "name": k,
            "margin": float(x),
            "low": float(l),
            "high": float(u),
            "passed": bool(l > 0),
        }
        for k, x, l, u in zip(names, M.mean(0), lo, hi, strict=False)
    ]
    # Failed controls invalidate inference; a well measured reversal limits the hypothesis.
    v, d = "U", None
    reason = degeneracy(raw) or (degeneracy(grouped) if n >= 10 else "")
    if reason:
        v = "X"
    elif n >= 10:
        if (hi[4:] < 0).any():
            v = "X"
        elif (lo[4:] > 0).all() and lo[2] > 0:
            if (lo[:4] > 0).all():
                v, d = "V", 1
            elif hi[0] < 0 or hi[1] < 0 or hi[3] < 0:
                v, d = "V", -1
            elif (
                0 < band < np.inf
                and (lo[directions] > -band).all()
                and (hi[directions] < band).all()
            ):
                v, d = "V", 0
    return {
        "validity": v,
        "direction": d,
        "level": p["level"] if v == "V" else None,
        "n": len(groups),
        "n_groups": n,
        "checks": checks,
        "means": {k: np.mean(grouped[k], axis=0).tolist() for k in KEYS},
        "bootstrap": {"draws": draws, "seed": 17, "tail": tail},
        "summary": f"{p['id']} · {len(groups)} rows in {n} groups · "
        + (
            {
                1: "supports the prediction",
                -1: "limits this hypothesis",
                0: f"all directional intervals inside the registered ±{band:g} band",
            }[d]
            if v == "V"
            else reason or "failed control"
            if v == "X"
            else "unresolved precision, adequacy or controls"
        ),
    }


def _functional_audit(raw, groups, p):
    """A passing task score is retained even if it fails to identify the mechanism."""
    trace = raw[site_test.TRACE]
    bins = site_test.strata(trace, groups)
    base = dict(p, site_test=None, family=p["family"] * (1 + len(bins)))
    result = audit(raw, groups, base)
    site = site_test.assess(trace, groups, p["site_test"], base["family"])
    scopes = []
    for name, mask in bins:
        count = len(np.unique(groups[mask]))
        row = {"scope": name, "n_groups": count, "validity": "U", "direction": None}
        if count >= 10:
            part = audit({k: raw[k][mask] for k in KEYS}, groups[mask], base)
            check = site_test.assess(
                trace[mask], groups[mask], p["site_test"], base["family"]
            )
            row.update(
                validity=part["validity"],
                direction=part["direction"],
                mediator=check["state"],
            )
        scopes.append(row)
    result.update(mechanism_check=site, scope_checks=scopes)
    scope_ok = all(
        r["direction"] == result["direction"] and r.get("mediator") == "confirmed"
        for r in scopes
    )
    if result["validity"] == "V" and (site["state"] != "confirmed" or not scope_ok):
        why = (
            site["summary"]
            if site["state"] != "confirmed"
            else "Required strata disagree or lack precision."
        )
        result.update(
            validity="X" if site["state"] == "invalid" else "U",
            direction=None,
            level=None,
            summary=p["id"] + " · Functional claim not established. " + why,
        )
    return result


def check_pairing(first, second, order, stage="pilot"):
    """Check both the predictions and host scores. Equal losses can hide reordered predictions."""
    x, original, _ = first
    z, changed, _ = second
    for before, after in (
        ((original, changed), (x, z)) if original is not x else ((x, z),)
    ):
        for k in before:
            repojudge.check_order(k, before[k][order], after[k], stage)


def run(base, tree, p, data, ids, stage):
    with TemporaryDirectory(dir=base) as name:
        temp = Path(name)
        mount = temp / "data"
        mount.mkdir()
        repojudge._write_data(
            mount / "fit.npz", data, data["role"] == "fit", labeled=True
        )
        repojudge._write_data(mount / "query.npz", data, ids, labeled=False)
        file = temp / "predictions.npz"
        plan = p.get("site_test")
        if plan:
            site_test.mount(mount, plan, site_test.P_ARMS)
        result = repoexec.run(
            tree,
            p["command"],
            p["resources"],
            readonly={"data": mount},
            prediction_file=file,
        )
        info = {
            k: result.get(k)
            for k in (
                "device",
                "peak_mb",
                "seconds",
                "returncode",
                "checkpoint_loaded",
                "loaded_parameters",
            )
        }
        known = set(repoexec.tree(tree))
        info["executed_files"] = [
            f for f in result.get("executed_files", []) if f in known
        ]
        if result["returncode"]:
            raise ValueError(
                "Command failed. "
                + (
                    result["output"][-2000:]
                    if stage != "diagnosis"
                    else "Scored panel sealed."
                )
            )
        k = len(p["bundle"]["controls"])
        scoring = p.get("scoring", "measured")
        if plan:
            keys = KEYS if scoring == "measured" else PREDICTIONS
            outputs = repojudge._arrays(file, measurements=(*keys, site_test.TRACE))
            trace = site_test.read_trace(outputs, result, plan, data["X"], ids)
            if stage in ("pilot", "fit rehearsal"):
                site_test.confirm_bypass(tree, p, temp, outputs, site_test.P_ARMS, info)
            raw = (
                _measured(outputs, len(ids), k)
                if scoring == "measured"
                else score_predictions(outputs, data["y"][ids], k, scoring)
            )
            raw[site_test.TRACE] = outputs[site_test.TRACE] = trace
        elif scoring == "measured":
            raw = outputs = measurements(file, len(ids), k)
        else:
            outputs = repojudge._arrays(file, measurements=PREDICTIONS)
            raw = score_predictions(outputs, data["y"][ids], k, scoring)
        return raw, outputs, dict(stage=stage, **info)


def validate(spec, b):
    if not 0 <= spec.get("neutral_band", 0.0) < np.inf:
        raise ValueError(
            "Register a finite nonnegative neutral band, or zero to disable it."
        )
    if spec.get("scoring", "measured") not in SCORING:
        raise ValueError("Unknown hypothesis scoring mode.")
    thresholds = (
        "control_tolerance",
        "increment",
        "baseline_min",
        "specialist_min",
        "confirmation_min",
    )
    if not all(np.isfinite(spec[k]) for k in thresholds) or spec["level"] not in (
        "D",
        "F",
    ):
        raise ValueError("Register finite thresholds and a D or F test.")
    if (
        spec["control_tolerance"] <= 0
        or spec["increment"] < 0
        or not spec["measurement"].strip()
        or not b["controls"]
    ):
        raise ValueError(
            "Register a positive control bound, a nonnegative increment, and measurement definitions."
        )
    if spec["level"] == "F" and (
        not spec["manipulation"].strip()
        or any(
            m["level"] != "F" or m["status"] != "confirmed"
            for m in b["methods"]
            if b[m["role"]] == m["method"]
        )
    ):
        raise ValueError(
            "F requires functional perturbation and strictly applicable methods. Use D for analogy."
        )


def binding(s, p, pid, ids):
    """Resume only the frozen claim, even if the caller proposes a different test."""
    b = p["bundle"]
    h = hypothesis(s, p["hypothesis"]["id"])
    cards = s.get("task_cards") or [s["grounding"]]
    card = next((c for c in cards if c["version"] == p["task_version"]), None)
    ext = s.get("panel_extension")
    prior = ext and int(pid[1:]) <= ext["original"] and p.get("time", "") < ext["at"]
    family = ext["original"] if prior else s["hypothesis_panels"]
    if (
        p["id"] != pid
        or p.get("study_id", s["id"]) != s["id"]
        or p["family"] != family
        or p["seed"] != 17
        or p["ids"] != ids.tolist()
        or card is None
        or b not in s["routes"]
        or h is None
        or b["hypothesis"] != h["id"]
        or {**p["hypothesis"], "status": h["status"]} != h
    ):
        raise ValueError(
            "The frozen hypothesis, panel or method route does not match this study."
        )
    validate(p, b)
    return h, b, card


def claim_status(h, evidence):
    """An invalid measurement cannot disprove a claim or erase a prior valid experiment."""
    records = [
        e
        for e in evidence
        if e.get("kind") == "hypothesis" and e["hypothesis"] == h["id"]
    ]
    if not records:
        return h["status"]
    valid = [e for e in records if e["validity"] == "V"]
    if not valid:
        return "unresolved"
    directions = {e["direction"] for e in valid}
    if 1 in directions and -1 in directions:
        return "unresolved"
    if 1 in directions:
        return "supported"
    if -1 in directions:
        return "limited"
    return "inconclusive"


def execute(agent, spec):
    s = agent.s
    i = 1 + sum(e["kind"] == "hypothesis" for e in s["evidence"])
    if s.get("kernel_version") == 2 and repojudge.sealed(s, agent.source):
        raise ValueError(
            "Target already opened. Do not register another functional test."
        )
    if i > s["hypothesis_panels"]:
        raise ValueError(
            "No unused hypothesis panel; continue free exploration or finish without a new formal claim."
        )
    pid = f"P{i}"
    folder = agent.base / pid
    from .extension import panel_files

    index_file, data_file = panel_files(agent.base, s, i)
    ids = np.load(index_file, allow_pickle=False)
    replay = folder.exists()
    if not replay:
        b = s["routes"][-1]
        h = hypothesis(s, b["hypothesis"])
        validate(spec, b)
        if (
            s.get("kernel_version") == 2
            and spec["level"] == "F"
            and not spec.get("site_test")
        ):
            raise ValueError("Register site_test for a V2 functional claim.")
        data = repojudge.validate(data_file, s["project"]["metric"])
        if (
            ids.ndim != 1
            or not len(ids)
            or ids.dtype.kind not in "iu"
            or (ids < 0).any()
            or (ids >= len(data["role"])).any()
        ):
            raise ValueError("Invalid measurement rows.")
        groups = data["groups"][ids]
        full = np.flatnonzero(np.isin(data["groups"], groups))
        if not np.all(data["role"][ids] == "diagnosis") or not np.array_equal(
            np.sort(ids), full
        ):
            raise ValueError("Measurements need disjoint whole diagnosis groups.")
        for previous in s["evidence"]:
            old = read_json(agent.base / previous["id"] / "protocol.json")
            if np.intersect1d(groups, data["groups"][old["ids"]]).size:
                raise ValueError(
                    "A previously registered assessment already used these groups."
                )
        p = dict(
            **{"scoring": "measured", "neutral_band": 0.0, **spec},
            task_version=s["grounding"]["version"],
            bundle=b,
            id=pid,
            hypothesis=h,
            study_id=s["id"],
            seed=17,
            ids=ids.tolist(),
            family=s["hypothesis_panels"],
            resources=agent.resources(),
            time=timestamp(),
        )
        history = []
        with TemporaryDirectory(dir=agent.base) as name:
            tmp = Path(name) / "registered"
            repoexec.prepare(agent.root, tmp / "tree")
            (tmp / "tree" / "predictions.npz").unlink(missing_ok=True)
            save_json(tmp / "protocol.json", p)
            pilot = np.flatnonzero(data["role"] == "pilot")
            first = run(tmp, tmp / "tree", p, data, pilot, "pilot")
            history.append(first[2])
            order = np.arange(len(pilot))[::-1]
            if len(pilot) >= 4:
                order = order[:-1]
            second = run(tmp, tmp / "tree", p, data, pilot[order], "permutation")
            history.append(second[2])
            check_pairing(first, second, order)
            del first, second
            save_json(tmp / "pilot.json", history)
            claim(s, agent.source)
            repoexec.rename(tmp, folder)
        try:
            raw, outputs, t = run(folder, folder / "tree", p, data, ids, "diagnosis")
            history.append(t)
            if p["scoring"] != "measured":
                np.savez_compressed(folder / "raw.npz", truth=data["y"][ids], **outputs)
            np.savez_compressed(folder / "matrix.npz", groups=groups, index=ids, **raw)
            with np.errstate(over="raise", invalid="raise"):
                result = audit(raw, groups, p)
        except Exception:  # noqa: BLE001 - never propagate guest-controlled query data.
            # Guest stderr, filenames, shape errors and output keys may contain query data.
            result = {
                "validity": "X",
                "direction": None,
                "level": None,
                "summary": "Protocol failure: scored panel sealed. Reproduce on fit before a fresh test.",
            }
        save_json(folder / "audit.json", dict(**result, telemetry=history))
    else:
        claim(s, agent.source)
    p = read_json(folder / "protocol.json")
    h, b, card = binding(s, p, pid, ids)
    result = (
        read_json(folder / "audit.json")
        if (folder / "audit.json").is_file()
        else {
            "validity": "X",
            "direction": None,
            "level": None,
            "summary": "Interrupted after registration; panel remains sealed.",
        }
    )
    if replay and (result["validity"] != "X" or "checks" in result):
        with np.load(folder / "matrix.npz", allow_pickle=False) as matrix:
            if not np.array_equal(matrix["index"], ids):
                raise ValueError(
                    "The frozen row order changed. The panel remains sealed."
                )
            raw = {k: matrix[k] for k in KEYS}
            if p.get("site_test"):
                raw[site_test.TRACE] = matrix[site_test.TRACE]
            verify_scores(folder / "raw.npz", p, raw)
            fresh = audit(raw, matrix["groups"], p)
        if any(result.get(k) != v for k, v in fresh.items()):
            raise ValueError(
                "The frozen audit differs from its measurements. The panel remains sealed."
            )
    gate = bool(
        result["validity"] == "V"
        and result["direction"] == 1
        and result["level"] == "F"
        and h["site"] in card["model"]["modifiable"]
    )
    e = dict(
        **result,
        id=pid,
        protocol=pid,
        scoring=p.get("scoring", "measured"),
        neutral_band=p.get("neutral_band", 0.0),
        kind="hypothesis",
        site=h["site"],
        hypothesis=h["id"],
        parents=[h["id"]],
        route=b["id"],
        gate=gate,
        **({"site_test": p["site_test"]} if p.get("site_test") else {}),
    )
    s["evidence"].append(e)
    from .findings import update

    update(s)
    from .repoaudit import describe_probes

    describe_probes(agent.base, s)
    h["status"] = claim_status(h, s["evidence"])
    from .decision_hub import panel

    panel(s, e)
    s.update(
        review_pending=pid, round=i + 1, current=h["id"], active_hypothesis=h["id"]
    )
    switch(s, "Evidence Hub")
    agent.save()
    return e
