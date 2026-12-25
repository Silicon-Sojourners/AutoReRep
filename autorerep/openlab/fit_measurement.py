"""Construct training-only folds, capture the hook and run isolated paired jobs."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ..local import read_json, save_json, timestamp
from . import benchmark_score as scoring
from . import repoexec, repojudge

# Capture the actual activation on the path used by the original predictor.
# A requested site is a literal named module, never an expression from a prompt.
_CAPTURE = """
import numpy as np, torch, pretrained
torch.manual_seed(seed)
np.random.seed(seed)
net=pretrained.load_model(device='cuda' if torch.cuda.is_available() else 'cpu')
net.eval()
modules=dict(net.named_modules())
if site!='auto' and site not in modules:
    raise ValueError("Choose an exact named_modules() path or auto.")
parts, preds=[], []
shapes={}
selected=None
def capture(name):
    def hook(module, args, out):
        # A shared module invoked twice cannot receive one edit per example.
        if name in seen:
            candidates.pop(name,None)
            return
        seen.add(name)
        if isinstance(out,(list,tuple)) and out:
            out=out[0]
        if site=='auto' and torch.is_tensor(out) and out.ndim==2 and out.shape[1]==classes:
            if not name or not args or not torch.is_tensor(args[0]): return
            out=args[0]
            key=(name or '<root>')+' (input)'
        else:
            key=name or '<root>'
        if not torch.is_tensor(out) or not out.is_floating_point(): return
        if out.ndim<2 or out.shape[0]!=len(batch) or not out.numel(): return
        if site=='auto' and out.ndim==2 and out.shape[1]==classes: return
        width=out.shape[-1] if out.ndim==3 else out.shape[1]
        if not 2<=width<=65536: return
        shapes[key]=list(out.shape[1:])
        # Pool only the diagnostic copy. The intervention uses the raw tensor.
        if out.ndim==2: vector=out.detach().float().clone()
        elif out.ndim==3: vector=out.mean(dim=1,dtype=torch.float32)
        else: vector=out.flatten(2).mean(dim=-1,dtype=torch.float32)
        candidates[name]=(key,vector)
    return hook
handles=[m.register_forward_hook(capture(n)) for n,m in modules.items() if site in ('auto',n)]
with np.load('/data/query.npz',allow_pickle=False) as d: x=d['X']
with torch.no_grad():
    for start in range(0,len(x),batch_size):
        batch=x[start:start+batch_size]
        candidates,seen={},set()
        pred=np.asarray(pretrained.predict(net,batch))
        if candidates:
            # Prefer the last embedding, then the last token or spatial map.
            key,tensor=max(reversed(candidates.values()),key=lambda item:len(shapes[item[0]])==1)
        else:
            if site!='auto': raise ValueError('Choose a floating layer with at least two channels, called once per batch.')
            key,tensor='output probabilities',torch.as_tensor(pred)
        if selected is not None and key!=selected: raise ValueError('Select an explicit layer for this dynamic model.')
        selected=key
        parts.append(tensor.cpu().numpy())
        candidates.clear()
        preds.append(pred)
for h in handles: h.remove()
np.savez('predictions.npz',vectors=np.concatenate(parts),original=np.concatenate(preds),site=np.frombuffer(selected.encode(),dtype=np.uint8))
print("SHAPE", *shapes.get(selected,[]))
"""


def fold_plan(y, groups, seed):
    """Return stable group-disjoint folds or None if a class cannot be retained."""
    y, groups = np.asarray(y), np.asarray(groups)
    labels = np.unique(y)
    if len(labels) < 2:
        return None
    count = min(4, min(len(np.unique(groups[y == v])) for v in labels))
    unique, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    singleton = len(unique) == len(y)
    if not singleton and len(y) - len(unique) <= len(y) // 100:
        # A few repeated identities should not cause a new draw for all other
        # rows. Keep the seeded assignment of the first occurrence per group.
        for k in range(count, 1, -1):
            cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
            ids = np.empty(len(y), dtype=int)
            for f, (_, q) in enumerate(cv.split(y, y)):
                ids[q] = f
            ids = ids[first[inverse]]
            if all(
                (ids == f).sum() >= 2 and len(np.unique(y[ids != f])) == len(labels)
                for f in range(k)
            ):
                return ids
    for k in range(count, 1, -1):
        for attempt in range(1 if singleton else 8):
            cv = (StratifiedKFold if singleton else StratifiedGroupKFold)(
                n_splits=k, shuffle=True, random_state=(seed + attempt) % 2**32
            )
            ids = np.full(len(y), -1, dtype=int)
            for f, (train, q) in enumerate(
                cv.split(y, y, None if singleton else groups)
            ):
                if len(q) < 2 or len(np.unique(y[train])) != len(labels):
                    break
                ids[q] = f
            if np.all(ids >= 0):
                return ids
    return None


def initialize(s, base):
    b = s["benchmark"]
    if b["metric"] != "accuracy":
        return
    with np.load(base / "explore" / "fit.npz", allow_pickle=False) as data:
        y = data["y"]
    groups = np.load(base / "private" / "fit_groups.npy", allow_pickle=False)
    ids = fold_plan(y, groups, s["seed"])
    if ids is None:
        b["limitations"].append(
            "No valid group split of the training data. No out-of-fold selection evidence."
        )
        return
    path = base / "fit_inquiry"
    path.mkdir(exist_ok=True)
    np.save(path / "folds.npy", ids, allow_pickle=False)
    b["inquiry"] = {
        "trials": [],
        "folds": int(ids.max() + 1),
        "scope": "Training only. Each candidate is fitted anew per group-disjoint fold. The checkpoint may already have seen these rows. Adaptive reuse means no independent generalization claim.",
    }
    if s.get("intent") == "optimize":
        copyfile(
            Path(__file__).with_name("operator_runtime.py"),
            path / "operator_runtime.py",
        )
        b["inquiry"]["operator_mode"] = True
        b["inquiry"]["full_training"] = True
        b["inquiry"]["scope"] = (
            "Measure the original checkpoint and operator on the entire training partition first. "
            "Then refit the operator without each query group as a stress test. "
            "The checkpoint may have seen these examples. Neither comparison measures test gain."
        )
        b["inquiry"]["executable_math"] = True
        b["inquiry"]["local_extrapolation"] = True


def _fit(agent):
    data = repojudge._arrays(agent.base / "explore" / "fit.npz")
    groups = np.load(agent.base / "private" / "fit_groups.npy", allow_pickle=False)
    return data["X"], data["y"], groups


def _backbone_site(s, site):
    config = s.get("source_protocol", {}).get("backbone") or {}
    target = config.get("entry", site) if site == "auto" else site
    allowed = config.get("frozen_modules")
    if allowed is not None and not any(
        path and (target == path or target.startswith(path + ".")) for path in allowed
    ):
        raise ValueError(
            f"Choose a hidden site inside {allowed}. The predictor output and readout are not backbone sites."
        )
    return target


def profile_site(agent, site):
    from .fit_diagnostics import boundary_geometry, profile

    b = agent.s["benchmark"]
    q = b["inquiry"]
    target = _backbone_site(agent.s, site)
    if q.get("executable_math"):
        # Also restore studies that lost operator_mode on an earlier failed auto probe.
        q["operator_mode"] = True
    for earlier in q.get("profiles", []):
        if site in (earlier["requested"], earlier["site"]):
            q["profile"] = earlier
            return earlier
    x, y, groups = _fit(agent)
    k = int(y.max()) + 1
    size = scoring._batch(agent.s)
    backbone = agent.s.get("source_protocol", {}).get("backbone", {})
    cmd = (
        f"python - <<'PY'\nsite={target!r}\nseed={agent.s['seed']}\nclasses={k}\nbatch_size={size}\n"
        + _CAPTURE
        + "\nPY"
    )
    folder = agent.base / "fit_inquiry"
    with TemporaryDirectory(dir=agent.base) as tmp:
        file = Path(tmp) / "output.npz"
        mount = Path(tmp) / "query"
        mount.mkdir()
        np.savez(mount / "query.npz", X=x)
        receipt = repoexec.run(
            agent.base / "original",
            cmd,
            agent.resources(),
            readonly={"data": mount},
            prediction_file=file,
        )
        if (
            receipt["returncode"]
            or not receipt.get("checkpoint_loaded")
            or (agent.s["gpu"] and not receipt.get("peak_mb"))
        ):
            raise ValueError(
                "Representation capture failed. " + receipt["output"][-1000:]
            )
        a = repojudge._arrays(file, measurements={"vectors", "original", "site"})
        scoring.probabilities(a["original"], len(y), k)
        name = a["site"].tobytes().decode("utf8")
        diagnostic_cache = {}
        stats = profile(
            y,
            a["original"],
            a["vectors"],
            groups,
            agent.s["seed"],
            diagnostics=diagnostic_cache,
        )
        if q.get("full_training"):
            from . import full_training

            train_seeds = q.get("development_seeds") or [agent.s["seed"]]
            training = full_training.references(
                agent, train_seeds, x, y, groups, captured=a["original"]
            )
            stats["full_training"] = full_training.profile(
                train_seeds,
                training,
                y,
                groups,
                np.load(folder / "folds.npy", allow_pickle=False),
            )
        if seeds := q.get("development_seeds"):
            from .error_geometry import analyze

            ids = np.load(folder / "folds.npy", allow_pickle=False)
            originals = np.stack(
                [
                    _reference(agent, x, y, groups, ids, replica=seed if i else None)[0]
                    for i, seed in enumerate(seeds)
                ]
            )
            if q.get("full_training"):
                stats["full_training"]["error_overlap"] = full_training.error_overlap(
                    y, seeds, training, originals
                )
            # A fitted probe must never certify its own transfer geometry.
            fixed = any(
                name == path or name.startswith(path + ".")
                for path in backbone.get("frozen_modules", [])
            )
            stats["error_geometry"] = analyze(
                y,
                originals,
                a["vectors"],
                ids,
                groups,
                seeds=seeds,
                representation="fixed" if fixed else "descriptive",
            )
        if q.get("local_extrapolation"):
            from .transfer_risk import neighborhood as reference_neighborhood
            from .transfer_risk import origin

            zones = reference_neighborhood(
                a["vectors"],
                y,
                groups,
                np.load(folder / "folds.npy", allow_pickle=False),
            )
            stats["error_structure"] = origin(y, a["original"], zones)
            diagnostic_cache["zones"] = zones
        if q.get("operator_mode") and name != "output probabilities":
            stats["boundaries"] = boundary_geometry(
                y,
                a["vectors"],
                a["original"],
                np.load(folder / "folds.npy", allow_pickle=False),
            )
        if name == "output probabilities":
            stats["warnings"].append(
                "Only output geometry was observed. Inspect named_modules() and call "
                "inspect_representation with an explicit hidden site before editing."
            )
        serial = len(q.get("profiles", [])) + 1
        out = folder / f"layer{serial}.npz"
        file.replace(out)
        if len(y) >= 4096:
            # Only small per-row diagnostics are reused within this live host.
            # No persisted cache. The independent freeze check recomputes them.
            if not hasattr(agent, "layer_diagnostics"):
                agent.layer_diagnostics = {}
            agent.layer_diagnostics[serial] = diagnostic_cache
    summary = {
        **stats,
        "site": name,
        "requested": site,
        "n": len(y),
        "width": int(a["vectors"].shape[1]),
        "layer_id": serial,
    }
    for line in receipt["output"].splitlines():
        if line.startswith("SHAPE "):
            summary["activation_shape"] = [int(v) for v in line.split()[1:]]
    if (
        name == "output probabilities"
        and not q["trials"]
        and not q.get("executable_math")
    ):
        q.pop("operator_mode", None)
    receipt.update(
        at=timestamp(), node=agent.s["current"], command=cmd, output=str(summary)[:6000]
    )
    agent.s["commands"].append(receipt)
    summary["command_id"] = len(agent.s["commands"])
    save_json(folder / f"layer{serial}.json", summary)
    q.setdefault("profiles", []).append(summary)
    q["profile"] = summary
    return summary


def neighborhood(y, vectors, groups, original, candidate, seed, *, good=None):
    """Correction gap between rows with a same-class nearest neighbour and other rows."""
    from .fit_diagnostics import same_class_neighbors

    if not np.any(vectors != vectors[0]):
        return {"neighborhood_gap": None, "neighborhood_counts": None}
    if good is None:
        good = same_class_neighbors(y, vectors, groups, seed)
    change = (candidate.argmax(1) == y).astype(int) - (original.argmax(1) == y)
    margin = np.sort(original, axis=1)[:, -1] - np.sort(original, axis=1)[:, -2]
    return {
        "neighborhood_gap": float(change[good].mean() - change[~good].mean())
        if good.any() and (~good).any()
        else None,
        "neighborhood_counts": [int(good.sum()), int((~good).sum())],
        "corrected_margin": float(margin[change > 0].mean())
        if (change > 0).any()
        else None,
        "harmed_margin": float(margin[change < 0].mean())
        if (change < 0).any()
        else None,
    }


def _reference(agent, x, y, groups, ids, *, replica=None):
    """Run the unchanged predictor once per fold on exactly the candidate's queries."""
    seed = agent.s["seed"] if replica is None else replica
    root = (
        agent.base
        / "fit_inquiry"
        / ("reference" if replica is None else f"reference-{seed}")
    )
    panel = agent.s["benchmark"]["inquiry"].get("development_seeds")
    k = int(y.max()) + 1
    if not root.is_dir():
        with TemporaryDirectory(dir=root.parent) as tmp:
            result = Path(tmp) / "reference"
            result.mkdir()
            baseline = np.empty((len(y), k))
            receipts = []
            for i in np.unique(ids):
                mask = ids == i
                with TemporaryDirectory(dir=agent.base) as work:
                    mount = Path(work) / "split"
                    mount.mkdir()
                    np.savez(mount / "query.npz", X=x[mask])
                    pred, receipt = scoring._run(
                        agent,
                        agent.base / "original",
                        mount,
                        "baseline",
                        probe=True,
                        **({"replica": seed, "fold": int(i)} if panel else {}),
                    )
                    scoring.probabilities(pred, int(mask.sum()), k)
                    baseline[mask] = pred
                    receipts.append(
                        {
                            **receipt,
                            "fold": int(i),
                            "withheld": int(mask.sum()),
                            "seed": seed,
                            "batch": scoring._batch(agent.s),
                        }
                    )
            np.savez(
                result / "paired.npz",
                baseline=baseline,
                truth=y,
                folds=ids,
                groups=groups,
            )
            save_json(result / "receipts.json", receipts)
            repoexec.rename(result, root)
    receipts = read_json(root / "receipts.json")
    with np.load(root / "paired.npz", allow_pickle=False) as r:
        if not all(
            np.array_equal(r[key], v)
            for key, v in (("folds", ids), ("groups", groups), ("truth", y))
        ) or any(
            t["seed"] != seed or t["batch"] != scoring._batch(agent.s) for t in receipts
        ):
            raise ValueError(
                "Original training reference no longer matches the fold plan."
            )
        return r["baseline"], receipts


def _crossfit(agent, folder, code, *, replica=None):
    # Each fold has a fresh interpreter and model. Its mount never contains other
    # folds' query labels, development scripts or per-row markers.
    x, y, groups = _fit(agent)
    root = agent.base / "fit_inquiry"
    ids = np.load(root / "folds.npy", allow_pickle=False)
    if not np.array_equal(ids, fold_plan(y, groups, agent.s["seed"])):
        raise ValueError("Training group assignment has changed.")
    k = int(y.max()) + 1
    seed = agent.s["seed"] if replica is None else replica
    original, reference = _reference(agent, x, y, groups, ids, replica=replica)
    candidate = np.empty((len(y), k))
    operator = agent.s["benchmark"]["inquiry"].get("operator_mode")
    inquiry = agent.s["benchmark"]["inquiry"]
    layer = inquiry["profile"]["layer_id"]
    raw = repojudge._arrays(
        root / f"layer{layer}.npz", measurements={"vectors", "original", "site"}
    )
    # A resumed process no longer has the profile cache. Rebuild once from
    # the host's original layer, not from an earlier candidate's predictions.
    cached = {}
    if len(y) >= 4096:
        if not hasattr(agent, "layer_diagnostics"):
            agent.layer_diagnostics = {}
        cached = agent.layer_diagnostics.setdefault(layer, {})
    zones = cached.get("zones")
    if operator and inquiry.get("local_extrapolation"):
        from .transfer_risk import RESPONSES
        from .transfer_risk import neighborhood as reference_neighborhood

        if zones is None:
            zones = reference_neighborhood(raw["vectors"], y, groups, ids)
            cached["zones"] = zones
    probes = {}
    receipts = []
    with TemporaryDirectory(dir=agent.base) as tmp:
        tree = Path(tmp) / "tree"
        repoexec.prepare(agent.base / "original", tree)
        repoexec.write(tree, "candidate.py", code)
        if inquiry.get("direction_validation"):
            source = folder if replica is None else folder.parent
            copyfile(source / "math_witness.py", tree / "math_witness.py")
        for i in np.unique(ids):
            q = ids == i
            with TemporaryDirectory(dir=agent.base) as work:
                mount = Path(work) / "split"
                mount.mkdir()
                np.savez(mount / "fit.npz", X=x[~q], y=y[~q])
                np.savez(mount / "query.npz", X=x[q])
                local = {}
                out, r = scoring._run(
                    agent,
                    tree,
                    mount,
                    "candidate",
                    probe=True,
                    operator_probes=local if operator else None,
                    **(
                        {"replica": seed, "fold": int(i)}
                        if inquiry.get("development_seeds")
                        else {}
                    ),
                    **(
                        {"anchors": zones["anchor"][q].tolist()}
                        if zones is not None
                        else {}
                    ),
                )
                for field, value in local.items():
                    if field not in ("geometry", "witness", "certificate"):
                        scoring.probabilities(value, int(q.sum()), k)
                    probes.setdefault(field, np.empty((len(y), value.shape[1])))[q] = (
                        value
                    )
                scoring.probabilities(out, int(q.sum()), k)
                if any(
                    reference[i][key] != r[key]
                    for key in ("device", "loaded_parameters")
                ):
                    raise ValueError(
                        "Fold predictors must use the same checkpoint and device."
                    )
                candidate[q] = out
                receipts.append(
                    {
                        **r,
                        "train": int((~q).sum()),
                        "withheld": int(q.sum()),
                        "fold": int(i),
                        "seed": seed,
                        "batch": scoring._batch(agent.s),
                    }
                )
    from .fit_diagnostics import compare

    stats = compare(y, original, candidate, groups, ids, agent.s["seed"])
    if not np.array_equal(original.argmax(1), raw["original"].argmax(1)):
        stats["warnings"].append(
            "Fold and full-profile predictions differ. Paired gains use the fold reference."
        )
    for previous in (
        agent.s["benchmark"]["inquiry"]["trials"] if replica is None else ()
    ):
        with np.load(root / previous["id"] / "paired.npz", allow_pickle=False) as d:
            if np.array_equal(d["candidate"], candidate):
                stats["warnings"].append(
                    f"Identical training probabilities to {previous['id']}. No behavior change here."
                )
                break
    if (
        len(y) >= 4096
        and "same_class" not in cached
        and np.any(raw["vectors"] != raw["vectors"][0])
    ):
        from .fit_diagnostics import same_class_neighbors

        cached["same_class"] = same_class_neighbors(
            y, raw["vectors"], groups, agent.s["seed"]
        )
    stats.update(
        neighborhood(
            y,
            raw["vectors"],
            groups,
            original,
            candidate,
            agent.s["seed"],
            good=cached.get("same_class"),
        )
    )
    np.savez(
        folder / "paired.npz",
        baseline=original,
        candidate=candidate,
        truth=y,
        folds=ids,
        groups=groups,
    )
    save_json(folder / "receipts.json", receipts)
    if operator:
        from .operator_effect import analyze

        if zones is not None:
            stress = {key: probes.pop(key) for key in RESPONSES}
            np.savez(folder / "stress.npz", **stress, **zones)
        if inquiry.get("direction_validation"):
            np.savez(
                folder / "counterfactual.npz",
                **{k: probes.pop(k) for k in ("witness", "half", "opposite_half")},
                **(
                    {"certificate": probes.pop("certificate")}
                    if "certificate" in probes
                    else {}
                ),
            )
        effect = analyze(y, original, candidate, **probes)
        effect["comparisons"] = {}
        base_ok, now = original.argmax(1) == y, candidate.argmax(1) == y
        for prior in (
            agent.s["benchmark"]["inquiry"]["trials"] if replica is None else ()
        ):
            with np.load(root / prior["id"] / "paired.npz", allow_pickle=False) as d:
                prior_scores = d["candidate"]
                prior_pred = prior_scores.argmax(1)
                old = prior_pred == y
            effect["comparisons"][prior["id"]] = {
                "same_code": (root / prior["id"] / "candidate.py").read_bytes()
                == (folder / "candidate.py").read_bytes(),
                "changed_decisions": int((candidate.argmax(1) != prior_pred).sum()),
                "changed_probabilities": int(
                    (candidate != prior_scores).any(axis=1).sum()
                ),
                "max_probability_difference": float(
                    np.abs(candidate - prior_scores).max()
                ),
                "retained_fixes": int((now & old & ~base_ok).sum()),
                "lost_fixes": int((~now & old & ~base_ok).sum()),
                "new_fixes": int((now & ~old & ~base_ok).sum()),
                "retained_harms": int((~now & ~old & base_ok).sum()),
                "recovered_harms": int((now & ~old & base_ok).sum()),
                "new_harms": int((~now & old & base_ok).sum()),
            }
        stats["effect"] = effect
        np.savez(folder / "operator.npz", **probes)
    return stats


def exploratory_profile(s):
    """Only the active, host-captured fit layer is shared with exploratory tools."""
    q = (s.get("benchmark") or {}).get("inquiry") or {}
    profile = q.get("profile") or {}
    key = profile.get("layer_id")
    if q.get("executable_math") and type(key) is int and key > 0:
        return f"layer{key}.npz"
    return None


def development_observation(agent):
    """Give the notebook aligned full-fit and fold rows. No such mount for candidates."""
    layer = exploratory_profile(agent.s)
    inquiry = (agent.s.get("benchmark") or {}).get("inquiry", {})
    profile = inquiry.get("profile") or {}
    g = profile.get("error_geometry")
    if not (layer and g and g["representation"] == "fixed"):
        return None
    from .fit_diagnostics import boundary_geometry
    from .transfer_risk import neighborhood as neighbors
    from .transfer_risk import origin

    root = agent.base / "fit_inquiry"
    file = root / "development.npz"
    report = root / (Path(layer).stem + "-development.json")
    if file.is_file() and report.is_file():
        saved = read_json(report)
        if "coordinate_check" in saved and (
            not inquiry.get("full_training") or "full_training" in saved
        ):
            return file, saved
    x, y, groups = _fit(agent)
    folds = np.load(root / "folds.npy", allow_pickle=False)
    seeds = inquiry["development_seeds"]
    if seeds != g["seeds"]:
        raise ValueError("The diagnostic and training panel must use the same seeds.")
    rows = []
    for i, seed in enumerate(seeds):
        source = root / (f"reference-{seed}" if i else "reference") / "paired.npz"
        with np.load(source, allow_pickle=False) as data:
            if not all(
                np.array_equal(data[k], v)
                for k, v in (("truth", y), ("groups", groups), ("folds", folds))
            ):
                raise ValueError("Development predictions lost row alignment.")
            rows.append(data["baseline"])
    with np.load(root / layer, allow_pickle=False) as data:
        vectors = data["vectors"]
    if len(vectors) != len(x):
        raise ValueError("The active layer does not match the training rows.")
    zones = neighbors(vectors, y, groups, folds)
    panel = {
        "observations": [
            {"seed": seed, **origin(y, p, zones)}
            for seed, p in zip(seeds, rows, strict=True)
        ],
        "primary_boundaries": boundary_geometry(y, vectors, rows[0], folds),
        "scope": "Out-of-fold predictions. The profile's original, class errors, boundaries and error_structure describe the full checkpoint. Check which of its failures actually persist across folds.",
    }
    extra = {}
    if inquiry.get("full_training"):
        from . import full_training

        extra["full_probabilities"] = full_training.references(
            agent, seeds, x, y, groups
        )
        panel["full_training"] = profile["full_training"]
        panel["scope"] = (
            "Use full_probabilities for the registered training population and full-fit "
            "readouts. The probabilities, observations and primary_boundaries fields are "
            "matched out-of-fold controls for those same rows, not full-checkpoint results. "
            "Neither set of observations is independent test evidence."
        )
    panel["coordinate_check"] = None
    checkpoint = agent.base / "weights/model.npz"
    if (
        agent.s.get("source_protocol", {}).get("backbone", {}).get("pullback")
        and checkpoint.is_file()
    ):
        from .error_geometry import compare_spaces

        with np.load(checkpoint, allow_pickle=False) as params:
            if "readout.weight" in params:
                panel["coordinate_check"] = compare_spaces(
                    y, vectors, groups, params["readout.weight"], g["pairs"]
                )
    if not file.is_file() or extra:
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / "development.npz"
            np.savez(
                path, probabilities=np.stack(rows), folds=folds, seeds=seeds, **extra
            )
            path.replace(file)
    save_json(report, panel)
    return file, panel
