"""The existing material dialogue opens one local, goal-led research workspace."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from ..local import read_json, save_json, timestamp
from . import measure, repoaudit, repoexec, repojudge, source_coverage, source_protocol
from .project_export import report
from .project_inputs import copy_upload, existing_dataset
from .repo_views import public_text, visible
from .repoagent import Start, create_study

__all__ = ["inspect", "start", "report", "dataset_file"]


def dataset_file(folder, dataset, seed, upload, *, provenance=None):
    file = folder / "data.npz"
    if dataset == "npz":
        if not upload:
            raise ValueError("Select a numeric NPZ file.")
        copy_upload(upload, file)
        inferred = repojudge.normalize_archive(file, metadata=provenance)
        with np.load(file, allow_pickle=False) as arrays:
            split = "role" in arrays.files or "groups" in arrays.files
            if not split and any(
                name.lower().startswith(
                    ("split", "train", "val_", "test", "x_train", "x_test", "x_val")
                )
                for name in arrays.files
            ):
                raise ValueError(
                    "Preserve the original split using role and groups with X and y."
                )
        if split:
            a = repojudge.validate(file, "mse")
            if provenance is not None:
                provenance.update(generated=False, groups_inferred=inferred)
            y = a["y"][a["role"] == "fit"]
            if (
                y.ndim == 1
                and y.dtype.kind in "iu"
                and np.array_equal(np.unique(y), np.arange(len(np.unique(y))))
            ):
                return "classification", "accuracy"
            if y.ndim in (3, 4) and np.isin(y, [0, 1]).all():
                return "segmentation", "miou"
            return "regression", "mse"
        raise ValueError(
            "Missing source partitions. Provide X_train/y_train and X_test/y_test or X/y/role. No split will be generated."
        )
    # A built-in example has its own explicit demonstration setup.
    card, parts = measure.prepare(dataset, seed, None)
    arrays = {k: np.concatenate([v[k] for v in parts.values()]) for k in ("X", "y")}
    np.savez(
        file,
        **arrays,
        role=np.repeat(list(parts), [len(v["X"]) for v in parts.values()]),
        groups=np.concatenate([v["index"] for v in parts.values()]),
    )
    return card["task"], "accuracy" if card["task"] == "classification" else "mse"


def inspect(
    folder, dataset, seed, data, model, code, paper=None, manifest=None, population=None
):
    provenance = {"generated": True, "seed": seed}
    task, metric = dataset_file(folder, dataset, seed, data, provenance=provenance)
    a = repojudge.validate(folder / "data.npz", metric)
    if manifest and provenance["generated"]:
        raise ValueError(
            "Supply the original role and groups arrays with a sample manifest."
        )
    source_protocol.manifest(folder, manifest, a)
    x, y = a["X"], a["y"]
    splits = {r: int((a["role"] == r).sum()) for r in repojudge.ROLES}
    groups = {r: len(np.unique(a["groups"][a["role"] == r])) for r in repojudge.ROLES}
    source = folder / "source"
    name = Path(data.filename).name if data and dataset == "npz" else dataset
    desc = (
        f"X {list(x.shape)} · y {list(y.shape)} · {task}. Rows / independent groups: "
        + ", ".join(f"{r} {n}/{groups[r]}" for r, n in splits.items())
    )
    materials = [{"kind": "data", "name": name, "summary": desc}]
    if code and Path(code.filename).suffix.lower() == ".zip":
        copy_upload(code, folder / "source.zip")
        repoexec.prepare(folder / "source.zip", source)
        (folder / "source.zip").unlink()
        materials.append(
            {
                "kind": "code",
                "name": Path(code.filename).name,
                "summary": f"{len(repoexec.tree(source))} source files. Entry point and dependencies require a sandbox trace.",
            }
        )
    else:
        source.mkdir()
        if code:
            name = Path(code.filename).name
            if Path(name).suffix.lower() not in {
                ".py",
                ".txt",
                ".json",
                ".yaml",
                ".yml",
                ".md",
            }:
                raise ValueError(
                    "Select code, configuration, documentation or a project ZIP."
                )
            repoexec.write(source, name, code.file.read(2**21 + 1).decode("utf-8-sig"))
            materials.append(
                {"kind": "code", "name": name, "summary": f"Unexecuted input: {name}"}
            )
    if source_protocol.isolate_samples(folder):
        for material in materials:
            if material["kind"] == "code":
                material["summary"] = (
                    f"{len(repoexec.tree(source))} source files after isolating possible sample tables."
                )
    if model:
        ext = Path(model.filename).suffix.lower()
        if ext not in {".npz", ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".bin"}:
            raise ValueError("Unsupported model format.")
        # A project can opt into an independently runnable reference by shipping
        # its own pretrained.py. Other projects keep the usual editable upload.
        reference = (source / "pretrained.py").is_file() and ext in {
            ".pth",
            ".pt",
            ".ckpt",
            ".safetensors",
            ".bin",
        }
        name = "uploaded_checkpoint" + ext
        if reference:
            name = Path(model.filename).name
            repoexec.relative_parts(name)
            (folder / "weights").mkdir()
            copy_upload(model, folder / "weights" / name)
        elif (source / name).exists():
            raise ValueError("The workspace already contains " + name)
        else:
            copy_upload(model, source / name)
        materials.append(
            {
                "kind": "model",
                "name": Path(model.filename).name,
                "summary": (
                    f"/weights/{name} · read-only. The sandbox will run pretrained.load_model(device=...) and pretrained.predict(model, X) on fit."
                    if reference
                    else f"{name} · weights not loaded on the host."
                ),
            }
        )
    source_coverage.attach(folder, population)
    source_protocol.attach(folder, paper)
    protocol = source_protocol.discover(
        folder, source_protocol.inputs(folder, a, metric, **provenance)
    )
    if dataset == "npz":
        protocol["inputs"]["metric_hint"] = metric
        protocol["inputs"]["metric"] = None
    if paper:
        materials.append(
            {
                "kind": "paper",
                "name": Path(paper.filename).name,
                "summary": "Source paper supplied for protocol review.",
            }
        )
    fit = a["role"] == "fit"
    facts = {
        "task": task,
        "dataset": dataset,
        "samples": len(y),
        "splits": splits,
        "groups": groups,
        "features": int(np.prod(x.shape[1:])),
        "classes": len(np.unique(y[fit])) if task == "classification" else 0,
        "input_shape": list(x.shape[1:]),
        "output_shape": list(y.shape[1:]),
        "source_files": repoexec.tree(source)[:60],
        "shape": [],
        "code_shape": [],
        "structure": [m["summary"] for m in materials[1:]],
        "metrics": [metric],
        "split_source": "generated" if provenance["generated"] else "supplied",
    }
    return public_text(
        {
            "id": folder.name,
            "autonomous_lab": True,
            "source_protocol": protocol,
            "dataset": dataset,
            "seed": provenance["seed"],
            "task": task,
            "metric": metric,
            "materials": materials,
            "facts": facts,
            "summary": "\n\n".join(m["summary"] for m in materials),
            "directions": [],
            "messages": [],
            "model_compatible": False,
            "run_id": None,
            "usage": {"requests": 0, "tokens": 0},
            "updated_at": timestamp(),
        }
    )


def start(ws, jobs, draft, item, chosen):
    protocol = draft.get("source_protocol")
    if (
        protocol
        and protocol["inputs"]["split_origin"] == "generated"
        and draft["dataset"] == "npz"
        and any(m["kind"] == "code" for m in draft["materials"])
        and not item.exploration_only
    ):
        raise ValueError(
            "No original split supplied. Choose exploration only or supply the original role and groups."
        )
    if not ws.key:
        raise ValueError("Configure the selected model first.")
    if item.resources.location != "local":
        raise ValueError("The autonomous workspace runs in local Docker.")
    if draft["task"] == "geometry" and chosen["kind"] != "analyze":
        raise ValueError("Unlabeled observations only support analysis.")
    base = ws.home / "intake" / draft["id"]
    slug = "study-" + draft["id"]
    dest = ws.home / "projects" / slug
    dest.parent.mkdir(exist_ok=True)
    imported = draft["dataset"] == "npz"
    real = imported and chosen["kind"] != "analyze"
    settings = (protocol or {}).get("constraints", {})
    if real:
        if not protocol or protocol["status"] != "confirmed":
            raise ValueError(
                "Check the original protocol before launching the project."
            )
        if (
            "seed" in settings
            and draft.get("seed") is not None
            and draft["seed"] != settings["seed"]
        ):
            raise ValueError("The requested seed conflicts with the original protocol.")
        if settings.get("seed", draft.get("seed")) is None:
            raise ValueError("Record the original seed. No experiment seed is preset.")
        if not settings.get("metric"):
            raise ValueError("Confirm the original evaluation metric.")
        if item.metric and settings.get("metric") and item.metric != settings["metric"]:
            raise ValueError("The selected metric differs from the original metric.")
        if (
            protocol["inputs"].get("reference_interface")
            and source_protocol.original_partitions(protocol)
            and not settings.get("test_batch_size")
        ):
            raise ValueError("Confirm the original inference batch size.")
    metric = item.metric or draft["metric"]
    if protocol and protocol["status"] == "confirmed" and chosen["kind"] != "analyze":
        registered_metric = protocol.get("constraints", {}).get("metric")
        if registered_metric and item.metric is None:
            if registered_metric not in repoaudit.GUARDS:
                raise ValueError(
                    "The registered metric is unsupported. Select an explicit exploratory metric."
                )
            metric = registered_metric
    arrays = repojudge.validate(base / "data.npz", metric)
    if real:
        source_coverage.check(base, protocol, arrays, launch=True)
    origin_metric = (
        protocol.get("constraints", {}).get("metric")
        or protocol.get("inputs", {}).get("metric")
        if protocol
        else None
    )
    goal = "\n".join(chosen[k] for k in ("objective", "success", "scope"))
    req = Start(
        goal=goal,
        minutes=item.max_minutes or 60,
        rounds=item.rounds,
        cpus=item.resources.cpus,
        gpu=item.resources.gpu,
        memory_mb=item.resources.memory_mb,
    )
    meta = {
        "title": item.title.strip() or chosen["title"],
        "metric": metric,
        "goal": goal,
        "dataset": draft["materials"][0]["name"],
        "data_note": draft["summary"],
    }
    with jobs.lock:
        if not dest.exists():
            owner = existing_dataset(ws, arrays)
            if owner:
                meta["dataset_owner"] = owner
            with TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp) / "study"
                repoexec.prepare(base / "source", stage / "source")
                if (base / "weights").is_dir():
                    repoexec.prepare(base / "weights", stage / "weights")
                    meta["reference_predictor"] = True
                copyfile(base / "data.npz", stage / "data.npz")
                if (base / "manifest.json").is_file():
                    copyfile(base / "manifest.json", stage / "manifest.json")
                if (base / source_coverage.POPULATION).exists():
                    copyfile(
                        base / source_coverage.POPULATION,
                        stage / source_coverage.POPULATION,
                    )
                for paper in base.glob("paper.*"):
                    if (
                        paper.suffix in source_protocol.PAPER_SUFFIXES
                        and not repoexec._is_link(paper)
                    ):
                        copyfile(paper, stage / paper.name)
                if draft.get("source_protocol"):
                    save_json(stage / "source_protocol.json", draft["source_protocol"])
                save_json(stage / "meta.json", public_text(meta))
                repoexec.rename(stage, dest)
        elif draft.get("source_protocol"):
            # A failed prior launch may already have staged the project.
            save_json(dest / "source_protocol.json", draft["source_protocol"])
            save_json(
                dest / "meta.json",
                {**read_json(dest / "meta.json"), **public_text(meta)},
            )
        s = create_study(
            ws,
            slug,
            req,
            workbench={
                "intent": chosen["kind"],
                "locale": item.locale,
                "brief": chosen,
                "resources": item.resources.model_dump(),
                "intake_id": draft["id"],
                "intake_usage": draft["usage"],
                "data_seed": settings.get("seed", draft["seed"]),
                "example": not imported,
                "exploration_only": bool(
                    item.exploration_only
                    or (item.metric and origin_metric and item.metric != origin_metric)
                ),
            },
        )
        jobs.submit(s)
    draft.update(run_id=s["id"], updated_at=timestamp())
    return visible(s)
