"""Blind repository execution and host-side measurement.

Only the fit labels reach the registered program. Each invocation starts with
the same source tree and an empty prediction slot. The agent keeps its own worktree.
"""

import json
import re
import shutil
from inspect import signature
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np

from ..local import read_json, save_json, timestamp
from . import repoaudit, repoexec, site_test, taskmetrics, taskstudy

ARMS = ("candidate", "control", "baseline", "reference")
SIGNALS = ("candidate_signal", "control_signal")
ROLES = ("fit", "pilot", "diagnosis", "target")
MAX_BYTES = 2 * 1024**3
SEED = 17


def _arrays(path: Path, *, predictions=False, measurements=None, partitions=False):
    """Check both the ZIP directory and the .npy header before allocating a tensor."""
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError(f"缺少 {path.name} 或超过 2 GiB。")
    values = {}
    try:
        with ZipFile(path) as archive:
            entries = archive.infolist()
            if len(entries) > 64 or sum(e.file_size for e in entries) > MAX_BYTES:
                raise ValueError("数组过大或数量超过 64。")
            for entry in entries:
                key = entry.filename.removesuffix(".npy")
                if (
                    entry.filename != key + ".npy"
                    or key in values
                    or not key.isidentifier()
                ):
                    raise ValueError("NPZ 仅接受不重名的数组。")
                if measurements is not None:
                    if key not in measurements:
                        raise ValueError("Unexpected measurement: " + key)
                elif predictions:
                    if key not in (*ARMS, *SIGNALS):
                        raise ValueError("predictions.npz 只应包含四项预测和两项信号。")
                elif partitions and (
                    key == "seed"
                    or re.fullmatch(
                        r"(?:x|y|groups)_(?:train|val|validation|test)", key.lower()
                    )
                ):
                    pass
                elif key not in ("X", "y", "role", "groups") and not key.startswith(
                    "aux_"
                ):
                    raise ValueError(
                        "data.npz 仅接受 X、y、role、groups 和静态 aux_* 数组。"
                    )
                with archive.open(entry) as stream:
                    fmt = np.lib.format
                    version = fmt.read_magic(stream)
                    if version not in ((1, 0), (2, 0)):
                        raise ValueError("需要 NumPy NPY 1.0 或 2.0 数组。")
                    header = (
                        fmt.read_array_header_1_0
                        if version == (1, 0)
                        else fmt.read_array_header_2_0
                    )
                    shape, _, dtype = header(stream)
                    strings = (
                        (
                            key in ("role", "groups")
                            or (partitions and key.lower().startswith("groups_"))
                        )
                        and dtype.kind in "US"
                        and dtype.itemsize <= 512
                    )
                    if not strings and (dtype.kind not in "biuf" or dtype.itemsize > 8):
                        raise ValueError(
                            f"{key} 需为简单实数数组，不接受对象、结构体或 pickle。"
                        )
                    if (
                        not dtype.itemsize
                        or any(i < 1 for i in shape)
                        or prod(shape) * dtype.itemsize
                        != entry.file_size - stream.tell()
                    ):
                        raise ValueError(f"{key} 的数组尺寸与实际字节数不符。")
                with archive.open(entry) as stream:
                    arr = np.load(stream, allow_pickle=False)
                if not strings and not np.isfinite(arr).all():
                    raise ValueError(f"{key} 含非有限数值。")
                values[key] = arr
    except (
        BadZipFile,
        RuntimeError,
        EOFError,
        OSError,
        OverflowError,
        TypeError,
    ) as exc:
        raise ValueError(f"{path.name} 不是可读取的普通数值 NPZ。") from exc
    return values


def normalize_archive(path: Path, *, metadata=None) -> bool:
    """Pack already separated arrays in source order, without selecting or dropping rows.

    Returns True for synthetic row IDs. No patient/scene identity can be inferred from them.
    """
    try:
        with ZipFile(path) as archive:
            keys = {n.removesuffix(".npy") for n in archive.namelist()}
    except BadZipFile as exc:
        raise ValueError("Expected a numeric NPZ file.") from exc
    separated = any(k.lower().startswith("x_train") for k in keys)
    if (
        "seed" not in keys
        and not separated
        and ("role" not in keys or "groups" in keys)
    ):
        return False
    data = _arrays(path, partitions=True)
    if "seed" in data:
        from ..experiments.partitions import source_seed

        if metadata is None:
            raise ValueError("Preserve the source seed in the imported protocol.")
        metadata["seed"] = source_seed(path, metadata.get("seed"))
        data.pop("seed")
    if not separated and "role" not in data:
        raise ValueError("Provide the original source partitions.")
    if separated:
        names = {k.lower(): k for k in data}
        if len(names) != len(data):
            raise ValueError("Duplicate input split keys.")
        parts = [
            "train",
            *(p for p in ("val", "validation") if f"x_{p}" in names),
            "test",
        ]
        grouped = any(k.startswith("groups_") for k in names)
        arrays = ("x", "y", "groups") if grouped else ("x", "y")
        expected = {f"{a}_{p}" for a in arrays for p in parts}
        if len(parts) > 3 or set(names) != expected:
            raise ValueError(
                "Keep X, y and optional groups aligned across the original named partitions."
            )
        batches = {}
        lengths = []
        for key in arrays:
            values = [data[names[f"{key}_{p}"]] for p in parts]
            if any(not v.ndim for v in values):
                raise ValueError("Each source partition needs a row dimension.")
            sizes = [len(v) for v in values]
            if lengths and sizes != lengths:
                raise ValueError("Source split lengths disagree.")
            if key != "groups" and any(v.dtype != values[0].dtype for v in values):
                raise ValueError("Original dtypes differ across splits.")
            lengths = sizes
            batches["X" if key == "x" else key] = np.concatenate(values)
        data = dict(batches, role=np.repeat(parts, lengths))
    if data["role"].ndim != 1:
        raise ValueError("Expected a vector of split names.")
    inferred = "groups" not in data
    if inferred:
        data["groups"] = np.arange(len(data["role"]))
    if not {"X", "y", "role"} <= data.keys():
        raise ValueError("Missing source arrays.")
    # Keep the original upload in the intake directory, never inside /work.
    original = path.with_name("source-partitions.npz")
    if original.exists():
        raise ValueError("A source partition archive already exists.")
    path.rename(original)
    np.savez(path, **data)
    return inferred


def validate(path: Path, metric: str):
    if metric not in repoaudit.GUARDS:
        raise ValueError("工程评分指标须为 accuracy、mae、mse、psnr 或 miou。")
    data = _arrays(Path(path))
    if not {"X", "y", "role", "groups"} <= data.keys():
        raise ValueError("data.npz 必须包含 X、y、role、groups。")
    x, y, role, groups = (data[key] for key in ("X", "y", "role", "groups"))
    if (
        not x.ndim
        or not y.ndim
        or len(x) != len(y)
        or groups.shape != (len(y),)
        or role.shape != groups.shape
    ):
        raise ValueError("X、y、role、groups 首维必须逐样本对齐，角色与组号为一维。")
    if role.dtype.kind not in "SU":
        raise ValueError("role 必须记录原始分区名称。")
    aliases = {
        "train": "fit",
        "val": "diagnosis",
        "validation": "diagnosis",
        "test": "target",
    }
    names = set(role.astype(str))
    translated = {k: aliases.get(k, k) for k in names}
    kinds = set(translated.values())
    if len(kinds) != len(names) or kinds not in (
        set(ROLES),
        {"fit", "diagnosis", "target"},
        {"fit", "target"},
    ):
        raise ValueError(
            "role 需为 train/val/test、train/test 或 fit、pilot、diagnosis、target。"
        )
    data["role"] = role = np.array([translated[k] for k in role.astype(str)])
    if groups.dtype.kind not in "iuUS":
        raise ValueError("groups 必须为整数或字符串。")
    counts = {k: len(np.unique(groups[role == k])) for k in ROLES}
    if sum(counts.values()) != len(np.unique(groups)):
        raise ValueError("同一组不能同时出现在多个分区。")
    if "pilot" in kinds and np.sum(role == "pilot") < 2:
        raise ValueError("先导至少需要两个查询样本来检查换序一致性。")
    if any(
        k.startswith("aux_") and a.ndim and a.shape[0] == len(y)
        for k, a in data.items()
    ):
        raise ValueError("aux_* 只接受所有分区共用的静态信息，逐样本输入须放在 X。")
    if metric == "accuracy" and (
        y.ndim != 1
        or y.dtype.kind not in "iu"
        or y.min() != 0
        or int(y.max()) + 1 != len(np.unique(y))
    ):
        raise ValueError("分类真值应为从 0 起连续编号的一维整数。")
    if metric == "miou" and not (
        (y.ndim == 3 or y.ndim == 4 and y.shape[1] == 1) and np.isin(y, [0, 1]).all()
    ):
        raise ValueError("分割真值应为 [N,H,W] 或 [N,1,H,W] 的二值蒙版。")
    if metric == "psnr" and (
        y.ndim not in (3, 4) or min(y.shape[-2:]) < 11 or y.min() < 0 or y.max() > 1
    ):
        raise ValueError("图像恢复真值应在 [0,1]，最后两个图像维度至少 11。")
    return data


def _write_data(path, data, ids, *, labeled):
    batch = {k: a for k, a in data.items() if k.startswith("aux_")}
    if labeled:
        batch["y"] = data["y"][ids]
    np.savez(path, X=data["X"][ids], **batch)


def setup(source: Path, base: Path, rounds: int, metric: str) -> int:
    explore, private = base / "explore", base / "private"
    explore.mkdir(parents=True, exist_ok=True)
    dataset = source / "data.npz"
    if not dataset.is_file():
        return 0
    if dataset.is_symlink() or dataset.stat().st_size > MAX_BYTES:
        raise ValueError("工程数据必须为 2 GiB 内的普通 NPZ 文件。")
    private.mkdir(parents=True, exist_ok=True)
    frozen = private / "data.npz"
    if not frozen.exists():
        shutil.copyfile(dataset, frozen)
    data = validate(frozen, metric)
    ids = {key: np.flatnonzero(data["role"] == key) for key in ROLES}
    if not len(ids["pilot"]):
        # Author splits stay intact. Never turn a validation example into a labeled pilot.
        _write_data(explore / "fit.npz", data, ids["fit"], labeled=True)
        np.save(
            private / "fit_groups.npy", data["groups"][ids["fit"]], allow_pickle=False
        )
        np.save(private / "T1.npy", ids["target"], allow_pickle=False)
        return 0
    for key in ("fit", "pilot"):
        _write_data(explore / f"{key}.npz", data, ids[key], labeled=True)
    # Rehearsals split by independent unit without reopening scored inputs.
    np.save(private / "fit_groups.npy", data["groups"][ids["fit"]], allow_pickle=False)
    idx = ids["diagnosis"]
    task = {"accuracy": "classification", "mae": "forecasting"}.get(
        metric, "regression"
    )
    panels = taskstudy.split_panels(
        data["y"][idx], data["groups"][idx], task, rounds, SEED
    )
    for i, panel in enumerate(panels, 1):
        np.save(private / f"E{i}.npy", idx[panel], allow_pickle=False)
    np.save(private / "T1.npy", ids["target"], allow_pickle=False)
    return len(panels)


def _predictions(path, n, plan=None):
    keys = {*ARMS, *SIGNALS}
    if plan:
        keys.add(site_test.TRACE)
    raw = _arrays(path, measurements=keys) if plan else _arrays(path, predictions=True)
    if set(raw) != keys:
        raise ValueError(
            "predictions.npz 需要 candidate、control、baseline、reference、candidate_signal、control_signal。"
        )
    for name in SIGNALS:
        if raw[name].shape != (n,):
            raise ValueError(f"{name} 应为逐例一维信号 [N]。")
        raw[name] = raw[name].astype(float)
    return raw


def _execute(snapshot, command, resources, data, idx, telemetry, label, plan=None):
    with TemporaryDirectory(dir=snapshot.parent) as tmp:
        mount = Path(tmp) / "data"
        output = Path(tmp) / "predictions.npz"
        mount.mkdir()
        _write_data(mount / "fit.npz", data, data["role"] == "fit", labeled=True)
        _write_data(mount / "query.npz", data, idx, labeled=False)
        if plan:
            site_test.mount(mount, plan, site_test.E_ARMS)
        result = repoexec.run(
            snapshot,
            command,
            resources,
            readonly={"data": mount},
            prediction_file=output,
        )
        fields = (
            "device",
            "peak_mb",
            "cuda_peaks_mb",
            "executed_files",
            "seconds",
            "returncode",
            "checkpoint_loaded",
            "loaded_parameters",
        )
        telemetry.append(
            {"stage": label, **{k: result[k] for k in fields if k in result}}
        )
        if result["returncode"]:
            message = f"命令退出码 {result['returncode']}。"
            if label in ("pilot", "permutation", "fit rehearsal", "fit permutation"):
                message += result["output"][-2500:]
            raise ValueError(message)
        predictions = _predictions(output, len(idx), plan)
        if plan:
            predictions[site_test.TRACE] = site_test.read_trace(
                predictions, result, plan, data["X"], idx
            )
            if label in ("pilot", "fit rehearsal"):
                request = {
                    "site_test": plan,
                    "command": command,
                    "resources": resources,
                }
                site_test.confirm_bypass(
                    snapshot,
                    request,
                    Path(tmp),
                    predictions,
                    site_test.E_ARMS,
                    telemetry[-1],
                )
        base = repoexec.study_root(snapshot)
        if base and (base / "baseline.json").is_file():
            from .pretrained import compare_baseline

            predictions["baseline"], telemetry[-1]["baseline_max_error"] = (
                compare_baseline(
                    base / "original", mount, resources, predictions["baseline"]
                )
            )
        return predictions


def check_order(key, expected, actual, stage="pilot"):
    """Keep the original acceptance tolerance and locate technical pairing errors."""
    message = f"{key} failed {stage} reorder/delete check"
    if expected.shape != actual.shape:
        raise ValueError(
            f"{message}: expected {expected.shape}, got {actual.shape}. Preserve all query axes."
        )
    mismatch = ~np.isclose(expected, actual, rtol=1e-5, atol=1e-6)
    if not mismatch.any():
        return
    n = len(expected)
    rows = mismatch.reshape(n, -1).any(1).sum()
    gap = np.max(np.abs(expected.astype(float) - actual))
    raise ValueError(
        f"{message}: {rows}/{n} rows differ, max absolute change {gap:.5g} "
        "(rtol=1e-5, atol=1e-6). Reuse the same fitted state, reset training seeds, "
        "disable stochastic inference, fit normalizers on training rows only, "
        "and pair controls by example rather than batch position."
    )


def _pilot(snapshot, proposal, resources, data, metric, telemetry):
    idx = np.flatnonzero(data["role"] == "pilot")
    raw = _execute(
        snapshot,
        proposal["command"],
        resources,
        data,
        idx,
        telemetry,
        "pilot",
        proposal.get("site_test"),
    )
    audit = repoaudit.audit(
        metric, {k: raw[k] for k in ARMS}, data["y"][idx], data["groups"][idx], 1, False
    )
    if audit["verdict"] == "invalid":
        raise ValueError(audit["reason"])
    # Also change the query population to catch normalizers fitted on the query set.
    order = np.arange(len(idx))[::-1]
    if len(idx) >= 4:
        order = order[:-1]
    changed = _execute(
        snapshot,
        proposal["command"],
        resources,
        data,
        idx[order],
        telemetry,
        "permutation",
        proposal.get("site_test"),
    )
    for key, values in raw.items():
        check_order(key, values[order], changed[key], stage="pilot (换序)")


def _conditions(study, resources, data, eid, idx):
    """Bind host scoring and experimental resources before any query is released."""
    metric = study["project"]["metric"]
    target = eid == "T1"
    stage = "target" if target else "diagnosis"
    if not np.all(data["role"][idx] == stage):
        raise ValueError("样本与登记分区不匹配。")
    # repoaudit delegates to taskmetrics.audit with its default bootstrap seed.
    # Statistical resampling has its own seed. It must not overwrite a training seed.
    if signature(taskmetrics.audit).parameters["seed"].default != SEED:
        raise ValueError("当前评分种子与工程登记规则不一致。")
    registered_seed = (
        study.get("source_protocol", {}).get("constraints", {}).get("seed")
    )
    if (
        registered_seed is not None
        and study.get("seed", registered_seed) != registered_seed
    ):
        raise ValueError("Source training seed changed.")
    return {
        **({"source_seed": registered_seed} if registered_seed is not None else {}),
        "study_id": study["id"],
        "stage": stage,
        "metric": metric,
        "guards": repoaudit.guards(metric, data["y"][idx]),
        "resources": resources,
        "family": 1 if target else study["panels"],
        "seed": SEED,
        "ids": idx.tolist(),
    }


def _check_registration(protocol, study, resources, data, eid, idx):
    expected = _conditions(study, resources, data, eid, idx)
    changed = [key for key, value in expected.items() if protocol.get(key) != value]
    if protocol.get("proposal", {}).get("id") != eid:
        changed.append("id")
    if changed:
        raise ValueError(
            f"与原登记不一致（{', '.join(changed)}），不再查询或重新评分。"
        )


def _paired_source(base, study, resources, data, original):
    if not re.fullmatch(r"E[1-9]\d*", original):
        raise ValueError("需要选择一次有效诊断。")
    parent = base / original
    audit = read_json(parent / "audit.json")
    if not (
        audit["reviewed"]
        and audit["eligible"]
        and audit["verdict"] == "supported"
        and not audit.get("verification_blocked")
    ):
        raise ValueError("该诊断未满足独立留出条件。")
    prior = read_json(parent / "protocol.json")
    idx = np.load(base / "private" / f"{original}.npy", allow_pickle=False)
    _check_registration(prior, study, resources, data, original, idx)
    paired = {
        **prior["proposal"],
        "metric": prior["metric"],
        "guards": prior["guards"],
        "family_size": prior["family"],
        "stage": "diagnosis",
    }
    if any(audit.get(key) != value for key, value in paired.items()):
        raise ValueError("入选诊断的原协议与审计记录不一致。")
    return {**prior["proposal"], "from": original, "id": "T1"}


def sealed(study, source):
    """A crash between target registration and saving the session cannot reopen it."""
    return (
        study["project"].get("holdout_used")
        or (source / "holdout.json").exists()
        or any(e.get("stage") == "target" for e in study.get("evaluations", []))
    )


def _register(base, study, proposal, resources, data, idx):
    eid = proposal["id"]
    target = eid == "T1"
    conditions = _conditions(study, resources, data, eid, idx)
    telemetry = []
    if target:
        original = proposal["from"]
        proposal = _paired_source(base, study, resources, data, original)
        tree = base / original / "tree"
    else:
        tree = base / "work"
    if (
        study.get("kernel_version") == 2
        and study.get("lab", {}).get("kind") == "autonomous"
    ):
        from .cycle import live_direction
        from .repoagent import best

        if target:
            selected = best(study)
            if not selected or selected["id"] != original:
                raise ValueError(
                    "Only the eligible selected intervention may open the target."
                )
            if not np.array_equal(idx, np.flatnonzero(data["role"] == "target")):
                raise ValueError("Use the complete original target in source order.")
        else:
            expected = np.flatnonzero(np.isin(data["groups"], data["groups"][idx]))
            if not np.array_equal(np.sort(idx), expected):
                raise ValueError("Use distinct whole groups for intervention testing.")
            for prior in study["evidence"]:
                ids = read_json(base / prior["id"] / "protocol.json")["ids"]
                if np.intersect1d(idx, ids).size:
                    raise ValueError(
                        "An earlier registered experiment already used these groups."
                    )
        direction = next(
            (d for d in study["directions"] if d["id"] == proposal["node"]), None
        )
        plan = proposal.get("site_test")
        if (
            not plan
            or not direction
            or study.get("intent") not in ("intervene", "optimize")
            or not live_direction(study, direction)
            or plan != direction.get("site_test")
            or plan["sign"] != proposal["sign"]
        ):
            raise ValueError(
                "Intervention must use the registered direction, readout and bounds."
            )
        parent = base / direction["parents"][0] / "tree"
        if site_test.source_body(tree, plan) != site_test.source_body(parent, plan):
            raise ValueError(
                "The readout definition changed after functional verification."
            )
    if proposal["sign"] not in ("higher", "lower") or not proposal["command"].strip():
        raise ValueError("请输入命令并登记信号方向 higher 或 lower。")
    with TemporaryDirectory(dir=base) as tmp:
        fresh = Path(tmp) / "trial"
        repoexec.prepare(tree, fresh / "tree")
        (fresh / "tree" / "predictions.npz").unlink(missing_ok=True)
        if not target:
            try:
                _pilot(
                    fresh / "tree",
                    proposal,
                    resources,
                    data,
                    conditions["metric"],
                    telemetry,
                )
            except Exception as exc:
                raise ValueError("先导未通过，可修订后重试。" + str(exc)) from exc
        protocol = {
            **conditions,
            "proposal": proposal,
            "telemetry": telemetry,
            "time": timestamp(),
        }
        save_json(fresh / "protocol.json", protocol)
        repoexec.rename(fresh, base / eid)
    return protocol


def judge(
    source: Path, base: Path, study: dict, proposal: dict, resources: dict
) -> dict:
    metric = study["project"]["metric"]
    eid = proposal["id"]
    target = eid == "T1"
    if not target and (
        not re.fullmatch(r"E[1-9]\d*", eid) or int(eid[1:]) > study["panels"]
    ):
        raise ValueError("该诊断批次未登记。")
    stage = "target" if target else "diagnosis"
    folder, private = base / eid, base / "private"
    if (folder / "audit.json").exists():
        saved = read_json(folder / "audit.json")
        if (
            study.get("kernel_version") == 2
            and target
            and saved.get("from") != proposal.get("from")
        ):
            raise ValueError(
                "The existing target result belongs to another frozen intervention."
            )
        return saved
    replay = (folder / "protocol.json").is_file()
    if study.get("kernel_version") == 2 and not replay and sealed(study, source):
        raise ValueError("Target already opened. Formal testing is closed.")
    data = validate(private / "data.npz", metric)
    idx = np.load(private / f"{eid}.npy", allow_pickle=False)
    requested_source = proposal.get("from")
    if replay:
        protocol = read_json(folder / "protocol.json")
    else:
        protocol = _register(base, study, proposal, resources, data, idx)
    proposal = protocol["proposal"]
    family, guards = (
        protocol.get("family", 1 if target else study["panels"]),
        protocol.get("guards", {}),
    )
    telemetry = protocol["telemetry"]
    truth, groups = data["y"][idx], data["groups"][idx]
    record = {
        **proposal,
        "stage": stage,
        "guards": guards,
        "telemetry": telemetry,
        "mechanism": "unresolved",
        "metric": metric,
    }
    try:
        if replay:
            _check_registration(protocol, study, resources, data, eid, idx)
            if target:
                paired = _paired_source(base, study, resources, data, requested_source)
                marker = read_json(source / "holdout.json")
                if (
                    paired != proposal
                    or marker.get("study_id") != study["id"]
                    or marker.get("source") != requested_source
                ):
                    raise ValueError("留出来源与原登记不一致，不再查询或重新评分。")
            if not (folder / "raw.npz").is_file():
                raise ValueError(
                    "评分已登记但执行中断，未保留完整预测。本批次不再查询。"
                )
            raw = _predictions(folder / "raw.npz", len(idx), proposal.get("site_test"))
            if (folder / "telemetry.json").is_file():
                record["telemetry"] = read_json(folder / "telemetry.json")
        elif target:
            marker = {
                "study_id": study["id"],
                "source": proposal["from"],
                "time": timestamp(),
            }
            try:
                with (source / "holdout.json").open("x", encoding="utf-8") as file:
                    json.dump(marker, file)
            except FileExistsError:
                raise ValueError("该工程配置的独立留出已使用，不重复访问。") from None
        if not replay:
            raw = _execute(
                folder / "tree",
                proposal["command"],
                protocol["resources"],
                data,
                idx,
                telemetry,
                stage,
                proposal.get("site_test"),
            )
            save_json(folder / "telemetry.json", telemetry)
            np.savez_compressed(folder / "raw.npz", **raw)
        if not replay or not (folder / "matrix.npz").exists():
            np.savez_compressed(
                folder / "matrix.npz", truth=truth, groups=groups, index=idx, **raw
            )
        audit = repoaudit.audit(
            metric, {k: raw[k] for k in ARMS}, truth, groups, family, target
        )
        signal = taskstudy.score_prediction(
            proposal["sign"], raw, groups, protocol["seed"], family
        )
        result = {
            **audit,
            **record,
            "guard_checks": audit["guards"],
            "prediction_test": signal,
        }
        if audit["verdict"] != "invalid":
            result["mechanism"] = signal["state"]
        if proposal.get("site_test"):
            result.update(
                site_test.verify_step(
                    raw, truth, groups, proposal, metric, family, target
                )
            )
        json.dumps(result, allow_nan=False)
    except Exception as exc:  # noqa: BLE001 — any failure after registration consumes this panel.
        invalid = taskmetrics.invalid(metric, truth, family, str(exc))
        result = {
            **record,
            **invalid,
            "guards": guards,
            "guard_checks": [],
            "verdict": "invalid",
            "reason": invalid["summary"],
            "reviewed": False,
            "review": "本批次无有效复算。",
        }
    save_json(folder / "audit.json", result)
    return result
