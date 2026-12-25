"""Verify supplied rows against the source population, independently of a task title."""

from pathlib import Path

import re

import numpy as np

from ..local import read_json, save_json

POPULATION = "source_population.json"
ALIASES = {
    "train": "fit",
    "test": "target",
    "validation": "diagnosis",
    "val": "diagnosis",
}
ROLES = {"fit", "pilot", "diagnosis", "target"}


def attach(folder: Path, upload=None):
    """Keep the source list private. It is never an input to model prompts."""
    target = folder / POPULATION
    embedded = [p / POPULATION for p in (folder / "source", folder / "withheld")]
    copies = [p for p in embedded if p.is_file()]
    if len(copies) + int(upload is not None) > 1:
        raise ValueError("Supply exactly one source population list.")
    if copies:
        copies[0].rename(target)
    elif upload:
        import json

        try:
            raw = upload.file.read(64 * 1024**2 + 1)
            if len(raw) > 64 * 1024**2:
                raise ValueError("Population too large")
            save_json(target, json.loads(raw.decode("utf-8-sig")))
        except (ValueError, RecursionError):
            raise ValueError(
                "Expected a source population JSON array up to 64 MiB."
            ) from None


def _index(rows):
    result = {}
    if not isinstance(rows, list) or not rows:
        raise ValueError("Supply the original population as a nonempty array.")
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("path"), str):
            raise ValueError("A source row needs path, role and label.")
        name = row["path"].strip().replace("\\", "/")
        role = row.get("role")
        if (
            not isinstance(role, str)
            or not name
            or name in result
            or type(row.get("label")) is not int
        ):
            raise ValueError(
                "Source rows require unique sample paths and integer labels."
            )
        role = ALIASES.get(role, role)
        if role not in ROLES:
            raise ValueError("Unknown source partition.")
        result[name] = (role, row["label"])
    return result


def verify(folder: Path, data, *, shots=None, kind="source", pending=False):
    manifest = folder / "manifest.json"
    population = folder / POPULATION
    n = int((data["role"] == "fit").sum()) if data is not None else 0
    coverage = dict(
        status="unverified",
        kind=kind,
        train_rows=n,
        source_rows=None,
        note="All supplied fit rows retained. Original population size not independently established.",
    )
    if data is None:
        if population.exists():
            raise ValueError("A source population requires data and a sample manifest.")
        return coverage
    actual = None
    if manifest.is_file():
        from .benchmark import validate_manifest

        rows = read_json(manifest)
        actual = _index(rows)
        validate_manifest(rows, data)
    if shots is not None:
        fit = data["y"][data["role"] == "fit"]
        if (
            fit.ndim != 1
            or fit.dtype.kind not in "iu"
            or not len(fit)
            or fit.min() < 0
            or int(data["y"].max()) >= len(fit)
        ):
            raise ValueError("Few-shot evidence needs contiguous integer class labels.")
        if not np.all(np.bincount(fit, minlength=int(data["y"].max()) + 1) == shots):
            raise ValueError("Training rows do not match the paper's per-class budget.")
    if not population.is_file():
        return coverage
    if actual is None:
        raise ValueError(
            "Provide a manifest of the imported samples as well as the source population."
        )
    original = _index(read_json(population))
    if any(original.get(k) != v for k, v in actual.items()):
        raise ValueError(
            "Supplied identities, roles or labels differ from the source population."
        )
    missing = [v for k, v in original.items() if k not in actual]
    if any(role != "fit" for role, _ in missing):
        raise ValueError("Source validation/test or pilot rows were omitted.")
    coverage["source_rows"] = n + len(missing)
    if missing and not shots:
        if pending:
            coverage["note"] = (
                "Missing source training rows. Restore the full split or provide an explicit paper protocol."
            )
            return coverage
        raise ValueError(
            "Restore every source training row. A subset requires explicit paper evidence."
        )
    if shots:
        classes = {label for role, label in original.values() if role == "fit"}
        if classes != {label for role, label in actual.values() if role == "fit"}:
            raise ValueError("The few-shot split omitted a class.")
    return dict(
        coverage,
        status="paper_few_shot" if shots else "full",
        note="Per-class budget from paper. Sample membership checked against the supplied population."
        if shots
        else "Exact coverage of the supplied source population. Training configuration is assessed separately.",
    )


def requires_shots(quote):
    """Use a positive experiment declaration, never a passing comparison or an alternative."""
    if re.search(
        r"\b(no|not|never|without|except|unlike|ablation|comparisons?|compared?|auxiliary|supplementary|optional|alternatively|example|preliminary|also|instead|or|instead|previous|baseline|e\.g)\b|并非|对比|无需|不采用|可选",
        quote,
        re.I,
    ):
        return False
    if re.search(r"\d\s*(?:/|,|and|to|-)\s*\d", quote, re.I):
        return False
    return bool(
        re.search(
            r"\b(we (?:use|train|adopt|follow|evaluate)|our (?:training|experiments?|protocol|setting)|requires?|benchmark|training protocol)\b|本文采用|我们使用|训练设置",
            quote,
            re.I,
        )
    )


def paper_budget(protocol):
    """Do not infer few-shot permission from a checkpoint name or a code default."""
    shots = protocol.get("constraints", {}).get("shots")
    if not shots:
        return None
    from .source_protocol import _scalars

    field = next((f for f in protocol.get("fields", []) if f["key"] == "samples"), {})
    evidence = field.get("evidence", [])
    for entry in evidence:
        if (
            entry.get("kind") == "paper"
            and requires_shots(entry["quote"])
            and ("shots", shots) in _scalars(entry["quote"])
        ):
            return shots
    raise ValueError(
        "A reduced per-class budget requires explicit evidence from the source paper."
    )


def check(folder, protocol, data, *, launch=False):
    """Recompute independently on launch. An absent population is never labeled full."""
    if not protocol:
        return
    existing = protocol.get("coverage", {})
    kind = existing.get("kind", "source")
    constraints = protocol.get("constraints", {})
    if (seed := protocol.get("inputs", {}).get("seed")) is not None and constraints.get(
        "seed", seed
    ) != seed:
        raise ValueError("The seed conflicts with the supplied project.")
    if launch and protocol.get("status") != "confirmed":
        raise ValueError(
            "Review the original source protocol before starting an experiment."
        )
    if launch and protocol["inputs"].get("split_origin") != "provided":
        raise ValueError(
            "Only the original source partitions may be used for an imported experiment."
        )
    if launch and data is not None:
        for name, count in protocol["inputs"].get("rows", {}).items():
            if int(np.sum(data["role"] == name)) != count:
                raise ValueError("Source partition sizes changed.")
    coverage = verify(folder, data, shots=paper_budget(protocol), kind=kind)
    if (
        existing.get("source_rows") is not None
        and existing["source_rows"] != coverage["source_rows"]
    ):
        raise ValueError("The original population was removed or changed.")
    if (
        launch
        and existing.get("status") in ("full", "paper_few_shot")
        and coverage != existing
    ):
        raise ValueError("The source coverage changed.")
    if (
        launch
        and (metric := constraints.get("metric"))
        and metric != protocol["inputs"].get("metric")
        and protocol["inputs"].get("metric_explicit")
    ):
        raise ValueError("The metric conflicts with the supplied project.")
    protocol["coverage"] = coverage
    return coverage
