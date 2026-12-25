"""Stage local materials without a dependency on the HTTP or model layers."""

from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile

MIB = 1024**2


def copy_bounded(source, target, limit):
    """Bound each transfer, including uploads without declared sizes."""
    while chunk := source.read(min(MIB, limit + 1)):
        if len(chunk) > limit:
            raise OverflowError
        target.write(chunk)
        limit -= len(chunk)


def _expanded_size(archive):
    return sum(entry.file_size for entry in archive.infolist())


def stage(folder, item, kind, *, project_state=False):
    """Write a single material in the caller's temporary initialization folder."""
    if item is None:
        return None
    suffix = Path(item.filename or "").suffix.lower()
    formats = {
        "data": {".npz"},
        "model": {".npz", ".safetensors"},
        "code": {".py", ".zip"},
    }
    if project_state:
        formats["model"].update({".pt", ".pth"})
    if suffix not in formats[kind]:
        raise ValueError("文件类型与材料不符。")
    size = 16 if kind == "code" else 128 if project_state else 512
    limit = size * MIB
    if (item.size or 0) > limit:
        raise ValueError(f"该材料超过 {size} MiB。")
    output = folder / (kind + suffix)
    try:
        with output.open("wb") as dest:
            copy_bounded(item.file, dest, limit)
    except OverflowError:
        raise ValueError(f"该材料超过 {size} MiB。") from None
    if suffix in {".npz", ".zip"}:
        with ZipFile(output) as source:
            if _expanded_size(source) > limit:
                raise ValueError(f"材料展开后超过 {size} MiB。")
    return output


def store_npz(uploads, item):
    """Check the direct matrix import and never leave a partial upload behind."""
    with ZipFile(item.file) as archive:
        keys = set(archive.namelist())
        if not keys.intersection({"y.npy", "task.npy"}) or ("X.npy" in keys) == (
            "Z.npy" in keys
        ):
            raise ValueError(
                "Expected exactly one feature matrix and a target or task."
            )
        if _expanded_size(archive) > 512 * MIB:
            raise OverflowError("本地版支持解压后 512 MiB 以内的矩阵。")

    item.file.seek(0)
    key = uuid4().hex
    with TemporaryDirectory(dir=uploads) as folder:
        staged = Path(folder) / f"{key}.npz"
        with staged.open("xb") as output:
            copyfileobj(item.file, output)
        staged.rename(uploads / staged.name)
    return {"id": key, "name": Path(item.filename or "").name}
