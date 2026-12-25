"""Shared input handling for dialogue-based intake and project imports."""

import itertools

import numpy as np

from ..local import read_json
from ..uploads import copy_bounded
from . import repoexec, repojudge, source_protocol


def copy_upload(upload, dest):
    try:
        with dest.open("wb") as output:
            copy_bounded(upload.file, output, repoexec.MAX_BYTES)
    except OverflowError:
        raise ValueError("单文件不能超过 2 GiB。") from None


def same_rows(a, b):
    """Check for an exact reimport, including a simple row permutation, by direct comparison."""
    if a.shape != b.shape:
        return False
    if np.array_equal(a, b):
        return True
    x, y = a.reshape(len(a), -1), b.reshape(len(b), -1)
    # Avoid sorting a copy of high-dimensional image tensors. Equal rows must
    # fall in the same bucket; compare the whole row even when the prefixes tie.
    order = np.linspace(0, x.shape[1] - 1, num=min(8, x.shape[1]), dtype=int)
    i, j = np.lexsort(x[:, order].T), np.lexsort(y[:, order].T)
    selected = x[i[:, None], order]
    if not np.array_equal(selected, y[j[:, None], order]):
        return False
    cuts = np.r_[0, np.where((selected[1:] != selected[:-1]).any(1))[0] + 1, len(i)]
    dtype = np.result_type(x, y)

    def row_key(row):
        canonical = row.astype(dtype, copy=True)
        canonical[canonical == 0] = 0
        return canonical.tobytes()

    for left, right in itertools.pairwise(cuts):
        if right - left > 1:
            for arr, ids in ((x, i), (y, j)):
                # Only tied samples need a full lexicographic comparison.
                ids[left:right] = sorted(ids[left:right], key=lambda n: row_key(arr[n]))
    for k in range(0, len(x), 128):
        if not np.array_equal(x[i[k : k + 128]], y[j[k : k + 128]]):
            return False
    return True


def existing_dataset(ws, data):
    for p in sorted((ws.home / "projects").glob("*/data.npz")):
        if not (p.parent / "meta.json").is_file() or read_json(
            p.parent / "meta.json"
        ).get("retired"):
            continue
        with np.load(p, allow_pickle=False) as arr:
            previous = arr["X"]
            if same_rows(data["X"], previous):
                # Compare prior role names without allocating a second copy of all input tensors.
                roles = np.array(
                    [
                        source_protocol.ROLE_ALIASES.get(k, k)
                        for k in arr["role"].astype(str)
                    ]
                )
                for role in repojudge.ROLES:
                    if not same_rows(
                        data["X"][data["role"] == role], previous[roles == role]
                    ):
                        raise ValueError(
                            "同一批样本的分区发生变化，请沿用首次登记的角色，避免把留出样本移入训练。"
                        )
                return read_json(p.parent / "meta.json").get(
                    "dataset_owner", p.parent.name
                )
    return None
