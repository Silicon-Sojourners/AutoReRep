"""Read an existing row partition without drawing, dropping or reordering examples."""

import numpy as np


def source_seed(path, requested=None):
    """Use a documented seed from the source or an explicit value from the caller."""
    with np.load(path, allow_pickle=False) as data:
        if "seed" in data:
            seed = data["seed"]
            if seed.ndim or seed.dtype.kind not in "iu":
                raise ValueError("NPZ 的 seed 必须是单个整数。")
            if requested is not None and requested != int(seed):
                raise ValueError("指定种子与原始 NPZ 记录不一致。")
            requested = int(seed)
    if type(requested) is not int or not 0 <= requested <= 2**32 - 4:
        raise ValueError("请在 NPZ 中记录原始实验种子 seed，或在启动时明确指定。")
    return requested


_ALIASES = {
    "train": "fit",
    "fit": "fit",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "pilot": "pilot",
    "diagnosis": "diagnosis",
    "diagnostic": "diagnosis",
    "diag": "diagnosis",
    "test": "target",
    "target": "target",
}


def declared_indices(path, n, required, optional=()):
    """Return None only when the file carries no partition declaration at all."""
    with np.load(path, allow_pickle=False) as data:
        roles = [k for k in ("role", "roles", "split", "splits") if k in data]
        keys = {
            key: role
            for key in data.files
            for role in _ALIASES
            if key
            in (role, role + "_idx", role + "_indices", role + "_mask", "idx_" + role)
        }
        if not (roles or keys):
            return None
        if len(roles) > 1 or roles and keys:
            raise ValueError("请只提供一套明确的数据划分，不能混合行角色与分区索引。")
        ids = {}
        if roles:
            raw = data[roles[0]]
            if raw.shape != (n,) or raw.dtype.kind not in "US":
                raise ValueError(
                    "role / split 应为逐行对应的字符串数组，无法推断数字编码的含义。"
                )
            names = np.char.lower(np.char.strip(raw.astype(str)))
            if set(np.unique(names)) - _ALIASES.keys():
                raise ValueError(
                    "数据中存在无法识别的分区名称，请明确标明每一行的用途。"
                )
            for role in {_ALIASES[name] for name in np.unique(names)}:
                ids[role] = np.flatnonzero(
                    np.isin(names, [k for k, v in _ALIASES.items() if v == role])
                )
        for key, name in keys.items():
            role = _ALIASES[name]
            raw = data[key]
            if role in ids:
                raise ValueError("同一数据分区有多套索引。")
            if raw.dtype.kind == "b" and raw.shape == (n,):
                ids[role] = np.flatnonzero(raw)
            elif raw.ndim == 1 and raw.dtype.kind in "iu" and not key.endswith("_mask"):
                if np.any(raw >= n) or np.any(raw < 0):
                    raise ValueError("分区索引超出输入数据范围。")
                ids[role] = raw.astype(np.intp)
            else:
                raise ValueError("分区应使用一维整数索引或与样本等长的布尔掩码。")
        if set(required) - ids.keys() or ids.keys() - set(required) - set(optional):
            raise ValueError(
                "当前流程需要独立分区 "
                + "、".join(required)
                + "。请改用保留原分区的工程工作台。不会拆分训练、验证或测试集来补齐面板。"
            )
        ordered = {k: ids[k] for k in (*required, *optional) if k in ids}
        all_ids = np.concatenate(list(ordered.values()))
        if any(not len(part) for part in ordered.values()) or not np.array_equal(
            np.sort(all_ids), np.arange(n)
        ):
            raise ValueError("各分区不能为空，每条记录必须且只能分配一次。")
        if "groups" in data:
            groups = data["groups"]
            if groups.shape != (n,) or len(np.unique(groups)) != n:
                raise ValueError(
                    "多行对应同一独立对象时，请改用支持分组评价的工程工作台。"
                )
        return ordered
