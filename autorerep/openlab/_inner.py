"""Reproduce the inner split recorded in pre-existing experiment bindings only."""

import numpy as np


def split_indices(y, classification):
    groups = [np.flatnonzero(y == c) for c in np.unique(y)] if classification else [np.arange(len(y))]
    valid = np.concatenate([g[: min(len(g) - 1, max(1, round(len(g) * 0.15)))] for g in groups])
    if not len(valid):
        raise ValueError("拟合区样本不足以建立内部验证集。")
    return np.setdiff1d(np.arange(len(y)), valid), np.sort(valid)
