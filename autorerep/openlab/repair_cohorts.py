"""Descriptive transfer audit. Discover opposing geometry without using query truth."""

import numpy as np
from threadpoolctl import threadpool_limits

from .error_geometry import _contrast


def opposition(support, labels, groups, query, base):
    """Each row's flag depends only on its own data and the common support."""
    base = np.asarray(base)
    n, m = len(support), len(query)
    if n != len(labels) or n != len(groups) or base.ndim != 3 or base.shape[1] != m:
        raise ValueError("Align the support and common query rows.")
    fit = np.arange(n + m) < n
    x = np.concatenate([support, query])
    y = np.concatenate([labels, np.full(m, -1)])
    group = np.concatenate([groups, np.zeros(m, dtype=int)])
    with threadpool_limits(limits=1, user_api="blas"):
        witnesses, _ = _contrast(x, y, group, fit, ~fit, base.shape[2])
    global_, local = witnesses[:, n:]
    # Ties and undefined axes abstain. The complement includes abstentions.
    return (
        (global_ >= 0)
        & (global_ == local)
        & (base.argmax(2) != global_[None, :]).all(0)
    )


def outcomes(flag, y, base, candidate):
    """Explain common corrections, harms and seed disagreements, never reselect."""
    if (
        base.shape != candidate.shape
        or base.ndim != 3
        or base.shape[0] < 2
        or base.shape[1] != len(y)
        or flag.shape != (len(y),)
        or flag.dtype != bool
    ):
        raise ValueError(
            "Require aligned seed predictions and one Boolean flag per row."
        )
    hit = base.argmax(2) == y
    after = candidate.argmax(2) == y
    wrong = ~hit.any(0)
    safe = hit.all(0)
    fixed = wrong & after.all(0)
    damaged = safe & ~after.any(0)
    shift = after.astype(int) - hit.astype(int)

    def count(mask):
        n = int(mask.sum())
        missed = int((mask & wrong).sum())
        correct = int((mask & safe).sum())
        repairs = int((mask & fixed).sum())
        loss = int((mask & damaged).sum())
        return {
            "n": n,
            "common_errors": missed,
            "stable_correct": correct,
            "shared_fixes": repairs,
            "shared_harms": loss,
            "fix_rate": repairs / missed if missed else None,
            "harm_rate": loss / correct if correct else None,
            "delta": float(shift[:, mask].mean()) if n else None,
        }

    return {
        "opposed": count(flag),
        "other": count(~flag),
        "all": count(np.ones(len(y), bool)),
    }
