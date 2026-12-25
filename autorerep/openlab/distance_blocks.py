"""Exhaustive large-panel neighbor search with bounded temporary storage.

The dot-product pass only prunes candidates. Before ordering, recompute squared
Euclidean distances for the entire ambiguity band using direct differences.
"""

from collections.abc import Iterator

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits


def blocks(
    query: np.ndarray, reference: np.ndarray
) -> Iterator[tuple[int, np.ndarray, float]]:
    """Yield every query against every reference, in original row order."""
    query, reference = np.asarray(query, float), np.asarray(reference, float)
    length = len(reference)
    width = max(1, (12 * 1024**2) // length)
    norms = np.einsum("ij,ij->i", reference, reference)
    with threadpool_limits(limits=6, user_api="blas"):
        for start in range(0, len(query), width):
            rows = query[start : start + width]
            qnorm = np.einsum("ij,ij->i", rows, rows)
            squared = rows @ reference.T
            squared *= -2
            squared += norms
            squared += qnorm[:, None]
            # Include roundoff in both Gram products and direct sums.
            slack = float(
                64
                * np.finfo(float).eps
                * reference.shape[1]
                * (norms.max() + qnorm.max())
            )
            if not np.isfinite(squared).all() or not np.isfinite(slack):
                raise ValueError(
                    "Normalize feature coordinates before computing distances."
                )
            yield start, squared, slack


def distinct_top(query, reference, groups, count=5):
    """The first k *groups* by distance. Stable ties follow source row order."""
    count = min(count, len(np.unique(groups)))
    for start, squared, slack in blocks(query, reference):
        for j, row in enumerate(squared, start):
            size = min(len(row), count + 4)
            while True:
                cutoff = np.partition(row, size - 1)[size - 1]
                ids = np.flatnonzero(row <= cutoff + slack)
                if len(np.unique(groups[ids])) >= count:
                    break
                size = min(len(row), size * 2)
            costs = cdist(query[j : j + 1], reference[ids], metric="sqeuclidean")[0]
            order = np.argsort(costs, kind="stable")
            first = np.unique(groups[ids[order]], return_index=True)[1]
            chosen = order[np.sort(first)[:count]]
            yield j, ids[chosen], costs[chosen]


def by_class(x, reference, y, group, order):
    """Stable nearest reference and same/other class distances outside each group."""
    nearest = np.empty(len(y), int)
    separation = np.full(len(y), np.nan)
    ties = 0
    labels = y[order]
    refs = group[order]
    for start, squared, slack in blocks(x, reference):
        for j, row in enumerate(squared, start):
            row[refs == group[j]] = np.inf
            same = labels == y[j]
            ia = row.min(where=same, initial=np.inf)
            ib = row.min(where=~same, initial=np.inf)
            candidates = np.flatnonzero(
                np.where(same, row <= ia + slack, row <= ib + slack) & np.isfinite(row)
            )
            exact = cdist(x[j : j + 1], reference[candidates])[0]
            best = exact.argmin()
            nearest[j] = order[candidates[best]]
            ties += int(np.count_nonzero(exact == exact[best]) > 1)
            subset = same[candidates]
            if subset.any() and not subset.all():
                a, b = exact[subset].min(), exact[~subset].min()
                if a + b > 0:
                    separation[j] = (b - a) / (a + b)
    return nearest, separation[np.isfinite(separation)], ties
