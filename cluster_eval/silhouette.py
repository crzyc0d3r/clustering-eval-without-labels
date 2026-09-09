"""Silhouette coefficient implemented from scratch in NumPy.

For every point ``x`` in cluster ``C``:

* ``a(x)`` = mean distance from ``x`` to every *other* point of ``C``,
* ``b(x)`` = the smallest, over all other clusters ``C'``, of the mean
  distance from ``x`` to the points of ``C'`` (the "nearest other cluster"),
* ``s(x) = (b - a) / max(a, b)``.

``s(x)`` lies in ``[-1, 1]``: close to 1 when the point sits deep inside a
compact cluster far from the others, around 0 when it sits on the border
between two clusters, negative when it is probably assigned to the wrong
cluster.  The silhouette *score* of a clustering is the mean of ``s`` over
all points.

Conventions match :func:`sklearn.metrics.silhouette_samples`:

* points in singleton clusters get ``s = 0`` (``a`` is undefined there),
* ``0 / 0`` (all distances zero) is mapped to ``0``,
* the number of clusters must satisfy ``2 <= k <= N - 1``.

Cost is ``O(N^2 * d)`` time because every pairwise distance is needed; the
distance matrix is processed in row blocks so memory stays ``O(N * block)``.
"""

from __future__ import annotations

import numpy as np

from .distances import _as_2d_float, iter_row_blocks


def _check_labels(labels, n_samples: int) -> tuple[np.ndarray, int]:
    labels = np.asarray(labels)
    if labels.shape != (n_samples,):
        raise ValueError(f"labels must have shape ({n_samples},), got {labels.shape}")
    _, encoded = np.unique(labels, return_inverse=True)
    encoded = encoded.reshape(-1)
    n_clusters = int(encoded.max()) + 1 if n_samples else 0
    if not 2 <= n_clusters <= n_samples - 1:
        raise ValueError(
            "silhouette needs 2 <= n_clusters <= n_samples - 1, "
            f"got n_clusters={n_clusters} for n_samples={n_samples}"
        )
    return encoded, n_clusters


def silhouette_samples(X, labels, block_size: int = 1024) -> np.ndarray:
    """Per-point silhouette values ``s(x)`` for a labelled dataset.

    Parameters
    ----------
    X : array-like, shape (N, d)
        Points.
    labels : array-like, shape (N,)
        Cluster label of every point (any hashable values, e.g. ints).
    block_size : int
        Number of rows of the pairwise distance matrix held in memory at once.

    Returns
    -------
    np.ndarray, shape (N,)
        Silhouette value of each point in ``[-1, 1]``.
    """
    X = _as_2d_float(X)
    n = X.shape[0]
    encoded, k = _check_labels(labels, n)

    # One-hot cluster membership, (N, k): D @ onehot gives the summed distance
    # from each point to every cluster in one matrix product per block.
    onehot = np.zeros((n, k), dtype=np.float64)
    onehot[np.arange(n), encoded] = 1.0
    cluster_sizes = onehot.sum(axis=0)

    dist_sums = np.empty((n, k), dtype=np.float64)
    for start, stop, block in iter_row_blocks(X, block_size=block_size):
        dist_sums[start:stop] = block @ onehot

    rows = np.arange(n)
    own_size = cluster_sizes[encoded]

    # a(x): mean over the (size - 1) *other* members of the own cluster.
    with np.errstate(divide="ignore", invalid="ignore"):
        a = dist_sums[rows, encoded] / (own_size - 1.0)

    # b(x): smallest mean distance to another cluster.
    means = dist_sums / cluster_sizes[None, :]
    means[rows, encoded] = np.inf
    b = means.min(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        s = (b - a) / np.maximum(a, b)

    # Singleton clusters (a is 0/0) and degenerate 0/0 cases map to 0, exactly
    # like scikit-learn's nan_to_num on the same quantity.
    s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    s[own_size == 1] = 0.0
    return s


def silhouette_score(X, labels, block_size: int = 1024) -> float:
    """Mean silhouette value over all points (higher is better, max 1)."""
    return float(np.mean(silhouette_samples(X, labels, block_size=block_size)))
