"""Calinski-Harabasz index (variance-ratio criterion) from scratch in NumPy.

With ``N`` points, ``k`` clusters, cluster centroids ``c_i`` and the global
centre ``c``:

* between-cluster dispersion ``A = sum_i |C_i| * ||c_i - c||^2``
  (how far the cluster centres sit from the overall centre, weighted by
  cluster size),
* within-cluster dispersion ``B = sum_i sum_{x in C_i} ||x - c_i||^2``
  (how tightly the points hug their own centroid),
* ``CH = (A / B) * (N - k) / (k - 1)``.

The ratio ``A / B`` is scaled by degrees of freedom so that adding clusters
does not automatically raise the score.  ``CH >> 1`` means the clusters are
far apart relative to their internal spread.  There is no upper bound, so it
is only meaningful to compare values on the same dataset.

The whole computation is a handful of vectorised passes over ``X``, i.e.
``O(N * d)`` time, in contrast to the quadratic silhouette.

Conventions match :func:`sklearn.metrics.calinski_harabasz_score`: the
function returns ``1.0`` when the within-cluster dispersion is exactly zero
and requires ``2 <= k <= N - 1``.
"""

from __future__ import annotations

import numpy as np

from .distances import _as_2d_float


def calinski_harabasz_score(X, labels) -> float:
    """Calinski-Harabasz index of a labelled dataset (higher is better)."""
    X = _as_2d_float(X)
    n = X.shape[0]
    labels = np.asarray(labels)
    if labels.shape != (n,):
        raise ValueError(f"labels must have shape ({n},), got {labels.shape}")
    _, encoded = np.unique(labels, return_inverse=True)
    encoded = encoded.reshape(-1)
    k = int(encoded.max()) + 1 if n else 0
    if not 2 <= k <= n - 1:
        raise ValueError(
            "calinski_harabasz needs 2 <= n_clusters <= n_samples - 1, "
            f"got n_clusters={k} for n_samples={n}"
        )

    grand_mean = X.mean(axis=0)
    sizes = np.bincount(encoded, minlength=k).astype(np.float64)
    # Centroids via a scatter-add: sums[c] = sum of the points labelled c.
    sums = np.zeros((k, X.shape[1]), dtype=np.float64)
    np.add.at(sums, encoded, X)
    centroids = sums / sizes[:, None]

    between = float(np.sum(sizes * np.sum((centroids - grand_mean) ** 2, axis=1)))
    within = float(np.sum((X - centroids[encoded]) ** 2))

    if within == 0.0:
        return 1.0
    return between / within * (n - k) / (k - 1.0)
