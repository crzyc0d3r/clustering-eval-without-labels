"""Vectorised Euclidean distance helpers shared by the three metrics.

Only NumPy is used.  Two entry points:

* :func:`pairwise_euclidean` - full ``(n, m)`` distance matrix between two
  point sets (or one set against itself).
* :func:`iter_row_blocks` - the same matrix in row blocks so that callers
  such as :func:`cluster_eval.silhouette.silhouette_samples` can process
  large ``N`` without materialising an ``N x N`` array.

Distances are computed with the expansion ``|x|^2 + |y|^2 - 2 x.y`` for
speed, then clipped at zero before the square root, and the diagonal of a
self-distance matrix is forced to exactly zero.  This is the same strategy
scikit-learn uses, so the two agree to well within ``1e-6``.
"""

from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np


def _as_2d_float(X) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError(f"expected a 2-D array of points, got shape {X.shape}")
    return X


def pairwise_euclidean(X, Y: Optional[np.ndarray] = None) -> np.ndarray:
    """Return the ``(len(X), len(Y))`` matrix of Euclidean distances.

    If ``Y`` is omitted the matrix is ``X`` against itself with an exactly
    zero diagonal.
    """
    X = _as_2d_float(X)
    if Y is None:
        d = _block_distances(X, X, np.einsum("ij,ij->i", X, X), None)
        np.fill_diagonal(d, 0.0)
        return d
    Y = _as_2d_float(Y)
    if X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must have the same number of features")
    return _block_distances(X, Y, np.einsum("ij,ij->i", X, X), np.einsum("ij,ij->i", Y, Y))


def _block_distances(A: np.ndarray, B: np.ndarray, a_sq: np.ndarray, b_sq: Optional[np.ndarray]) -> np.ndarray:
    if b_sq is None:
        b_sq = a_sq
    sq = a_sq[:, None] + b_sq[None, :] - 2.0 * (A @ B.T)
    np.maximum(sq, 0.0, out=sq)
    return np.sqrt(sq, out=sq)


def iter_row_blocks(X, block_size: int = 1024) -> Iterator[Tuple[int, int, np.ndarray]]:
    """Yield ``(start, stop, D[start:stop])`` blocks of the self-distance matrix.

    Memory use is bounded by ``block_size * len(X)`` floats instead of
    ``len(X) ** 2``.  The diagonal entries inside each block are exactly zero.
    """
    X = _as_2d_float(X)
    n = X.shape[0]
    sq_norms = np.einsum("ij,ij->i", X, X)
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        block = _block_distances(X[start:stop], X, sq_norms[start:stop], sq_norms)
        block[np.arange(stop - start), np.arange(start, stop)] = 0.0
        yield start, stop, block
