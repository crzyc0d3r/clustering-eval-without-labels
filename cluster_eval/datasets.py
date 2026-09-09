"""Synthetic 2-D datasets used by the demos and tests.

Each generator returns ``(X, y)`` with ``X`` of shape ``(n, 2)`` and integer
ground-truth labels ``y`` (only used to *check* the metrics, never fed to
them).  scikit-learn's ``make_blobs`` / ``make_moons`` / ``make_circles``
are used when available; a pure NumPy fallback produces the same shapes
otherwise (not the identical random draws).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

try:  # pragma: no cover - exercised implicitly depending on the environment
    from sklearn import datasets as _skd

    HAVE_SKLEARN = True
except ImportError:  # pragma: no cover
    _skd = None
    HAVE_SKLEARN = False


# Five well separated centres on a circle of radius 8 - the "true k" for the
# k-sweep demo is unambiguous with this layout.
PENTAGON_CENTERS = 8.0 * np.column_stack(
    [np.cos(np.linspace(0, 2 * np.pi, 5, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, 5, endpoint=False))]
)


def make_blobs(
    n_samples: int = 600,
    centers: Optional[Sequence[Sequence[float]]] = None,
    cluster_std: float = 1.0,
    random_state: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Isotropic Gaussian blobs (default: 5 centres on a pentagon)."""
    centers = PENTAGON_CENTERS if centers is None else np.asarray(centers, dtype=float)
    if HAVE_SKLEARN:
        X, y = _skd.make_blobs(
            n_samples=n_samples, centers=centers, cluster_std=cluster_std, random_state=random_state
        )
        return np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    rng = np.random.default_rng(random_state)
    k = len(centers)
    y = np.arange(n_samples) % k
    rng.shuffle(y)
    X = centers[y] + rng.normal(scale=cluster_std, size=(n_samples, centers.shape[1]))
    return X, y


def make_moons(n_samples: int = 500, noise: float = 0.06, random_state: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Two interleaving half circles - non-convex, globally not linearly separable."""
    if HAVE_SKLEARN:
        X, y = _skd.make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
        return np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    rng = np.random.default_rng(random_state)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    t_out = np.linspace(0, np.pi, n_out)
    t_in = np.linspace(0, np.pi, n_in)
    outer = np.column_stack([np.cos(t_out), np.sin(t_out)])
    inner = np.column_stack([1 - np.cos(t_in), 1 - np.sin(t_in) - 0.5])
    X = np.vstack([outer, inner]) + rng.normal(scale=noise, size=(n_samples, 2))
    y = np.concatenate([np.zeros(n_out, dtype=int), np.ones(n_in, dtype=int)])
    return X, y


def make_circles(
    n_samples: int = 500, factor: float = 0.5, noise: float = 0.05, random_state: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """Two concentric rings (outer radius 1, inner radius ``factor``)."""
    if HAVE_SKLEARN:
        X, y = _skd.make_circles(n_samples=n_samples, factor=factor, noise=noise, random_state=random_state)
        return np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    rng = np.random.default_rng(random_state)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    t_out = np.linspace(0, 2 * np.pi, n_out, endpoint=False)
    t_in = np.linspace(0, 2 * np.pi, n_in, endpoint=False)
    outer = np.column_stack([np.cos(t_out), np.sin(t_out)])
    inner = factor * np.column_stack([np.cos(t_in), np.sin(t_in)])
    X = np.vstack([outer, inner]) + rng.normal(scale=noise, size=(n_samples, 2))
    y = np.concatenate([np.zeros(n_out, dtype=int), np.ones(n_in, dtype=int)])
    return X, y
