"""DBCV - Density-Based Clustering Validation - implemented from scratch.

Reference: Moulavi, Jaskowiak, Campello, Zimek, Sander,
"Density-Based Clustering Validation", SDM 2014.

Silhouette and Calinski-Harabasz reward compact, globular clusters and
therefore mis-rank density-based clusterings of curved or nested shapes.
DBCV instead compares the *density inside* each cluster with the *density
of the gap* between clusters, using the following ingredients (``dim`` is
the number of features, ``d`` the Euclidean distance):

1. **All-points core distance** of a point ``x`` in cluster ``C`` with
   ``n`` members::

       apts_coredist(x) = ( sum_{y in C, y != x} (1 / d(x, y))^dim / (n - 1) )^(-1 / dim)

   A small value means ``x`` sits in a dense neighbourhood.  Implemented in
   log-space so that large ``dim`` and tiny distances do not overflow; a
   point with an exact duplicate gets core distance ``0`` (infinite density).

2. **Mutual reachability distance**
   ``d_mr(x, y) = max(core(x), core(y), d(x, y))`` - the plain distance
   inflated so that points in sparse regions are "far" from everything.

3. A **minimum spanning tree** of each cluster's complete mutual
   reachability graph (Prim's algorithm, NumPy only).  Nodes of MST degree
   greater than one are *internal nodes*; edges joining two internal nodes
   are *internal edges*.  Ignoring the leaves removes the influence of
   border points and outliers.  Mutual reachability weights tie very often
   (most MST edge weights equal an endpoint's core distance), and the paper
   does not say how to break ties even though the leaf/internal split - and
   so the score - depends on it.  Plain Prim's/Kruskal's therefore give
   results that change with the row order of the data.  This implementation
   compares edges lexicographically on
   ``(d_mr(x, y), core(x) + core(y), d(x, y))``: among equally cheap edges
   prefer the one between dense points, then the geometrically shorter
   one.  The MST is then unique for generic data, sparse border points
   stay leaves as the paper intends, and the score is order-independent.
   Other implementations break ties differently, so absolute DBCV values
   differ between libraries (typically by a few tenths on small 2-D
   datasets) while the ranking of clusterings agrees.

4. **Density sparseness of a cluster** ``DSC(C_i)`` = the largest weight
   among the internal edges of the MST (the "widest gap" one must cross to
   travel through the cluster's core).  Clusters with no internal edges
   (fewer than three points, or a pure star) fall back to all edges, which
   is what the original authors' implementation does.

5. **Density separation** of two clusters ``DSPC(C_i, C_j)`` = the minimum
   mutual reachability distance between an internal node of ``C_i`` and an
   internal node of ``C_j`` (all nodes if a cluster has no internal ones).

6. **Cluster validity**::

       VC(C_i) = (min_{j != i} DSPC(C_i, C_j) - DSC(C_i))
                 / max(min_{j != i} DSPC(C_i, C_j), DSC(C_i))

   ``VC`` is in ``[-1, 1]``: positive when the cluster's sparsest internal
   region is still denser than the gap to its nearest neighbour cluster.

7. **DBCV** ``= sum_i (|C_i| / N) * VC(C_i)`` where ``N`` counts *every*
   point including noise (label ``-1``).  Noise points belong to no cluster,
   so they only dilute the score.

Degenerate inputs are handled without NaN or inf leaking out:

* fewer than two real clusters -> score ``0.0`` (separation is undefined),
* a singleton cluster has no edges, so its validity is defined as ``0.0``
  and its core distance as ``0.0`` when other clusters measure their
  separation from it,
* a ``0 / 0`` validity ratio (all relevant distances zero) is ``0.0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .distances import _as_2d_float, pairwise_euclidean


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def all_points_core_distance(dist_matrix, dim: int) -> np.ndarray:
    """All-points core distance of every point of one cluster.

    Parameters
    ----------
    dist_matrix : array, shape (n, n)
        Pairwise Euclidean distances *within* the cluster (zero diagonal).
    dim : int
        Number of features of the points (the exponent in the formula).

    Returns
    -------
    np.ndarray, shape (n,)
        ``( sum_{y != x} (1 / d(x, y))^dim / (n - 1) )^(-1 / dim)`` for each
        ``x``.  Returns zeros for ``n < 2`` (undefined; see module docstring).
    """
    D = np.asarray(dist_matrix, dtype=np.float64)
    n = D.shape[0]
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    dim = float(dim)
    with np.errstate(divide="ignore"):
        log_inv_pow = -dim * np.log(D)  # +inf where d == 0 (duplicate points)
    np.fill_diagonal(log_inv_pow, -np.inf)  # exclude the point itself
    row_max = log_inv_pow.max(axis=1)
    finite = np.isfinite(row_max)
    log_sum = np.full(n, np.inf, dtype=np.float64)
    if finite.any():
        shifted = np.exp(log_inv_pow[finite] - row_max[finite][:, None])
        log_sum[finite] = row_max[finite] + np.log(shifted.sum(axis=1))
    with np.errstate(invalid="ignore"):
        log_core = (np.log(n - 1.0) - log_sum) / dim
    return np.exp(log_core)  # exp(-inf) == 0 for points with a duplicate


def mutual_reachability(dist_matrix, core_row, core_col=None) -> np.ndarray:
    """``max(core(x), core(y), d(x, y))`` for every pair.

    ``core_row`` holds the core distances of the row points and ``core_col``
    those of the column points (defaults to ``core_row`` for a symmetric
    within-cluster matrix, in which case the diagonal is reset to zero).
    """
    D = np.asarray(dist_matrix, dtype=np.float64)
    core_row = np.asarray(core_row, dtype=np.float64)
    symmetric = core_col is None
    core_col = core_row if symmetric else np.asarray(core_col, dtype=np.float64)
    mr = np.maximum(np.maximum(D, core_row[:, None]), core_col[None, :])
    if symmetric and D.shape[0] == D.shape[1]:
        np.fill_diagonal(mr, 0.0)
    return mr


def minimum_spanning_tree(weights, tie_breakers=()) -> np.ndarray:
    """Prim's algorithm on a dense symmetric weight matrix.

    Returns an array of shape ``(n - 1, 3)`` whose rows are ``(u, v, w)``.
    Unlike :func:`scipy.sparse.csgraph.minimum_spanning_tree`, zero-weight
    edges are genuine edges here, which matters for duplicate points whose
    mutual reachability distance is exactly zero.  ``O(n^2)`` with a
    vectorised inner step.

    ``tie_breakers`` is an optional sequence of further ``(n, n)`` matrices.
    Edges are then compared *lexicographically* on
    ``(weights, tie_breakers[0], tie_breakers[1], ...)``, lowest index last.
    With symmetric tie-breakers that are distinct for every pair, the MST is
    unique, so the result does not depend on the order of the points or on
    the algorithm used.  This matters for DBCV: mutual reachability graphs
    are full of ties (an edge weight usually *is* one endpoint's core
    distance), every MST has the same multiset of edge weights, but which
    nodes end up as leaves - and hence the DSC - differs between MSTs.
    """
    W = np.asarray(weights, dtype=np.float64)
    n = W.shape[0]
    if n < 2:
        return np.empty((0, 3), dtype=np.float64)
    keys = [W] + [np.asarray(t, dtype=np.float64) for t in tie_breakers]
    if any(k.shape != W.shape for k in keys):
        raise ValueError("weights and tie_breakers must all have the same (n, n) shape")
    n_keys = len(keys)

    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    # best[w] = lexicographic key of the cheapest known edge from the tree to w.
    best = np.stack([k[0] for k in keys], axis=1)
    best[0] = np.inf
    parent = np.zeros(n, dtype=np.int64)
    edges = np.empty((n - 1, 3), dtype=np.float64)
    for i in range(n - 1):
        # Pick the outside node with the lexicographically smallest key.
        candidates = np.flatnonzero(~in_tree)
        for k in range(n_keys):
            column = best[candidates, k]
            candidates = candidates[column == column.min()]
            if len(candidates) == 1:
                break
        v = int(candidates[0])
        edges[i] = (parent[v], v, W[parent[v], v])
        in_tree[v] = True
        best[v] = np.inf
        # Relax: an edge from v improves w if its key is lexicographically smaller.
        rows = [k[v] for k in keys]
        better = np.zeros(n, dtype=bool)
        equal_so_far = ~in_tree
        for k in range(n_keys):
            better |= equal_so_far & (rows[k] < best[:, k])
            equal_so_far &= rows[k] == best[:, k]
        for k in range(n_keys):
            best[better, k] = rows[k][better]
        parent[better] = v
    return edges


def internal_nodes(mst_edges, n_nodes: int) -> np.ndarray:
    """Indices of MST nodes with degree > 1 (empty for n_nodes < 3)."""
    if len(mst_edges) == 0:
        return np.empty(0, dtype=np.int64)
    ends = mst_edges[:, :2].astype(np.int64).ravel()
    degree = np.bincount(ends, minlength=n_nodes)
    return np.flatnonzero(degree > 1)


def density_sparseness(mst_edges, n_nodes: int) -> float:
    """``DSC``: maximum internal-edge weight of the cluster's MST.

    Falls back to the maximum over *all* edges when there is no internal edge
    and to ``0.0`` for a cluster without edges (a singleton).
    """
    if len(mst_edges) == 0:
        return 0.0
    internal = internal_nodes(mst_edges, n_nodes)
    if len(internal) >= 2:
        is_internal = np.zeros(n_nodes, dtype=bool)
        is_internal[internal] = True
        ends = mst_edges[:, :2].astype(np.int64)
        both_internal = is_internal[ends[:, 0]] & is_internal[ends[:, 1]]
        if both_internal.any():
            return float(mst_edges[both_internal, 2].max())
    return float(mst_edges[:, 2].max())


def density_separation(points_i, core_i, points_j, core_j) -> float:
    """``DSPC``: minimum mutual reachability distance between the given
    (internal) points of two clusters."""
    D = pairwise_euclidean(points_i, points_j)
    return float(mutual_reachability(D, core_i, core_j).min())


def cluster_validity(min_separation: float, sparseness: float) -> float:
    """``VC = (DSPC_min - DSC) / max(DSPC_min, DSC)``, ``0.0`` if undefined."""
    denom = max(min_separation, sparseness)
    if not np.isfinite(denom) or denom <= 0.0:
        return 0.0
    return float((min_separation - sparseness) / denom)


# --------------------------------------------------------------------------- #
# Putting it together
# --------------------------------------------------------------------------- #
@dataclass
class ClusterSummary:
    """Everything DBCV needs to know about one cluster."""

    label: object
    indices: np.ndarray  # positions of the members in X
    core: np.ndarray  # all-points core distance of each member
    mst_edges: np.ndarray  # (n - 1, 3) rows (u, v, weight) in member-local ids
    internal: np.ndarray  # member-local ids used for DSPC (internal nodes)
    sparseness: float  # DSC

    @property
    def size(self) -> int:
        return int(len(self.indices))


@dataclass
class DBCVResult:
    """Score plus the per-cluster quantities behind it."""

    score: float
    n_samples: int
    n_noise: int
    labels: List[object] = field(default_factory=list)
    sizes: List[int] = field(default_factory=list)
    sparseness: List[float] = field(default_factory=list)  # DSC per cluster
    separation: List[float] = field(default_factory=list)  # min_j DSPC per cluster
    validity: List[float] = field(default_factory=list)  # VC per cluster

    def as_rows(self) -> List[Dict[str, object]]:
        return [
            {
                "label": lab,
                "size": size,
                "DSC": dsc,
                "min DSPC": sep,
                "VC": vc,
            }
            for lab, size, dsc, sep, vc in zip(
                self.labels, self.sizes, self.sparseness, self.separation, self.validity
            )
        ]


def summarise_cluster(X, indices, label=None) -> ClusterSummary:
    """Core distances, mutual reachability MST, internal nodes and DSC of one cluster."""
    X = _as_2d_float(X)
    indices = np.asarray(indices, dtype=np.int64)
    points = X[indices]
    n = points.shape[0]
    if n < 2:
        return ClusterSummary(
            label=label,
            indices=indices,
            core=np.zeros(n),
            mst_edges=np.empty((0, 3)),
            internal=np.arange(n),
            sparseness=0.0,
        )
    D = pairwise_euclidean(points)
    core = all_points_core_distance(D, X.shape[1])
    # Ties in mutual reachability are broken by (core(u) + core(v), d(u, v)):
    # prefer edges between dense points, then geometrically short ones.  The
    # MST - and with it the internal nodes and DSC - is then unique and
    # independent of the row order of X (see minimum_spanning_tree).
    mst = minimum_spanning_tree(
        mutual_reachability(D, core), tie_breakers=(core[:, None] + core[None, :], D)
    )
    internal = internal_nodes(mst, n)
    if len(internal) == 0:  # two-point cluster: both nodes are leaves
        internal = np.arange(n)
    return ClusterSummary(
        label=label,
        indices=indices,
        core=core,
        mst_edges=mst,
        internal=internal,
        sparseness=density_sparseness(mst, n),
    )


def dbcv_details(X, labels, noise_label=-1) -> DBCVResult:
    """Full DBCV computation returning per-cluster DSC, DSPC and validity."""
    X = _as_2d_float(X)
    labels = np.asarray(labels)
    n = X.shape[0]
    if labels.shape != (n,):
        raise ValueError(f"labels must have shape ({n},), got {labels.shape}")

    unique = [lab for lab in np.unique(labels) if lab != noise_label]
    n_noise = int(np.sum(labels == noise_label))
    if len(unique) < 2:
        # Separation between clusters is undefined with a single cluster.
        return DBCVResult(score=0.0, n_samples=n, n_noise=n_noise)

    summaries = [summarise_cluster(X, np.flatnonzero(labels == lab), lab) for lab in unique]
    k = len(summaries)

    # Pairwise density separation between the internal nodes of each cluster.
    dspc = np.full((k, k), np.inf, dtype=np.float64)
    for i in range(k):
        si = summaries[i]
        pts_i = X[si.indices[si.internal]]
        core_i = si.core[si.internal]
        for j in range(i + 1, k):
            sj = summaries[j]
            pts_j = X[sj.indices[sj.internal]]
            core_j = sj.core[sj.internal]
            dspc[i, j] = dspc[j, i] = density_separation(pts_i, core_i, pts_j, core_j)

    result = DBCVResult(score=0.0, n_samples=n, n_noise=n_noise)
    score = 0.0
    for i, s in enumerate(summaries):
        min_sep = float(dspc[i].min())
        vc = 0.0 if s.size < 2 else cluster_validity(min_sep, s.sparseness)
        score += (s.size / n) * vc
        result.labels.append(s.label)
        result.sizes.append(s.size)
        result.sparseness.append(s.sparseness)
        result.separation.append(min_sep)
        result.validity.append(vc)
    result.score = float(score)
    return result


def dbcv_score(X, labels, noise_label=-1) -> float:
    """DBCV score of a clustering in ``[-1, 1]`` (higher is better).

    Points labelled ``noise_label`` (default ``-1``) are not part of any
    cluster but still count towards ``N`` in the size weights.  Returns
    ``0.0`` when fewer than two non-noise clusters are present.
    """
    return dbcv_details(X, labels, noise_label=noise_label).score
