"""Intrinsic (label-free) clustering evaluation metrics implemented in NumPy.

* :func:`silhouette_score` / :func:`silhouette_samples` - cohesion vs separation per point, ``O(N^2)``.
* :func:`calinski_harabasz_score` - between/within dispersion ratio, ``O(N)``.
* :func:`dbcv_score` / :func:`dbcv_details` - density-based validation for arbitrary cluster shapes.
"""

from .calinski import calinski_harabasz_score
from .dbcv import (
    DBCVResult,
    all_points_core_distance,
    cluster_validity,
    dbcv_details,
    dbcv_score,
    density_separation,
    density_sparseness,
    internal_nodes,
    minimum_spanning_tree,
    mutual_reachability,
)
from .distances import pairwise_euclidean
from .silhouette import silhouette_samples, silhouette_score

__version__ = "0.1.0"

__all__ = [
    "DBCVResult",
    "all_points_core_distance",
    "calinski_harabasz_score",
    "cluster_validity",
    "dbcv_details",
    "dbcv_score",
    "density_separation",
    "density_sparseness",
    "internal_nodes",
    "minimum_spanning_tree",
    "mutual_reachability",
    "pairwise_euclidean",
    "silhouette_samples",
    "silhouette_score",
]
