"""Cross-checks against scikit-learn and behavioural tests for the three metrics."""

import numpy as np
import pytest
from sklearn import metrics as skm
from sklearn.cluster import DBSCAN, KMeans

from cluster_eval import (
    all_points_core_distance,
    calinski_harabasz_score,
    cluster_validity,
    dbcv_details,
    dbcv_score,
    density_sparseness,
    internal_nodes,
    minimum_spanning_tree,
    mutual_reachability,
    pairwise_euclidean,
    silhouette_samples,
    silhouette_score,
)
from cluster_eval.datasets import make_blobs, make_circles, make_moons

TOL = 1e-6


@pytest.fixture(scope="module")
def moons():
    X, _ = make_moons(n_samples=500, noise=0.06, random_state=0)
    kmeans = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
    dbscan = DBSCAN(eps=0.2, min_samples=5).fit_predict(X)
    return X, kmeans, dbscan


@pytest.fixture(scope="module")
def blobs():
    X, y = make_blobs(n_samples=600, cluster_std=1.0, random_state=0)
    return X, y


# --------------------------------------------------------------------------- #
# Distances
# --------------------------------------------------------------------------- #
def test_pairwise_euclidean_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    Y = rng.normal(size=(20, 3))
    np.testing.assert_allclose(pairwise_euclidean(X), skm.pairwise_distances(X), atol=TOL)
    np.testing.assert_allclose(pairwise_euclidean(X, Y), skm.pairwise_distances(X, Y), atol=TOL)
    assert np.all(np.diag(pairwise_euclidean(X)) == 0.0)


# --------------------------------------------------------------------------- #
# Silhouette
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed,n,d,k", [(0, 200, 2, 3), (1, 300, 5, 4), (2, 150, 1, 2), (3, 400, 3, 7)])
def test_silhouette_matches_sklearn_random_data(seed, n, d, k):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    labels = rng.integers(0, k, size=n)
    np.testing.assert_allclose(silhouette_samples(X, labels), skm.silhouette_samples(X, labels), atol=TOL)
    assert abs(silhouette_score(X, labels) - skm.silhouette_score(X, labels)) < TOL


def test_silhouette_matches_sklearn_with_singleton_clusters():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(120, 3))
    labels = rng.integers(0, 4, size=120)
    labels[0], labels[1], labels[2] = 10, 11, 12  # three singleton clusters
    ours = silhouette_samples(X, labels)
    ref = skm.silhouette_samples(X, labels)
    np.testing.assert_allclose(ours, ref, atol=TOL)
    assert ours[0] == ours[1] == ours[2] == 0.0
    assert abs(silhouette_score(X, labels) - skm.silhouette_score(X, labels)) < TOL


def test_silhouette_small_block_size_gives_same_result():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(257, 2))
    labels = rng.integers(0, 3, size=257)
    np.testing.assert_allclose(silhouette_samples(X, labels, block_size=32), silhouette_samples(X, labels), atol=1e-12)


def test_silhouette_rejects_degenerate_label_counts():
    X = np.random.default_rng(0).normal(size=(10, 2))
    with pytest.raises(ValueError):
        silhouette_score(X, np.zeros(10, dtype=int))
    with pytest.raises(ValueError):
        silhouette_score(X, np.arange(10))


def test_silhouette_on_well_separated_blobs_is_high(blobs):
    X, y = blobs
    assert silhouette_score(X, y) > 0.7


# --------------------------------------------------------------------------- #
# Calinski-Harabasz
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed,n,d,k", [(0, 200, 2, 3), (1, 300, 5, 4), (2, 150, 1, 2), (3, 400, 3, 7)])
def test_calinski_harabasz_matches_sklearn(seed, n, d, k):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    labels = rng.integers(0, k, size=n)
    ref = skm.calinski_harabasz_score(X, labels)
    assert abs(calinski_harabasz_score(X, labels) - ref) <= TOL * max(1.0, abs(ref))


def test_calinski_harabasz_matches_sklearn_on_blobs(blobs):
    X, y = blobs
    ref = skm.calinski_harabasz_score(X, y)
    assert abs(calinski_harabasz_score(X, y) - ref) <= TOL * max(1.0, abs(ref))
    assert ref > 100  # well separated: far above 1


# --------------------------------------------------------------------------- #
# Both together: sweeping k recovers the true number of clusters
# --------------------------------------------------------------------------- #
def test_k_sweep_peaks_at_true_k(blobs):
    X, _ = blobs
    ks = list(range(2, 9))
    sil, ch = [], []
    for k in ks:
        labels = KMeans(n_clusters=k, n_init=5, random_state=0).fit_predict(X)
        sil.append(silhouette_score(X, labels))
        ch.append(calinski_harabasz_score(X, labels))
    assert ks[int(np.argmax(sil))] == 5
    assert ks[int(np.argmax(ch))] == 5


# --------------------------------------------------------------------------- #
# DBCV building blocks
# --------------------------------------------------------------------------- #
def test_core_distance_hand_computed_example():
    # Three points in 2-D: x0 = (0, 0), x1 = (1, 0), x2 = (0, 2).
    # For x0: distances 1 and 2, dim = 2:
    #   ((1/1)^2 + (1/2)^2) / (3 - 1) = 1.25 / 2 = 0.625 -> 0.625^(-1/2) = 1.264911...
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    D = pairwise_euclidean(X)
    core = all_points_core_distance(D, dim=2)
    assert abs(core[0] - 0.625 ** -0.5) < 1e-12
    # x1: distances 1 and sqrt(5): ((1)^2 + (1/sqrt5)^2) / 2 = (1 + 0.2) / 2 = 0.6
    assert abs(core[1] - 0.6 ** -0.5) < 1e-12
    # x2: distances 2 and sqrt(5): (0.25 + 0.2) / 2 = 0.225
    assert abs(core[2] - 0.225 ** -0.5) < 1e-12


def test_core_distance_log_space_matches_direct_formula():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(40, 3))
    D = pairwise_euclidean(X)
    n, dim = X.shape
    direct = np.empty(n)
    for i in range(n):
        others = np.delete(D[i], i)
        direct[i] = (np.sum((1.0 / others) ** dim) / (n - 1)) ** (-1.0 / dim)
    np.testing.assert_allclose(all_points_core_distance(D, dim), direct, rtol=1e-10)


def test_core_distance_of_duplicate_points_is_zero_and_singleton_is_defined():
    X = np.array([[0.0, 0.0], [0.0, 0.0], [3.0, 4.0]])
    core = all_points_core_distance(pairwise_euclidean(X), dim=2)
    assert core[0] == 0.0 and core[1] == 0.0 and np.isfinite(core[2]) and core[2] > 0
    assert all_points_core_distance(np.zeros((1, 1)), dim=2).tolist() == [0.0]


def test_mutual_reachability_is_at_least_euclidean_distance():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(60, 2))
    D = pairwise_euclidean(X)
    core = all_points_core_distance(D, dim=2)
    mr = mutual_reachability(D, core)
    off = ~np.eye(60, dtype=bool)
    assert np.all(mr[off] >= D[off])
    assert np.all(mr[off] >= core[:, None].repeat(60, axis=1)[off])
    assert np.all(np.diag(mr) == 0.0)
    assert np.allclose(mr, mr.T)
    # Cross-cluster version with two different core vectors.
    Y = rng.normal(size=(15, 2))
    DY = pairwise_euclidean(X, Y)
    mr_xy = mutual_reachability(DY, core, np.full(15, 0.5))
    assert np.all(mr_xy >= DY) and np.all(mr_xy >= 0.5)


def test_prim_mst_matches_scipy_on_random_weights():
    scipy_mst = pytest.importorskip("scipy.sparse.csgraph").minimum_spanning_tree
    rng = np.random.default_rng(8)
    for n in (2, 3, 7, 50):
        W = rng.uniform(0.1, 1.0, size=(n, n))
        W = np.triu(W, 1)
        W = W + W.T
        ours = minimum_spanning_tree(W)
        ref = scipy_mst(W).tocoo()
        assert ours.shape == (n - 1, 3)
        assert abs(ours[:, 2].sum() - ref.data.sum()) < 1e-10
        ours_edges = {tuple(sorted(e)) for e in ours[:, :2].astype(int).tolist()}
        ref_edges = {tuple(sorted((int(a), int(b)))) for a, b in zip(ref.row, ref.col)}
        assert ours_edges == ref_edges


def test_prim_mst_keeps_zero_weight_edges():
    W = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 7.0], [5.0, 7.0, 0.0]])
    edges = minimum_spanning_tree(W)
    assert edges.shape == (2, 3)
    assert sorted(edges[:, 2].tolist()) == [0.0, 5.0]


def test_mst_tie_breakers_make_the_tree_unique():
    # A star-shaped tie: every edge into node 0 weighs 1, the other edges weigh 1 too.
    W = np.ones((4, 4)) - np.eye(4)
    tie = np.array([[0, 1, 2, 3], [1, 0, 9, 9], [2, 9, 0, 9], [3, 9, 9, 0]], dtype=float)
    edges = minimum_spanning_tree(W, tie_breakers=(tie,))
    assert {tuple(sorted(e)) for e in edges[:, :2].astype(int).tolist()} == {(0, 1), (0, 2), (0, 3)}


def test_internal_nodes_and_density_sparseness():
    # Path 0-1-2-3 with weights 1, 5, 2: internal nodes {1, 2}, internal edge (1,2) -> DSC 5
    edges = np.array([[0, 1, 1.0], [1, 2, 5.0], [2, 3, 2.0]])
    assert internal_nodes(edges, 4).tolist() == [1, 2]
    assert density_sparseness(edges, 4) == 5.0
    # Star: centre 0 is the only internal node, no internal edge -> fall back to max edge
    star = np.array([[0, 1, 1.0], [0, 2, 3.0], [0, 3, 2.0]])
    assert internal_nodes(star, 4).tolist() == [0]
    assert density_sparseness(star, 4) == 3.0
    # Two points: no internal nodes, DSC is the single edge
    assert internal_nodes(np.array([[0, 1, 4.0]]), 2).size == 0
    assert density_sparseness(np.array([[0, 1, 4.0]]), 2) == 4.0
    assert density_sparseness(np.empty((0, 3)), 1) == 0.0


def test_cluster_validity_formula_and_guards():
    assert cluster_validity(min_separation=2.0, sparseness=1.0) == pytest.approx(0.5)
    assert cluster_validity(min_separation=1.0, sparseness=2.0) == pytest.approx(-0.5)
    assert cluster_validity(0.0, 0.0) == 0.0
    assert cluster_validity(np.inf, 1.0) == 0.0


def test_dbcv_hand_computed_two_point_clusters():
    # Clusters {(0,0),(0,1)} and {(10,0),(10,1)}: core = 1 for every point,
    # DSC = 1 for both, DSPC = max(1, 1, 10) = 10 -> VC = 0.9 -> DBCV = 0.9
    X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 0.0], [10.0, 1.0]])
    assert dbcv_score(X, [0, 0, 1, 1]) == pytest.approx(0.9)


# --------------------------------------------------------------------------- #
# DBCV behaviour
# --------------------------------------------------------------------------- #
def test_dbcv_in_unit_interval(moons, blobs):
    X, km, db = moons
    Xb, yb = blobs
    rng = np.random.default_rng(9)
    for X_, labels in [(X, km), (X, db), (Xb, yb), (Xb, rng.integers(0, 4, size=len(Xb)))]:
        s = dbcv_score(X_, labels)
        assert np.isfinite(s) and -1.0 <= s <= 1.0


def test_dbcv_prefers_dbscan_on_moons(moons):
    X, km, db = moons
    assert len(set(db.tolist()) - {-1}) == 2, "DBSCAN parameters should give two clusters"
    assert dbcv_score(X, db) > 0.3
    assert dbcv_score(X, km) < 0.0
    assert dbcv_score(X, db) > dbcv_score(X, km)


def test_silhouette_and_ch_prefer_kmeans_on_moons(moons):
    X, km, db = moons
    mask = db != -1
    assert silhouette_score(X, km) > silhouette_score(X[mask], db[mask])
    assert calinski_harabasz_score(X, km) > calinski_harabasz_score(X[mask], db[mask])


def test_dbcv_prefers_dbscan_on_circles():
    X, _ = make_circles(n_samples=500, factor=0.5, noise=0.05, random_state=0)
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
    db = DBSCAN(eps=0.15, min_samples=5).fit_predict(X)
    assert len(set(db.tolist()) - {-1}) == 2, "DBSCAN parameters should give two rings"
    assert dbcv_score(X, db) > dbcv_score(X, km)
    assert silhouette_score(X, km) > silhouette_score(X, db)


def test_dbcv_true_blob_labels_high_and_shuffled_low(blobs):
    X, y = blobs
    true = dbcv_score(X, y)
    shuffled = dbcv_score(X, np.random.default_rng(10).permutation(y))
    assert true > 0.5
    assert shuffled < true
    assert shuffled < 0.0


def test_dbcv_is_finite_with_noise_points(moons):
    X, _, db = moons
    labels = db.copy()
    labels[::25] = -1  # sprinkle noise
    result = dbcv_details(X, labels)
    assert result.n_noise == int(np.sum(labels == -1)) > 0
    assert np.isfinite(result.score) and -1.0 <= result.score <= 1.0
    # Noise dilutes the size weights, so the score drops relative to the clean labelling.
    assert result.score < dbcv_score(X, db)
    assert sum(result.sizes) + result.n_noise == len(X)


def test_dbcv_details_weights_sum_to_score(moons):
    X, _, db = moons
    res = dbcv_details(X, db)
    expected = sum(size / res.n_samples * vc for size, vc in zip(res.sizes, res.validity))
    assert res.score == pytest.approx(expected)
    assert all(-1.0 <= vc <= 1.0 for vc in res.validity)
    assert all(np.isfinite(res.sparseness)) and all(np.isfinite(res.separation))


def test_dbcv_independent_of_point_order(moons):
    X, _, db = moons
    base = dbcv_score(X, db)
    for seed in range(3):
        perm = np.random.default_rng(seed).permutation(len(X))
        assert dbcv_score(X[perm], db[perm]) == pytest.approx(base, abs=1e-9)


def test_dbcv_degenerate_inputs_are_finite():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(20, 2))
    assert dbcv_score(X, np.zeros(20, dtype=int)) == 0.0  # one cluster: undefined -> 0
    assert dbcv_score(X, -np.ones(20, dtype=int)) == 0.0  # all noise
    singleton = np.array([0] * 10 + [1] * 9 + [2])
    assert np.isfinite(dbcv_score(X, singleton))
    assert dbcv_details(X, singleton).validity[2] == 0.0
    pairs = np.array([0] * 18 + [1] * 2)
    assert np.isfinite(dbcv_score(X, pairs))
    dup = np.vstack([np.zeros((5, 2)), np.ones((5, 2))])
    assert dbcv_score(dup, [0] * 5 + [1] * 5) == pytest.approx(1.0)
    identical = np.zeros((10, 2))
    assert dbcv_score(identical, [0] * 5 + [1] * 5) == 0.0


def test_dbcv_custom_noise_label():
    X, _ = make_moons(n_samples=200, noise=0.06, random_state=1)
    labels = DBSCAN(eps=0.25, min_samples=5).fit_predict(X)
    relabelled = np.where(labels == -1, 99, labels)
    assert dbcv_score(X, labels) == pytest.approx(dbcv_score(X, relabelled, noise_label=99))
