# clustering-eval-without-labels

How good is a clustering when nobody can tell you the right answer? This project
implements three *intrinsic* (label-free) clustering quality metrics from
scratch in NumPy, cross-checks two of them against scikit-learn to `1e-6`, and
runs demos that show where each metric shines and where it misleads:

| Metric | Measures | Cost | Bias |
|---|---|---|---|
| **Silhouette coefficient** | cohesion vs separation, per point | `O(N^2)` | prefers compact, globular clusters |
| **Calinski-Harabasz index** | between- vs within-cluster dispersion | `O(N)` | prefers compact, globular clusters |
| **DBCV** (Density-Based Clustering Validation) | density inside clusters vs density of the gaps between them | `O(sum n_i^2)` | shape-agnostic; built for density-based clusterings, handles noise |

The headline result, reproduced by `python demo.py`: on the two-moons dataset
DBSCAN's clustering is visibly correct, yet **silhouette and Calinski-Harabasz
score KMeans higher**, while **DBCV scores DBSCAN higher**.

![globular bias on two moons](docs/globular_bias_moons.png)

(`docs/globular_bias_moons.png` is a checked-in copy of the figure `demo.py` writes to `figures/`.)

## The three metrics

### 1. Silhouette coefficient

For every point `x` in cluster `C`:

- `A` = mean distance from `x` to all *other* points of its own cluster,
- `B` = mean distance from `x` to all points of the *nearest other* cluster
  (the other cluster with the smallest mean distance),
- `s(x) = (B - A) / max(A, B)`.

The silhouette score of the clustering is the mean of `s(x)` over all points.
`s(x)` is close to `1` when the point sits deep inside a tight cluster far from
the others, near `0` on a border between clusters, and negative when the point
is probably in the wrong cluster. Points in singleton clusters get `s = 0`,
matching scikit-learn.

Because `A` and `B` need every pairwise distance, the cost grows quadratically
with the number of points. Sweeping it over a range of `k` and taking the
argmax is a common way to pick a promising number of clusters
(`cluster_eval/silhouette.py`).

### 2. Calinski-Harabasz index

With `N` points, `k` clusters, cluster centroids `c_i` and the overall centre
`c`:

- `A` = between-cluster dispersion `sum_i |C_i| * ||c_i - c||^2`
  (squared distances between the centroids and the dataset centre, weighted by
  cluster size),
- `B` = within-cluster dispersion `sum_i sum_{x in C_i} ||x - c_i||^2`
  (squared distances between points and their own centroid),
- `CH = (A / B) * (N - k) / (k - 1)`.

`CH >> 1` means the clusters are far apart relative to their internal spread.
The degrees-of-freedom factor stops the score from growing automatically with
`k`. It carries the same intuition as the silhouette (tight clusters, far from
each other) but costs only a few passes over the data, so it scales to very
large `N` (`cluster_eval/calinski.py`). It is unbounded above, so only compare
values on the same dataset.

### 3. DBCV (Density-Based Clustering Validation)

Silhouette and CH are variance-based: they implicitly assume each cluster is a
ball around a centroid. For curved, elongated or nested clusters (moons,
rings) they rate a clean density-based clustering *lower* than a KMeans split
that cuts straight through the shapes. DBCV (Moulavi et al., SDM 2014) instead
asks: *is every cluster denser on the inside than the gap separating it from
its neighbours?* Its ingredients (`dim` = number of features, `d` = Euclidean
distance):

- **All-points core distance** of `x` in cluster `C` with `n` members:
  `apts_coredist(x) = ( sum_{y in C, y != x} (1 / d(x, y))^dim / (n - 1) )^(-1/dim)`.
  Small when `x` sits in a dense neighbourhood.
- **Mutual reachability distance**
  `d_mr(x, y) = max(core(x), core(y), d(x, y))`: the plain distance inflated so
  that sparse points are "far" from everything.
- A **minimum spanning tree** (Prim's algorithm, pure NumPy) of each cluster's
  complete mutual-reachability graph. Nodes with MST degree `> 1` are
  *internal nodes*; edges joining two internal nodes are *internal edges*.
  Leaves (typically border points) are ignored.
- **Density sparseness of a cluster** `DSC(C_i)` = the largest internal edge
  weight of its MST (the widest gap one has to cross while travelling through
  the cluster's core). Clusters without internal edges fall back to all edges.
- **Density separation of two clusters** `DSPC(C_i, C_j)` = the minimum
  mutual-reachability distance between an internal node of `C_i` and an
  internal node of `C_j`.
- **Validity of a cluster**
  `VC(C_i) = (min_j DSPC(C_i, C_j) - DSC(C_i)) / max(min_j DSPC(C_i, C_j), DSC(C_i))`,
  in `[-1, 1]`: positive when the cluster's sparsest internal region is still
  denser than the gap to its closest neighbour.
- **DBCV** `= sum_i (|C_i| / N) * VC(C_i)`, where `N` counts *all* points
  including noise (label `-1`); noise points belong to no cluster and only
  dilute the score.

The result is in `[-1, 1]`, higher is better (`cluster_eval/dbcv.py`).

#### Implementation notes worth knowing

- **Ties in the MST.** Almost every mutual-reachability edge weight equals one
  endpoint's core distance, so the MST is far from unique, and although every
  MST has the same edge weights, *which nodes are leaves* - and therefore the
  DSC - depends on tie-breaking. The paper does not specify a rule, and plain
  Prim's/Kruskal's (as in existing implementations) yield scores that change
  with the row order of the data (we measured 0.40 to 0.67 for the same moons
  clustering under random permutations). This implementation compares edges
  lexicographically on `(d_mr, core(u) + core(v), d(u, v))`: among equally
  cheap edges prefer the one between dense points, then the geometrically
  shorter one. The tree is then unique for generic data, sparse border points
  stay leaves as the paper intends, and the score is independent of point
  order (tested). Absolute values therefore differ from other libraries
  (e.g. `hdbscan.validity_index` gives 0.19 where we give 0.67 on the moons
  DBSCAN clustering) while the ranking of clusterings agrees.
- **Degenerate input** never produces NaN or inf: fewer than two real clusters
  returns `0.0` (separation is undefined); a singleton cluster has validity
  `0.0` and core distance `0.0`; duplicate points have core distance `0`
  (infinite density); a `0 / 0` validity ratio is `0.0`.
- **Numerics.** Core distances are computed in log-space so that
  `(1 / d)^dim` cannot overflow for large `dim` or tiny `d`.
- **Cost.** Pairwise distances and Prim's are quadratic *per cluster*
  (`O(sum_i n_i^2)`), so DBCV is about as expensive as the silhouette.
  5000 points take roughly a quarter of a second.

### When to use which

| Situation | Use |
|---|---|
| Choosing `k` for KMeans / Gaussian-mixture style clusterings on roughly globular data | silhouette (small/medium `N`) or Calinski-Harabasz (large `N`, same conclusion, orders of magnitude faster) |
| Comparing density-based clusterings (DBSCAN, HDBSCAN, OPTICS), non-convex shapes, or clusterings that label noise | DBCV |
| Comparing a centroid-based and a density-based clustering of the same data | DBCV; silhouette/CH will favour the globular split even when it is wrong |
| Huge `N` where anything quadratic is off the table | Calinski-Harabasz (or silhouette on a random subsample) |

None of these metrics replaces looking at the data; they all reward *some*
geometric notion of "well separated", and DBCV in particular becomes noisy on
very small clusters.

## Code map

| File | Responsibility |
|---|---|
| `cluster_eval/__init__.py` | Package entry point; re-exports the public functions (`silhouette_score`, `silhouette_samples`, `calinski_harabasz_score`, `dbcv_score`, `dbcv_details`, DBCV building blocks, `pairwise_euclidean`). |
| `cluster_eval/distances.py` | Vectorised Euclidean distance matrices (`pairwise_euclidean`) and a row-block iterator so the silhouette never holds an `N x N` matrix. |
| `cluster_eval/silhouette.py` | `silhouette_samples` / `silhouette_score` from scratch: one-hot cluster matrix times distance blocks gives per-cluster mean distances; singleton clusters map to 0 like scikit-learn. |
| `cluster_eval/calinski.py` | `calinski_harabasz_score` from scratch: centroids via scatter-add, between/within dispersion, degrees-of-freedom scaling. |
| `cluster_eval/dbcv.py` | DBCV from scratch: `all_points_core_distance`, `mutual_reachability`, Prim's `minimum_spanning_tree` with lexicographic tie-breaking, `internal_nodes`, `density_sparseness` (DSC), `density_separation` (DSPC), `cluster_validity` (VC), `summarise_cluster`, `dbcv_details` (per-cluster table) and `dbcv_score`. Noise (`-1`) and degenerate input handling documented in the module docstring. |
| `cluster_eval/datasets.py` | Blobs (five pentagon centres), two moons and concentric circles; scikit-learn's `make_*` when available with NumPy fallbacks. |
| `cluster_eval/plotting.py` | Headless matplotlib figures: metric-vs-k sweep, side-by-side clusterings with scores in the titles, runtime-vs-N plot. |
| `demo.py` | Runs the three demos (choosing `k`, globular bias on moons and circles, runtime), prints the tables and writes PNGs to `figures/`. |
| `tests/test_metrics.py` | Cross-checks silhouette/CH against scikit-learn (random data, singleton clusters), Prim's MST against SciPy, hand-computed core distances, DBCV range/ordering/noise/degenerate behaviour, the moons bias in both directions, permutation invariance, and that the `k` sweep peaks at the true `k`. |
| `conftest.py` | Puts the project root on `sys.path` and forces the `Agg` backend for tests. |
| `requirements.txt` | numpy, scipy (MST cross-check in the tests), scikit-learn (reference metrics, KMeans/DBSCAN, data generators), matplotlib, pytest. |
| `.gitignore` | Ignores the generated `figures/` directory and Python build artefacts. |
| `docs/globular_bias_moons.png` | Checked-in copy of the headline figure so it renders in this README. |

## How the pieces fit together

```mermaid
flowchart LR
    subgraph data ["cluster_eval/datasets.py"]
        B["blobs (5 centres)"]
        M["two moons"]
        C["concentric circles"]
    end
    subgraph clusterers ["scikit-learn clusterers"]
        KM["KMeans, k = 2..10"]
        DB["DBSCAN (eps, min_samples)"]
    end
    subgraph metrics ["cluster_eval"]
        DIST["distances.py"]
        S["silhouette.py - O(N^2)"]
        CH["calinski.py - O(N)"]
        D["dbcv.py: core distance → mutual reachability → MST → DSC, DSPC → VC"]
        DIST --> S
        DIST --> D
    end
    B --> KM
    M --> KM
    M --> DB
    C --> KM
    C --> DB
    KM --> S
    KM --> CH
    KM --> D
    DB --> S
    DB --> CH
    DB --> D
    S --> OUT["demo.py tables + plotting.py figures"]
    CH --> OUT
    D --> OUT
    T["tests/test_metrics.py"] -. "cross-check to 1e-6" .-> SK["sklearn.metrics silhouette and CH"]
    T -. "MST vs SciPy, hand-computed cases, ordering claims" .-> D
    SK -. "same numbers" .-> S
    SK -. "same numbers" .-> CH
```

Data generators feed two clusterers; every clustering is scored by all three
metrics; the demo turns the scores into tables and figures. The tests verify
the silhouette and CH implementations against scikit-learn, verify the DBCV
building blocks (core distance formula, MST vs SciPy, DSC/DSPC/VC on hand
computed examples) and check the behavioural claims in this README.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt

python -m pytest -q          # 35 tests, about 2 seconds
python demo.py               # tables on stdout, PNGs in figures/
python demo.py --only bias   # or: k, runtime
```

Library use:

```python
from cluster_eval import silhouette_score, calinski_harabasz_score, dbcv_score, dbcv_details

s = silhouette_score(X, labels)           # [-1, 1]
ch = calinski_harabasz_score(X, labels)   # >= 0, unbounded
v = dbcv_score(X, labels)                 # [-1, 1]; label -1 = noise
dbcv_details(X, labels).as_rows()         # per-cluster size, DSC, min DSPC, VC
```

### Expected demo outcome

**Demo 1 - choosing k** (600 points, five Gaussian blobs, KMeans for `k = 2..10`):
both curves peak at the true `k = 5` (`figures/choosing_k.png`).

| k | silhouette | Calinski-Harabasz | DBCV |
|---|---|---|---|
| 2 | 0.457 | 450 | 0.333 |
| 3 | 0.549 | 715 | 0.485 |
| 4 | 0.647 | 1,036 | 0.676 |
| **5** | **0.801** | **5,044** | **0.861** |
| 6 | 0.711 | 4,419 | 0.690 |
| 7 | 0.613 | 3,981 | 0.450 |
| 8 | 0.522 | 3,720 | 0.212 |
| 9 | 0.427 | 3,561 | -0.098 |
| 10 | 0.333 | 3,476 | -0.292 |

**Demo 2 - globular bias.** Two moons: 500 points, `noise = 0.06`,
`DBSCAN(eps=0.2, min_samples=5)` finds exactly the two moons with no noise
points. Concentric circles: 500 points, `factor = 0.5`, `noise = 0.05`,
`DBSCAN(eps=0.15, min_samples=5)` finds exactly the two rings. Silhouette and
CH for DBSCAN are computed on its non-noise points (there are none here); DBCV
counts noise as unclustered.

| dataset / metric | KMeans (k=2) | DBSCAN | prefers |
|---|---|---|---|
| moons / silhouette | 0.489 | 0.330 | KMeans |
| moons / CH | 739.6 | 325.9 | KMeans |
| moons / DBCV | -0.717 | 0.667 | **DBSCAN** |
| circles / silhouette | 0.356 | 0.111 | KMeans |
| circles / CH | 291.5 | 0.008 | KMeans |
| circles / DBCV | -0.493 | 0.411 | **DBSCAN** |

The demo prints `Expected outcome ...: REPRODUCED` when every row matches this
pattern (`figures/globular_bias_moons.png`, `figures/globular_bias_circles.png`).

**Demo 3 - runtime** (five blobs, KMeans labels, best of three runs; numbers
from one machine, expect different absolutes):

| N | silhouette (ms) | CH (ms) | DBCV (ms) | silhouette / CH |
|---|---|---|---|---|
| 500 | 2.9 | 0.26 | 6.0 | 11 |
| 2000 | 32.4 | 0.20 | 46.9 | 160 |
| 5000 | 234.3 | 0.25 | 252.5 | 950 |

Ten times more points cost the silhouette about 80x more time (quadratic),
while CH stays flat because at these sizes it is dominated by fixed overhead
(`figures/runtime.png`).

## References

- D. Moulavi, P. A. Jaskowiak, R. J. G. B. Campello, A. Zimek, J. Sander,
  "Density-Based Clustering Validation", *Proceedings of the 2014 SIAM
  International Conference on Data Mining (SDM 2014)*, pp. 839-847.
  https://doi.org/10.1137/1.9781611973440.96
- Reference DBCV implementation (read for guidance; this project's code is its
  own, per-cluster MST implementation following the paper):
  https://github.com/christopherjenness/DBCV
- scikit-learn, "Clustering performance evaluation":
  https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation
- P. J. Rousseeuw, "Silhouettes: a graphical aid to the interpretation and
  validation of cluster analysis", *J. Comput. Appl. Math.* 20 (1987).
- T. Calinski, J. Harabasz, "A dendrite method for cluster analysis",
  *Communications in Statistics* 3(1) (1974).
