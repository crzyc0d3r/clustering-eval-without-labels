"""Three demos of label-free clustering evaluation.

1. Choosing k       - silhouette and Calinski-Harabasz vs k on Gaussian blobs.
2. Globular bias    - KMeans vs DBSCAN on two moons (and concentric circles):
                      silhouette/CH prefer KMeans, DBCV prefers DBSCAN.
3. Runtime          - quadratic silhouette vs linear Calinski-Harabasz.

Run ``python demo.py``; tables go to stdout and PNGs to ``figures/``.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

try:
    from sklearn.cluster import DBSCAN, KMeans
except ImportError as exc:  # pragma: no cover
    sys.exit(f"scikit-learn is required for the demo clusterers: {exc}")

from cluster_eval import calinski_harabasz_score, dbcv_details, dbcv_score, silhouette_score
from cluster_eval.datasets import make_blobs, make_circles, make_moons
from cluster_eval.plotting import plot_clusterings, plot_k_sweep, plot_runtime

FIG_DIR = Path(__file__).resolve().parent / "figures"
SEED = 0

# DBSCAN settings that give a clean two-cluster solution on the demo data.
MOONS = dict(n_samples=500, noise=0.06)
MOONS_DBSCAN = dict(eps=0.2, min_samples=5)
CIRCLES = dict(n_samples=500, factor=0.5, noise=0.05)
CIRCLES_DBSCAN = dict(eps=0.15, min_samples=5)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def fmt(value, digits: int = 3) -> str:
    if isinstance(value, str):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.{digits}f}"


def print_table(headers: Sequence[str], rows: Sequence[Sequence], title: str | None = None) -> None:
    cells = [[fmt(c) for c in row] for row in rows]
    widths = [max(len(str(h)), *(len(r[i]) for r in cells)) for i, h in enumerate(headers)]
    if title:
        print(f"\n{title}")
    line = "  ".join(str(h).ljust(w) if i == 0 else str(h).rjust(w) for i, (h, w) in enumerate(zip(headers, widths)))
    print(line)
    print("  ".join("-" * w for w in widths))
    for row in cells:
        print("  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths))))


def n_clusters(labels: np.ndarray) -> int:
    return len(set(labels.tolist()) - {-1})


def score_clustering(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Silhouette and CH on the non-noise points, DBCV on everything.

    Silhouette and CH have no notion of noise, so DBSCAN's ``-1`` points are
    left out of those two (the usual practice); DBCV counts them as
    unclustered, which lowers its score.
    """
    labels = np.asarray(labels)
    mask = labels != -1
    if n_clusters(labels) >= 2:
        sil = silhouette_score(X[mask], labels[mask])
        ch = calinski_harabasz_score(X[mask], labels[mask])
    else:
        sil = ch = float("nan")
    return {"silhouette": sil, "CH": ch, "DBCV": dbcv_score(X, labels)}


# --------------------------------------------------------------------------- #
# Demo 1: choosing k
# --------------------------------------------------------------------------- #
def demo_choose_k(true_k: int = 5, ks: Sequence[int] = range(2, 11)) -> Dict[str, int]:
    print("\n" + "=" * 78)
    print(f"Demo 1 - choosing k: Gaussian blobs with {true_k} true clusters, KMeans for k = {ks[0]}..{ks[-1]}")
    print("=" * 78)
    X, _ = make_blobs(n_samples=600, cluster_std=1.0, random_state=SEED)
    sil, ch, dbcv, rows = [], [], [], []
    for k in ks:
        labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(X)
        sil.append(silhouette_score(X, labels))
        ch.append(calinski_harabasz_score(X, labels))
        dbcv.append(dbcv_score(X, labels))
        rows.append([k, sil[-1], ch[-1], dbcv[-1]])
    best = {"silhouette": ks[int(np.argmax(sil))], "CH": ks[int(np.argmax(ch))], "DBCV": ks[int(np.argmax(dbcv))]}
    for row in rows:
        marks = [name for name, kk in best.items() if kk == row[0]]
        row.append("<- best " + ", ".join(marks) if marks else "")
    print_table(["k", "silhouette", "Calinski-Harabasz", "DBCV", ""], rows)
    print(f"\nargmax silhouette = {best['silhouette']}, argmax CH = {best['CH']} (true k = {true_k})")
    path = plot_k_sweep(ks, sil, ch, true_k, FIG_DIR / "choosing_k.png")
    print(f"figure: {path}")
    return best


# --------------------------------------------------------------------------- #
# Demo 2: globular bias
# --------------------------------------------------------------------------- #
def compare_clusterers(name: str, X: np.ndarray, dbscan_kwargs: dict, fig_name: str) -> List[List]:
    km = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit_predict(X)
    db = DBSCAN(**dbscan_kwargs).fit_predict(X)
    print(
        f"\n{name}: KMeans(k=2) vs DBSCAN({', '.join(f'{k}={v}' for k, v in dbscan_kwargs.items())})"
        f" -> DBSCAN found {n_clusters(db)} clusters and {int(np.sum(db == -1))} noise points"
    )
    scores = {"KMeans": score_clustering(X, km), "DBSCAN": score_clustering(X, db)}
    rows = []
    for metric in ("silhouette", "CH", "DBCV"):
        a, b = scores["KMeans"][metric], scores["DBSCAN"][metric]
        prefers = "KMeans" if a > b else "DBSCAN"
        rows.append([f"{name} / {metric}", a, b, prefers])
    print_table(["dataset / metric", "KMeans", "DBSCAN", "prefers"], rows)

    details = dbcv_details(X, db)
    print_table(
        ["DBSCAN cluster", "size", "DSC", "min DSPC", "VC"],
        [[str(r["label"]), r["size"], r["DSC"], r["min DSPC"], r["VC"]] for r in details.as_rows()],
        title=f"DBCV per-cluster breakdown for DBSCAN on {name} (noise points: {details.n_noise})",
    )
    path = plot_clusterings(
        X,
        [("KMeans (k=2)", km, scores["KMeans"]), (f"DBSCAN (eps={dbscan_kwargs['eps']})", db, scores["DBSCAN"])],
        f"{name}: silhouette / CH prefer KMeans, DBCV prefers DBSCAN",
        FIG_DIR / fig_name,
    )
    print(f"figure: {path}")
    return rows


def demo_globular_bias() -> List[List]:
    print("\n" + "=" * 78)
    print("Demo 2 - globular bias: non-convex shapes, KMeans vs DBSCAN under each metric")
    print("=" * 78)
    rows = []
    X, _ = make_moons(random_state=SEED, **MOONS)
    rows += compare_clusterers("moons", X, MOONS_DBSCAN, "globular_bias_moons.png")
    X, _ = make_circles(random_state=SEED, **CIRCLES)
    rows += compare_clusterers("circles", X, CIRCLES_DBSCAN, "globular_bias_circles.png")
    print_table(["dataset / metric", "KMeans", "DBSCAN", "prefers"], rows, title="Summary - which metric prefers which clustering")
    ok = all(
        (r[3] == "DBSCAN") == r[0].endswith("DBCV") for r in rows
    )
    print(
        "\nExpected outcome (silhouette and CH prefer the globular KMeans split, DBCV prefers the density-based one): "
        + ("REPRODUCED" if ok else "NOT reproduced")
    )
    return rows


# --------------------------------------------------------------------------- #
# Demo 3: runtime
# --------------------------------------------------------------------------- #
def best_of(fn, repeats: int = 3) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def demo_runtime(ns: Sequence[int] = (500, 2000, 5000)) -> Dict[str, List[float]]:
    print("\n" + "=" * 78)
    print("Demo 3 - runtime: silhouette O(N^2) vs Calinski-Harabasz O(N) (best of 3 runs)")
    print("=" * 78)
    timings: Dict[str, List[float]] = {"silhouette": [], "CH": [], "DBCV": []}
    rows = []
    for n in ns:
        X, _ = make_blobs(n_samples=n, cluster_std=1.0, random_state=SEED)
        labels = KMeans(n_clusters=5, n_init=3, random_state=SEED).fit_predict(X)
        timings["silhouette"].append(best_of(lambda: silhouette_score(X, labels)))
        timings["CH"].append(best_of(lambda: calinski_harabasz_score(X, labels)))
        timings["DBCV"].append(best_of(lambda: dbcv_score(X, labels)))
        rows.append(
            [
                n,
                timings["silhouette"][-1] * 1000,
                timings["CH"][-1] * 1000,
                timings["DBCV"][-1] * 1000,
                timings["silhouette"][-1] / timings["CH"][-1],
            ]
        )
    print_table(["N", "silhouette (ms)", "CH (ms)", "DBCV (ms)", "silhouette / CH"], rows)
    n0, n1 = ns[0], ns[-1]
    print(
        f"\nN grew {n1 / n0:.0f}x: silhouette time grew "
        f"{timings['silhouette'][-1] / timings['silhouette'][0]:.0f}x (quadratic -> ~{(n1 / n0) ** 2:.0f}x expected), "
        f"CH grew {timings['CH'][-1] / timings['CH'][0]:.1f}x (linear, and dominated by fixed overhead at these sizes)"
    )
    path = plot_runtime(ns, timings, FIG_DIR / "runtime.png")
    print(f"figure: {path}")
    return timings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["k", "bias", "runtime"], help="run a single demo")
    args = parser.parse_args(argv)
    FIG_DIR.mkdir(exist_ok=True)
    if args.only in (None, "k"):
        demo_choose_k()
    if args.only in (None, "bias"):
        demo_globular_bias()
    if args.only in (None, "runtime"):
        demo_runtime()
    print(f"\nDone. Figures written to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
