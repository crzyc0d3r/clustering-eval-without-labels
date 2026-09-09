"""Matplotlib figures for the demos (headless ``Agg`` backend)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_k_sweep(ks: Sequence[int], silhouette: Sequence[float], calinski: Sequence[float], true_k: int, path) -> Path:
    """Silhouette and Calinski-Harabasz versus the number of clusters ``k``."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, values, name in zip(axes, (silhouette, calinski), ("Silhouette", "Calinski-Harabasz")):
        ax.plot(list(ks), list(values), marker="o")
        ax.axvline(true_k, color="grey", linestyle="--", label=f"true k = {true_k}")
        best = list(ks)[int(np.argmax(values))]
        ax.scatter([best], [max(values)], color="red", zorder=3, label=f"argmax = {best}")
        ax.set_xlabel("k (KMeans)")
        ax.set_ylabel(name)
        ax.set_title(f"{name} vs k")
        ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def plot_clusterings(
    X: np.ndarray,
    panels: Sequence[Tuple[str, np.ndarray, Dict[str, float]]],
    suptitle: str,
    path,
) -> Path:
    """Side-by-side scatter plots; each panel is ``(name, labels, scores)``.

    Noise points (label ``-1``) are drawn as grey crosses.  The scores dict
    (e.g. ``{"silhouette": .., "CH": .., "DBCV": ..}``) ends up in the title.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.6), squeeze=False)
    for ax, (name, labels, scores) in zip(axes[0], panels):
        labels = np.asarray(labels)
        noise = labels == -1
        ax.scatter(X[~noise, 0], X[~noise, 1], c=labels[~noise], cmap="tab10", s=12, vmin=0, vmax=9)
        if noise.any():
            ax.scatter(X[noise, 0], X[noise, 1], c="grey", marker="x", s=18, label=f"noise ({noise.sum()})")
            ax.legend(loc="lower left")
        score_text = "   ".join(f"{k} = {v:.3f}" if abs(v) < 1e3 else f"{k} = {v:.0f}" for k, v in scores.items())
        ax.set_title(f"{name}\n{score_text}", fontsize=10)
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle(suptitle)
    fig.tight_layout()
    return _save(fig, path)


def plot_runtime(ns: Sequence[int], timings: Dict[str, Sequence[float]], path) -> Path:
    """Wall-clock seconds versus N for each metric on a log-log scale."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, secs in timings.items():
        ax.plot(list(ns), list(secs), marker="o", label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("N points")
    ax.set_ylabel("seconds")
    ax.set_title("Runtime vs N (log-log)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
