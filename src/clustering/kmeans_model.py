"""
Stage 3b — K-Means Clustering (Baseline)
==========================================
Runs sklearn KMeans on the same per-time-window feature Parquet files used
by DBSCAN, selecting k fairly via:

  1. **Elbow method** — inertia (within-cluster sum of squares) vs k.
     The "knee" of this curve suggests diminishing returns from more clusters.
  2. **Silhouette sweep** — silhouette_score vs k (computed on a subsample
     for speed).  The k maximising silhouette score is a second, independent
     criterion.

Both curves are saved as a combined PNG per time window in --plotdir
(default: reports/).

Output
------
Labels are written to --outdir (default: data/processed/clustered_kmeans/)
in the **exact same column format** as the DBSCAN output so evaluation
(Stage 4) can diff them directly:

    cluster_label  (int32)  — KMeans cluster ID, 0 … k-1
    is_noise       (bool)   — always False (KMeans has no noise concept)

The absence of −1 labels and is_noise=False everywhere is precisely what
the evaluation module will quantify as a weakness vs DBSCAN on noisy data.

Coordinate space
----------------
KMeans uses the Euclidean metric.  We cluster on (pickup_lat, pickup_lon)
in degrees — for a city-scale region (~50 km wide) the spherical distortion
is <0.3%, negligible for this analysis.  (DBSCAN used radians + haversine
because it handles arbitrary shapes and scales; KMeans's spherical assumption
is a known limitation, which this project's evaluation makes explicit.)

Usage
-----
    python -m src.clustering.kmeans_model \\
        --indir  data/processed/features \\
        --outdir data/processed/clustered_kmeans \\
        --k-min 2 --k-max 20

    # Fix k manually (skip sweep):
    python -m src.clustering.kmeans_model --k 8

    # Choose k by silhouette instead of elbow:
    python -m src.clustering.kmeans_model --k-select silhouette

    # Only a subset of windows:
    python -m src.clustering.kmeans_model --windows morning_rush evening_rush
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.clustering.tune_eps_minpts import detect_knee   # reuse knee algorithm

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

WINDOW_ORDER = ["morning_rush", "midday", "evening_rush", "night"]

# Coordinate columns — degrees, Euclidean (see module docstring)
COORD_COLS = ["pickup_lat", "pickup_lon"]

# Subsample size for silhouette (O(n²) — must stay small)
SILHOUETTE_SAMPLE = 5_000


# ---------------------------------------------------------------------------
# k sweep — inertia + silhouette
# ---------------------------------------------------------------------------

def sweep_k(
    coords: np.ndarray,
    k_min: int,
    k_max: int,
    silhouette_sample: int,
    random_state: int = 42,
) -> tuple[list[int], list[float], list[float]]:
    """
    Fit KMeans for every k in [k_min, k_max] and record inertia and
    silhouette score.

    Parameters
    ----------
    coords            : (N, 2) float array of (lat, lon) in degrees.
    k_min / k_max     : Inclusive range of k values to evaluate.
    silhouette_sample : Maximum rows to use for silhouette_score (for speed).
    random_state      : Random seed for reproducibility.

    Returns
    -------
    (ks, inertias, silhouettes)
        ks          — list of k values tried
        inertias    — WCSS for each k
        silhouettes — silhouette score for each k (NaN if not computable)
    """
    ks:          list[int]   = []
    inertias:    list[float] = []
    silhouettes: list[float] = []

    # Subsample once for all silhouette calls (consistent sample across k)
    n = len(coords)
    if n > silhouette_sample:
        rng = np.random.default_rng(seed=random_state)
        sil_idx = rng.choice(n, size=silhouette_sample, replace=False)
        coords_sil = coords[sil_idx]
    else:
        coords_sil = coords

    for k in range(k_min, k_max + 1):
        km = KMeans(
            n_clusters=k,
            n_init="auto",          # suppresses FutureWarning in sklearn ≥ 1.4
            random_state=random_state,
        )
        km.fit(coords)
        ks.append(k)
        inertias.append(float(km.inertia_))

        # Silhouette requires ≥ 2 clusters and ≥ 2 samples per cluster
        if k >= 2 and len(coords_sil) > k:
            labels_sil = km.predict(coords_sil)
            # Skip if any cluster is empty in the subsample
            if len(np.unique(labels_sil)) == k:
                sil = silhouette_score(coords_sil, labels_sil, metric="euclidean")
            else:
                sil = float("nan")
        else:
            sil = float("nan")

        silhouettes.append(sil)
        log.info("    k=%2d  inertia=%.2f  silhouette=%s",
                 k, inertias[-1],
                 f"{sil:.4f}" if not np.isnan(sil) else "n/a")

    return ks, inertias, silhouettes


# ---------------------------------------------------------------------------
# Automatic k selection
# ---------------------------------------------------------------------------

def select_k_elbow(ks: list[int], inertias: list[float]) -> int:
    """
    Choose k by finding the knee of the inertia curve.
    Reuses the same max-perpendicular-distance algorithm as the DBSCAN
    eps tuning, applied to the inertia array.

    Returns the k value (not the index).
    """
    arr = np.array(inertias, dtype=float)
    knee_idx = detect_knee(arr)
    return ks[knee_idx]


def select_k_silhouette(ks: list[int], silhouettes: list[float]) -> int:
    """
    Choose k by maximising the silhouette score.
    NaN values (from empty-cluster sub-samples) are ignored.
    Falls back to k_min if all silhouette scores are NaN.

    Returns the k value (not the index).
    """
    valid = [(k, s) for k, s in zip(ks, silhouettes) if not np.isnan(s)]
    if not valid:
        log.warning("All silhouette scores are NaN — falling back to k_min=%d", ks[0])
        return ks[0]
    best_k, best_sil = max(valid, key=lambda x: x[1])
    log.info("  Best silhouette k=%d  (score=%.4f)", best_k, best_sil)
    return best_k


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_sweep(
    ks: list[int],
    inertias: list[float],
    silhouettes: list[float],
    selected_k: int,
    window: str,
    k_select: str,
    out_path: Path,
) -> None:
    """
    Combined elbow + silhouette plot for one time window.
    Dual y-axes: left = inertia, right = silhouette score.
    """
    fig, ax1 = plt.subplots(figsize=(10, 5))

    # Inertia (left axis)
    color_elbw = "#2563eb"
    ax1.plot(ks, inertias, color=color_elbw, marker="o", markersize=4,
             linewidth=1.4, label="Inertia (WCSS)")
    ax1.set_xlabel("Number of clusters  k", fontsize=11)
    ax1.set_ylabel("Inertia (WCSS)", color=color_elbw, fontsize=11)
    ax1.tick_params(axis="y", labelcolor=color_elbw)

    # Silhouette (right axis)
    ax2 = ax1.twinx()
    color_sil = "#16a34a"
    sil_arr = np.array(silhouettes)
    valid_mask = ~np.isnan(sil_arr)
    ax2.plot(
        np.array(ks)[valid_mask], sil_arr[valid_mask],
        color=color_sil, marker="s", markersize=4,
        linewidth=1.4, linestyle="--", label="Silhouette score",
    )
    ax2.set_ylabel("Silhouette score", color=color_sil, fontsize=11)
    ax2.tick_params(axis="y", labelcolor=color_sil)

    # Selected k
    ax1.axvline(x=selected_k, color="#dc2626", linewidth=1.8,
                linestyle=":", label=f"Selected k={selected_k} ({k_select})")

    ax1.set_title(
        f"KMeans k-Sweep — {window.replace('_', ' ').title()}",
        fontsize=13, fontweight="bold",
    )
    ax1.set_xticks(ks)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="upper right")

    ax1.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Saved sweep plot → %s", out_path)


# ---------------------------------------------------------------------------
# Final KMeans fit
# ---------------------------------------------------------------------------

def fit_kmeans(
    df: pd.DataFrame,
    k: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Fit KMeans with *k* clusters on (pickup_lat, pickup_lon) and append
    ``cluster_label`` and ``is_noise`` columns to *df*.

    Returns a copy of *df* — original is not mutated.

    Column contract (matches DBSCAN output):
        cluster_label  int32   — 0 … k-1
        is_noise       bool    — always False for KMeans
    """
    coords = df[COORD_COLS].to_numpy(dtype=float)

    km = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
    labels = km.fit_predict(coords)

    df = df.copy()
    df["cluster_label"] = labels.astype(np.int32)
    df["is_noise"]      = False          # KMeans has no noise concept
    return df


# ---------------------------------------------------------------------------
# Per-window stats
# ---------------------------------------------------------------------------

def log_kmeans_stats(window: str, df: pd.DataFrame, k: int) -> dict:
    """Log and return stats for one window's KMeans output."""
    labels = df["cluster_label"]
    total  = len(labels)

    cluster_counts = labels.value_counts()
    largest = int(cluster_counts.iloc[0])
    smallest = int(cluster_counts.iloc[-1])

    log.info("  ┌─ KMeans summary for window: %s", window)
    log.info("  │  Total rows      : %d", total)
    log.info("  │  k (clusters)    : %d", k)
    log.info("  │  Noise points    : 0  (0.0%%)  — KMeans assigns all points")
    log.info("  │  Largest cluster : %d rows", largest)
    log.info("  │  Smallest cluster: %d rows", smallest)
    log.info("  └─")

    return {
        "window":          window,
        "total_rows":      total,
        "n_clusters":      k,
        "noise_count":     0,
        "noise_pct":       0.0,
        "largest_cluster": largest,
        "smallest_cluster": smallest,
        "k_selected":      k,
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    indir: Path,
    outdir: Path,
    plotdir: Path,
    k_min: int,
    k_max: int,
    fixed_k: int | None,
    k_select: str,
    windows: list[str] | None,
    silhouette_sample: int,
    random_state: int,
) -> list[dict]:
    """
    Full Stage 3b pipeline: sweep k, select best k, fit, save.

    Returns list of per-window stats dicts.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    plotdir.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted(indir.glob("*.parquet"))
    if not parquet_files:
        log.error("No parquet files in %s — run Stage 2 first.", indir)
        sys.exit(1)

    def _sort_key(p: Path) -> int:
        try:
            return WINDOW_ORDER.index(p.stem)
        except ValueError:
            return 99

    parquet_files = sorted(parquet_files, key=_sort_key)
    if windows:
        parquet_files = [p for p in parquet_files if p.stem in windows]
        if not parquet_files:
            log.error("None of the requested windows found in %s.", indir)
            sys.exit(1)

    all_stats: list[dict] = []

    for pf in parquet_files:
        window = pf.stem
        log.info("=" * 60)
        log.info("Window: %s", window)

        df = pd.read_parquet(pf)

        # Validate required columns
        missing = set(COORD_COLS) - set(df.columns)
        if missing:
            log.error("  %s missing columns %s — re-run Stage 2.", pf.name, missing)
            continue

        coords = df[COORD_COLS].to_numpy(dtype=float)
        n = len(coords)
        log.info("  Loaded %d rows", n)

        # Determine k
        if fixed_k is not None:
            # User pinned k — skip sweep, go straight to fitting
            selected_k = fixed_k
            log.info("  Using fixed k=%d (--k override)", selected_k)

            # Still compute inertia/silhouette for the single k so we can log it
            ks, inertias, silhouettes = sweep_k(
                coords, k_min=selected_k, k_max=selected_k,
                silhouette_sample=silhouette_sample,
                random_state=random_state,
            )
        else:
            # Clamp k_max to dataset size - 1
            effective_k_max = min(k_max, n - 1)
            if effective_k_max < k_min:
                log.warning("  Dataset too small for k sweep — using k=%d", k_min)
                selected_k = k_min
                ks, inertias, silhouettes = [k_min], [0.0], [float("nan")]
            else:
                log.info("  Sweeping k=%d … %d", k_min, effective_k_max)
                ks, inertias, silhouettes = sweep_k(
                    coords,
                    k_min=k_min,
                    k_max=effective_k_max,
                    silhouette_sample=silhouette_sample,
                    random_state=random_state,
                )

                if k_select == "silhouette":
                    selected_k = select_k_silhouette(ks, silhouettes)
                    log.info("  Auto-selected k=%d via silhouette", selected_k)
                else:
                    selected_k = select_k_elbow(ks, inertias)
                    log.info("  Auto-selected k=%d via elbow (knee)", selected_k)

                # Save sweep plot
                plot_path = plotdir / f"kmeans_sweep_{window}.png"
                plot_sweep(
                    ks=ks,
                    inertias=inertias,
                    silhouettes=silhouettes,
                    selected_k=selected_k,
                    window=window,
                    k_select=k_select,
                    out_path=plot_path,
                )

        # Fit final model
        log.info("  Fitting KMeans  k=%d  n=%d", selected_k, n)
        df = fit_kmeans(df, k=selected_k, random_state=random_state)

        # Stats
        stats = log_kmeans_stats(window, df, selected_k)
        all_stats.append(stats)

        # Write output
        out_path = outdir / f"{window}.parquet"
        df.to_parquet(out_path, index=False, compression="snappy")
        size_mb = out_path.stat().st_size / 1e6
        log.info("  Saved → %s  (%.1f MB)", out_path, size_mb)

    # Summary table
    log.info("=" * 60)
    log.info("KMEANS CLUSTERING SUMMARY")
    log.info("  %-16s  %8s  %6s  %10s  %s",
             "Window", "Rows", "k", "Noise (%)", "Largest cluster")
    log.info("  " + "-" * 60)
    for s in all_stats:
        log.info(
            "  %-16s  %8d  %6d  %9.1f%%  %d",
            s["window"], s["total_rows"], s["n_clusters"],
            s["noise_pct"], s["largest_cluster"],
        )
    log.info("=" * 60)

    return all_stats


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="kmeans_model",
        description=(
            "Stage 3b — KMeans baseline clustering.\n"
            "Sweeps k via elbow/silhouette, fits the best k per window,\n"
            "and writes output in the same format as dbscan_model.py."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--indir", "-i",
        default="data/processed/features",
        metavar="DIR",
        help="Directory of per-window feature Parquet files (Stage 2 output).",
    )
    parser.add_argument(
        "--outdir", "-o",
        default="data/processed/clustered_kmeans",
        metavar="DIR",
        help="Directory to write labelled Parquet files (default: data/processed/clustered_kmeans).",
    )
    parser.add_argument(
        "--plotdir",
        default="reports",
        metavar="DIR",
        help="Directory to save sweep PNG plots (default: reports/).",
    )
    parser.add_argument(
        "--k-min",
        type=int,
        default=2,
        metavar="INT",
        help="Minimum k for sweep (default: 2).",
    )
    parser.add_argument(
        "--k-max",
        type=int,
        default=20,
        metavar="INT",
        help="Maximum k for sweep (default: 20).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        metavar="INT",
        help="Fix k directly, skipping the sweep (overrides --k-min/--k-max).",
    )
    parser.add_argument(
        "--k-select",
        choices=["elbow", "silhouette"],
        default="elbow",
        help="Criterion for automatic k selection (default: elbow).",
    )
    parser.add_argument(
        "--silhouette-sample",
        type=int,
        default=SILHOUETTE_SAMPLE,
        metavar="INT",
        help=f"Max rows used for silhouette computation (default: {SILHOUETTE_SAMPLE}).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        metavar="INT",
        help="Random seed for KMeans (default: 42).",
    )
    parser.add_argument(
        "--windows",
        nargs="+",
        default=None,
        metavar="WINDOW",
        help="Only process these windows (space-separated). Default: all.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_pipeline(
        indir=Path(args.indir),
        outdir=Path(args.outdir),
        plotdir=Path(args.plotdir),
        k_min=args.k_min,
        k_max=args.k_max,
        fixed_k=args.k,
        k_select=args.k_select,
        windows=args.windows,
        silhouette_sample=args.silhouette_sample,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
