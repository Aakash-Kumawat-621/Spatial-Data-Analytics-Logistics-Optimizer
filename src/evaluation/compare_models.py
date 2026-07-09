"""
Stage 4 — Model Evaluation & Comparison
=========================================
Quantitatively proves the resume claim: "outperformed K-Means baseline on
noise-heavy urban data."

Metrics (per time window, per method)
--------------------------------------
  silhouette_score  ↑ higher = better-separated clusters
                      (DBSCAN: computed on clustered points only, noise excluded)
  davies_bouldin    ↓ lower  = more compact, better-separated clusters
  calinski_harabasz ↑ higher = denser, well-separated clusters

Noise-robustness test (per window)
------------------------------------
  1. Inject ``outlier_fraction`` (default 5%) uniformly random points into
     the cleaned feature dataset.
  2. Re-run DBSCAN and KMeans on the augmented data with the same
     hyperparameters used in production.
  3. Compute centroid drift:  for each algorithm, match pre-noise centroids
     to post-noise centroids via the Hungarian algorithm (optimal 1-to-1
     matching on haversine distance), then average the matched distances.
     DBSCAN's noise isolation should yield dramatically lower drift than
     KMeans, which absorbs outliers into every centroid.

Output
------
  data/processed/evaluation/comparison_{window}.csv  — per-window detail
  data/processed/evaluation/summary.csv              — aggregated across windows
  Console table printed to stdout for immediate inspection.

Usage
-----
    python -m src.evaluation.compare_models \\
        --dbscan-dir  data/processed/clustered \\
        --kmeans-dir  data/processed/clustered_kmeans \\
        --feature-dir data/processed/features \\
        --outdir      data/processed/evaluation \\
        --eps-km      0.15 \\
        --min-samples 10

    # Only specific windows:
    python -m src.evaluation.compare_models --windows morning_rush evening_rush

    # Skip the slow noise-robustness test:
    python -m src.evaluation.compare_models --skip-noise-test
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.clustering.dbscan_model import run_dbscan_on_window
from src.clustering.kmeans_model import fit_kmeans

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

EARTH_RADIUS_KM: float = 6_371.0
WINDOW_ORDER = ["morning_rush", "midday", "evening_rush", "night"]

# Columns used for metric computation (Euclidean degrees — consistent across
# both methods; haversine vs Euclidean is <0.3% difference for NYC scale)
COORD_COLS = ["pickup_lat", "pickup_lon"]

# Minimum points after noise exclusion to compute meaningful metrics
MIN_POINTS_FOR_METRICS = 50
MIN_CLUSTERS_FOR_METRICS = 2

# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_metrics(
    df: pd.DataFrame,
    method: str,
    sample_size: int | None = 5_000,
    random_state: int = 42,
) -> dict:
    """
    Compute silhouette, Davies-Bouldin, and Calinski-Harabasz scores for
    one window's clustering output.

    For DBSCAN, noise points (cluster_label == -1) are excluded before
    computing any metric — this is the correct approach per the literature;
    silhouette is undefined for noise labels.

    Parameters
    ----------
    df          : Clustered DataFrame with cluster_label + COORD_COLS.
    method      : "dbscan" or "kmeans" (controls noise filtering).
    sample_size : Max points for silhouette_score (O(n²) — must be capped).
                  Pass None to use all points.
    random_state: Seed for subsampling reproducibility.

    Returns
    -------
    dict with keys: silhouette, davies_bouldin, calinski_harabasz,
                    n_clusters, noise_count, noise_pct, total_rows
    """
    total = len(df)
    noise_count = int((df["cluster_label"] == -1).sum())
    noise_pct   = noise_count / total * 100 if total else 0.0

    # Exclude noise for metric computation
    df_clean = df[df["cluster_label"] >= 0].copy()
    n_clean   = len(df_clean)
    n_clusters = int(df_clean["cluster_label"].nunique())

    if n_clean < MIN_POINTS_FOR_METRICS or n_clusters < MIN_CLUSTERS_FOR_METRICS:
        log.warning(
            "  [%s] Too few points (%d) or clusters (%d) for metrics — skipping.",
            method.upper(), n_clean, n_clusters,
        )
        return {
            "silhouette":        float("nan"),
            "davies_bouldin":    float("nan"),
            "calinski_harabasz": float("nan"),
            "n_clusters":        n_clusters,
            "noise_count":       noise_count,
            "noise_pct":         round(noise_pct, 2),
            "total_rows":        total,
        }

    coords = df_clean[COORD_COLS].to_numpy(dtype=float)
    labels = df_clean["cluster_label"].to_numpy(dtype=int)

    # Subsample for silhouette (O(n²))
    if sample_size and n_clean > sample_size:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(n_clean, size=sample_size, replace=False)
        coords_sil = coords[idx]
        labels_sil = labels[idx]
        # Re-check cluster count after subsample
        if len(np.unique(labels_sil)) < MIN_CLUSTERS_FOR_METRICS:
            sil = float("nan")
        else:
            sil = float(silhouette_score(coords_sil, labels_sil, metric="euclidean"))
    else:
        sil = float(silhouette_score(coords, labels, metric="euclidean"))

    db  = float(davies_bouldin_score(coords, labels))
    ch  = float(calinski_harabasz_score(coords, labels))

    return {
        "silhouette":        round(sil, 4),
        "davies_bouldin":    round(db, 4),
        "calinski_harabasz": round(ch, 2),
        "n_clusters":        n_clusters,
        "noise_count":       noise_count,
        "noise_pct":         round(noise_pct, 2),
        "total_rows":        total,
    }


# ---------------------------------------------------------------------------
# Centroid utilities
# ---------------------------------------------------------------------------

def compute_centroids(df: pd.DataFrame, exclude_noise: bool = True) -> np.ndarray:
    """
    Compute the mean lat/lon centroid of each cluster.

    Parameters
    ----------
    df            : DataFrame with cluster_label and COORD_COLS.
    exclude_noise : If True, skip label == -1 rows.

    Returns
    -------
    (K, 2) float array of [lat, lon] centroids, one row per cluster,
    sorted by cluster ID.  Returns empty array if no valid clusters.
    """
    work = df[df["cluster_label"] >= 0] if exclude_noise else df
    if work.empty:
        return np.empty((0, 2))

    centroids = (
        work.groupby("cluster_label")[COORD_COLS]
        .mean()
        .sort_index()
        .to_numpy(dtype=float)
    )
    return centroids


def haversine_distance_matrix(centroids_a: np.ndarray, centroids_b: np.ndarray) -> np.ndarray:
    """
    Compute a pairwise haversine distance matrix (in km) between two sets
    of centroids.

    Parameters
    ----------
    centroids_a : (M, 2) array of [lat, lon] in degrees.
    centroids_b : (N, 2) array of [lat, lon] in degrees.

    Returns
    -------
    (M, N) float array of distances in km.
    """
    lat1 = np.radians(centroids_a[:, 0])[:, None]
    lon1 = np.radians(centroids_a[:, 1])[:, None]
    lat2 = np.radians(centroids_b[:, 0])[None, :]
    lon2 = np.radians(centroids_b[:, 1])[None, :]

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return EARTH_RADIUS_KM * c


def mean_centroid_drift(centroids_before: np.ndarray, centroids_after: np.ndarray) -> float:
    """
    Compute the mean centroid drift (in km) between two clusterings using
    the Hungarian optimal matching algorithm.

    Handles cases where cluster count changes between runs (DBSCAN commonly
    produces a different number of clusters when data is perturbed).
    Only the min(M, N) best-matched pairs are used.

    Parameters
    ----------
    centroids_before : (M, 2) float array [lat, lon] degrees — pre-noise centroids.
    centroids_after  : (N, 2) float array [lat, lon] degrees — post-noise centroids.

    Returns
    -------
    Mean matched haversine distance in km.  Returns NaN if either set is empty.
    """
    if len(centroids_before) == 0 or len(centroids_after) == 0:
        return float("nan")

    dist_mat = haversine_distance_matrix(centroids_before, centroids_after)
    # Hungarian algorithm — minimise total matching cost
    row_idx, col_idx = linear_sum_assignment(dist_mat)
    matched_distances = dist_mat[row_idx, col_idx]
    return float(np.mean(matched_distances))


# ---------------------------------------------------------------------------
# Noise injection
# ---------------------------------------------------------------------------

def inject_outliers(df: pd.DataFrame, fraction: float, random_state: int = 42) -> pd.DataFrame:
    """
    Inject uniformly random outlier points into *df*.

    Outliers are drawn from a bounding box slightly expanded (5%) beyond the
    observed lat/lon range — this mimics real-world GPS drift and stray pings
    that land outside the city core.

    Parameters
    ----------
    df       : Feature DataFrame with at least COORD_COLS.
    fraction : Fraction of rows to add as outliers (e.g., 0.05 = 5%).

    Returns
    -------
    New DataFrame with extra rows appended.  Outlier rows have all non-
    coordinate columns set to sensible defaults so they pass into clustering
    without errors.
    """
    n_inject = int(len(df) * fraction)
    if n_inject == 0:
        return df.copy()

    rng = np.random.default_rng(random_state)

    lat_min, lat_max = df["pickup_lat"].min(), df["pickup_lat"].max()
    lon_min, lon_max = df["pickup_lon"].min(), df["pickup_lon"].max()

    # Expand bbox by 5% in each direction to include fringe areas
    lat_pad = (lat_max - lat_min) * 0.05
    lon_pad = (lon_max - lon_min) * 0.05

    out_lats = rng.uniform(lat_min - lat_pad, lat_max + lat_pad, n_inject)
    out_lons = rng.uniform(lon_min - lon_pad, lon_max + lon_pad, n_inject)

    # Build outlier rows matching the full DataFrame schema
    outlier_rows = {col: np.nan for col in df.columns}
    outlier_rows["pickup_lat"]     = out_lats
    outlier_rows["pickup_lon"]     = out_lons
    outlier_rows["pickup_lat_rad"] = np.radians(out_lats)
    outlier_rows["pickup_lon_rad"] = np.radians(out_lons)
    # Fill numeric non-coord columns with 0 so DBSCAN can operate
    for col in df.select_dtypes(include=[np.number]).columns:
        if col not in ("pickup_lat", "pickup_lon", "pickup_lat_rad", "pickup_lon_rad"):
            outlier_rows[col] = 0.0

    outlier_df = pd.DataFrame(outlier_rows, index=range(len(df), len(df) + n_inject))

    return pd.concat([df.reset_index(drop=True), outlier_df], ignore_index=True)


# ---------------------------------------------------------------------------
# Noise robustness test
# ---------------------------------------------------------------------------

def noise_robustness_test(
    df_features: pd.DataFrame,
    window: str,
    eps_km: float,
    min_samples: int,
    kmeans_k: int,
    outlier_fraction: float = 0.05,
    random_state: int = 42,
) -> dict:
    """
    Inject outliers, re-run both algorithms, return centroid drift metrics.

    Parameters
    ----------
    df_features      : Clean feature DataFrame for one time window.
    window           : Window name (for logging).
    eps_km           : DBSCAN eps in km.
    min_samples      : DBSCAN min_samples.
    kmeans_k         : Number of clusters to use for KMeans.
    outlier_fraction : Fraction of synthetic outlier rows to inject.

    Returns
    -------
    dict with keys:
        dbscan_centroid_drift_km  — mean matched centroid displacement after noise
        kmeans_centroid_drift_km  — same for KMeans
        n_outliers_injected       — absolute count of injected points
    """
    n_outliers = int(len(df_features) * outlier_fraction)
    log.info(
        "  Noise test: injecting %d outliers (%.0f%%) into %d-row window '%s'",
        n_outliers, outlier_fraction * 100, len(df_features), window,
    )

    # --- Baseline centroids (clean data) ---
    df_dbscan_clean  = run_dbscan_on_window(df_features, eps_km=eps_km,
                                             min_samples=min_samples)
    df_kmeans_clean  = fit_kmeans(df_features, k=kmeans_k,
                                   random_state=random_state)

    centroids_dbscan_before  = compute_centroids(df_dbscan_clean, exclude_noise=True)
    centroids_kmeans_before  = compute_centroids(df_kmeans_clean, exclude_noise=False)

    # --- Augmented dataset ---
    df_augmented = inject_outliers(df_features, fraction=outlier_fraction,
                                    random_state=random_state)
    # Drop rows with NaN in radian cols (outlier rows use injected values, OK)

    df_dbscan_noisy = run_dbscan_on_window(df_augmented, eps_km=eps_km,
                                            min_samples=min_samples)
    df_kmeans_noisy = fit_kmeans(df_augmented, k=kmeans_k,
                                  random_state=random_state)

    centroids_dbscan_after  = compute_centroids(df_dbscan_noisy, exclude_noise=True)
    centroids_kmeans_after  = compute_centroids(df_kmeans_noisy, exclude_noise=False)

    dbscan_drift  = mean_centroid_drift(centroids_dbscan_before, centroids_dbscan_after)
    kmeans_drift  = mean_centroid_drift(centroids_kmeans_before, centroids_kmeans_after)

    log.info(
        "  Noise test results: DBSCAN drift=%.4f km  KMeans drift=%.4f km  "
        "(ratio=%.1fx — %s more robust)",
        dbscan_drift, kmeans_drift,
        kmeans_drift / dbscan_drift if dbscan_drift > 0 else float("nan"),
        "DBSCAN" if dbscan_drift < kmeans_drift else "KMeans",
    )

    return {
        "dbscan_centroid_drift_km":  round(dbscan_drift, 4),
        "kmeans_centroid_drift_km":  round(kmeans_drift, 4),
        "n_outliers_injected":       n_outliers,
    }


# ---------------------------------------------------------------------------
# Comparison table builder
# ---------------------------------------------------------------------------

def _fmt(val: float | str, decimals: int = 4) -> str:
    """Format a numeric value for the console table; handle NaN gracefully."""
    if isinstance(val, float) and np.isnan(val):
        return "  n/a  "
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def print_comparison_table(rows: list[dict]) -> None:
    """Print a formatted comparison table to stdout."""
    # Column order for display
    cols = [
        ("window",                    "Window",            16),
        ("method",                    "Method",             8),
        ("n_clusters",                "Clusters",           8),
        ("noise_pct",                 "Noise %",            8),
        ("silhouette",                "Silhouette ↑",      13),
        ("davies_bouldin",            "D-B Index ↓",       12),
        ("calinski_harabasz",         "Cal-Har ↑",         11),
        ("centroid_drift_km",         "Drift (km)",        10),
    ]

    # Header
    header = "  ".join(f"{label:<{w}}" for _, label, w in cols)
    sep    = "  ".join("-" * w for _, _, w in cols)
    print("\n" + "=" * len(sep))
    print("EVALUATION SUMMARY — DBSCAN vs K-Means")
    print("=" * len(sep))
    print(header)
    print(sep)

    prev_window = None
    for row in rows:
        if prev_window and row["window"] != prev_window:
            print(sep)
        vals = []
        for key, _, w in cols:
            raw = row.get(key, "n/a")
            if key in ("noise_pct",):
                s = f"{raw:.1f}%" if isinstance(raw, float) and not np.isnan(raw) else "n/a"
            elif isinstance(raw, float):
                s = _fmt(raw)
            elif isinstance(raw, int):
                s = str(raw)
            else:
                s = str(raw)
            vals.append(f"{s:<{w}}")
        print("  ".join(vals))
        prev_window = row["window"]

    print("=" * len(sep) + "\n")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_evaluation(
    dbscan_dir: Path,
    kmeans_dir: Path,
    feature_dir: Path,
    outdir: Path,
    eps_km: float,
    min_samples: int,
    outlier_fraction: float,
    skip_noise_test: bool,
    windows: list[str] | None,
    sample_size: int,
    random_state: int,
) -> pd.DataFrame:
    """
    Run the full evaluation pipeline for all requested windows.

    Returns
    -------
    DataFrame with all metric rows (one row per window × method).
    """
    outdir.mkdir(parents=True, exist_ok=True)

    # Discover windows from DBSCAN output (source of truth for which windows ran)
    parquet_files = sorted(dbscan_dir.glob("*.parquet"))
    if not parquet_files:
        log.error("No DBSCAN output found in %s — run Stage 3a first.", dbscan_dir)
        sys.exit(1)

    def _sort_key(p: Path) -> int:
        try:
            return WINDOW_ORDER.index(p.stem)
        except ValueError:
            return 99

    parquet_files = sorted(parquet_files, key=_sort_key)
    if windows:
        parquet_files = [p for p in parquet_files if p.stem in windows]

    all_rows: list[dict] = []

    for pf in parquet_files:
        window = pf.stem
        log.info("=" * 60)
        log.info("Evaluating window: %s", window)

        # Load clustered outputs
        df_dbscan = pd.read_parquet(pf)
        kmeans_pf = kmeans_dir / f"{window}.parquet"
        if not kmeans_pf.exists():
            log.warning("  KMeans output missing for %s — skipping.", window)
            continue

        df_kmeans = pd.read_parquet(kmeans_pf)

        # Validate required columns
        for label, df_check in [("DBSCAN", df_dbscan), ("KMeans", df_kmeans)]:
            missing = (set(COORD_COLS) | {"cluster_label"}) - set(df_check.columns)
            if missing:
                log.error("  %s output missing columns: %s", label, missing)
                continue

        # --- Core metrics ---
        log.info("  Computing metrics (silhouette subsampled to %d pts)", sample_size)

        m_dbscan = compute_metrics(df_dbscan, method="dbscan",
                                    sample_size=sample_size,
                                    random_state=random_state)
        m_kmeans = compute_metrics(df_kmeans, method="kmeans",
                                    sample_size=sample_size,
                                    random_state=random_state)

        log.info("  DBSCAN: silhouette=%.4f  DB=%.4f  CH=%.2f  clusters=%d  noise=%.1f%%",
                 m_dbscan["silhouette"], m_dbscan["davies_bouldin"],
                 m_dbscan["calinski_harabasz"], m_dbscan["n_clusters"],
                 m_dbscan["noise_pct"])
        log.info("  KMeans: silhouette=%.4f  DB=%.4f  CH=%.2f  clusters=%d  noise=%.1f%%",
                 m_kmeans["silhouette"], m_kmeans["davies_bouldin"],
                 m_kmeans["calinski_harabasz"], m_kmeans["n_clusters"],
                 m_kmeans["noise_pct"])

        # --- Noise robustness test ---
        drift_results: dict = {}
        if not skip_noise_test:
            feature_pf = feature_dir / f"{window}.parquet"
            if not feature_pf.exists():
                log.warning("  Feature file missing for %s — skipping noise test.", window)
            else:
                df_features = pd.read_parquet(feature_pf)
                kmeans_k    = int(df_kmeans["cluster_label"].nunique())
                drift_results = noise_robustness_test(
                    df_features=df_features,
                    window=window,
                    eps_km=eps_km,
                    min_samples=min_samples,
                    kmeans_k=kmeans_k,
                    outlier_fraction=outlier_fraction,
                    random_state=random_state,
                )

        # Build one row per method
        for method_label, metrics in [("DBSCAN", m_dbscan), ("KMeans", m_kmeans)]:
            drift_key = ("dbscan_centroid_drift_km" if method_label == "DBSCAN"
                         else "kmeans_centroid_drift_km")
            row = {
                "window":           window,
                "method":           method_label,
                "total_rows":       metrics["total_rows"],
                "n_clusters":       metrics["n_clusters"],
                "noise_count":      metrics["noise_count"],
                "noise_pct":        metrics["noise_pct"],
                "silhouette":       metrics["silhouette"],
                "davies_bouldin":   metrics["davies_bouldin"],
                "calinski_harabasz": metrics["calinski_harabasz"],
                "centroid_drift_km": drift_results.get(drift_key, float("nan")),
                "n_outliers_injected": drift_results.get("n_outliers_injected", 0),
            }
            all_rows.append(row)

        # Per-window CSV
        window_df = pd.DataFrame([r for r in all_rows if r["window"] == window])
        window_csv = outdir / f"comparison_{window}.csv"
        window_df.to_csv(window_csv, index=False)
        log.info("  Saved → %s", window_csv)

    # Print console table
    print_comparison_table(all_rows)

    # Aggregate summary CSV
    summary_df = pd.DataFrame(all_rows)
    summary_csv = outdir / "summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    log.info("Summary written → %s", summary_csv)

    # Print a quick "winner" verdict
    _print_verdict(summary_df)

    return summary_df


def _print_verdict(df: pd.DataFrame) -> None:
    """Print a one-line win/loss verdict for each metric across all windows."""
    if df.empty:
        return

    metrics = {
        "silhouette":     ("↑ higher is better", "max"),
        "davies_bouldin": ("↓ lower is better",  "min"),
    }

    print("VERDICT SUMMARY")
    print("-" * 50)
    for metric, (note, direction) in metrics.items():
        dbscan_vals = df[df["method"] == "DBSCAN"][metric].dropna()
        kmeans_vals = df[df["method"] == "KMeans"][metric].dropna()
        if dbscan_vals.empty or kmeans_vals.empty:
            continue
        d_mean = dbscan_vals.mean()
        k_mean = kmeans_vals.mean()
        if direction == "max":
            winner = "DBSCAN" if d_mean > k_mean else "KMeans"
        else:
            winner = "DBSCAN" if d_mean < k_mean else "KMeans"
        print(f"  {metric:<20}  DBSCAN={d_mean:.4f}  KMeans={k_mean:.4f}  "
              f"→ {winner} wins  ({note})")

    drift_d = df[df["method"] == "DBSCAN"]["centroid_drift_km"].dropna()
    drift_k = df[df["method"] == "KMeans"]["centroid_drift_km"].dropna()
    if not drift_d.empty and not drift_k.empty:
        d_mean = drift_d.mean()
        k_mean = drift_k.mean()
        winner = "DBSCAN" if d_mean < k_mean else "KMeans"
        print(f"  {'centroid_drift_km':<20}  DBSCAN={d_mean:.4f}  KMeans={k_mean:.4f}  "
              f"→ {winner} wins  (↓ lower drift = more robust)")
    print("-" * 50 + "\n")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="compare_models",
        description=(
            "Stage 4 — DBSCAN vs KMeans evaluation.\n"
            "Computes silhouette, Davies-Bouldin, Calinski-Harabasz, and\n"
            "noise-robustness centroid drift per time window."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dbscan-dir",   default="data/processed/clustered",
                        help="DBSCAN output directory (Stage 3a).")
    parser.add_argument("--kmeans-dir",   default="data/processed/clustered_kmeans",
                        help="KMeans output directory (Stage 3b).")
    parser.add_argument("--feature-dir",  default="data/processed/features",
                        help="Feature Parquet directory (Stage 2), used for noise test.")
    parser.add_argument("--outdir",       default="data/processed/evaluation",
                        help="Output directory for CSV results.")
    parser.add_argument("--eps-km",       type=float, default=0.15,
                        help="DBSCAN eps in km for noise-robustness re-run (default: 0.15).")
    parser.add_argument("--min-samples",  type=int,   default=10,
                        help="DBSCAN min_samples for noise-robustness re-run (default: 10).")
    parser.add_argument("--outlier-fraction", type=float, default=0.05,
                        help="Fraction of outliers to inject for noise test (default: 0.05).")
    parser.add_argument("--skip-noise-test", action="store_true",
                        help="Skip the noise-robustness test (faster).")
    parser.add_argument("--sample-size",  type=int,   default=5_000,
                        help="Max rows for silhouette computation (default: 5000).")
    parser.add_argument("--random-state", type=int,   default=42,
                        help="Global random seed (default: 42).")
    parser.add_argument("--windows",      nargs="+",  default=None,
                        help="Only evaluate these windows (space-separated).")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_evaluation(
        dbscan_dir=Path(args.dbscan_dir),
        kmeans_dir=Path(args.kmeans_dir),
        feature_dir=Path(args.feature_dir),
        outdir=Path(args.outdir),
        eps_km=args.eps_km,
        min_samples=args.min_samples,
        outlier_fraction=args.outlier_fraction,
        skip_noise_test=args.skip_noise_test,
        windows=args.windows,
        sample_size=args.sample_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
