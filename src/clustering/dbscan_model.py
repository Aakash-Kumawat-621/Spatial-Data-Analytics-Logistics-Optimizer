"""
Stage 3a — DBSCAN Clustering
==============================
Runs sklearn DBSCAN with metric='haversine' and algorithm='ball_tree'
on pickup coordinates (in radians) for each time-window batch separately.

Why per-window batching?
-------------------------
- Real demand hotspots shift by time of day.  Clustering all 2.5M points
  at once would mix morning and evening demand into the same "cluster",
  obscuring the temporal signal entirely.
- Per-batch sizing also keeps memory bounded and makes DBSCAN tractable
  on laptop hardware without Dask.

eps / min_samples
-----------------
eps is specified in km and converted internally:
    eps_rad = eps_km / 6371   (haversine metric expects radians)

Run tune_eps_minpts.py first to read the suggested values from the
elbow plots, then pass them here via --eps-km / --min-samples.

Defaults:
    eps_km      = 0.15 km  (150 m neighbourhood radius — typical urban block)
    min_samples = 10        (at least 10 pickups in 150 m to form a cluster)

Output columns added to the parquet
-------------------------------------
    cluster_label  (int)  — DBSCAN label; -1 = noise
    is_noise       (bool) — convenience flag, True when cluster_label == -1

Output location
---------------
    data/processed/clustered/<window>.parquet

Logged per window
-----------------
    • Total rows
    • Number of valid clusters (labels ≥ 0)
    • Noise-point count and percentage
    • Largest cluster size

Usage
-----
    python -m src.clustering.dbscan_model \\
        --indir    data/processed/features \\
        --outdir   data/processed/clustered \\
        --eps-km   0.15 \\
        --min-samples 10

    # Different eps per window (pass a comma-separated JSON-ish string
    # or just run separately with different values):
    python -m src.clustering.dbscan_model --eps-km 0.12 --min-samples 8

    # Only process specific windows:
    python -m src.clustering.dbscan_model --windows morning_rush evening_rush
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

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


# ---------------------------------------------------------------------------
# DBSCAN runner
# ---------------------------------------------------------------------------

def run_dbscan_on_window(
    df: pd.DataFrame,
    eps_km: float,
    min_samples: int,
) -> pd.DataFrame:
    """
    Run DBSCAN on the pickup coordinates in *df* and append cluster columns.

    Parameters
    ----------
    df          : Feature-engineered DataFrame containing pickup_lat_rad and
                  pickup_lon_rad.
    eps_km      : Neighbourhood radius in kilometres.
    min_samples : Minimum points in eps-neighbourhood to form a core point.

    Returns
    -------
    DataFrame with two new columns:
        ``cluster_label`` (int)  — DBSCAN label, -1 = noise
        ``is_noise``      (bool) — True when label == -1
    """
    eps_rad = eps_km / EARTH_RADIUS_KM

    # DBSCAN with haversine requires inputs in radians and ball_tree algorithm
    coords = df[["pickup_lat_rad", "pickup_lon_rad"]].to_numpy(dtype=float)

    log.info(
        "  DBSCAN fit: eps=%.4f km (%.6f rad)  min_samples=%d  n_points=%d",
        eps_km, eps_rad, min_samples, len(coords),
    )

    db = DBSCAN(
        eps=eps_rad,
        min_samples=min_samples,
        metric="haversine",
        algorithm="ball_tree",
        n_jobs=-1,
    )
    labels = db.fit_predict(coords)

    df = df.copy()
    df["cluster_label"] = labels.astype(np.int32)
    df["is_noise"]      = labels == -1
    return df


# ---------------------------------------------------------------------------
# Stats & logging
# ---------------------------------------------------------------------------

def log_cluster_stats(window: str, df: pd.DataFrame) -> dict:
    """
    Compute and log cluster statistics for one time window.

    Returns a stats dict suitable for the summary table.
    """
    labels      = df["cluster_label"]
    total       = len(labels)
    noise_count = int((labels == -1).sum())
    noise_pct   = noise_count / total * 100 if total else 0.0
    n_clusters  = int(labels[labels >= 0].nunique())

    # Largest cluster by row count (excluding noise)
    if n_clusters > 0:
        largest_cluster = int(
            df[df["cluster_label"] >= 0]["cluster_label"]
            .value_counts()
            .iloc[0]
        )
    else:
        largest_cluster = 0

    log.info("  ┌─ Cluster summary for window: %s", window)
    log.info("  │  Total rows        : %d", total)
    log.info("  │  Clusters found    : %d", n_clusters)
    log.info("  │  Noise points      : %d  (%.1f%%)", noise_count, noise_pct)
    log.info("  │  Largest cluster   : %d rows", largest_cluster)
    log.info("  └─")

    return {
        "window":          window,
        "total_rows":      total,
        "n_clusters":      n_clusters,
        "noise_count":     noise_count,
        "noise_pct":       round(noise_pct, 2),
        "largest_cluster": largest_cluster,
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    indir: Path,
    outdir: Path,
    eps_km: float,
    min_samples: int,
    windows: list[str] | None,
    eps_per_window: dict[str, float] | None,
) -> list[dict]:
    """
    Load every window parquet from *indir*, run DBSCAN, and write results
    to *outdir*.

    Parameters
    ----------
    indir           : Directory containing per-window feature Parquet files.
    outdir          : Destination for clustered Parquet files.
    eps_km          : Default eps in km (overridden per window by eps_per_window).
    min_samples     : DBSCAN min_samples.
    windows         : Subset of window names to process, or None for all.
    eps_per_window  : Optional dict mapping window name → specific eps_km.

    Returns
    -------
    List of per-window stats dicts.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    eps_per_window = eps_per_window or {}

    # Discover input files, sorted by canonical window order
    parquet_files = sorted(indir.glob("*.parquet"))
    if not parquet_files:
        log.error("No Parquet files found in %s — run Stage 2 first.", indir)
        sys.exit(1)

    def _sort_key(p: Path) -> int:
        try:
            return WINDOW_ORDER.index(p.stem)
        except ValueError:
            return 99

    parquet_files = sorted(parquet_files, key=_sort_key)

    # Filter to requested windows
    if windows:
        parquet_files = [p for p in parquet_files if p.stem in windows]
        if not parquet_files:
            log.error("None of the requested windows found in %s.", indir)
            sys.exit(1)

    all_stats: list[dict] = []

    for pf in parquet_files:
        window = pf.stem
        log.info("=" * 60)
        log.info("Processing window: %s  (%s)", window, pf.name)

        # Validate columns
        df = pd.read_parquet(pf)
        required = {"pickup_lat_rad", "pickup_lon_rad"}
        missing  = required - set(df.columns)
        if missing:
            log.error(
                "  %s is missing columns: %s  — re-run Stage 2.", pf.name, missing
            )
            continue

        # Per-window eps override from tuning
        window_eps_km = eps_per_window.get(window, eps_km)
        if window in eps_per_window:
            log.info(
                "  Using per-window eps_km=%.4f for %s (from --eps-config)",
                window_eps_km, window,
            )

        # Run DBSCAN
        df = run_dbscan_on_window(df, eps_km=window_eps_km, min_samples=min_samples)

        # Log stats
        stats = log_cluster_stats(window, df)
        all_stats.append(stats)

        # Write output
        out_path = outdir / f"{window}.parquet"
        df.to_parquet(out_path, index=False, compression="snappy")
        size_mb = out_path.stat().st_size / 1e6
        log.info("  Saved → %s  (%.1f MB)", out_path, size_mb)

    # Final summary table
    log.info("=" * 60)
    log.info("DBSCAN CLUSTERING SUMMARY")
    log.info(
        "  %-16s  %8s  %9s  %10s  %10s  %s",
        "Window", "Rows", "Clusters", "Noise (#)", "Noise (%)", "Largest cluster"
    )
    log.info("  " + "-" * 72)
    for s in all_stats:
        log.info(
            "  %-16s  %8d  %9d  %10d  %9.1f%%  %d",
            s["window"], s["total_rows"], s["n_clusters"],
            s["noise_count"], s["noise_pct"], s["largest_cluster"],
        )
    log.info("=" * 60)

    return all_stats


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dbscan_model",
        description=(
            "Stage 3a — DBSCAN clustering on per-time-window trip pickup data.\n"
            "Reads feature Parquet files, adds cluster_label / is_noise columns,\n"
            "and writes output to --outdir."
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
        default="data/processed/clustered",
        metavar="DIR",
        help="Directory to write clustered Parquet files (default: data/processed/clustered).",
    )
    parser.add_argument(
        "--eps-km",
        type=float,
        default=0.15,
        metavar="FLOAT",
        help=(
            "DBSCAN neighbourhood radius in kilometres (default: 0.15 = 150 m).  "
            "Converted internally to radians.  "
            "Use tune_eps_minpts.py to choose this from the k-distance elbow plot."
        ),
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=10,
        metavar="INT",
        help=(
            "DBSCAN min_samples — minimum trip count within eps-neighbourhood "
            "to form a core point (default: 10)."
        ),
    )
    parser.add_argument(
        "--eps-config",
        type=str,
        default=None,
        metavar="JSON",
        help=(
            'JSON string or path to JSON file mapping window → eps_km.  '
            'Example: \'{"morning_rush": 0.12, "evening_rush": 0.18}\'.  '
            "Overrides --eps-km for specific windows."
        ),
    )
    parser.add_argument(
        "--windows",
        nargs="+",
        default=None,
        metavar="WINDOW",
        help=(
            "Process only these time windows (space-separated).  "
            "Default: all windows found in --indir."
        ),
    )
    return parser.parse_args()


def _load_eps_config(eps_config_arg: str | None) -> dict[str, float]:
    """Parse --eps-config: accepts a raw JSON string or a path to a JSON file."""
    if not eps_config_arg:
        return {}
    p = Path(eps_config_arg)
    if p.exists():
        return json.loads(p.read_text())
    try:
        return json.loads(eps_config_arg)
    except json.JSONDecodeError as exc:
        log.error("Could not parse --eps-config: %s", exc)
        sys.exit(1)


def main() -> None:
    args = _parse_args()
    eps_per_window = _load_eps_config(args.eps_config)

    run_pipeline(
        indir=Path(args.indir),
        outdir=Path(args.outdir),
        eps_km=args.eps_km,
        min_samples=args.min_samples,
        windows=args.windows,
        eps_per_window=eps_per_window,
    )


if __name__ == "__main__":
    main()
