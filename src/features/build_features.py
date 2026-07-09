"""
Stage 2 — Feature Engineering
==============================
Loads the cleaned interim Parquet produced by Stage 1, adds derived
features, segments the data into time windows, and writes one Parquet
file per window to ``data/processed/features/``.

Features added
--------------
- ``trip_distance_km``   – Haversine great-circle distance (pickup → dropoff).
- ``pickup_lat_rad``     – pickup_lat converted to radians (for DBSCAN haversine metric).
- ``pickup_lon_rad``     – pickup_lon converted to radians.
- ``time_window``        – Categorical label (one of the four windows below).

Time windows (spec §4, Stage 2)
--------------------------------
  morning_rush   07:00 – 09:59  (inclusive)
  midday         10:00 – 16:59
  evening_rush   17:00 – 19:59
  night          20:00 – 06:59  (wraps midnight)

Output
------
  data/processed/features/
  ├── morning_rush.parquet
  ├── midday.parquet
  ├── evening_rush.parquet
  └── night.parquet

Usage
-----
    python -m src.features.build_features \\
        --input  data/interim/cleaned.parquet \\
        --outdir data/processed/features

    # Custom output directory:
    python -m src.features.build_features \\
        --input data/interim/cleaned.parquet \\
        --outdir data/processed/features_v2
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EARTH_RADIUS_KM: float = 6_371.0

# Time-window definitions:  window_name → set of hours (0-23) it covers.
# Night spans two calendar-day segments, so we use all remaining hours.
TIME_WINDOWS: dict[str, list[int]] = {
    "morning_rush": list(range(7, 10)),        # 07, 08, 09
    "midday":       list(range(10, 17)),       # 10 … 16
    "evening_rush": list(range(17, 20)),       # 17, 18, 19
    "night":        list(range(20, 24)) + list(range(0, 7)),  # 20-23 + 00-06
}

# Build a reverse lookup: hour → window name (computed once at import time).
_HOUR_TO_WINDOW: dict[int, str] = {
    hour: window
    for window, hours in TIME_WINDOWS.items()
    for hour in hours
}

# ---------------------------------------------------------------------------
# Feature functions
# ---------------------------------------------------------------------------


def add_haversine_distance(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the great-circle distance in km between each trip's pickup and
    dropoff coordinates using the Haversine formula, and store it in a new
    ``trip_distance_km`` column.

    Rows where any coordinate is NaN produce NaN distance (not dropped here;
    callers may filter afterwards if needed).

    Parameters
    ----------
    df : DataFrame that must contain columns:
         pickup_lat, pickup_lon, dropoff_lat, dropoff_lon  (degrees, float)

    Returns
    -------
    DataFrame with ``trip_distance_km`` column appended.
    """
    lat1 = np.radians(df["pickup_lat"].to_numpy(dtype=float))
    lon1 = np.radians(df["pickup_lon"].to_numpy(dtype=float))
    lat2 = np.radians(df["dropoff_lat"].to_numpy(dtype=float))
    lon2 = np.radians(df["dropoff_lon"].to_numpy(dtype=float))

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))  # clip guards fp noise

    df = df.copy()
    df["trip_distance_km"] = EARTH_RADIUS_KM * c
    log.info(
        "  add_haversine_distance: trip_distance_km added  "
        "(mean=%.2f km, max=%.2f km)",
        df["trip_distance_km"].mean(),
        df["trip_distance_km"].max(),
    )
    return df


def add_radians_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert pickup lat/lon from degrees to radians and store as
    ``pickup_lat_rad`` and ``pickup_lon_rad``.

    These columns are consumed directly by scikit-learn's DBSCAN when
    ``metric='haversine'``, which expects inputs in radians.
    """
    df = df.copy()
    df["pickup_lat_rad"] = np.radians(df["pickup_lat"].to_numpy(dtype=float))
    df["pickup_lon_rad"] = np.radians(df["pickup_lon"].to_numpy(dtype=float))
    log.info("  add_radians_columns   : pickup_lat_rad, pickup_lon_rad added")
    return df


def add_time_window(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign each row to a named time window based on ``hour_of_day``.

    The mapping is defined by ``TIME_WINDOWS`` at the top of this module.
    Any hour not covered (shouldn't happen with 0-23) is labelled ``unknown``.
    """
    df = df.copy()
    df["time_window"] = df["hour_of_day"].map(_HOUR_TO_WINDOW).fillna("unknown")
    counts = df["time_window"].value_counts().to_dict()
    log.info("  add_time_window       : window distribution → %s", counts)
    return df


# ---------------------------------------------------------------------------
# Segmentation & persistence
# ---------------------------------------------------------------------------


def split_and_save(
    df: pd.DataFrame,
    outdir: Path,
    windows: list[str] | None = None,
) -> dict[str, int]:
    """
    Split *df* by ``time_window`` and write one Parquet file per window.

    Parameters
    ----------
    df     : Full feature-engineered DataFrame with a ``time_window`` column.
    outdir : Directory to write ``<window_name>.parquet`` files into.
    windows: Subset of window names to write.  Defaults to all four.

    Returns
    -------
    Dict mapping window name → row count written.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    windows = windows or list(TIME_WINDOWS.keys())
    results: dict[str, int] = {}

    for window in windows:
        subset = df[df["time_window"] == window].copy()
        out_path = outdir / f"{window}.parquet"
        subset.to_parquet(out_path, index=False, compression="snappy")
        size_mb = out_path.stat().st_size / 1e6
        log.info(
            "  %-14s → %8d rows  → %s  (%.1f MB)",
            window, len(subset), out_path.name, size_mb,
        )
        results[window] = len(subset)

    return results


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def run_pipeline(input_path: Path, outdir: Path) -> None:
    """
    Full Stage 2 pipeline:
      1. Load cleaned interim Parquet.
      2. Add haversine trip distance.
      3. Add pickup lat/lon in radians.
      4. Assign time windows.
      5. Split by window and write to *outdir*.
    """
    if not input_path.exists():
        log.error("Input file not found: %s", input_path)
        sys.exit(1)

    log.info("Loading cleaned data from: %s", input_path)
    df = pd.read_parquet(input_path)
    log.info("Loaded %d rows, %d columns", len(df), df.shape[1])

    # Validate required columns from Stage 1 output
    required = {"pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon", "hour_of_day"}
    missing = required - set(df.columns)
    if missing:
        log.error(
            "Input Parquet is missing required columns: %s\n"
            "Make sure you ran Stage 1 (load_and_clean.py) first.",
            sorted(missing),
        )
        sys.exit(1)

    # Feature steps
    log.info("Step 1/4 — Haversine trip distance")
    df = add_haversine_distance(df)

    log.info("Step 2/4 — Convert lat/lon to radians")
    df = add_radians_columns(df)

    log.info("Step 3/4 — Assign time windows")
    df = add_time_window(df)

    log.info("Step 4/4 — Split by time window and write Parquet files")
    row_counts = split_and_save(df, outdir)

    total_written = sum(row_counts.values())
    log.info("━" * 60)
    log.info("Feature engineering complete.")
    log.info("  Total rows           : %d", len(df))
    log.info("  Rows written (split) : %d", total_written)
    log.info("  Output directory     : %s", outdir)
    log.info("━" * 60)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="build_features",
        description=(
            "Stage 2 — Feature engineering for the Spatial Logistics Optimizer.\n"
            "Adds haversine distance, radian coordinates, time-window labels,\n"
            "and splits into per-window Parquet files."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        metavar="FILE",
        help="Path to the cleaned interim Parquet (output of Stage 1).",
    )
    parser.add_argument(
        "--outdir", "-o",
        default="data/processed/features",
        metavar="DIR",
        help="Directory to write per-window Parquet files into (default: data/processed/features).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_pipeline(
        input_path=Path(args.input),
        outdir=Path(args.outdir),
    )


if __name__ == "__main__":
    main()
