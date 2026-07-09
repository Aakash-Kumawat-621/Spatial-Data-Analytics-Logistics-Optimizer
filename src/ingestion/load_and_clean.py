"""
Stage 1 — Ingestion & Cleaning
================================
Chunk-loads raw NYC TLC trip CSV or Parquet files, applies a cleaning
pipeline, and writes the result to data/interim/ as Parquet.

Usage
-----
    python -m src.ingestion.load_and_clean \\
        --input  data/raw/yellow_tripdata_2023-01.parquet \\
        --output data/interim/cleaned.parquet

    # Multiple input files (concatenated before writing):
    python -m src.ingestion.load_and_clean \\
        --input data/raw/*.parquet \\
        --output data/interim/cleaned.parquet

    # Override the city bounding box (default: NYC):
    python -m src.ingestion.load_and_clean \\
        --input data/raw/trips.csv \\
        --output data/interim/cleaned.parquet \\
        --lat-min 40.4774 --lat-max 40.9176 \\
        --lon-min -74.2591 --lon-max -73.7004

Cleaning steps (logged with before/after row counts)
-----------------------------------------------------
1.  Load in chunks of ``--chunksize`` rows (default 500 000).
2.  Drop rows where pickup lat/lon is null or exactly zero.
3.  Filter rows outside the city bounding box.
4.  Drop duplicate trip_id values (keep first occurrence).
5.  Parse pickup_datetime; drop rows that fail to parse.
6.  Derive hour_of_day, day_of_week, is_weekend.
7.  Write final DataFrame to Parquet (snappy compression).
"""

from __future__ import annotations

import argparse
import glob
import logging
import sys
from pathlib import Path
from typing import Iterator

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
# NYC TLC column aliases
# The TLC schema varies slightly by year; we map whatever column names exist
# onto a canonical internal schema.
# ---------------------------------------------------------------------------

#: Candidate column names for each canonical field, in priority order.
COLUMN_MAP: dict[str, list[str]] = {
    "trip_id":         ["index", "trip_id", "VendorID"],          # TLC has no unique trip ID; we'll synthesize one
    "pickup_datetime": ["tpep_pickup_datetime", "lpep_pickup_datetime", "pickup_datetime"],
    "pickup_lat":      ["pickup_latitude",  "start_lat",  "pickup_lat"],
    "pickup_lon":      ["pickup_longitude", "start_lon",  "pickup_lon"],
    "dropoff_lat":     ["dropoff_latitude", "end_lat",    "dropoff_lat"],
    "dropoff_lon":     ["dropoff_longitude","end_lon",    "dropoff_lon"],
    "passenger_count": ["passenger_count"],
    "trip_distance":   ["trip_distance"],
}

# NYC bounding box (degrees)
DEFAULT_BBOX = {
    "lat_min":  40.4774,
    "lat_max":  40.9176,
    "lon_min": -74.2591,
    "lon_max": -73.7004,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first candidate column name that exists in *df*."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _iter_chunks(path: Path, chunksize: int) -> Iterator[pd.DataFrame]:
    """
    Yield DataFrame chunks from a CSV or Parquet file.

    Parquet files do not natively support chunked reading in the same way
    as CSV, so for Parquet we load the whole file and split manually.
    This keeps memory usage predictable for files that fit in RAM.  If a
    single Parquet file is larger than available memory, use Dask instead
    (future enhancement noted in the spec).
    """
    suffix = path.suffix.lower()

    if suffix == ".csv":
        for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
            yield chunk

    elif suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
        for start in range(0, len(df), chunksize):
            yield df.iloc[start : start + chunksize].copy()

    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'.  Only .csv and .parquet are supported."
        )


def _canonical_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename TLC-specific columns to the canonical schema defined in COLUMN_MAP.
    Synthesises a trip_id column if none exists (global sequential index).
    """
    rename: dict[str, str] = {}
    for canonical, candidates in COLUMN_MAP.items():
        if canonical == "trip_id":
            continue  # handled separately below
        found = _resolve_column(df, candidates)
        if found and found != canonical:
            rename[found] = canonical

    df = df.rename(columns=rename)

    # Synthesise trip_id if absent (TLC parquet files lack a unique row key).
    if "trip_id" not in df.columns:
        df.insert(0, "trip_id", range(len(df)))

    return df


# ---------------------------------------------------------------------------
# Cleaning steps — each returns a cleaned DataFrame and logs row counts
# ---------------------------------------------------------------------------

def step_drop_null_zero_coords(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where pickup lat or lon is null or exactly zero."""
    before = len(df)
    mask = (
        df["pickup_lat"].notna()
        & df["pickup_lon"].notna()
        & (df["pickup_lat"] != 0.0)
        & (df["pickup_lon"] != 0.0)
    )
    df = df[mask].copy()
    log.info("  drop_null_zero_coords : %d → %d rows  (dropped %d)", before, len(df), before - len(df))
    return df


def step_filter_bbox(
    df: pd.DataFrame,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> pd.DataFrame:
    """Keep only rows whose pickup coordinates fall inside the bounding box."""
    before = len(df)
    mask = (
        (df["pickup_lat"] >= lat_min)
        & (df["pickup_lat"] <= lat_max)
        & (df["pickup_lon"] >= lon_min)
        & (df["pickup_lon"] <= lon_max)
    )
    df = df[mask].copy()
    log.info(
        "  filter_bbox           : %d → %d rows  (dropped %d)  bbox=[%.4f,%.4f]×[%.4f,%.4f]",
        before, len(df), before - len(df),
        lat_min, lat_max, lon_min, lon_max,
    )
    return df


def step_drop_duplicate_trip_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate trip_id rows, keeping the first occurrence."""
    before = len(df)
    df = df.drop_duplicates(subset=["trip_id"], keep="first")
    log.info("  drop_duplicate_ids    : %d → %d rows  (dropped %d)", before, len(df), before - len(df))
    return df


def step_parse_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse the pickup_datetime column.  Rows that cannot be parsed are dropped.
    """
    before = len(df)
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], errors="coerce", format="mixed")
    df = df.dropna(subset=["pickup_datetime"])
    log.info("  parse_datetime        : %d → %d rows  (dropped %d unparseable)", before, len(df), before - len(df))
    return df


def step_derive_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive hour_of_day, day_of_week, is_weekend from pickup_datetime."""
    df["hour_of_day"]  = df["pickup_datetime"].dt.hour
    df["day_of_week"]  = df["pickup_datetime"].dt.dayofweek   # Monday=0, Sunday=6
    df["is_weekend"]   = df["day_of_week"].isin([5, 6])
    log.info("  derive_temporal       : added hour_of_day, day_of_week, is_weekend")
    return df


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    input_paths: list[Path],
    output_path: Path,
    chunksize: int,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> None:
    """
    Execute the full ingestion & cleaning pipeline across all *input_paths*.

    Chunks are processed and accumulated in memory until all files are read,
    then concatenated and written as a single Parquet file.  For very large
    datasets (> available RAM) consider switching to a Dask-based approach.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_chunks: list[pd.DataFrame] = []
    total_raw = 0
    file_count = 0

    # ----- global trip_id offset so synthesised IDs don't clash across files -----
    id_offset = 0

    for fpath in input_paths:
        log.info("Loading file: %s", fpath)
        file_raw = 0

        for chunk_idx, raw_chunk in enumerate(_iter_chunks(fpath, chunksize)):
            chunk_rows = len(raw_chunk)
            total_raw  += chunk_rows
            file_raw   += chunk_rows

            log.info("  Chunk %d: %d raw rows", chunk_idx + 1, chunk_rows)

            chunk = _canonical_columns(raw_chunk)

            # Offset synthesised trip IDs so they remain globally unique
            if chunk["trip_id"].dtype in (int, "int64", "int32"):
                chunk["trip_id"] = chunk["trip_id"] + id_offset

            # Run cleaning steps
            chunk = step_drop_null_zero_coords(chunk)
            chunk = step_filter_bbox(chunk, lat_min, lat_max, lon_min, lon_max)
            chunk = step_drop_duplicate_trip_ids(chunk)
            chunk = step_parse_datetime(chunk)
            chunk = step_derive_temporal_features(chunk)

            all_chunks.append(chunk)

        id_offset += file_raw
        file_count += 1
        log.info("File %s loaded: %d raw rows", fpath.name, file_raw)

    if not all_chunks:
        log.error("No data survived cleaning.  Check input files and bounding box settings.")
        sys.exit(1)

    log.info("Concatenating %d chunks from %d file(s)…", len(all_chunks), file_count)
    df_final = pd.concat(all_chunks, ignore_index=True)

    log.info("Total raw rows ingested        : %d", total_raw)
    log.info("Rows after all cleaning steps  : %d", len(df_final))

    # Cross-file duplicate trip_id removal (catches collisions across files)
    before_dedup = len(df_final)
    df_final = df_final.drop_duplicates(subset=["trip_id"], keep="first")
    if len(df_final) < before_dedup:
        log.info("Cross-file dedup removed %d additional rows.", before_dedup - len(df_final))

    log.info("Final cleaned row count        : %d", len(df_final))
    log.info("Writing Parquet → %s", output_path)
    df_final.to_parquet(output_path, index=False, compression="snappy")
    log.info("Done. Output file: %s  (%.1f MB)", output_path, output_path.stat().st_size / 1e6)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="load_and_clean",
        description=(
            "Stage 1 — Ingest & clean NYC TLC trip data.\n"
            "Supports .csv and .parquet input files."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--input", "-i",
        nargs="+",
        required=True,
        metavar="FILE",
        help=(
            "One or more input file paths (CSV or Parquet).  "
            "Glob patterns are expanded automatically, e.g. data/raw/*.parquet"
        ),
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        metavar="FILE",
        help="Output Parquet file path, e.g. data/interim/cleaned.parquet",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=500_000,
        metavar="N",
        help="Rows per CSV chunk (default: 500 000).  Ignored for Parquet.",
    )

    bbox = parser.add_argument_group("City bounding box (default: NYC)")
    bbox.add_argument("--lat-min", type=float, default=DEFAULT_BBOX["lat_min"])
    bbox.add_argument("--lat-max", type=float, default=DEFAULT_BBOX["lat_max"])
    bbox.add_argument("--lon-min", type=float, default=DEFAULT_BBOX["lon_min"])
    bbox.add_argument("--lon-max", type=float, default=DEFAULT_BBOX["lon_max"])

    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    # Expand globs (shell doesn't expand on Windows)
    raw_paths: list[Path] = []
    for pattern in args.input:
        expanded = glob.glob(pattern)
        if expanded:
            raw_paths.extend(Path(p) for p in expanded)
        else:
            # Treat as a literal path (may not exist — let downstream error)
            raw_paths.append(Path(pattern))

    if not raw_paths:
        log.error("No input files matched the provided pattern(s).")
        sys.exit(1)

    log.info("Input files (%d):", len(raw_paths))
    for p in raw_paths:
        log.info("  %s", p)

    run_pipeline(
        input_paths=raw_paths,
        output_path=Path(args.output),
        chunksize=args.chunksize,
        lat_min=args.lat_min,
        lat_max=args.lat_max,
        lon_min=args.lon_min,
        lon_max=args.lon_max,
    )


if __name__ == "__main__":
    main()
