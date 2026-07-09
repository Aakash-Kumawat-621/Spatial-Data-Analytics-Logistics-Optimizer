"""
Stage 5 — Hotspot Aggregation
=============================
Converts raw point-level DBSCAN output into a clean, structured table of
high-demand zones (hotspots).

For each valid cluster (excluding noise, label != -1) in each time window,
this module:
  1. Computes the centroid (mean lat/lon).
  2. Computes the demand count (number of pickups).
  3. Generates a convex hull bounding polygon using Shapely (stored as GeoJSON).
  4. Ranks clusters by demand count to identify top priority zones.
  5. Assigns a stable zone_id (e.g., {window}_01).

Output
------
A single file `data/processed/hotspots.parquet` containing all windows,
with the exact schema required for Stage 6 / Stage 7:
    zone_id          (string)
    time_window      (string)
    demand_count     (int)
    centroid_lat     (float)
    centroid_lon     (float)
    polygon_geojson  (string)

Usage
-----
    python -m src.aggregation.build_hotspots \\
        --indir  data/processed/clustered \\
        --outdir data/processed
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import MultiPoint, mapping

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


# ---------------------------------------------------------------------------
# Aggregation Core
# ---------------------------------------------------------------------------

def compute_convex_hull_geojson(lats: np.ndarray, lons: np.ndarray) -> str:
    """
    Given arrays of lats and lons, compute the convex hull polygon and
    return it as a GeoJSON string.

    Note: GeoJSON strictly uses [longitude, latitude] coordinate order.
    """
    if len(lats) < 3:
        # A convex hull requires at least 3 points for a proper polygon.
        # If fewer, MultiPoint handles it, but we pad it slightly to make a
        # small triangle so the mapping/dashboard layer doesn't crash on Point/LineString.
        if len(lats) == 0:
            return "{}"
        
        base_lat, base_lon = lats[0], lons[0]
        # Create a tiny triangle ~10 meters wide
        pts = [
            (base_lon, base_lat),
            (base_lon + 0.0001, base_lat),
            (base_lon, base_lat + 0.0001)
        ]
        poly = MultiPoint(pts).convex_hull
    else:
        pts = list(zip(lons, lats))
        poly = MultiPoint(pts).convex_hull

    # Return GeoJSON string
    return json.dumps(mapping(poly))


def aggregate_window_hotspots(df: pd.DataFrame, window: str) -> pd.DataFrame:
    """
    Aggregate point-level DBSCAN output into zone-level hotspots for a single window.
    Excludes noise points (cluster_label == -1).
    """
    # 1. Exclude noise
    valid_points = df[df["cluster_label"] >= 0]
    
    if valid_points.empty:
        log.warning("  [%s] No valid clusters found.", window)
        return pd.DataFrame(columns=[
            "zone_id", "time_window", "demand_count", 
            "centroid_lat", "centroid_lon", "polygon_geojson"
        ])

    records = []
    
    # 2. Group by cluster
    grouped = valid_points.groupby("cluster_label")
    for cluster_id, group in grouped:
        demand = len(group)
        c_lat = group["pickup_lat"].mean()
        c_lon = group["pickup_lon"].mean()
        
        geojson_str = compute_convex_hull_geojson(
            group["pickup_lat"].to_numpy(),
            group["pickup_lon"].to_numpy()
        )
        
        records.append({
            "time_window": window,
            "demand_count": demand,
            "centroid_lat": c_lat,
            "centroid_lon": c_lon,
            "polygon_geojson": geojson_str,
        })
        
    zones_df = pd.DataFrame(records)
    
    # 3. Rank by demand_count descending
    zones_df = zones_df.sort_values("demand_count", ascending=False).reset_index(drop=True)
    
    # 4. Generate stable zone_id (e.g., morning_rush_01, morning_rush_02...)
    # Z-fill to 3 digits so lexical sorting works (e.g. 001 to 999)
    zones_df["zone_id"] = [f"{window}_{str(i+1).zfill(3)}" for i in range(len(zones_df))]
    
    # Reorder columns
    cols = ["zone_id", "time_window", "demand_count", "centroid_lat", "centroid_lon", "polygon_geojson"]
    return zones_df[cols]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_aggregation_pipeline(indir: Path, outdir: Path) -> pd.DataFrame:
    """
    Reads all clustered parquet files, aggregates them, and saves a combined
    hotspots.parquet dataset.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    
    parquet_files = sorted(indir.glob("*.parquet"))
    if not parquet_files:
        log.error("No clustered files found in %s. Run Stage 3a first.", indir)
        sys.exit(1)
        
    def _sort_key(p: Path) -> int:
        try:
            return WINDOW_ORDER.index(p.stem)
        except ValueError:
            return 99

    parquet_files = sorted(parquet_files, key=_sort_key)
    
    all_hotspots = []
    
    log.info("=" * 60)
    log.info("AGGREGATING HOTSPOTS (STAGE 5)")
    log.info("=" * 60)
    
    for pf in parquet_files:
        window = pf.stem
        df = pd.read_parquet(pf)
        
        if "cluster_label" not in df.columns:
            log.warning("  [%s] Missing 'cluster_label' column. Skipping.", window)
            continue
            
        n_rows_before = len(df)
        zones_df = aggregate_window_hotspots(df, window)
        n_zones = len(zones_df)
        
        if n_zones > 0:
            top_demand = zones_df.iloc[0]["demand_count"]
            log.info("  %-15s : %3d zones extracted from %7d points. (Top zone demand: %d)", 
                     window, n_zones, n_rows_before, top_demand)
        else:
            log.info("  %-15s :   0 zones extracted.", window)
            
        all_hotspots.append(zones_df)
        
    if not all_hotspots:
        log.error("No zones were extracted from any window.")
        sys.exit(1)
        
    combined_df = pd.concat(all_hotspots, ignore_index=True)
    
    out_path = outdir / "hotspots.parquet"
    combined_df.to_parquet(out_path, index=False, compression="snappy")
    
    log.info("-" * 60)
    log.info("Total hotspots    : %d", len(combined_df))
    log.info("Saved             : %s", out_path)
    log.info("=" * 60)
    
    return combined_df


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="build_hotspots",
        description="Stage 5 — Aggregates DBSCAN points into convex hull hotspot zones.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--indir", "-i", default="data/processed/clustered",
                        help="Input directory containing DBSCAN clustered parquet files.")
    parser.add_argument("--outdir", "-o", default="data/processed",
                        help="Output directory to save hotspots.parquet.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_aggregation_pipeline(Path(args.indir), Path(args.outdir))


if __name__ == "__main__":
    main()
