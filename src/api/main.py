"""
Stage 6 — Prediction / Serving Interface
========================================
FastAPI application serving the aggregated hotspots.

Endpoints:
  GET  /hotspots               : Returns ranked high-demand zones for a window.
  POST /predict-zone           : Assigns a new point to the nearest cluster.
  GET  /route-recommendation   : Recommends nearby high-demand zones to a driver.

Usage:
    uvicorn src.api.main:app --reload
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.api.schemas import Centroid, PredictZoneRequest, ZoneResponse
from src.evaluation.compare_models import haversine_distance_matrix

log = logging.getLogger("api")

app = FastAPI(
    title="Spatial Logistics Optimizer API",
    description="Real-time predictive routing and hotspot recommendations based on DBSCAN clustering.",
    version="1.0.0",
)

HOTSPOTS_FILE = Path("data/processed/hotspots.parquet")
hotspots_df = pd.DataFrame()


@app.on_event("startup")
def load_data() -> None:
    global hotspots_df
    if HOTSPOTS_FILE.exists():
        hotspots_df = pd.read_parquet(HOTSPOTS_FILE)
        log.info(f"Loaded {len(hotspots_df)} hotspots from {HOTSPOTS_FILE}.")
    else:
        log.warning(f"Startup: {HOTSPOTS_FILE} not found. API will return 503s.")


def _get_time_window(dt: datetime) -> str:
    """Map a timestamp to a time window, consistent with Stage 2 feature engineering."""
    h = dt.hour
    if 7 <= h < 10:
        return "morning_rush"
    elif 10 <= h < 16:
        return "midday"
    elif 16 <= h < 19:
        return "evening_rush"
    else:
        return "night"


def _make_response(row: pd.Series) -> ZoneResponse:
    """Format a dataframe row into the exact JSON schema from the spec."""
    demand = int(row["demand_count"])
    
    # Simple rule-based action logic for the demo
    if demand > 5000:
        action = "dispatch_3_drivers"
    elif demand > 2000:
        action = "dispatch_2_drivers"
    else:
        action = "dispatch_1_driver"

    return ZoneResponse(
        zone_id=str(row["zone_id"]),
        centroid=Centroid(lat=float(row["centroid_lat"]), lon=float(row["centroid_lon"])),
        demand_score=demand,
        time_window=str(row["time_window"]),
        recommended_action=action,
    )


@app.get("/hotspots", response_model=List[ZoneResponse])
def get_hotspots(time_window: str) -> List[ZoneResponse]:
    """Returns ranked list of current high-demand zones with lat/lon + demand score."""
    if hotspots_df.empty:
        raise HTTPException(status_code=503, detail="Hotspots data not loaded")

    subset = hotspots_df[hotspots_df["time_window"] == time_window]
    if subset.empty:
        return []
        
    return [_make_response(row) for _, row in subset.iterrows()]


@app.post("/predict-zone", response_model=ZoneResponse)
def predict_zone(req: PredictZoneRequest) -> ZoneResponse:
    """
    Given a new lat/lon + timestamp, returns the nearest known hotspot.
    Implements a k-NN (k=1) lookup using haversine distance since DBSCAN 
    has no native predict method for new points.
    """
    if hotspots_df.empty:
        raise HTTPException(status_code=503, detail="Hotspots data not loaded")

    window = _get_time_window(req.timestamp)
    subset = hotspots_df[hotspots_df["time_window"] == window]

    if subset.empty:
        raise HTTPException(status_code=404, detail=f"No hotspots for window: {window}")

    # Nearest-centroid lookup
    centroids = subset[["centroid_lat", "centroid_lon"]].to_numpy(dtype=float)
    point = np.array([[req.lat, req.lon]])
    
    dists = haversine_distance_matrix(point, centroids)[0]
    best_idx = int(np.argmin(dists))
    
    return _make_response(subset.iloc[best_idx])


@app.get("/route-recommendation", response_model=List[ZoneResponse])
def route_recommendation(
    driver_lat: float, 
    driver_lon: float, 
    timestamp: Optional[datetime] = None
) -> List[ZoneResponse]:
    """
    Suggests nearest 1–3 high-demand zones ranked by distance + demand score.
    """
    if hotspots_df.empty:
        raise HTTPException(status_code=503, detail="Hotspots data not loaded")

    dt = timestamp or datetime.now()
    window = _get_time_window(dt)
    subset = hotspots_df[hotspots_df["time_window"] == window]

    if subset.empty:
        return []

    centroids = subset[["centroid_lat", "centroid_lon"]].to_numpy(dtype=float)
    point = np.array([[driver_lat, driver_lon]])
    
    dists = haversine_distance_matrix(point, centroids)[0]
    
    # Avoid SettingWithCopyWarning
    work_df = subset.copy()
    work_df["dist_km"] = dists
    
    # Rank by: demand_count / (distance_in_km + epsilon)
    # This naturally balances "really close" vs "really high demand"
    work_df["score"] = work_df["demand_count"] / (work_df["dist_km"] + 0.1)
    
    top_3 = work_df.sort_values("score", ascending=False).head(3)
    
    return [_make_response(row) for _, row in top_3.iterrows()]
