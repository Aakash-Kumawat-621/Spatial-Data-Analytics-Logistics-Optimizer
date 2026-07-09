"""
Stage 6 — API Schemas
=====================
Pydantic models defining the API inputs and outputs.
"""

from datetime import datetime
from pydantic import BaseModel


class Centroid(BaseModel):
    lat: float
    lon: float


class ZoneResponse(BaseModel):
    """Matches the exact JSON response shape described in the spec."""
    zone_id: str
    centroid: Centroid
    demand_score: int
    time_window: str
    recommended_action: str


class PredictZoneRequest(BaseModel):
    lat: float
    lon: float
    timestamp: datetime
