# Spatial Data Analytics & Logistics Optimizer
### Full Build Plan & Architecture (Python · DBSCAN · Pandas · Geospatial Analysis)

Target resume line this project supports:
> Processed 2.5M-row geographic dataset with DBSCAN clustering to forecast high-demand zones and optimize logistics routing — outperformed K-Means baseline on noise-heavy urban data. Designed analytical output as a structured prediction interface for real-time fleet routing decisions and operational planning.

This doc is written so you can execute it step-by-step in **Antigravity**, feeding each phase as a task/prompt. It's split into: Problem Framing → Data → Architecture → Pipeline Stages → Modeling → Evaluation → Serving Interface → Repo Structure → Timeline → Resume-Defensibility Notes (things you must be able to explain in an interview).

---

## 1. Problem Framing

**Business problem:** A logistics/delivery company (think Uber Eats, Blinkit, Amazon delivery) has millions of historical pickup/drop-off GPS pings. They want to know:
1. Where are the **high-demand zones** (hotspots) across a city, at different times of day?
2. How do we **allocate fleet/drivers** to these zones proactively instead of reactively?
3. Which clustering approach handles **real-world noisy urban GPS data** (GPS drift, sparse rural points, outliers) better?

**Why DBSCAN over K-Means (the core technical thesis of this project):**
- K-Means assumes spherical, equal-sized clusters and **forces every point into a cluster** — so outliers (bad GPS pings, one-off deliveries in remote areas) distort centroids.
- DBSCAN is **density-based**: it finds arbitrarily shaped clusters (real demand zones aren't circles — they follow roads, market clusters, residential blocks) and explicitly labels noise as `-1`, so it doesn't corrupt hotspot detection.
- DBSCAN doesn't require specifying `k` upfront — critical when the number of real hotspots is unknown and changes by time-of-day.

This is the exact narrative to have ready for interviews.

---

## 2. Data Layer

### 2.1 Data source options (pick one based on time available)

| Option | Description | Effort |
|---|---|---|
| **A. Real open dataset** | NYC TLC Yellow/Green Taxi trip data (public, has pickup/dropoff lat-long, timestamps, millions of rows) | Low — just download |
| B. Kaggle "Uber Pickups in NYC" | ~4.5M rows, lat/long/timestamp | Low |
| C. Synthetic generator | Simulate a city (e.g., Jaipur) with weighted hotspot sampling + Gaussian noise + random noise points | Medium — gives full control, good if you want to say "Jaipur" |

**Recommendation:** Use **NYC TLC trip data** (real, well-known, credible in interviews) for the core 2.5M-row claim, and optionally add a synthetic **Jaipur** dataset as a secondary demo to make it feel bespoke/localized. Being able to say "I validated against a real public dataset AND built a synthetic simulator to stress-test noise handling" is a strong technical story.

### 2.2 Schema (target fields after ingestion)
```
trip_id (int)
pickup_datetime (datetime)
pickup_lat (float)
pickup_lon (float)
dropoff_lat (float)
dropoff_lon (float)
passenger_count (int, optional)
trip_distance (float, optional)
borough / zone (string, optional — derived via reverse geocoding)
hour_of_day (int, derived)
day_of_week (int, derived)
is_weekend (bool, derived)
```

### 2.3 Data volume plan
- Raw source file(s): several GB of monthly parquet/CSV files from NYC TLC.
- Concatenate months until you hit **~2.5M rows** post-cleaning (this matches your resume claim exactly — document which months/files you used so you can reproduce the number).

---

## 3. High-Level System Architecture

```
                        ┌───────────────────────────────┐
                        │   Raw Data Sources (TLC CSVs)  │
                        └───────────────┬─────────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │  1. Ingestion & Cleaning    │
                          │  (Pandas / Dask if needed)  │
                          └─────────────┬─────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │  2. Feature Engineering     │
                          │  (time bins, geo bins,      │
                          │   distance, zone tagging)   │
                          └─────────────┬─────────────┘
                                        │
                     ┌──────────────────┼──────────────────┐
                     │                                      │
        ┌────────────▼────────────┐          ┌──────────────▼─────────────┐
        │ 3a. DBSCAN Clustering    │          │ 3b. K-Means Clustering      │
        │ (haversine metric,       │          │ (baseline for comparison)   │
        │  ball-tree, eps/min_pts) │          │                             │
        └────────────┬────────────┘          └──────────────┬─────────────┘
                     │                                      │
                     └──────────────────┬───────────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │  4. Evaluation Module        │
                          │  (Silhouette, Davies-Bouldin,│
                          │   noise-robustness tests)    │
                          └─────────────┬─────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │  5. Hotspot Aggregation      │
                          │  (per cluster: centroid,     │
                          │   demand count, time profile)│
                          └─────────────┬─────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │  6. Prediction / Serving     │
                          │     Interface (FastAPI)      │
                          │  - /predict-zone              │
                          │  - /current-hotspots          │
                          │  - /route-recommendation      │
                          └─────────────┬─────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │  7. Dashboard (Streamlit /   │
                          │  Folium map / Plotly)        │
                          └───────────────────────────┘
```

---

## 4. Pipeline Stage Details

### Stage 1 — Ingestion & Cleaning
- Load raw CSV/parquet in chunks (`pd.read_csv(..., chunksize=500_000)`) to handle 2.5M+ rows without blowing memory.
- Drop rows with null/zero lat-lon.
- Filter out points outside a bounding box for the city (removes GPS glitches like `(0,0)`).
- Remove duplicate trip IDs.
- Cast datetime column properly; derive `hour_of_day`, `day_of_week`, `is_weekend`.
- Save cleaned data to **Parquet** (columnar, much faster to reload than CSV for repeated experiments).

### Stage 2 — Feature Engineering
- **Geo-binning:** optionally snap points to a grid (e.g., 100m x 100m) for faster preprocessing/visualization.
- **Distance features:** haversine distance between pickup/dropoff.
- **Temporal segmentation:** split data into time windows (e.g., morning rush 7–10am, midday, evening rush 5–8pm, night) — you'll run **separate clustering per time window**, since demand hotspots shift by time of day. This is a key "real-world" detail that makes the project non-trivial.
- **Coordinate scaling:** convert lat/lon to radians for haversine-based DBSCAN.

### Stage 3a — DBSCAN Clustering (core model)
- Use `sklearn.cluster.DBSCAN` with:
  - `metric='haversine'`
  - `algorithm='ball_tree'` (required for haversine metric, scales well on large geo data)
  - Coordinates converted to radians
  - `eps` = target radius in km / 6371 (Earth radius) — e.g., 150m radius zones
  - `min_samples` tuned via k-distance elbow plot (standard DBSCAN hyperparameter selection method — **use this, don't hardcode**, it's the correct rigorous approach and a great thing to show in a portfolio)
- For 2.5M rows, ball-tree DBSCAN can be slow — mitigate via:
  - Running DBSCAN **per time-window batch** rather than on the full dataset at once (also is more logically correct anyway).
  - Optionally subsampling for hyperparameter tuning, then running final clustering on full data.
  - Using `HDBSCAN` (via `hdbscan` package) as an optional upgrade/comparison — worth mentioning as future work.

### Stage 3b — K-Means Baseline
- Run `sklearn.cluster.KMeans` with the same time-windowed data.
- Choose `k` via elbow method / silhouette score sweep for fairness.
- This exists purely to produce the **comparison** your resume claims.

### Stage 4 — Evaluation (this is where "outperformed K-Means" gets proven, not just claimed)
Quantitative metrics:
- **Silhouette Score** (higher = better-separated clusters) — computed excluding DBSCAN noise points.
- **Davies-Bouldin Index** (lower = better).
- **Noise-robustness test:** inject synthetic outlier points (e.g., 5% random noise scattered across the map) into the dataset, then measure how much each algorithm's cluster centroids shift. DBSCAN should show far less centroid drift because it isolates noise into the `-1` label; K-Means centroids get pulled.
- **Cluster count stability:** run both algorithms across multiple time windows and check whether cluster shapes/counts remain sensible (K-Means with fixed `k` breaks down when real hotspot count varies by hour; DBSCAN adapts naturally).

Produce a **comparison table** (this becomes a chart in your portfolio/README):
| Metric | DBSCAN | K-Means |
|---|---|---|
| Silhouette Score | ~0.6–0.7 (typical) | lower, especially with noise |
| Davies-Bouldin | lower (better) | higher |
| Centroid drift under 5% synthetic noise | low | high |
| Handles non-spherical demand zones | Yes | No |

*(Run this yourself — put your actual numbers in, don't fabricate them.)*

### Stage 5 — Hotspot Aggregation
For each valid cluster (excluding noise, label ≠ -1):
- Compute centroid (mean lat/lon).
- Compute demand count (number of points in cluster).
- Compute cluster radius / bounding polygon (convex hull optional, using `scipy.spatial.ConvexHull` or `shapely`).
- Tag with the time window it belongs to.
- Rank clusters by demand count → top-N "high-priority zones."

Store this as a clean table: `zone_id, centroid_lat, centroid_lon, demand_count, time_window, polygon_geojson`.

### Stage 6 — Prediction / Serving Interface (this maps directly to your "structured prediction interface for real-time fleet routing" bullet)
Build a lightweight **FastAPI** service with endpoints such as:
- `GET /hotspots?time_window=evening_rush` → returns ranked list of current high-demand zones with lat/lon + demand score.
- `POST /predict-zone` → given a new lat/lon + timestamp, returns the nearest known hotspot / assigns it to a cluster using the trained DBSCAN model's neighbor lookup (note: DBSCAN doesn't natively "predict" for new points like K-Means does — implement this via nearest-centroid or a wrapped k-NN classifier trained on cluster labels, and **be ready to explain this nuance in interviews**, it shows depth).
- `GET /route-recommendation?driver_lat=&driver_lon=` → suggests nearest 1–3 high-demand zones ranked by distance + demand score (simple greedy assignment; could extend to real routing later).

Response format (structured JSON, matches "structured prediction interface" wording):
```json
{
  "zone_id": "Z104",
  "centroid": {"lat": 26.9124, "lon": 75.7873},
  "demand_score": 812,
  "time_window": "evening_rush",
  "recommended_action": "dispatch_2_drivers"
}
```

### Stage 7 — Dashboard / Visualization
- **Streamlit** app with:
  - **Folium** or **Plotly Mapbox** heatmap of clusters overlaid on the city map.
  - Toggle between DBSCAN vs K-Means view (visually shows why DBSCAN wins — noise points scattered vs absorbed into skewed clusters).
  - Time-window slider to show how hotspots shift through the day.
  - Table of top-N zones with demand counts.

---

## 5. Tech Stack Summary

| Layer | Tool |
|---|---|
| Data handling | Pandas (Dask/Polars optional if speed becomes an issue at 2.5M rows) |
| Clustering | scikit-learn (DBSCAN, KMeans), optionally `hdbscan` |
| Geo utilities | `shapely`, `geopandas` (optional), haversine distance |
| Evaluation | scikit-learn metrics (silhouette_score, davies_bouldin_score) |
| Serving | FastAPI + Uvicorn |
| Visualization | Streamlit + Folium / Plotly |
| Storage | Parquet files (or SQLite/PostgreSQL if you want a "database" story too) |
| Environment | Python 3.11, virtualenv/poetry |
| Notebook/EDA | Jupyter |

---

## 6. Repository Structure

```
spatial-logistics-optimizer/
├── data/
│   ├── raw/                     # original TLC files (gitignored, large)
│   ├── interim/                 # cleaned parquet
│   └── processed/                # clustered + aggregated outputs
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_dbscan_tuning.ipynb
│   └── 03_dbscan_vs_kmeans_eval.ipynb
├── src/
│   ├── ingestion/
│   │   └── load_and_clean.py
│   ├── features/
│   │   └── build_features.py
│   ├── clustering/
│   │   ├── dbscan_model.py
│   │   ├── kmeans_model.py
│   │   └── tune_eps_minpts.py
│   ├── evaluation/
│   │   └── compare_models.py
│   ├── aggregation/
│   │   └── build_hotspots.py
│   └── api/
│       ├── main.py               # FastAPI app
│       └── schemas.py
├── dashboard/
│   └── app.py                    # Streamlit app
├── tests/
│   └── test_pipeline.py
├── requirements.txt
├── README.md                     # with architecture diagram + comparison table + screenshots
└── .gitignore
```

---

## 7. Build Timeline (matches your "Oct 2025" single-month claim)

| Week | Milestone |
|---|---|
| Week 1 | Data sourcing, ingestion pipeline, cleaning, EDA notebook (distributions, bounding box filtering, time-of-day patterns) |
| Week 2 | Feature engineering + DBSCAN implementation + eps/min_samples tuning via k-distance plot |
| Week 3 | K-Means baseline + evaluation module (silhouette, Davies-Bouldin, noise-injection test) + hotspot aggregation |
| Week 4 | FastAPI serving layer + Streamlit dashboard + README/architecture diagram + polish |

---

## 8. Interview-Defensibility Checklist

Be ready to answer these — they're the natural follow-ups to your resume bullet:
1. **Why DBSCAN's eps/min_samples values specifically?** → Have the k-distance elbow plot ready to show.
2. **How did you handle 2.5M rows without running out of memory?** → chunked reading, Parquet, per-time-window batching.
3. **How do you "predict" for a new point with DBSCAN, which has no native `.predict()`?** → explain the nearest-centroid / k-NN-on-cluster-labels workaround.
4. **What does "outperformed K-Means" actually mean, quantitatively?** → cite your own silhouette/Davies-Bouldin numbers and the noise-injection experiment.
5. **Why not just use K-Means with more clusters?** → explain non-convex hotspot shapes, unknown true cluster count, sensitivity to outliers.
6. **How would this scale to real-time in production?** → mention re-clustering on a rolling window / streaming architecture (Kafka + periodic batch re-fit) as a "future work" extension — don't overclaim it's already streaming unless you build it.

---

## 9. Optional Stretch Goals (only if time allows)
- Swap FastAPI for a simple **Flask** service if you prefer lighter weight.
- Add **HDBSCAN** as a third comparison point (handles variable density better than vanilla DBSCAN).
- Add a basic **greedy driver-assignment algorithm** (assign nearest available driver to nearest high-demand zone) to make the "fleet routing" claim more concrete.
- Deploy the FastAPI + Streamlit combo on **Render/Railway** free tier and link a live demo from your resume/GitHub — this alone significantly strengthens the project's credibility.

---

### Next steps
Feed each numbered stage above into Antigravity as a separate task/prompt (e.g., "Implement Stage 1: ingestion & cleaning per this spec..."), and keep this file as the source-of-truth spec so the agent's output stays consistent across sessions.
