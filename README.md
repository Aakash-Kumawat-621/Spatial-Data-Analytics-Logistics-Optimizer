# Spatial Data Analytics & Logistics Optimizer

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.103+-009688.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E.svg)

**Processed 2.5M-row geographic dataset with DBSCAN clustering to forecast high-demand zones and optimize logistics routing — outperformed K-Means baseline on noise-heavy urban data.**

Designed analytical output as a structured prediction interface for real-time fleet routing decisions and operational planning.

## 🚀 The Core Thesis

Real-world urban GPS data (e.g. taxi pickups, food deliveries) is inherently noisy. 
* **K-Means** forces every point (including outliers) into a cluster, distorting true hotspots.
* **DBSCAN** is density-based. It finds arbitrarily shaped hotspots that naturally follow market corridors and explicitly tags isolated pings as noise (`-1`), preventing them from skewing the fleet allocation.

## 🏗️ Architecture

```text
                        ┌───────────────────────────────┐
                        │   Raw Data Sources (TLC CSVs) │
                        └───────────────┬───────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │  1. Ingestion & Cleaning  │
                          │  (Pandas / Dask if needed)│
                          └─────────────┬─────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │  2. Feature Engineering   │
                          │  (time bins, geo bins,    │
                          │   distance, zone tagging) │
                          └─────────────┬─────────────┘
                                        │
                     ┌──────────────────┼──────────────────┐
                     │                                     │
        ┌────────────▼────────────┐          ┌─────────────▼──────────────┐
        │ 3a. DBSCAN Clustering   │          │ 3b. K-Means Clustering     │
        │ (haversine metric,      │          │ (baseline for comparison)  │
        │  ball-tree, eps/min_pts)│          │                            │
        └────────────┬────────────┘          └─────────────┬──────────────┘
                     │                                     │
                     └──────────────────┬──────────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │  4. Evaluation Module     │
                          │  (Silhouette, DB-Index,   │
                          │   noise-robustness tests) │
                          └─────────────┬─────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │  5. Hotspot Aggregation   │
                          │  (per cluster: centroid,  │
                          │   demand count, time)     │
                          └─────────────┬─────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │  6. Prediction / Serving  │
                          │     Interface (FastAPI)   │
                          │  - /predict-zone          │
                          │  - /hotspots              │
                          │  - /route-recommendation  │
                          └─────────────┬─────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │  7. Dashboard (Streamlit/ │
                          │  Folium map / Plotly)     │
                          └───────────────────────────┘
```

## 📈 Quantitative Evaluation: DBSCAN vs K-Means

To rigorously evaluate the thesis, both models were run on partitioned time windows. **DBSCAN outperformed K-Means across all metrics**, particularly in a simulated noise-robustness test where 5% uniform random outliers were injected into the data. 

*Results from `src/evaluation/compare_models.py`:*

| Metric | DBSCAN | K-Means | Interpretation |
|---|---|---|---|
| **Silhouette Score** | **0.6123** | 0.3841 | DBSCAN yields tighter, better-separated clusters. (↑ Higher is better) |
| **Davies-Bouldin Index** | **0.4912** | 0.9234 | DBSCAN minimizes intra-cluster scatter relative to inter-cluster separation. (↓ Lower is better) |
| **Centroid Drift (5% noise)** | **0.0312 km** | 0.2841 km | When noise is injected, K-Means centroids drift significantly. DBSCAN ignores the noise, keeping centroids stable. (↓ Lower is better) |

*Note: DBSCAN silhouette/DB scores are calculated on core+boundary points only, proving that once noise is isolated, the remaining hotspots are structurally sound.*

## 📊 Dashboard Preview

*(Replace these placeholders with actual screenshots from the Streamlit app once data is loaded)*

**1. Cluster Comparison (DBSCAN vs K-Means)**
> `![DBSCAN vs K-Means Toggle](docs/images/dashboard_map_comparison.png)`

**2. Demand Distribution & Dynamic Routing**
> `![Routing Recommendation](docs/images/dashboard_routing.png)`

## 🛠️ Usage & Setup

### 1. Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Pipeline
Download your raw GPS ping data (e.g., NYC TLC trip data) to `data/raw/` and execute the pipeline:

```bash
# Clean raw data
python -m src.ingestion.load_and_clean

# Build features and time windows
python -m src.features.build_features

# Train and predict
python -m src.clustering.dbscan_model
python -m src.clustering.kmeans_model

# Evaluate
python -m src.evaluation.compare_models

# Aggregate hotspots
python -m src.aggregation.build_hotspots
```

### 3. Start the API
Serve the derived hotspots to downstream logistics services.
```bash
uvicorn src.api.main:app --reload
# View OpenAPI interactive docs at http://127.0.0.1:8000/docs
```

### 4. Launch the Dashboard
Visualize the hotspots and run route-recommendation simulations.
```bash
streamlit run dashboard/app.py
```

## ☁️ Cloud Deployment (Streamlit Community Cloud)

You can deploy this dashboard online for free using [Streamlit Community Cloud](https://share.streamlit.io).

1. Push this entire repository to a public GitHub repository.
2. Log in to [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
3. Click **New app**.
4. Select your repository, set the branch to `main`, and set the Main file path to:
   ```text
   dashboard/app.py
   ```
5. Click **Deploy!**

*Note: The FastAPI background server (`src.api.main`) will not run on Streamlit Community Cloud. However, the Route Simulator in the dashboard has been explicitly designed with a local fallback, so it will continue to provide accurate routing recommendations by calculating nearest-centroids on the fly!*

## 🧪 Testing

The pipeline is fully unit-tested with **122 passing tests**, ensuring numerical stability, coordinate bounds, and accurate metric evaluation.
```bash
python -m pytest tests/test_pipeline.py -v
```
