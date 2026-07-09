"""
Stage 7 — Interactive Dashboard
=================================
Streamlit application for exploring clustering results and hotspot zones.

Features:
  • Plotly Mapbox scatter map of DBSCAN and K-Means cluster points
  • Time-window selector (morning_rush / midday / evening_rush / night)
  • DBSCAN vs K-Means toggle — visually shows why DBSCAN wins
  • Top-N hotspot table pulled from hotspots.parquet
  • Live route-recommendation panel via FastAPI (if server is running)
  • KPI cards: cluster count, noise %, top zone demand

Usage:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Spatial Logistics Optimizer",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent.parent
HOTSPOTS_PATH = BASE_DIR / "data" / "processed" / "hotspots.parquet"
CLUSTERED_DIR = BASE_DIR / "data" / "processed" / "clustered"
KMEANS_DIR   = BASE_DIR / "data" / "processed" / "kmeans"

API_BASE = "http://127.0.0.1:8000"
MAPBOX_STYLE = "carto-darkmatter"  # no token required

WINDOW_LABELS = {
    "morning_rush": "🌅 Morning Rush (7–10am)",
    "midday":       "☀️  Midday (10am–4pm)",
    "evening_rush": "🌆 Evening Rush (4–7pm)",
    "night":        "🌙 Night (7pm–7am)",
}

CLUSTER_PALETTE = px.colors.qualitative.Vivid  # rich distinct colours

# ─────────────────────────────────────────────────────────────────────────────
# CSS — dark premium feel
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── global */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1117 0%, #1a1d2e 100%);
    border-right: 1px solid #2d2f45;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

/* ── KPI cards */
.kpi-card {
    background: linear-gradient(135deg, #1e2235 0%, #252840 100%);
    border: 1px solid #3d4065;
    border-radius: 12px;
    padding: 18px 22px;
    text-align: center;
    box-shadow: 0 4px 24px rgba(0,0,0,0.35);
    transition: transform 0.2s;
}
.kpi-card:hover { transform: translateY(-2px); }
.kpi-label { color: #8892a4; font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 6px; }
.kpi-value { color: #7ee8fa; font-size: 2.1rem; font-weight: 700; line-height: 1; }
.kpi-sub   { color: #5a6278; font-size: 0.72rem; margin-top: 4px; }

/* ── section headings */
.section-header {
    border-left: 3px solid #7ee8fa;
    padding-left: 10px;
    margin: 22px 0 10px 0;
    font-size: 1.05rem;
    font-weight: 600;
    color: #c4cfe8;
    letter-spacing: 0.02em;
}

/* ── top-N table */
.dataframe thead th {
    background: #1a1d2e !important;
    color: #7ee8fa !important;
    font-size: 0.78rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}
.dataframe tbody tr:nth-child(even) { background: #181b2c !important; }
.dataframe tbody td { color: #c4cfe8 !important; font-size: 0.84rem !important; }

/* ── status badges */
.badge-high   { background:#ef4444; color:#fff; border-radius:6px; padding:2px 8px; font-size:0.73rem; font-weight:600; }
.badge-medium { background:#f59e0b; color:#000; border-radius:6px; padding:2px 8px; font-size:0.73rem; font-weight:600; }
.badge-low    { background:#22c55e; color:#000; border-radius:6px; padding:2px 8px; font-size:0.73rem; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Data Loaders (cached)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def load_hotspots() -> Optional[pd.DataFrame]:
    if not HOTSPOTS_PATH.exists():
        return None
    return pd.read_parquet(HOTSPOTS_PATH)


@st.cache_data(ttl=300)
def load_clustered(window: str, model: str) -> Optional[pd.DataFrame]:
    """Load sampled cluster-labelled points for the map."""
    if model == "DBSCAN":
        fpath = CLUSTERED_DIR / f"{window}.parquet"
        label_col = "cluster_label"
    else:  # KMeans
        fpath = KMEANS_DIR / f"{window}.parquet"
        label_col = "cluster_label"

    if not fpath.exists():
        return None

    df = pd.read_parquet(fpath)
    
    # Sample for performance — show max 15 000 points on the map
    if len(df) > 15_000:
        df = df.sample(15_000, random_state=42)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def demand_badge(n: int) -> str:
    if n > 5000:
        return '<span class="badge-high">HIGH</span>'
    elif n > 2000:
        return '<span class="badge-medium">MEDIUM</span>'
    return '<span class="badge-low">LOW</span>'


def action_for_demand(n: int) -> str:
    if n > 5000:
        return "dispatch_3_drivers"
    elif n > 2000:
        return "dispatch_2_drivers"
    return "dispatch_1_driver"


def fetch_api_recommendations(lat: float, lon: float, hotspots_df: pd.DataFrame = None, window: str = None) -> list[dict]:
    try:
        r = requests.get(
            f"{API_BASE}/route-recommendation",
            params={"driver_lat": lat, "driver_lon": lon},
            timeout=1,
        )
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    
    # ☁️ Local Fallback (for Cloud Deployment without FastAPI)
    if hotspots_df is None or hotspots_df.empty or window is None:
        return []
        
    hz = hotspots_df[hotspots_df["time_window"] == window].copy()
    if hz.empty:
        return []
        
    # Haversine distance
    r_earth = 6371
    phi1, phi2 = np.radians(lat), np.radians(hz["centroid_lat"])
    dphi = np.radians(hz["centroid_lat"] - lat)
    dlam = np.radians(hz["centroid_lon"] - lon)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    hz["dist_km"] = 2 * r_earth * np.arcsin(np.sqrt(a))
    
    hz["score"] = hz["demand_count"] / (hz["dist_km"] + 0.1)
    top = hz.sort_values("score", ascending=False).head(3)
    
    return [
        {
            "zone_id": row["zone_id"],
            "distance_km": round(row["dist_km"], 2),
            "demand_score": int(row["demand_count"]),
            "recommended_action": action_for_demand(int(row["demand_count"])),
            "centroid": {"lat": row["centroid_lat"], "lon": row["centroid_lon"]}
        }
        for _, row in top.iterrows()
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Map Builder
# ─────────────────────────────────────────────────────────────────────────────

def build_cluster_map(
    points_df: pd.DataFrame,
    hotspots_df: pd.DataFrame,
    window: str,
    model: str,
    show_hotspot_polygons: bool,
) -> go.Figure:
    fig = go.Figure()
    label_col = "cluster_label"

    if points_df is not None and not points_df.empty:
        # ── 1. Noise points (label == -1) — grey, tiny
        if model == "DBSCAN":
            noise = points_df[points_df[label_col] == -1]
            if not noise.empty:
                fig.add_trace(go.Scattermapbox(
                    lat=noise["pickup_lat"],
                    lon=noise["pickup_lon"],
                    mode="markers",
                    marker=dict(size=3, color="rgba(140,140,160,0.25)", opacity=0.4),
                    name="Noise",
                    hoverinfo="skip",
                ))

        # ── 2. Cluster points — coloured by label
        valid = points_df[points_df[label_col] >= 0].copy()
        if not valid.empty:
            n_clusters = int(valid[label_col].nunique())
            # Map label → colour from palette
            unique_labels = sorted(valid[label_col].unique())
            colour_map = {
                lbl: CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)]
                for i, lbl in enumerate(unique_labels)
            }
            valid["_colour"] = valid[label_col].map(colour_map)
            valid["_label_str"] = "Cluster " + valid[label_col].astype(str)
            cluster_sizes = valid.groupby(label_col).size()
            valid["_population"] = valid[label_col].map(cluster_sizes)

            fig.add_trace(go.Scattermapbox(
                lat=valid["pickup_lat"],
                lon=valid["pickup_lon"],
                mode="markers",
                marker=dict(
                    size=5,
                    color=valid["_colour"],
                    opacity=0.55,
                ),
                text=valid["_label_str"],
                customdata=valid["_population"],
                hovertemplate="<b>%{text}</b><br>Population: %{customdata:,}<br>Lat: %{lat:.5f}<br>Lon: %{lon:.5f}<extra></extra>",
                name=f"{model} Clusters",
            ))

    # ── 3. Hotspot centroids — bold pulsing markers
    hz = hotspots_df[hotspots_df["time_window"] == window] if hotspots_df is not None else pd.DataFrame()
    if not hz.empty:
        hz = hz.copy()
        hz["_action"] = hz["demand_count"].apply(action_for_demand)
        hz["_rank"] = range(1, len(hz) + 1)

        fig.add_trace(go.Scattermapbox(
            lat=hz["centroid_lat"],
            lon=hz["centroid_lon"],
            mode="markers+text",
            marker=dict(
                size=hz["demand_count"].clip(upper=10000).pipe(
                    lambda s: 10 + 18 * (s - s.min()) / (s.max() - s.min() + 1)
                ),
                color="#7ee8fa",
                opacity=0.95,
                symbol="circle",
            ),
            text=hz["_rank"].astype(str),
            textfont=dict(size=9, color="#0a0d1a", family="Inter"),
            textposition="middle center",
            customdata=hz[["zone_id", "demand_count", "_action"]],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Demand: %{customdata[1]:,}<br>"
                "Action: %{customdata[2]}<br>"
                "<extra></extra>"
            ),
            name="Hotspot Centroids",
        ))

        # ── 4. Convex hull polygons (optional)
        if show_hotspot_polygons:
            for _, row in hz.iterrows():
                try:
                    geojson = json.loads(row["polygon_geojson"])
                    if geojson and "coordinates" in geojson:
                        coords = geojson["coordinates"][0]
                        poly_lons = [c[0] for c in coords]
                        poly_lats = [c[1] for c in coords]
                        fig.add_trace(go.Scattermapbox(
                            lat=poly_lats,
                            lon=poly_lons,
                            mode="lines",
                            line=dict(color="rgba(126,232,250,0.45)", width=1.5),
                            fill="toself",
                            fillcolor="rgba(126,232,250,0.07)",
                            name=row["zone_id"],
                            showlegend=False,
                            hoverinfo="skip",
                        ))
                except Exception:
                    pass

    # ── Layout
    centre_lat = 40.7128
    centre_lon = -74.0060

    if points_df is not None and not points_df.empty:
        centre_lat = float(points_df["pickup_lat"].mean())
        centre_lon = float(points_df["pickup_lon"].mean())

    fig.update_layout(
        mapbox=dict(
            style=MAPBOX_STYLE,
            center=dict(lat=centre_lat, lon=centre_lon),
            zoom=10,
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="#0f1117",
        plot_bgcolor="#0f1117",
        legend=dict(
            bgcolor="rgba(15,17,23,0.85)",
            bordercolor="#2d2f45",
            borderwidth=1,
            font=dict(color="#c4cfe8", size=11),
            x=0.01, y=0.98,
        ),
        height=580,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🗺️ Spatial Logistics\n**Optimizer Dashboard**")
    st.markdown("---")

    st.markdown("### ⚙️ Controls")

    selected_window_key = st.selectbox(
        "Time Window",
        options=list(WINDOW_LABELS.keys()),
        format_func=lambda k: WINDOW_LABELS[k],
        index=0,
    )

    DAY_LABELS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    selected_days = st.multiselect(
        "Day of Week Filter (Map)",
        options=range(7),
        format_func=lambda d: DAY_LABELS[d],
        default=list(range(7)),
    )

    model_toggle = st.radio(
        "Clustering Model",
        options=["DBSCAN", "KMeans"],
        horizontal=True,
        help="Toggle to compare DBSCAN (noise-aware) vs K-Means (force-assigns all points).",
    )
    
    tune_dbscan = False
    if model_toggle == "DBSCAN":
        with st.expander("🧪 Live Tune DBSCAN"):
            st.markdown("Dynamically adjust hyperparams on the sampled data.")
            tune_dbscan = st.checkbox("Enable Live Tuning", value=False)
            live_eps = st.slider("eps (meters radius)", 50, 1000, 150, 50)
            live_min = st.slider("min_samples", 5, 100, 10, 5)

    top_n = st.slider("Top-N Hotspots", min_value=3, max_value=20, value=10, step=1)
    show_polygons = st.checkbox("Show Convex Hull Polygons", value=True)

    st.markdown("---")
    st.markdown("### 🚗 Route Simulator")
    st.markdown("Enter a driver position to get recommendations:")
    driver_lat = st.number_input("Driver Latitude",  value=40.7128, format="%.4f")
    driver_lon = st.number_input("Driver Longitude", value=-74.0060, format="%.4f")
    run_route   = st.button("🔍 Get Recommendations", use_container_width=True)

    st.markdown("---")
    st.markdown(
        "<p style='color:#5a6278; font-size:0.72rem;'>API: "
        f"<code style='color:#7ee8fa'>{API_BASE}</code></p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='color:#5a6278; font-size:0.72rem;'>Spec: Section 4, Stage 7</p>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────────────────────────────────────────

hotspots = load_hotspots()
points   = load_clustered(selected_window_key, model_toggle)

if points is not None and not points.empty:
    # 1. Apply Day of Week filter
    if "day_of_week" in points.columns and len(selected_days) < 7:
        points = points[points["day_of_week"].isin(selected_days)].copy()

    # 2. Live Tune DBSCAN
    if tune_dbscan and model_toggle == "DBSCAN" and not points.empty:
        from sklearn.cluster import DBSCAN
        rad_eps = (live_eps / 1000.0) / 6371.0
        coords = np.radians(points[["pickup_lat", "pickup_lon"]].values)
        model = DBSCAN(eps=rad_eps, min_samples=live_min, metric="haversine", algorithm="ball_tree")
        points["cluster_label"] = model.fit_predict(coords)

window_hotspots = (
    hotspots[hotspots["time_window"] == selected_window_key].copy()
    if hotspots is not None else pd.DataFrame()
)

# ─────────────────────────────────────────────────────────────────────────────
# Main Layout
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    "<h1 style='color:#7ee8fa; font-size:1.8rem; margin-bottom:2px;'>"
    "🗺️ Spatial Logistics Optimizer"
    "</h1>"
    "<p style='color:#5a6278; font-size:0.9rem; margin-top:0;'>"
    "DBSCAN-powered demand zone detection · NYC TLC Trip Data · 2.5M rows"
    "</p>",
    unsafe_allow_html=True,
)

st.markdown(f"**Active window:** {WINDOW_LABELS[selected_window_key]} &nbsp;|&nbsp; **Model:** `{model_toggle}`")

# ── KPI Row ────────────────────────────────────────────────────────────────

col1, col2, col3, col4 = st.columns(4)

if not window_hotspots.empty:
    n_zones      = len(window_hotspots)
    top_demand   = int(window_hotspots["demand_count"].iloc[0])
    total_demand = int(window_hotspots["demand_count"].sum())

    if points is not None and model_toggle == "DBSCAN":
        noise_n   = int((points["cluster_label"] == -1).sum())
        noise_pct = f"{100*noise_n/len(points):.1f}%"
    else:
        noise_pct = "0.0%"  # KMeans has no noise
else:
    n_zones = top_demand = total_demand = 0
    noise_pct = "—"

with col1:
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">Demand Zones</div>'
        f'<div class="kpi-value">{n_zones}</div>'
        f'<div class="kpi-sub">Valid clusters (non-noise)</div>'
        f'</div>', unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">Top Zone Demand</div>'
        f'<div class="kpi-value">{top_demand:,}</div>'
        f'<div class="kpi-sub">Pickups in #1 zone</div>'
        f'</div>', unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">Total Demand</div>'
        f'<div class="kpi-value">{total_demand:,}</div>'
        f'<div class="kpi-sub">All clustered pickups</div>'
        f'</div>', unsafe_allow_html=True,
    )
with col4:
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">Noise Points</div>'
        f'<div class="kpi-value">{noise_pct}</div>'
        f'<div class="kpi-sub">DBSCAN outlier rate</div>'
        f'</div>', unsafe_allow_html=True,
    )

st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

# ── Map + Table ────────────────────────────────────────────────────────────

map_col, table_col = st.columns([2.3, 1], gap="medium")

with map_col:
    st.markdown(
        f'<div class="section-header">'
        f'Cluster Map — {model_toggle} · {WINDOW_LABELS[selected_window_key]}'
        f'</div>',
        unsafe_allow_html=True,
    )

    if points is None and window_hotspots.empty:
        st.info(
            "No data found. Run the pipeline first:\n"
            "1. `python -m src.clustering.dbscan_model` → `data/processed/clustered/`\n"
            "2. `python -m src.clustering.kmeans_model` → `data/processed/kmeans/`\n"
            "3. `python -m src.aggregation.build_hotspots` → `data/processed/hotspots.parquet`"
        )
    else:
        fig = build_cluster_map(
            points_df=points,
            hotspots_df=hotspots,
            window=selected_window_key,
            model=model_toggle,
            show_hotspot_polygons=show_polygons,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "scrollZoom": True})

        if model_toggle == "DBSCAN":
            st.caption(
                "🔵 Coloured points = cluster members  ·  "
                "⚪ Grey points = noise (label -1)  ·  "
                "🩵 Numbered circles = ranked hotspot centroids"
            )
        else:
            st.caption(
                "🔵 Coloured points = K-Means clusters (no noise — every point forced into a cluster)  ·  "
                "🩵 Numbered circles = ranked hotspot centroids"
            )

with table_col:
    st.markdown(
        f'<div class="section-header">Top-{top_n} Demand Zones</div>',
        unsafe_allow_html=True,
    )

    if window_hotspots.empty:
        st.info("No hotspots data. Run `build_hotspots.py` first.")
    else:
        display_df = window_hotspots.head(top_n)[
            ["zone_id", "centroid_lat", "centroid_lon", "demand_count"]
        ].copy()
        display_df["centroid_lat"] = display_df["centroid_lat"].round(5)
        display_df["centroid_lon"] = display_df["centroid_lon"].round(5)
        display_df["action"] = display_df["demand_count"].apply(action_for_demand)
        display_df.columns = ["Zone ID", "Lat", "Lon", "Demand", "Action"]
        display_df.index = range(1, len(display_df) + 1)

        st.dataframe(
            display_df,
            use_container_width=True,
            height=530,
        )

# ── DBSCAN vs KMeans Comparison Strip ─────────────────────────────────────

st.markdown(
    '<div class="section-header">DBSCAN vs K-Means — Why DBSCAN Wins on Urban Noise</div>',
    unsafe_allow_html=True,
)

cmp_a, cmp_b, cmp_c = st.columns(3)

with cmp_a:
    st.markdown(
        """
        **Noise Handling**
        - DBSCAN → explicitly flags outliers as `-1`
        - K-Means → absorbs every GPS drift point into a cluster, distorting centroids
        """
    )
with cmp_b:
    st.markdown(
        """
        **Cluster Shape**
        - DBSCAN → arbitrary shapes (follows roads, market corridors)
        - K-Means → forces spherical, equal-variance clusters
        """
    )
with cmp_c:
    st.markdown(
        """
        **Hyper-parameters**
        - DBSCAN → `eps` chosen via k-distance elbow plot (data-driven)
        - K-Means → `k` chosen via inertia / silhouette sweep (but still requires an assumed `k`)
        """
    )

# ── Demand Distribution Chart ──────────────────────────────────────────────

if not window_hotspots.empty:
    st.markdown(
        '<div class="section-header">Demand Distribution Across Zones</div>',
        unsafe_allow_html=True,
    )

    bar_df = window_hotspots.head(min(25, len(window_hotspots))).copy()
    
    fig_bar = px.bar(
        bar_df,
        x="zone_id",
        y="demand_count",
        color="demand_count",
        color_continuous_scale=["#1e2235", "#7ee8fa"],
        labels={"zone_id": "Zone", "demand_count": "Demand (pickups)"},
        template="plotly_dark",
    )
    fig_bar.update_layout(
        paper_bgcolor="#0f1117",
        plot_bgcolor="#0f1117",
        coloraxis_showscale=False,
        margin=dict(l=0, r=0, t=10, b=0),
        height=240,
        xaxis=dict(tickfont=dict(size=9), showgrid=False),
        yaxis=dict(gridcolor="#2d2f45"),
    )
    st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

# ── Route Recommendation Panel ─────────────────────────────────────────────

if run_route:
    st.markdown(
        '<div class="section-header">🚗 Route Recommendations</div>',
        unsafe_allow_html=True,
    )

    recs = fetch_api_recommendations(driver_lat, driver_lon, hotspots, selected_window_key)

    if recs:
        st.success(f"Found {len(recs)} recommended zone(s).")
        for i, z in enumerate(recs):
            with st.expander(f"**#{i+1} {z['zone_id']}** — Demand: {z['demand_score']:,}", expanded=(i == 0)):
                cols = st.columns(3)
                cols[0].metric("Centroid Lat", f"{z['centroid']['lat']:.5f}")
                cols[1].metric("Centroid Lon", f"{z['centroid']['lon']:.5f}")
                cols[2].metric("Action", z["recommended_action"].replace("_", " ").title())
    else:
        st.warning(
            "No hotspots available for routing.",
            icon="⚠️",
        )

# ── Footer ─────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<p style='color:#3a3d55; font-size:0.72rem; text-align:center;'>"
    "Spatial Logistics Optimizer · Stage 7 Dashboard · "
    "DBSCAN | K-Means | FastAPI | Streamlit | NYC TLC Data"
    "</p>",
    unsafe_allow_html=True,
)
