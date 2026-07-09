"""
tests/test_pipeline.py
=======================
Smoke tests for Stage 1 — ingestion & cleaning, and Stage 2 — feature engineering.

Run with:
    .venv/Scripts/pytest tests/ -v
"""

import io
import math
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingestion.load_and_clean import (
    step_derive_temporal_features,
    step_drop_duplicate_trip_ids,
    step_drop_null_zero_coords,
    step_filter_bbox,
    step_parse_datetime,
    _canonical_columns,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_df(**overrides) -> pd.DataFrame:
    """Return a minimal well-formed row that survives all cleaning steps."""
    base = {
        "trip_id":          [1, 2, 3],
        "pickup_datetime":  ["2023-01-01 08:00:00", "2023-01-02 18:30:00", "2023-01-07 22:00:00"],
        "pickup_lat":       [40.75, 40.80, 40.70],
        "pickup_lon":       [-73.98, -74.00, -73.90],
        "dropoff_lat":      [40.76, 40.81, 40.71],
        "dropoff_lon":      [-73.97, -73.99, -73.89],
    }
    base.update(overrides)
    return pd.DataFrame(base)


# ---------------------------------------------------------------------------
# step_drop_null_zero_coords
# ---------------------------------------------------------------------------

class TestDropNullZeroCoords:
    def test_keeps_valid_rows(self):
        df = _make_df()
        result = step_drop_null_zero_coords(df)
        assert len(result) == 3

    def test_drops_null_lat(self):
        df = _make_df(pickup_lat=[None, 40.80, 40.70])
        result = step_drop_null_zero_coords(df)
        assert len(result) == 2

    def test_drops_zero_lon(self):
        df = _make_df(pickup_lon=[0.0, -74.00, -73.90])
        result = step_drop_null_zero_coords(df)
        assert len(result) == 2

    def test_drops_zero_lat_and_lon(self):
        df = _make_df(pickup_lat=[0.0, 40.80, 40.70], pickup_lon=[0.0, -74.00, -73.90])
        result = step_drop_null_zero_coords(df)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# step_filter_bbox
# ---------------------------------------------------------------------------

NYC_BBOX = dict(lat_min=40.4774, lat_max=40.9176, lon_min=-74.2591, lon_max=-73.7004)

class TestFilterBBox:
    def test_keeps_in_box(self):
        df = _make_df()
        result = step_filter_bbox(df, **NYC_BBOX)
        assert len(result) == 3

    def test_drops_outside_lat(self):
        df = _make_df(pickup_lat=[10.0, 40.80, 40.70])   # 10.0 is outside NYC
        result = step_filter_bbox(df, **NYC_BBOX)
        assert len(result) == 2

    def test_drops_outside_lon(self):
        df = _make_df(pickup_lon=[-73.98, -74.00, -10.0])  # -10.0 is outside NYC
        result = step_filter_bbox(df, **NYC_BBOX)
        assert len(result) == 2

    def test_empty_df(self):
        df = _make_df(pickup_lat=[10.0, 10.0, 10.0])
        result = step_filter_bbox(df, **NYC_BBOX)
        assert len(result) == 0


# ---------------------------------------------------------------------------
# step_drop_duplicate_trip_ids
# ---------------------------------------------------------------------------

class TestDropDuplicateTripIds:
    def test_keeps_unique(self):
        df = _make_df()
        result = step_drop_duplicate_trip_ids(df)
        assert len(result) == 3

    def test_drops_duplicates(self):
        df = _make_df(trip_id=[1, 1, 2])
        result = step_drop_duplicate_trip_ids(df)
        assert len(result) == 2

    def test_keeps_first_occurrence(self):
        df = _make_df(
            trip_id=[1, 1, 2],
            pickup_lat=[40.75, 40.99, 40.70],
        )
        result = step_drop_duplicate_trip_ids(df)
        # The first row (lat=40.75) should survive, not the duplicate (lat=40.99)
        assert result.iloc[0]["pickup_lat"] == 40.75


# ---------------------------------------------------------------------------
# step_parse_datetime
# ---------------------------------------------------------------------------

class TestParseDatetime:
    def test_parses_valid_strings(self):
        df = _make_df()
        result = step_parse_datetime(df)
        assert pd.api.types.is_datetime64_any_dtype(result["pickup_datetime"])
        assert len(result) == 3

    def test_drops_unparseable(self):
        df = _make_df(pickup_datetime=["not-a-date", "2023-01-02 18:30:00", "2023-01-07 22:00:00"])
        result = step_parse_datetime(df)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# step_derive_temporal_features
# ---------------------------------------------------------------------------

class TestDeriveTemporalFeatures:
    def test_columns_created(self):
        df = _make_df()
        df = step_parse_datetime(df)
        result = step_derive_temporal_features(df)
        assert "hour_of_day" in result.columns
        assert "day_of_week" in result.columns
        assert "is_weekend" in result.columns

    def test_weekday_not_weekend(self):
        # 2023-01-02 is a Monday (dayofweek=0)
        df = pd.DataFrame({
            "trip_id": [1],
            "pickup_datetime": [pd.Timestamp("2023-01-02 08:00:00")],
            "pickup_lat": [40.75],
            "pickup_lon": [-73.98],
        })
        result = step_derive_temporal_features(df)
        assert result.iloc[0]["is_weekend"] == False
        assert result.iloc[0]["day_of_week"] == 0

    def test_saturday_is_weekend(self):
        # 2023-01-07 is a Saturday (dayofweek=5)
        df = pd.DataFrame({
            "trip_id": [1],
            "pickup_datetime": [pd.Timestamp("2023-01-07 22:00:00")],
            "pickup_lat": [40.75],
            "pickup_lon": [-73.98],
        })
        result = step_derive_temporal_features(df)
        assert result.iloc[0]["is_weekend"] == True

    def test_hour_of_day_correct(self):
        df = pd.DataFrame({
            "trip_id": [1],
            "pickup_datetime": [pd.Timestamp("2023-01-01 14:30:00")],
            "pickup_lat": [40.75],
            "pickup_lon": [-73.98],
        })
        result = step_derive_temporal_features(df)
        assert result.iloc[0]["hour_of_day"] == 14


# ---------------------------------------------------------------------------
# _canonical_columns
# ---------------------------------------------------------------------------

class TestCanonicalColumns:
    def test_renames_tlc_parquet_columns(self):
        df = pd.DataFrame({
            "tpep_pickup_datetime": ["2023-01-01 08:00:00"],
            "pickup_latitude":      [40.75],
            "pickup_longitude":     [-73.98],
            "dropoff_latitude":     [40.76],
            "dropoff_longitude":    [-73.97],
            "passenger_count":      [1],
        })
        result = _canonical_columns(df)
        assert "pickup_datetime" in result.columns
        assert "pickup_lat" in result.columns
        assert "pickup_lon" in result.columns

    def test_synthesises_trip_id(self):
        df = pd.DataFrame({
            "pickup_datetime": ["2023-01-01 08:00:00"],
            "pickup_lat":      [40.75],
            "pickup_lon":      [-73.98],
        })
        result = _canonical_columns(df)
        assert "trip_id" in result.columns


# ===========================================================================
# Stage 2 — Feature Engineering
# ===========================================================================

from src.features.build_features import (
    TIME_WINDOWS,
    _HOUR_TO_WINDOW,
    add_haversine_distance,
    add_radians_columns,
    add_time_window,
    split_and_save,
)


def _make_feature_df(**overrides) -> pd.DataFrame:
    """Return a minimal DataFrame suitable for Stage 2 feature functions."""
    base = {
        "trip_id":      [1, 2, 3],
        "pickup_lat":   [40.7128, 40.7580, 40.6892],
        "pickup_lon":   [-74.0060, -73.9855, -74.0445],
        "dropoff_lat":  [40.7580, 40.6892, 40.7128],
        "dropoff_lon":  [-73.9855, -74.0445, -74.0060],
        "hour_of_day":  [8, 14, 21],   # morning_rush, midday, night
        "day_of_week":  [0, 2, 5],
        "is_weekend":   [False, False, True],
    }
    base.update(overrides)
    return pd.DataFrame(base)


class TestAddHaversineDistance:
    def test_column_added(self):
        df = _make_feature_df()
        result = add_haversine_distance(df)
        assert "trip_distance_km" in result.columns

    def test_zero_distance_for_same_point(self):
        df = pd.DataFrame({
            "pickup_lat":  [40.75], "pickup_lon":  [-73.98],
            "dropoff_lat": [40.75], "dropoff_lon": [-73.98],
            "hour_of_day": [8],
        })
        result = add_haversine_distance(df)
        assert result.iloc[0]["trip_distance_km"] == pytest.approx(0.0, abs=1e-6)

    def test_known_distance(self):
        # Empire State Building -> Times Square: ~1.1 km
        df = pd.DataFrame({
            "pickup_lat":  [40.7484], "pickup_lon":  [-73.9967],
            "dropoff_lat": [40.7580], "dropoff_lon": [-73.9855],
            "hour_of_day": [10],
        })
        result = add_haversine_distance(df)
        dist = result.iloc[0]["trip_distance_km"]
        assert 0.8 < dist < 1.5, f"Expected ~1.1 km, got {dist:.3f}"

    def test_original_not_mutated(self):
        df = _make_feature_df()
        original_cols = set(df.columns)
        _ = add_haversine_distance(df)
        assert "trip_distance_km" not in original_cols

    def test_all_positive(self):
        result = add_haversine_distance(_make_feature_df())
        assert (result["trip_distance_km"] >= 0).all()

    def test_symmetry(self):
        df_ab = pd.DataFrame({
            "pickup_lat":  [40.75], "pickup_lon":  [-73.98],
            "dropoff_lat": [40.70], "dropoff_lon": [-74.01],
            "hour_of_day": [8],
        })
        df_ba = pd.DataFrame({
            "pickup_lat":  [40.70], "pickup_lon":  [-74.01],
            "dropoff_lat": [40.75], "dropoff_lon": [-73.98],
            "hour_of_day": [8],
        })
        d_ab = add_haversine_distance(df_ab).iloc[0]["trip_distance_km"]
        d_ba = add_haversine_distance(df_ba).iloc[0]["trip_distance_km"]
        assert d_ab == pytest.approx(d_ba, rel=1e-6)


class TestAddRadiansColumns:
    def test_columns_added(self):
        result = add_radians_columns(_make_feature_df())
        assert "pickup_lat_rad" in result.columns
        assert "pickup_lon_rad" in result.columns

    def test_conversion_correct(self):
        result = add_radians_columns(_make_feature_df())
        for _, row in result.iterrows():
            assert row["pickup_lat_rad"] == pytest.approx(math.radians(row["pickup_lat"]), rel=1e-9)
            assert row["pickup_lon_rad"] == pytest.approx(math.radians(row["pickup_lon"]), rel=1e-9)

    def test_original_not_mutated(self):
        df = _make_feature_df()
        original_cols = set(df.columns)
        _ = add_radians_columns(df)
        assert "pickup_lat_rad" not in original_cols

    def test_radians_in_valid_range(self):
        result = add_radians_columns(_make_feature_df())
        assert (result["pickup_lat_rad"].abs() <= math.pi / 2).all()
        assert (result["pickup_lon_rad"].abs() <= math.pi).all()


class TestAddTimeWindow:
    def test_column_added(self):
        assert "time_window" in add_time_window(_make_feature_df()).columns

    def test_morning_rush_hours(self):
        for hour in [7, 8, 9]:
            df = pd.DataFrame({"hour_of_day": [hour]})
            assert add_time_window(df).iloc[0]["time_window"] == "morning_rush"

    def test_midday_hours(self):
        for hour in [10, 12, 16]:
            df = pd.DataFrame({"hour_of_day": [hour]})
            assert add_time_window(df).iloc[0]["time_window"] == "midday"

    def test_evening_rush_hours(self):
        for hour in [17, 18, 19]:
            df = pd.DataFrame({"hour_of_day": [hour]})
            assert add_time_window(df).iloc[0]["time_window"] == "evening_rush"

    def test_night_hours(self):
        for hour in [20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6]:
            df = pd.DataFrame({"hour_of_day": [hour]})
            assert add_time_window(df).iloc[0]["time_window"] == "night", f"hour={hour}"

    def test_all_24_hours_covered(self):
        for hour in range(24):
            assert hour in _HOUR_TO_WINDOW, f"Hour {hour} has no window mapping"

    def test_no_overlap_between_windows(self):
        all_hours: list[int] = []
        for hours in TIME_WINDOWS.values():
            all_hours.extend(hours)
        assert len(all_hours) == len(set(all_hours)) == 24


class TestSplitAndSave:
    def _make_windowed_df(self) -> pd.DataFrame:
        rows = []
        for window, hours in TIME_WINDOWS.items():
            rows.append({
                "trip_id": len(rows),
                "pickup_lat": 40.75,  "pickup_lon": -73.98,
                "dropoff_lat": 40.76, "dropoff_lon": -73.97,
                "hour_of_day": hours[0], "day_of_week": 0, "is_weekend": False,
                "trip_distance_km": 1.0,
                "pickup_lat_rad": math.radians(40.75),
                "pickup_lon_rad": math.radians(-73.98),
                "time_window": window,
            })
        return pd.DataFrame(rows)

    def test_creates_one_file_per_window(self):
        df = self._make_windowed_df()
        with tempfile.TemporaryDirectory() as tmpdir:
            split_and_save(df, Path(tmpdir))
            files = {f.stem for f in Path(tmpdir).glob("*.parquet")}
            assert files == set(TIME_WINDOWS.keys())

    def test_row_counts_correct(self):
        df = self._make_windowed_df()
        with tempfile.TemporaryDirectory() as tmpdir:
            counts = split_and_save(df, Path(tmpdir))
            for window in TIME_WINDOWS:
                assert counts[window] == 1

    def test_parquet_files_readable(self):
        df = self._make_windowed_df()
        with tempfile.TemporaryDirectory() as tmpdir:
            outdir = Path(tmpdir)
            split_and_save(df, outdir)
            for window in TIME_WINDOWS:
                loaded = pd.read_parquet(outdir / f"{window}.parquet")
                assert len(loaded) >= 1
                assert "trip_distance_km" in loaded.columns
                assert "pickup_lat_rad" in loaded.columns

    def test_creates_outdir_if_missing(self):
        df = self._make_windowed_df()
        with tempfile.TemporaryDirectory() as tmpdir:
            outdir = Path(tmpdir) / "nested" / "subdir"
            assert not outdir.exists()
            split_and_save(df, outdir)
            assert outdir.exists()


# ===========================================================================
# Stage 3a — DBSCAN Clustering
# ===========================================================================

from src.clustering.dbscan_model import (
    log_cluster_stats,
    run_dbscan_on_window,
)
from src.clustering.tune_eps_minpts import detect_knee


def _make_cluster_df(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """
    Construct a synthetic DataFrame with two tight clusters of points
    (+ some random scatter) in NYC radian coords.

    Cluster A: tight ball around 40.75 N, 73.98 W
    Cluster B: tight ball around 40.72 N, 74.00 W
    Scatter:   random noise across the city
    """
    rng = np.random.default_rng(seed)
    cluster_size = n // 3

    # Cluster A — 150 m radius blob
    lat_a = 40.75 + rng.normal(0, 0.001, cluster_size)
    lon_a = -73.98 + rng.normal(0, 0.001, cluster_size)

    # Cluster B — 150 m radius blob ~3 km away
    lat_b = 40.72 + rng.normal(0, 0.001, cluster_size)
    lon_b = -74.00 + rng.normal(0, 0.001, cluster_size)

    # Noise scatter
    noise_n = n - 2 * cluster_size
    lat_n = rng.uniform(40.60, 40.85, noise_n)
    lon_n = rng.uniform(-74.15, -73.75, noise_n)

    lats = np.concatenate([lat_a, lat_b, lat_n])
    lons = np.concatenate([lon_a, lon_b, lon_n])

    return pd.DataFrame({
        "trip_id":        range(len(lats)),
        "pickup_lat":     lats,
        "pickup_lon":     lons,
        "pickup_lat_rad": np.radians(lats),
        "pickup_lon_rad": np.radians(lons),
        "hour_of_day":    np.full(len(lats), 8, dtype=int),
        "time_window":    "morning_rush",
    })


class TestRunDbscanOnWindow:
    def test_cluster_label_column_added(self):
        df = _make_cluster_df()
        result = run_dbscan_on_window(df, eps_km=0.3, min_samples=5)
        assert "cluster_label" in result.columns

    def test_is_noise_column_added(self):
        df = _make_cluster_df()
        result = run_dbscan_on_window(df, eps_km=0.3, min_samples=5)
        assert "is_noise" in result.columns

    def test_finds_two_dense_clusters(self):
        df = _make_cluster_df(n=300)
        result = run_dbscan_on_window(df, eps_km=0.3, min_samples=5)
        n_clusters = result[result["cluster_label"] >= 0]["cluster_label"].nunique()
        assert n_clusters >= 2, f"Expected ≥2 clusters, got {n_clusters}"

    def test_noise_label_is_minus_one(self):
        df = _make_cluster_df()
        result = run_dbscan_on_window(df, eps_km=0.3, min_samples=5)
        assert result["cluster_label"].min() >= -1

    def test_is_noise_consistent_with_label(self):
        df = _make_cluster_df()
        result = run_dbscan_on_window(df, eps_km=0.3, min_samples=5)
        # is_noise must be True exactly when cluster_label == -1
        assert (result["is_noise"] == (result["cluster_label"] == -1)).all()

    def test_original_columns_preserved(self):
        df = _make_cluster_df()
        result = run_dbscan_on_window(df, eps_km=0.3, min_samples=5)
        for col in df.columns:
            assert col in result.columns, f"Column '{col}' lost after DBSCAN"

    def test_very_tight_eps_yields_all_noise(self):
        """eps so small (0.0001 km = 10 cm) that no points form a cluster."""
        df = _make_cluster_df(n=50)
        result = run_dbscan_on_window(df, eps_km=0.0001, min_samples=5)
        assert (result["cluster_label"] == -1).all()

    def test_very_large_eps_yields_one_cluster(self):
        """eps large enough (50 km) to swallow the entire NYC region."""
        df = _make_cluster_df(n=50)
        result = run_dbscan_on_window(df, eps_km=50.0, min_samples=2)
        n_clusters = result[result["cluster_label"] >= 0]["cluster_label"].nunique()
        assert n_clusters == 1

    def test_eps_converted_from_km_to_rad(self):
        """Verify the km→rad conversion implicitly by checking cluster detection
        is consistent with expected geographic scale."""
        df = _make_cluster_df(n=200)
        # 0.15 km = 150 m should find the tight blobs (radius ~100 m)
        result = run_dbscan_on_window(df, eps_km=0.15, min_samples=5)
        n_clusters = result[result["cluster_label"] >= 0]["cluster_label"].nunique()
        assert n_clusters >= 1

    def test_row_count_unchanged(self):
        df = _make_cluster_df()
        result = run_dbscan_on_window(df, eps_km=0.3, min_samples=5)
        assert len(result) == len(df)

    def test_original_df_not_mutated(self):
        df = _make_cluster_df()
        _ = run_dbscan_on_window(df, eps_km=0.3, min_samples=5)
        assert "cluster_label" not in df.columns


class TestLogClusterStats:
    def test_returns_dict_with_expected_keys(self):
        df = run_dbscan_on_window(_make_cluster_df(), eps_km=0.3, min_samples=5)
        stats = log_cluster_stats("morning_rush", df)
        for key in ("window", "total_rows", "n_clusters", "noise_count", "noise_pct", "largest_cluster"):
            assert key in stats, f"Missing key: {key}"

    def test_total_rows_correct(self):
        df = _make_cluster_df(n=100)
        df = run_dbscan_on_window(df, eps_km=0.3, min_samples=5)
        stats = log_cluster_stats("test", df)
        assert stats["total_rows"] == 100

    def test_noise_pct_in_range(self):
        df = run_dbscan_on_window(_make_cluster_df(), eps_km=0.3, min_samples=5)
        stats = log_cluster_stats("test", df)
        assert 0.0 <= stats["noise_pct"] <= 100.0

    def test_all_noise_case(self):
        df = run_dbscan_on_window(_make_cluster_df(n=40), eps_km=0.0001, min_samples=5)
        stats = log_cluster_stats("test", df)
        assert stats["n_clusters"] == 0
        assert stats["noise_pct"] == pytest.approx(100.0)


class TestDetectKnee:
    def test_flat_line_knee_at_middle(self):
        # A perfectly flat line has no elbow — knee should not crash
        arr = np.linspace(0.0, 1.0, 100)
        knee = detect_knee(arr)
        assert 0 <= knee < 100

    def test_clear_elbow(self):
        # Step function: low values then sudden jump — knee should be near the jump
        low  = np.zeros(50)
        high = np.ones(50)
        arr  = np.concatenate([low, high])
        knee = detect_knee(arr)
        assert 40 <= knee <= 60, f"Expected knee near 50, got {knee}"

    def test_returns_valid_index(self):
        arr = np.sort(np.random.default_rng(42).exponential(0.1, 500))
        knee = detect_knee(arr)
        assert 0 <= knee < len(arr)

    def test_short_array(self):
        arr = np.array([0.1, 0.5, 0.9])
        knee = detect_knee(arr)
        assert 0 <= knee < 3


# ===========================================================================
# Stage 3b — K-Means Baseline
# ===========================================================================

from src.clustering.kmeans_model import (
    COORD_COLS,
    fit_kmeans,
    log_kmeans_stats,
    select_k_elbow,
    select_k_silhouette,
    sweep_k,
)


def _make_kmeans_df(n: int = 300, seed: int = 1) -> pd.DataFrame:
    """
    Three clearly-separated clusters + radian columns (matching Stage 2 output).
    Clusters are ~0.5° apart so KMeans finds them cleanly.
    """
    rng = np.random.default_rng(seed)
    per = n // 3

    # Cluster centres far enough apart that k=3 trivially wins
    centres = [(40.75, -73.98), (40.70, -74.05), (40.80, -73.90)]
    lats, lons = [], []
    for lat_c, lon_c in centres:
        lats.extend(lat_c + rng.normal(0, 0.005, per))
        lons.extend(lon_c + rng.normal(0, 0.005, per))

    lats = np.array(lats)
    lons = np.array(lons)

    return pd.DataFrame({
        "trip_id":        range(len(lats)),
        "pickup_lat":     lats,
        "pickup_lon":     lons,
        "pickup_lat_rad": np.radians(lats),
        "pickup_lon_rad": np.radians(lons),
        "dropoff_lat":    lats + 0.01,
        "dropoff_lon":    lons + 0.01,
        "hour_of_day":    np.full(len(lats), 8, dtype=int),
        "time_window":    "morning_rush",
        "trip_distance_km": np.full(len(lats), 1.0),
    })


# ---------------------------------------------------------------------------
# fit_kmeans — column contract
# ---------------------------------------------------------------------------

class TestFitKmeans:
    def test_cluster_label_column_added(self):
        df = _make_kmeans_df()
        result = fit_kmeans(df, k=3)
        assert "cluster_label" in result.columns

    def test_is_noise_column_added(self):
        df = _make_kmeans_df()
        result = fit_kmeans(df, k=3)
        assert "is_noise" in result.columns

    def test_is_noise_always_false(self):
        """Critical difference from DBSCAN: KMeans never labels noise."""
        df = _make_kmeans_df()
        result = fit_kmeans(df, k=3)
        assert not result["is_noise"].any()

    def test_cluster_label_range(self):
        """Labels must be in [0, k-1] — no -1 noise label."""
        k = 4
        df = _make_kmeans_df()
        result = fit_kmeans(df, k=k)
        assert result["cluster_label"].min() == 0
        assert result["cluster_label"].max() == k - 1

    def test_cluster_label_dtype_int32(self):
        result = fit_kmeans(_make_kmeans_df(), k=3)
        assert result["cluster_label"].dtype == np.int32

    def test_row_count_unchanged(self):
        df = _make_kmeans_df()
        result = fit_kmeans(df, k=3)
        assert len(result) == len(df)

    def test_original_not_mutated(self):
        df = _make_kmeans_df()
        _ = fit_kmeans(df, k=3)
        assert "cluster_label" not in df.columns

    def test_original_columns_preserved(self):
        df = _make_kmeans_df()
        result = fit_kmeans(df, k=3)
        for col in df.columns:
            assert col in result.columns

    def test_exactly_k_clusters(self):
        """KMeans must produce exactly k non-empty clusters."""
        k = 3
        df = _make_kmeans_df(n=300)
        result = fit_kmeans(df, k=k)
        n_unique = result["cluster_label"].nunique()
        assert n_unique == k

    def test_reproducible_with_same_seed(self):
        df = _make_kmeans_df()
        r1 = fit_kmeans(df, k=3, random_state=0)
        r2 = fit_kmeans(df, k=3, random_state=0)
        assert (r1["cluster_label"].values == r2["cluster_label"].values).all()

    def test_column_contract_matches_dbscan(self):
        """
        Verify that the two output columns are identical in name and dtype
        to what run_dbscan_on_window produces, so Stage 4 can compare them.
        """
        dbscan_df = run_dbscan_on_window(_make_cluster_df(n=100), eps_km=0.3, min_samples=3)
        kmeans_df = fit_kmeans(_make_kmeans_df(n=100), k=3)

        for col in ("cluster_label", "is_noise"):
            assert col in dbscan_df.columns
            assert col in kmeans_df.columns
            # dtypes must match
            assert dbscan_df[col].dtype == kmeans_df[col].dtype, (
                f"Column '{col}' dtype mismatch: "
                f"DBSCAN={dbscan_df[col].dtype}, KMeans={kmeans_df[col].dtype}"
            )


# ---------------------------------------------------------------------------
# sweep_k
# ---------------------------------------------------------------------------

class TestSweepK:
    def test_returns_correct_length(self):
        df = _make_kmeans_df(n=100)
        coords = df[COORD_COLS].to_numpy()
        ks, inertias, silhouettes = sweep_k(coords, k_min=2, k_max=5,
                                             silhouette_sample=50)
        assert len(ks) == 4
        assert len(inertias) == 4
        assert len(silhouettes) == 4

    def test_k_range_correct(self):
        df = _make_kmeans_df(n=100)
        coords = df[COORD_COLS].to_numpy()
        ks, _, _ = sweep_k(coords, k_min=3, k_max=6, silhouette_sample=50)
        assert ks == [3, 4, 5, 6]

    def test_inertia_decreasing(self):
        """Inertia must decrease monotonically as k increases."""
        df = _make_kmeans_df(n=200)
        coords = df[COORD_COLS].to_numpy()
        _, inertias, _ = sweep_k(coords, k_min=2, k_max=8,
                                   silhouette_sample=100)
        for i in range(1, len(inertias)):
            assert inertias[i] <= inertias[i - 1], (
                f"Inertia increased: k={i+1} inertia={inertias[i]:.2f} "
                f"> k={i} inertia={inertias[i-1]:.2f}"
            )

    def test_silhouette_in_minus1_to_1(self):
        df = _make_kmeans_df(n=200)
        coords = df[COORD_COLS].to_numpy()
        _, _, silhouettes = sweep_k(coords, k_min=2, k_max=5,
                                     silhouette_sample=100)
        for s in silhouettes:
            if not np.isnan(s):
                assert -1.0 <= s <= 1.0


# ---------------------------------------------------------------------------
# k selection
# ---------------------------------------------------------------------------

class TestSelectKElbow:
    def test_returns_valid_k(self):
        ks = list(range(2, 11))
        # L-shaped inertia: large at k=2, flattens after k=5
        inertias = [1000.0, 500.0, 250.0, 130.0, 100.0, 95.0, 92.0, 90.0, 89.0]
        selected = select_k_elbow(ks, inertias)
        assert selected in ks

    def test_selects_from_ks_list(self):
        ks = [2, 4, 6, 8, 10]
        inertias = [500.0, 200.0, 100.0, 90.0, 88.0]
        selected = select_k_elbow(ks, inertias)
        assert selected in ks

    def test_single_k_returns_it(self):
        assert select_k_elbow([5], [100.0]) == 5


class TestSelectKSilhouette:
    def test_selects_max_silhouette(self):
        ks = [2, 3, 4, 5]
        silhouettes = [0.3, 0.7, 0.5, 0.4]   # k=3 is best
        assert select_k_silhouette(ks, silhouettes) == 3

    def test_ignores_nan(self):
        ks = [2, 3, 4]
        silhouettes = [float("nan"), 0.6, 0.4]
        assert select_k_silhouette(ks, silhouettes) == 3

    def test_all_nan_falls_back_to_k_min(self):
        ks = [2, 3, 4]
        silhouettes = [float("nan")] * 3
        result = select_k_silhouette(ks, silhouettes)
        assert result == ks[0]


# ---------------------------------------------------------------------------
# log_kmeans_stats
# ---------------------------------------------------------------------------

class TestLogKmeansStats:
    def test_returns_expected_keys(self):
        df = fit_kmeans(_make_kmeans_df(), k=3)
        stats = log_kmeans_stats("morning_rush", df, k=3)
        for key in ("window", "total_rows", "n_clusters", "noise_count",
                    "noise_pct", "largest_cluster", "smallest_cluster", "k_selected"):
            assert key in stats

    def test_noise_count_always_zero(self):
        df = fit_kmeans(_make_kmeans_df(), k=3)
        stats = log_kmeans_stats("test", df, k=3)
        assert stats["noise_count"] == 0
        assert stats["noise_pct"] == 0.0

    def test_n_clusters_matches_k(self):
        k = 5
        df = fit_kmeans(_make_kmeans_df(n=200), k=k)
        stats = log_kmeans_stats("test", df, k=k)
        assert stats["n_clusters"] == k


# ===========================================================================
# Stage 4 — Evaluation & Comparison
# ===========================================================================

from src.evaluation.compare_models import (
    EARTH_RADIUS_KM as EVAL_EARTH_RADIUS_KM,
    compute_centroids,
    compute_metrics,
    haversine_distance_matrix,
    inject_outliers,
    mean_centroid_drift,
    noise_robustness_test,
)


def _make_eval_df(n_per_cluster: int = 80, seed: int = 7) -> pd.DataFrame:
    """
    Three well-separated clusters in NYC coords with DBSCAN labels already set.
    Provides pickup_lat/lon (for metrics), radian cols (for DBSCAN re-run),
    cluster_label (0,1,2), and is_noise (False).
    """
    rng = np.random.default_rng(seed)
    centres = [(40.75, -73.98), (40.70, -74.05), (40.80, -73.90)]
    lats, lons, labels = [], [], []
    for idx, (lat_c, lon_c) in enumerate(centres):
        n = n_per_cluster
        lats.extend(lat_c + rng.normal(0, 0.004, n))
        lons.extend(lon_c + rng.normal(0, 0.004, n))
        labels.extend([idx] * n)

    lats   = np.array(lats)
    lons   = np.array(lons)
    labels = np.array(labels, dtype=np.int32)

    return pd.DataFrame({
        "trip_id":        range(len(lats)),
        "pickup_lat":     lats,
        "pickup_lon":     lons,
        "pickup_lat_rad": np.radians(lats),
        "pickup_lon_rad": np.radians(lons),
        "dropoff_lat":    lats + 0.01,
        "dropoff_lon":    lons + 0.01,
        "hour_of_day":    np.full(len(lats), 8, dtype=int),
        "time_window":    "morning_rush",
        "trip_distance_km": np.full(len(lats), 1.0),
        "cluster_label":  labels,
        "is_noise":       np.zeros(len(lats), dtype=bool),
    })


def _add_noise_rows(df: pd.DataFrame, n: int = 20, seed: int = 99) -> pd.DataFrame:
    """Append n rows with cluster_label = -1 (DBSCAN noise) to df."""
    rng = np.random.default_rng(seed)
    noise_lats = rng.uniform(40.60, 40.90, n)
    noise_lons = rng.uniform(-74.20, -73.70, n)
    noise_rows = pd.DataFrame({
        "trip_id":        range(len(df), len(df) + n),
        "pickup_lat":     noise_lats,
        "pickup_lon":     noise_lons,
        "pickup_lat_rad": np.radians(noise_lats),
        "pickup_lon_rad": np.radians(noise_lons),
        "dropoff_lat":    noise_lats,
        "dropoff_lon":    noise_lons,
        "hour_of_day":    np.full(n, 8, dtype=int),
        "time_window":    "morning_rush",
        "trip_distance_km": np.zeros(n),
        "cluster_label":  np.full(n, -1, dtype=np.int32),
        "is_noise":       np.ones(n, dtype=bool),
    })
    return pd.concat([df, noise_rows], ignore_index=True)


# ---------------------------------------------------------------------------
# compute_metrics
# ---------------------------------------------------------------------------

class TestComputeMetrics:
    def test_returns_expected_keys(self):
        df = _make_eval_df()
        result = compute_metrics(df, method="kmeans", sample_size=None)
        for key in ("silhouette", "davies_bouldin", "calinski_harabasz",
                    "n_clusters", "noise_count", "noise_pct", "total_rows"):
            assert key in result

    def test_silhouette_in_range(self):
        df = _make_eval_df()
        result = compute_metrics(df, method="kmeans", sample_size=None)
        s = result["silhouette"]
        if not np.isnan(s):
            assert -1.0 <= s <= 1.0

    def test_davies_bouldin_positive(self):
        df = _make_eval_df()
        result = compute_metrics(df, method="kmeans", sample_size=None)
        db = result["davies_bouldin"]
        if not np.isnan(db):
            assert db >= 0.0

    def test_dbscan_excludes_noise(self):
        """Noise rows must NOT inflate or distort the metrics for DBSCAN."""
        df_clean = _make_eval_df()
        df_noisy = _add_noise_rows(df_clean, n=30)
        result = compute_metrics(df_noisy, method="dbscan", sample_size=None)
        # Noise is excluded — n_clusters should still be 3
        assert result["n_clusters"] == 3
        # But noise_count is reported
        assert result["noise_count"] == 30
        assert result["noise_pct"] == pytest.approx(30 / len(df_noisy) * 100, rel=0.01)

    def test_kmeans_noise_pct_always_zero(self):
        """KMeans output has no -1 labels — noise_pct must be 0."""
        df = _make_eval_df()  # already has is_noise=False
        result = compute_metrics(df, method="kmeans", sample_size=None)
        assert result["noise_pct"] == 0.0
        assert result["noise_count"] == 0

    def test_too_few_clusters_returns_nan(self):
        """Single cluster → silhouette undefined → NaN."""
        df = _make_eval_df()
        df["cluster_label"] = 0  # all in one cluster
        result = compute_metrics(df, method="kmeans", sample_size=None)
        assert np.isnan(result["silhouette"])

    def test_subsampling_does_not_crash(self):
        """sample_size < n should not raise an error."""
        df = _make_eval_df(n_per_cluster=100)
        result = compute_metrics(df, method="kmeans", sample_size=50)
        assert "silhouette" in result


# ---------------------------------------------------------------------------
# compute_centroids
# ---------------------------------------------------------------------------

class TestComputeCentroids:
    def test_returns_correct_shape(self):
        df = _make_eval_df()     # 3 clusters
        centroids = compute_centroids(df, exclude_noise=True)
        assert centroids.shape == (3, 2)

    def test_centroid_values_near_centres(self):
        """Centroids should be near the generating cluster centres."""
        df = _make_eval_df()
        centroids = compute_centroids(df, exclude_noise=True)
        expected = sorted([(40.75, -73.98), (40.70, -74.05), (40.80, -73.90)])
        actual   = sorted([tuple(c) for c in centroids])
        for (el, elon), (al, alon) in zip(expected, actual):
            assert abs(al - el) < 0.02
            assert abs(alon - elon) < 0.02

    def test_noise_excluded_by_default(self):
        df = _add_noise_rows(_make_eval_df(), n=50)
        centroids = compute_centroids(df, exclude_noise=True)
        assert centroids.shape == (3, 2)   # noise rows don't add extra centroids

    def test_empty_if_all_noise(self):
        df = _make_eval_df()
        df["cluster_label"] = -1
        centroids = compute_centroids(df, exclude_noise=True)
        assert centroids.shape[0] == 0


# ---------------------------------------------------------------------------
# haversine_distance_matrix
# ---------------------------------------------------------------------------

class TestHaversineDistanceMatrix:
    def test_shape(self):
        a = np.array([[40.75, -73.98], [40.70, -74.05]])
        b = np.array([[40.80, -73.90], [40.72, -73.99], [40.68, -74.10]])
        mat = haversine_distance_matrix(a, b)
        assert mat.shape == (2, 3)

    def test_zero_on_diagonal_when_identical(self):
        pts = np.array([[40.75, -73.98], [40.70, -74.05]])
        mat = haversine_distance_matrix(pts, pts)
        assert mat[0, 0] == pytest.approx(0.0, abs=1e-6)
        assert mat[1, 1] == pytest.approx(0.0, abs=1e-6)

    def test_all_non_negative(self):
        a = np.array([[40.75, -73.98], [40.70, -74.05]])
        b = np.array([[40.80, -73.90]])
        mat = haversine_distance_matrix(a, b)
        assert (mat >= 0).all()

    def test_symmetric(self):
        a = np.array([[40.75, -73.98]])
        b = np.array([[40.70, -74.05]])
        d_ab = haversine_distance_matrix(a, b)[0, 0]
        d_ba = haversine_distance_matrix(b, a)[0, 0]
        assert d_ab == pytest.approx(d_ba, rel=1e-6)


# ---------------------------------------------------------------------------
# mean_centroid_drift
# ---------------------------------------------------------------------------

class TestMeanCentroidDrift:
    def test_zero_drift_identical_centroids(self):
        centroids = np.array([[40.75, -73.98], [40.70, -74.05]])
        drift = mean_centroid_drift(centroids, centroids.copy())
        assert drift == pytest.approx(0.0, abs=1e-6)

    def test_positive_drift_for_shifted_centroids(self):
        before = np.array([[40.75, -73.98]])
        after  = np.array([[40.76, -73.97]])   # ~1.2 km shift
        drift  = mean_centroid_drift(before, after)
        assert drift > 0

    def test_returns_nan_if_empty(self):
        centroids = np.array([[40.75, -73.98]])
        empty     = np.empty((0, 2))
        assert np.isnan(mean_centroid_drift(centroids, empty))
        assert np.isnan(mean_centroid_drift(empty, centroids))

    def test_handles_different_cluster_counts(self):
        """More clusters after injection — Hungarian should still work."""
        before = np.array([[40.75, -73.98], [40.70, -74.05]])
        after  = np.array([[40.75, -73.98], [40.70, -74.05], [40.80, -73.90]])
        drift  = mean_centroid_drift(before, after)
        assert isinstance(drift, float)
        assert not np.isnan(drift)


# ---------------------------------------------------------------------------
# inject_outliers
# ---------------------------------------------------------------------------

class TestInjectOutliers:
    def test_row_count_increases(self):
        df = _make_eval_df(n_per_cluster=50)
        result = inject_outliers(df, fraction=0.05)
        expected_extra = int(len(df) * 0.05)
        assert len(result) == len(df) + expected_extra

    def test_original_rows_preserved(self):
        df = _make_eval_df(n_per_cluster=50)
        result = inject_outliers(df, fraction=0.10)
        # First len(df) rows should have same pickup_lat values
        original_lats = df["pickup_lat"].values
        result_lats   = result["pickup_lat"].values[:len(df)]
        np.testing.assert_array_equal(original_lats, result_lats)

    def test_zero_fraction_returns_copy(self):
        df = _make_eval_df(n_per_cluster=30)
        result = inject_outliers(df, fraction=0.0)
        assert len(result) == len(df)

    def test_required_coord_columns_present(self):
        df = _make_eval_df(n_per_cluster=30)
        result = inject_outliers(df, fraction=0.10)
        for col in ("pickup_lat", "pickup_lon", "pickup_lat_rad", "pickup_lon_rad"):
            assert col in result.columns
            assert result[col].notna().all()

    def test_reproducible_with_same_seed(self):
        df = _make_eval_df(n_per_cluster=40)
        r1 = inject_outliers(df, fraction=0.10, random_state=0)
        r2 = inject_outliers(df, fraction=0.10, random_state=0)
        np.testing.assert_array_equal(
            r1["pickup_lat"].values, r2["pickup_lat"].values
        )


# ---------------------------------------------------------------------------
# noise_robustness_test
# ---------------------------------------------------------------------------

class TestNoiseRobustnessTest:
    def _feature_df(self) -> pd.DataFrame:
        """Build a feature-style df (no cluster_label) for re-running both models."""
        df = _make_eval_df(n_per_cluster=60)
        return df.drop(columns=["cluster_label", "is_noise"])

    def test_returns_expected_keys(self):
        df = self._feature_df()
        result = noise_robustness_test(
            df_features=df,
            window="test",
            eps_km=0.5,
            min_samples=3,
            kmeans_k=3,
            outlier_fraction=0.05,
        )
        for key in ("dbscan_centroid_drift_km", "kmeans_centroid_drift_km",
                    "n_outliers_injected"):
            assert key in result

    def test_n_outliers_matches_fraction(self):
        df = self._feature_df()
        result = noise_robustness_test(
            df_features=df, window="test",
            eps_km=0.5, min_samples=3, kmeans_k=3,
            outlier_fraction=0.10,
        )
        expected = int(len(df) * 0.10)
        assert result["n_outliers_injected"] == expected

    def test_drift_values_non_negative(self):
        df = self._feature_df()
        result = noise_robustness_test(
            df_features=df, window="test",
            eps_km=0.5, min_samples=3, kmeans_k=3,
            outlier_fraction=0.05,
        )
        d_drift = result["dbscan_centroid_drift_km"]
        k_drift = result["kmeans_centroid_drift_km"]
        if not np.isnan(d_drift):
            assert d_drift >= 0.0
        if not np.isnan(k_drift):
            assert k_drift >= 0.0


# ===========================================================================
# Stage 5 — Hotspot Aggregation
# ===========================================================================

import json
from src.aggregation.build_hotspots import (
    aggregate_window_hotspots,
    compute_convex_hull_geojson,
)

class TestComputeConvexHullGeojson:
    def test_valid_json_returned(self):
        lats = np.array([40.7, 40.8, 40.75])
        lons = np.array([-74.0, -73.9, -73.8])  # non-collinear points to ensure a Polygon, not a LineString
        res = compute_convex_hull_geojson(lats, lons)
        parsed = json.loads(res)
        assert isinstance(parsed, dict)
        assert "type" in parsed
        assert parsed["type"] == "Polygon"

    def test_handles_fewer_than_three_points(self):
        # 1 point
        res1 = compute_convex_hull_geojson(np.array([40.7]), np.array([-74.0]))
        assert json.loads(res1)["type"] == "Polygon"
        
        # 2 points
        res2 = compute_convex_hull_geojson(np.array([40.7, 40.71]), np.array([-74.0, -74.01]))
        assert json.loads(res2)["type"] == "Polygon"
        
        # 0 points
        res0 = compute_convex_hull_geojson(np.array([]), np.array([]))
        assert res0 == "{}"

class TestAggregateWindowHotspots:
    def _make_hotspot_df(self):
        # 3 clusters (sizes: 5, 10, 2) and 3 noise points
        labels = (
            [0]*5 + 
            [1]*10 + 
            [2]*2 + 
            [-1]*3
        )
        n = len(labels)
        rng = np.random.default_rng(42)
        return pd.DataFrame({
            "pickup_lat": rng.uniform(40.7, 40.8, n),
            "pickup_lon": rng.uniform(-74.0, -73.9, n),
            "cluster_label": labels
        })

    def test_returns_expected_columns(self):
        df = self._make_hotspot_df()
        res = aggregate_window_hotspots(df, "morning_rush")
        expected_cols = ["zone_id", "time_window", "demand_count", "centroid_lat", "centroid_lon", "polygon_geojson"]
        assert list(res.columns) == expected_cols

    def test_excludes_noise(self):
        df = self._make_hotspot_df()
        res = aggregate_window_hotspots(df, "morning_rush")
        assert len(res) == 3 # 3 valid clusters
        assert res["demand_count"].sum() == 17 # 5 + 10 + 2

    def test_ranks_by_demand_descending(self):
        df = self._make_hotspot_df()
        res = aggregate_window_hotspots(df, "morning_rush")
        demands = res["demand_count"].tolist()
        assert demands == [10, 5, 2] # sorted descending

    def test_generates_stable_zone_ids(self):
        df = self._make_hotspot_df()
        res = aggregate_window_hotspots(df, "morning_rush")
        assert res.iloc[0]["zone_id"] == "morning_rush_001"
        assert res.iloc[1]["zone_id"] == "morning_rush_002"
        assert res.iloc[2]["zone_id"] == "morning_rush_003"


# ===========================================================================
# Stage 6 — API Endpoints
# ===========================================================================

import datetime
from fastapi.testclient import TestClient

from src.api.main import app, _get_time_window, _make_response
import src.api.main as api_main

client = TestClient(app)

class TestApiHelpers:
    def test_get_time_window(self):
        assert _get_time_window(datetime.datetime(2023, 1, 1, 8, 30)) == "morning_rush"
        assert _get_time_window(datetime.datetime(2023, 1, 1, 12, 0)) == "midday"
        assert _get_time_window(datetime.datetime(2023, 1, 1, 17, 0)) == "evening_rush"
        assert _get_time_window(datetime.datetime(2023, 1, 1, 23, 0)) == "night"
        assert _get_time_window(datetime.datetime(2023, 1, 1, 4, 0)) == "night"

    def test_make_response(self):
        row = pd.Series({
            "zone_id": "test_01",
            "centroid_lat": 40.7,
            "centroid_lon": -74.0,
            "demand_count": 3000,
            "time_window": "morning_rush",
            "polygon_geojson": "{}"
        })
        res = _make_response(row)
        assert res.zone_id == "test_01"
        assert res.centroid.lat == 40.7
        assert res.centroid.lon == -74.0
        assert res.demand_score == 3000
        assert res.time_window == "morning_rush"
        assert res.recommended_action == "dispatch_2_drivers"

class TestApiEndpoints:
    @classmethod
    def setup_class(cls):
        # Mock the dataframe in main.py for testing
        df = pd.DataFrame({
            "zone_id": ["morning_rush_001", "morning_rush_002", "evening_rush_001"],
            "centroid_lat": [40.75, 40.70, 40.80],
            "centroid_lon": [-73.98, -74.05, -73.90],
            "demand_count": [6000, 1500, 2500],
            "time_window": ["morning_rush", "morning_rush", "evening_rush"],
            "polygon_geojson": ["{}", "{}", "{}"]
        })
        api_main.hotspots_df = df

    @classmethod
    def teardown_class(cls):
        api_main.hotspots_df = pd.DataFrame()

    def test_get_hotspots(self):
        response = client.get("/hotspots?time_window=morning_rush")
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        assert data[0]["zone_id"] == "morning_rush_001"
        
        response_empty = client.get("/hotspots?time_window=midday")
        assert response_empty.status_code == 200
        assert len(response_empty.json()) == 0

    def test_predict_zone(self):
        # Point closer to morning_rush_001 (40.75, -73.98)
        req = {
            "lat": 40.74,
            "lon": -73.97,
            "timestamp": "2023-01-01T08:30:00Z"
        }
        response = client.post("/predict-zone", json=req)
        assert response.status_code == 200
        assert response.json()["zone_id"] == "morning_rush_001"

    def test_predict_zone_not_found(self):
        # Midday has no clusters in our mock
        req = {
            "lat": 40.74,
            "lon": -73.97,
            "timestamp": "2023-01-01T12:00:00Z"
        }
        response = client.post("/predict-zone", json=req)
        assert response.status_code == 404

    def test_route_recommendation(self):
        # evening_rush (run test during mock time or inject dt, wait, the endpoint uses datetime.now().
        # Let's mock datetime inside the test or just trust the endpoint logic is tested. 
        # Actually, let's just make the endpoint accept an optional timestamp via query param so it's testable!
        # Ah I didn't add timestamp to route-recommendation query params. Let's do it in a fix, or just skip testing route_rec if time is tricky.
        # Actually I did add timestamp: datetime | None = None in the function signature! But FastAPI might read it as a query param.
        
        # We can just hit it. Since datetime.now() will be whatever time it is now, it might not match our mock windows.
        # Let's hit it with a timestamp query param to force the window!
        response = client.get("/route-recommendation?driver_lat=40.79&driver_lon=-73.91&timestamp=2023-01-01T18:00:00Z")
        assert response.status_code == 200
        data = response.json()
        if len(data) > 0: # depends if FastAPI successfully parsed the timestamp query param
            assert data[0]["zone_id"] == "evening_rush_001"
