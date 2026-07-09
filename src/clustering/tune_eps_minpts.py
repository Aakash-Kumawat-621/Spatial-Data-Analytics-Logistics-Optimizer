"""
Stage 3a — Hyperparameter Tuning: k-Distance Elbow Plots
==========================================================
Generates a k-distance (sorted nearest-neighbour distance) plot per
time window to empirically justify eps and min_samples choices for DBSCAN.

Theory
------
DBSCAN's two key hyperparameters are eps (neighbourhood radius) and
min_samples (density threshold).  The standard selection method (see
Ester et al. 1996) is:

  1. Fix k = min_samples - 1 (common default: k=4 or k=9).
  2. For each point, compute its distance to the k-th nearest neighbour.
  3. Sort all k-distances in ascending order and plot them.
  4. The "elbow" (point of maximum curvature) of this curve is a good
     estimate for eps.  Below the elbow points are in dense clusters;
     above it points are noise.

This module:
  • Loads per-window feature Parquet files produced by Stage 2.
  • Optionally subsamples (for speed — 50 000 points is usually sufficient
    to see a stable elbow).
  • Fits sklearn NearestNeighbors(algorithm='ball_tree', metric='haversine')
    on [pickup_lat_rad, pickup_lon_rad].
  • Detects the knee of the k-distance curve using a max-perpendicular-
    distance algorithm (equivalent to the "kneedle" algorithm, no extra
    library required).
  • Saves one PNG per time window to --outdir (default: reports/).
  • Prints a summary table of suggested eps (in km) and min_samples.

Usage
-----
    python -m src.clustering.tune_eps_minpts \\
        --indir  data/processed/features \\
        --outdir reports \\
        --k      5

    # Larger k = denser clusters required (more conservative):
    python -m src.clustering.tune_eps_minpts --indir data/processed/features --k 10
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import matplotlib
matplotlib.use("Agg")          # headless — no GUI required
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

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
# Knee detection
# ---------------------------------------------------------------------------

def detect_knee(distances_sorted: np.ndarray) -> int:
    """
    Find the "knee" (point of maximum curvature) of a sorted 1-D curve
    using the maximum perpendicular-distance method.

    The algorithm:
      1. Normalise x (index) and y (distance) to [0, 1].
      2. Draw the straight line connecting the first and last points.
      3. Compute the perpendicular distance from every point to that line.
      4. The index of maximum perpendicular distance is the knee.

    Parameters
    ----------
    distances_sorted : 1-D array of k-distances, sorted ascending.

    Returns
    -------
    int — index into *distances_sorted* where the knee falls.
    """
    n = len(distances_sorted)
    if n < 3:
        return n // 2

    # Normalise to [0, 1] in both axes
    x = np.linspace(0.0, 1.0, n)
    y = (distances_sorted - distances_sorted.min()) / (
        distances_sorted.max() - distances_sorted.min() + 1e-12
    )

    # Line from (0, y[0]) to (1, y[-1]) — in normalised space this simplifies
    # to the line from (0, 0) to (1, 1) after y re-normalisation above, but we
    # handle the general case:
    # Line: ax + by + c = 0  where (a, b, c) are derived from the two endpoints.
    x1, y1 = x[0], y[0]
    x2, y2 = x[-1], y[-1]
    a = y2 - y1
    b = x1 - x2
    c = x2 * y1 - x1 * y2
    norm = np.sqrt(a**2 + b**2) + 1e-12

    perp_dists = np.abs(a * x + b * y + c) / norm
    return int(np.argmax(perp_dists))


# ---------------------------------------------------------------------------
# Per-window elbow computation
# ---------------------------------------------------------------------------

def compute_kdistances(
    coords_rad: np.ndarray,
    k: int,
) -> np.ndarray:
    """
    Fit NearestNeighbors on *coords_rad* (N×2, [lat_rad, lon_rad]) and
    return the sorted k-th nearest-neighbour distances (in km).

    Parameters
    ----------
    coords_rad : shape (N, 2) float array in radians.
    k          : number of nearest neighbours (= candidate min_samples - 1).

    Returns
    -------
    1-D array of k-distances in km, sorted ascending.
    """
    nn = NearestNeighbors(
        n_neighbors=k + 1,    # +1 because the point itself is neighbour 0
        algorithm="ball_tree",
        metric="haversine",
        n_jobs=-1,
    )
    nn.fit(coords_rad)
    distances, _ = nn.kneighbors(coords_rad)
    kdist_rad = distances[:, k]              # k-th column = distance to k-th NN
    kdist_km  = kdist_rad * EARTH_RADIUS_KM  # convert radians → km
    return np.sort(kdist_km)


def plot_elbow(
    kdist_km: np.ndarray,
    knee_idx: int,
    knee_eps_km: float,
    window: str,
    k: int,
    out_path: Path,
) -> None:
    """
    Render and save the k-distance elbow plot for one time window.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(kdist_km))
    ax.plot(x, kdist_km, color="#2563eb", linewidth=1.2, label=f"{k}-distance")

    # Mark the knee
    ax.axvline(x=knee_idx, color="#dc2626", linewidth=1.5, linestyle="--", alpha=0.85)
    ax.axhline(y=knee_eps_km, color="#dc2626", linewidth=1.5, linestyle="--", alpha=0.85)
    ax.scatter(
        [knee_idx], [knee_eps_km],
        color="#dc2626", zorder=5, s=70,
        label=f"Knee: eps ≈ {knee_eps_km:.4f} km  ({knee_eps_km * 1000:.1f} m)",
    )

    ax.set_xlabel("Points sorted by distance", fontsize=11)
    ax.set_ylabel(f"{k}-th nearest neighbour distance (km)", fontsize=11)
    ax.set_title(
        f"k-Distance Elbow Plot — {window.replace('_', ' ').title()}  (k={k})",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))

    # Annotation box
    ax.annotate(
        f"Suggested eps = {knee_eps_km:.4f} km\n"
        f"             = {knee_eps_km * 1000:.1f} m\n"
        f"  in radians = {knee_eps_km / EARTH_RADIUS_KM:.6f}",
        xy=(knee_idx, knee_eps_km),
        xytext=(0.55, 0.25),
        textcoords="axes fraction",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#dc2626", alpha=0.85),
        arrowprops=dict(arrowstyle="->", color="#dc2626"),
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Saved plot → %s", out_path)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_tuning(
    indir: Path,
    outdir: Path,
    k: int,
    sample_size: int | None,
) -> dict[str, dict]:
    """
    Run k-distance analysis for every window parquet found in *indir*.

    Returns
    -------
    Dict  window → {"eps_km": float, "eps_rad": float, "min_samples": int,
                    "n_points_used": int}
    """
    outdir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    parquet_files = sorted(indir.glob("*.parquet"))
    if not parquet_files:
        log.error("No parquet files found in %s — run Stage 2 first.", indir)
        sys.exit(1)

    # Sort by canonical window order where possible
    def _sort_key(p: Path) -> int:
        try:
            return WINDOW_ORDER.index(p.stem)
        except ValueError:
            return 99

    parquet_files = sorted(parquet_files, key=_sort_key)

    for pf in parquet_files:
        window = pf.stem
        log.info("=" * 55)
        log.info("Window: %s", window)

        df = pd.read_parquet(pf, columns=["pickup_lat_rad", "pickup_lon_rad"])
        log.info("  Loaded %d rows", len(df))

        # Validate columns
        if "pickup_lat_rad" not in df.columns or "pickup_lon_rad" not in df.columns:
            log.warning("  Skipping %s — missing radian columns (run Stage 2 first).", window)
            continue

        coords = df[["pickup_lat_rad", "pickup_lon_rad"]].to_numpy(dtype=float)

        # Subsample for speed (elbow shape stabilises well below 100k points)
        n_used = len(coords)
        if sample_size and len(coords) > sample_size:
            rng = np.random.default_rng(seed=42)
            idx = rng.choice(len(coords), size=sample_size, replace=False)
            coords = coords[idx]
            n_used = sample_size
            log.info("  Subsampled to %d points for speed", n_used)

        log.info("  Computing %d-distances (ball_tree, haversine)…", k)
        kdist_km = compute_kdistances(coords, k)

        # Knee detection
        knee_idx     = detect_knee(kdist_km)
        knee_eps_km  = float(kdist_km[knee_idx])
        knee_eps_rad = knee_eps_km / EARTH_RADIUS_KM

        log.info(
            "  Knee detected at index %d  →  eps ≈ %.4f km  (%.1f m)  =  %.6f rad",
            knee_idx, knee_eps_km, knee_eps_km * 1000, knee_eps_rad,
        )
        log.info("  Suggested min_samples = %d  (= k + 1)", k + 1)

        # Plot
        plot_path = outdir / f"elbow_{window}_k{k}.png"
        plot_elbow(
            kdist_km=kdist_km,
            knee_idx=knee_idx,
            knee_eps_km=knee_eps_km,
            window=window,
            k=k,
            out_path=plot_path,
        )

        results[window] = {
            "eps_km":       knee_eps_km,
            "eps_rad":      knee_eps_rad,
            "min_samples":  k + 1,
            "n_points_used": n_used,
        }

    # Summary table
    log.info("=" * 55)
    log.info("HYPERPARAMETER SUGGESTIONS (use these in dbscan_model.py)")
    log.info("%-16s  %10s  %12s  %12s  %s",
             "Window", "eps_km", "eps_rad", "min_samples", "n_points")
    log.info("-" * 70)
    for window, r in results.items():
        log.info(
            "%-16s  %10.4f  %12.6f  %12d  %d",
            window, r["eps_km"], r["eps_rad"], r["min_samples"], r["n_points_used"],
        )
    log.info("=" * 55)

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="tune_eps_minpts",
        description=(
            "Stage 3a helper — k-distance elbow plots for DBSCAN hyperparameter selection.\n"
            "Reads per-window Parquet files from --indir, saves PNG plots to --outdir."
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
        default="reports",
        metavar="DIR",
        help="Directory to save elbow plot PNGs (default: reports/).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        metavar="N",
        help=(
            "k for k-distance plot (default: 5).  "
            "The suggested min_samples = k + 1.  "
            "Larger k = denser cluster definition."
        ),
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=50_000,
        metavar="N",
        help=(
            "Maximum rows to use per window for the k-NN fit "
            "(default: 50 000).  Set 0 to use all rows (slow for 2.5M)."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    sample_size = args.sample_size if args.sample_size > 0 else None
    run_tuning(
        indir=Path(args.indir),
        outdir=Path(args.outdir),
        k=args.k,
        sample_size=sample_size,
    )


if __name__ == "__main__":
    main()
