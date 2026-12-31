"""Phase 2: Fast Resumable Statewide Maharashtra Telemetry (2019-2026) via GEE reduceRegions.

Optimized for ~8,800 H3 Res-6 cells (~2-4 min total):
  - Scopes every ImageCollection per chunk with .filterBounds(chunk_bbox)
  - Removes ee.Algorithms.If() / .size() bottlenecks
  - Uses cloud-free dry-season windows (Jan 1 - May 31) for the 5 milestone years
    (2019, 2021, 2023, 2025, 2026) and single-pass Dynamic World [built, bare]
  - Reduces at 500m scale (~144 pixels per Res-6 hex) in compact 80-hex chunks

Outputs:
  data/processed/discovery/maharashtra_res6_telemetry.parquet
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from pathlib import Path
import socket
import time

import ee
import geopandas as gpd
import h3
import numpy as np
import pandas as pd

from src.discovery.statewide_grid import DISCOVERY_DIR, GRID_OUT, _resolve_gee_project

CHUNKS_DIR = DISCOVERY_DIR / "telemetry_chunks"
TELEMETRY_OUT = DISCOVERY_DIR / "maharashtra_res6_telemetry.parquet"

YEARS = (2019, 2021, 2023, 2025, 2026)
BARE_YEARS = (2021, 2025, 2026)


def _build_chunk_image(chunk_bounds: ee.Geometry) -> tuple[ee.Image, list[str]]:
    """Build a spatially filtered multi-band GEE image strictly for one chunk's bbox."""
    # 1. Static SRTM terrain & ESA WorldCover developability
    srtm = ee.Image("USGS/SRTMGL1_003").select("elevation").toFloat()
    slope = ee.Terrain.slope(srtm).toFloat()
    flat = slope.lte(10).toFloat().rename("flat_frac")

    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    wc_water = wc.eq(80).toFloat().rename("wc_water_frac")
    wc_tree = wc.eq(10).toFloat().rename("wc_tree_frac")
    wc_crop = wc.eq(40).toFloat().rename("wc_crop_frac")
    wc_built = wc.eq(50).toFloat().rename("wc_built_frac")
    developable = (
        wc.neq(80).And(wc.neq(10)).And(slope.lte(12)).toFloat().rename("developable_frac")
    )

    bands: list[ee.Image] = [
        srtm.rename("elev_mean"),
        slope.rename("slope_mean"),
        flat,
        wc_water,
        wc_tree,
        wc_crop,
        wc_built,
        developable,
    ]
    names: list[str] = [
        "elev_mean",
        "slope_mean",
        "flat_frac",
        "wc_water_frac",
        "wc_tree_frac",
        "wc_crop_frac",
        "wc_built_frac",
        "developable_frac",
    ]

    # 2. Dynamic World dry-season (Jan-May) built-up & bare probabilities in single pass
    dw_local = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(chunk_bounds)
    for yr in YEARS:
        start, end = f"{yr}-01-01", f"{yr}-06-01"
        if yr in BARE_YEARS:
            img = (
                dw_local.filterDate(start, end)
                .select(["built", "bare"])
                .mean()
                .rename([f"dw_built_{yr}", f"dw_bare_{yr}"])
                .toFloat()
            )
            bands.append(img)
            names.extend([f"dw_built_{yr}", f"dw_bare_{yr}"])
        else:
            img = (
                dw_local.filterDate(start, end)
                .select(["built"])
                .mean()
                .rename([f"dw_built_{yr}"])
                .toFloat()
            )
            bands.append(img)
            names.append(f"dw_built_{yr}")

    # 3. VIIRS dry-season (Jan-May) stray-light corrected nightlights
    viirs_local = (
        ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG")
        .filterBounds(chunk_bounds)
        .select("avg_rad")
    )
    for yr in YEARS:
        start, end = f"{yr}-01-01", f"{yr}-06-01"
        v_img = (
            viirs_local.filterDate(start, end)
            .mean()
            .max(0)
            .rename(f"viirs_{yr}")
            .toFloat()
        )
        bands.append(v_img)
        names.append(f"viirs_{yr}")

    return ee.Image.cat(bands), names


def _fetch_chunk(
    chunk_idx: int,
    chunk_df: gpd.GeoDataFrame,
    scale: int,
    max_retries: int = 3,
) -> Path:
    out_path = CHUNKS_DIR / f"chunk_{chunk_idx:03d}.parquet"
    if out_path.exists():
        return out_path

    minx, miny, maxx, maxy = chunk_df.total_bounds
    chunk_bounds = ee.Geometry.Rectangle(
        [float(minx) - 0.05, float(miny) - 0.05, float(maxx) + 0.05, float(maxy) + 0.05]
    )
    stacked_img, band_names = _build_chunk_image(chunk_bounds)

    features = []
    for row in chunk_df.itertuples(index=False):
        coords = [[list(pt) for pt in row.geometry.exterior.coords]]
        features.append(
            ee.Feature(
                ee.Geometry.Polygon(coords),
                {"h3_res6": str(row.h3_res6)},
            )
        )
    fc = ee.FeatureCollection(features)

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            reduced = stacked_img.reduceRegions(
                collection=fc,
                reducer=ee.Reducer.mean(),
                scale=scale,
                crs="EPSG:4326",
                tileScale=2,
            ).select(["h3_res6"] + band_names, retainGeometry=False)

            info = reduced.getInfo()
            rows = [f["properties"] for f in info.get("features", [])]
            df = pd.DataFrame(rows)
            for col in band_names:
                if col not in df.columns:
                    df[col] = np.nan
                df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

            df = df[["h3_res6"] + band_names]
            df.to_parquet(out_path, index=False)
            return out_path
        except Exception as exc:
            last_err = exc
            wait = 2.0 * attempt
            print(
                f"  [chunk {chunk_idx:03d}] attempt {attempt}/{max_retries} failed ({exc}); retrying in {wait:.1f}s...",
                flush=True,
            )
            time.sleep(wait)

    raise RuntimeError(f"Chunk {chunk_idx:03d} failed after {max_retries} attempts: {last_err}")


def _add_spatial_lags_and_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Compute historical deltas (2019->2021, 2021->2025, 2023->2026) and 1-ring H3 neighbor lags."""
    out = df.copy()

    # Early momentum (pre-2021 features for blind 2021->2025 backtest)
    out["dw_built_delta_19_21"] = out["dw_built_2021"] - out["dw_built_2019"]
    out["viirs_delta_19_21"] = out["viirs_2021"] - out["viirs_2019"]
    out["viirs_log_2021"] = np.log1p(np.clip(out["viirs_2021"].fillna(0.0), 0.0, None))

    # Ground-truth physical takeoff outcomes (2021 -> 2025)
    out["dw_built_delta_21_25"] = out["dw_built_2025"] - out["dw_built_2021"]
    out["viirs_delta_21_25"] = out["viirs_2025"] - out["viirs_2021"]
    out["viirs_log_delta_21_25"] = (
        np.log1p(np.clip(out["viirs_2025"].fillna(0.0), 0.0, None)) - out["viirs_log_2021"]
    )

    # Live 2026 momentum features (2023 -> 2026 for 2026->2030 forward scoring)
    out["dw_built_delta_23_26"] = out["dw_built_2026"] - out["dw_built_2023"]
    out["viirs_delta_23_26"] = out["viirs_2026"] - out["viirs_2023"]
    out["viirs_log_2026"] = np.log1p(np.clip(out["viirs_2026"].fillna(0.0), 0.0, None))
    out["dw_bare_delta_21_26"] = out["dw_bare_2026"] - out["dw_bare_2021"]

    # 1-ring H3 neighbor spillover pressure (mean + max neighbor built-up & nightlights)
    lag_cols = [
        "dw_built_2021",
        "viirs_2021",
        "dw_built_delta_19_21",
        "dw_built_2026",
        "viirs_2026",
        "dw_built_delta_23_26",
    ]
    id_to_idx = {cid: i for i, cid in enumerate(out["h3_res6"].astype(str))}
    val_mat = out[lag_cols].to_numpy(dtype=np.float64)
    n = len(out)

    nbr_mean = np.full((n, len(lag_cols)), np.nan, dtype=np.float32)
    nbr_max_b21 = np.full(n, np.nan, dtype=np.float32)
    nbr_max_b26 = np.full(n, np.nan, dtype=np.float32)

    for i, cid in enumerate(out["h3_res6"].astype(str)):
        nbr_idxs = [id_to_idx[nb] for nb in h3.grid_disk(cid, 1) if nb != cid and nb in id_to_idx]
        if not nbr_idxs:
            continue
        sub = val_mat[nbr_idxs]
        with np.errstate(all="ignore"):
            nbr_mean[i] = np.nanmean(sub, axis=0)
            nbr_max_b21[i] = np.nanmax(sub[:, 0])
            nbr_max_b26[i] = np.nanmax(sub[:, 3])

    for j, col in enumerate(lag_cols):
        out[f"nbr1_{col}"] = nbr_mean[:, j]
    out["nbr1_max_dw_built_2021"] = nbr_max_b21
    out["nbr1_max_dw_built_2026"] = nbr_max_b26

    # Spillover gradient: neighbor is much more urban than focal cell -> high spillover pressure
    out["spillover_grad_2021"] = out["nbr1_max_dw_built_2021"] - out["dw_built_2021"]
    out["spillover_grad_2026"] = out["nbr1_max_dw_built_2026"] - out["dw_built_2026"]

    return out


def run_telemetry(batch_size: int = 80, workers: int = 8, scale: int = 500) -> pd.DataFrame:
    if not GRID_OUT.exists():
        raise FileNotFoundError(f"Missing {GRID_OUT}. Run src.discovery.statewide_grid first.")

    project_id = _resolve_gee_project()
    if not project_id:
        raise RuntimeError("GEE project ID not found. Set $env:GEE_PROJECT and re-run.")

    socket.setdefaulttimeout(120)
    ee.Initialize(project=project_id)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    # Sorting by h3_res6 keeps every 80-hex chunk geographically compact
    grid = gpd.read_parquet(GRID_OUT).sort_values("h3_res6").reset_index(drop=True)
    n_total = len(grid)
    n_chunks = math.ceil(n_total / batch_size)
    existing = sum(1 for i in range(n_chunks) if (CHUNKS_DIR / f"chunk_{i:03d}.parquet").exists())

    print(
        f"=== STATEWIDE TELEMETRY EXPORT: {n_total:,} Res-6 hexes | "
        f"{n_chunks} chunks ({existing} cached) | scale={scale}m | workers={workers} ===",
        flush=True,
    )

    t0 = time.time()
    completed = existing

    pending = [
        (i, grid.iloc[i * batch_size : (i + 1) * batch_size])
        for i in range(n_chunks)
        if not (CHUNKS_DIR / f"chunk_{i:03d}.parquet").exists()
    ]

    if pending:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(_fetch_chunk, idx, cdf, scale): idx
                for idx, cdf in pending
            }
            for fut in as_completed(futs):
                fut.result()
                completed += 1
                elapsed = time.time() - t0
                if completed % 10 == 0 or completed == n_chunks:
                    rate = (completed - existing) / max(elapsed, 1e-6)
                    eta = (n_chunks - completed) / max(rate, 1e-6)
                    print(
                        f"  Progress: {completed}/{n_chunks} chunks ({completed / n_chunks * 100:.1f}%) "
                        f"[{elapsed:.1f}s elapsed | ETA ~{eta:.0f}s]",
                        flush=True,
                    )

    parts = [pd.read_parquet(CHUNKS_DIR / f"chunk_{i:03d}.parquet") for i in range(n_chunks)]
    tel = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["h3_res6"])
    meta = pd.DataFrame(grid.drop(columns=["geometry"]))
    merged = meta.merge(tel, on="h3_res6", how="left")
    merged = _add_spatial_lags_and_deltas(merged)

    merged.to_parquet(TELEMETRY_OUT, index=False)

    valid_dev = int((merged["developable_frac"].fillna(0) >= 0.25).sum())
    print(f"\nSaved statewide Res-6 telemetry ({len(merged):,} rows, {merged.shape[1]} cols) -> {TELEMETRY_OUT}", flush=True)
    print(f"  Developable cells (>=25% flat non-forest/water): {valid_dev:,} / {len(merged):,}", flush=True)
    print(
        f"  Median dw_built 2021 -> 2026: "
        f"{merged['dw_built_2021'].median():.4f} -> {merged['dw_built_2026'].median():.4f}",
        flush=True,
    )
    print(
        f"  Median VIIRS 2021 -> 2026: "
        f"{merged['viirs_2021'].median():.3f} -> {merged['viirs_2026'].median():.3f}",
        flush=True,
    )
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Export statewide Maharashtra Res-6 telemetry from GEE.")
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--scale", type=int, default=500)
    args = parser.parse_args()
    run_telemetry(batch_size=args.batch_size, workers=args.workers, scale=args.scale)


if __name__ == "__main__":
    main()