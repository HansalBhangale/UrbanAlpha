"""Resumable multi-region Google Earth Engine downloader (Sentinel-2, VIIRS, SRTM, JRC Flood).

Matches MMR's exact config.yaml / gee_export.py contract:
  - Cloud masking: GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED via linkCollection (0.55 / 0.30 Q3)
  - Band order: [B2, B3, B4, B8, B11, B12] -> (6, 128, 128) float32
  - UTM meter grid (EPSG:32643 for MMR/PMR/Nashik/Sambhajinagar, EPSG:32644 for Nagpur)
  - Masked/nodata pixels stored as -1.0; valid pixels clipped to [0.0, 1.0]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import os
from pathlib import Path
import socket
import time
from typing import Any

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import yaml

from src.config.regions import REPO_ROOT

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SAT_DIR = REPO_ROOT / "data" / "raw" / "satellite"
CONFIGS_DIR = REPO_ROOT / "configs"

DEFAULT_BANDS = ("B2", "B3", "B4", "B8", "B11", "B12")
HIGHVOL_URL = "https://earthengine-highvolume.googleapis.com"
HTTP_TIMEOUT_SEC = 60.0

REGION_UTM_CRS: dict[str, str] = {
    "mmr": "EPSG:32643",
    "pmr": "EPSG:32643",
    "nashik": "EPSG:32643",
    "sambhajinagar": "EPSG:32643",
    "nagpur": "EPSG:32644",
}


def load_base_satellite_cfg() -> dict[str, Any]:
    """Auto-discover existing GEE settings from configs/config.yaml."""
    preferred = CONFIGS_DIR / "config.yaml"
    candidates = [preferred] if preferred.exists() else []
    candidates += [p for p in sorted(CONFIGS_DIR.glob("*.y*ml")) if p.name not in ("regions.yaml", "config.yaml")]

    for path in candidates:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            if isinstance(data, dict) and ("satellite" in data or "project" in data):
                print(f"Loaded base GEE settings from {path.name}", flush=True)
                return data
        except Exception:  # noqa: BLE001
            continue
    return {}


def build_quarters(start_year: int = 2019, end_year: int = 2026) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    q_dates = [
        ("Q1", "01-01", "04-01"),
        ("Q2", "04-01", "07-01"),
        ("Q3", "07-01", "10-01"),
        ("Q4", "10-01", "01-01"),
    ]
    for y in range(start_year, end_year + 1):
        for q, s_md, e_md in q_dates:
            end_y = y + 1 if q == "Q4" else y
            out.append((f"{y}{q}", f"{y}-{s_md}", f"{end_y}-{e_md}"))
    return out


def init_ee(project: str | None) -> None:
    socket.setdefaulttimeout(HTTP_TIMEOUT_SEC)
    proj = project or os.getenv("GEE_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")
    kwargs: dict[str, Any] = {"opt_url": HIGHVOL_URL}
    if proj:
        kwargs["project"] = proj
    ee.Initialize(**kwargs)
    if hasattr(ee.data, "setDeadline"):
        ee.data.setDeadline(int(HTTP_TIMEOUT_SEC * 1000))
    print(
        f"GEE initialized (high-volume endpoint, project={proj or 'default'}, timeout={int(HTTP_TIMEOUT_SEC)}s)",
        flush=True,
    )


def _get_info_with_retry(ee_obj: Any, retries: int = 3) -> Any:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            return ee_obj.getInfo()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"GEE getInfo failed after {retries} attempts: {last_err}") from last_err


def _s2_quarterly_composite(
    q_label: str,
    start_date: str,
    end_date: str,
    bands: tuple[str, ...],
    roi: ee.Geometry,
    s2_collection: str,
    cs_collection: str,
    cs_threshold: float,
    monsoon_cs_threshold: float,
) -> ee.Image | None:
    raw_all = (
        ee.ImageCollection(s2_collection)
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )
    if int(_get_info_with_retry(raw_all.size())) == 0:
        return None

    cs_plus = (
        ee.ImageCollection(cs_collection)
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )
    thresh = monsoon_cs_threshold if q_label.endswith("Q3") else cs_threshold
    linked = raw_all.linkCollection(cs_plus, ["cs_cdf"])

    def _mask_cloud(img: ee.Image) -> ee.Image:
        return (
            img.updateMask(img.select("cs_cdf").gte(thresh))
            .select(list(bands))
            .divide(10000.0)
            .toFloat()
        )

    masked = linked.map(_mask_cloud).median()
    raw_fallback = raw_all.select(list(bands)).median().divide(10000.0).toFloat()
    return masked.unmask(raw_fallback).unmask(-1.0).select(list(bands)).toFloat()


def _parse_compute_pixels(raw: Any, bands: tuple[str, ...], patch_px: int) -> np.ndarray:
    """Convert ee.data.computePixels output (structured ndarray or NPY bytes) into (C, H, W) float32."""
    if isinstance(raw, np.ndarray):
        arr = raw
    elif isinstance(raw, (bytes, bytearray, memoryview)):
        arr = np.load(io.BytesIO(bytes(raw)), allow_pickle=False)
    else:
        raise TypeError(f"Unexpected computePixels return type: {type(raw).__name__}")

    if arr.dtype.names:
        patch = np.stack([arr[b].astype(np.float32) for b in bands], axis=0)
    elif arr.ndim == 3 and arr.shape[-1] == len(bands):
        patch = np.transpose(arr.astype(np.float32), (2, 0, 1))
    elif arr.ndim == 3 and arr.shape[0] == len(bands):
        patch = arr.astype(np.float32)
    else:
        raise ValueError(f"Unexpected array shape/dtype from GEE: shape={arr.shape}, dtype={arr.dtype}")

    expected = (len(bands), patch_px, patch_px)
    if patch.shape != expected:
        raise ValueError(f"Expected patch shape {expected}, got {patch.shape}")

    return np.where(np.isnan(patch) | (patch < 0.0), -1.0, np.clip(patch, 0.0, 1.0)).astype(np.float32)


def _download_one_patch(
    composite: ee.Image,
    h3_id: str,
    utm_x: float,
    utm_y: float,
    utm_crs: str,
    out_path: Path,
    bands: tuple[str, ...],
    patch_px: int,
    scale_m: float,
    overwrite: bool = False,
    retries: int = 3,
) -> tuple[str, bool, str]:
    if not overwrite and out_path.exists():
        return h3_id, True, "cached"

    half_span = (patch_px * scale_m) / 2.0
    request = {
        "expression": composite,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": patch_px, "height": patch_px},
            "affineTransform": {
                "scaleX": scale_m,
                "shearX": 0.0,
                "translateX": utm_x - half_span,
                "shearY": 0.0,
                "scaleY": -scale_m,
                "translateY": utm_y + half_span,
            },
            "crsCode": utm_crs,
        },
    }

    last_err = ""
    for attempt in range(retries):
        tmp_path = out_path.with_name(f".{out_path.stem}.tmp.npy")
        try:
            raw = ee.data.computePixels(request)
            patch = _parse_compute_pixels(raw, bands, patch_px)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(tmp_path, patch)
            tmp_path.replace(out_path)
            return h3_id, True, "downloaded"
        except Exception as exc:  # noqa: BLE001
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(2.0 * (attempt + 1))
    return h3_id, False, last_err


def _compute_patch_indices(patch: np.ndarray) -> tuple[float, float, float]:
    # Exact band order: 0:B2, 1:B3, 2:B4(Red), 3:B8(NIR), 4:B11(SWIR1), 5:B12(SWIR2)
    valid_mask = np.all(patch >= 0.0, axis=0)
    valid_frac = float(valid_mask.mean())
    if valid_frac <= 0.0:
        return np.nan, np.nan, 0.0
    eps = 1e-6
    red = patch[2][valid_mask]
    nir = patch[3][valid_mask]
    swir1 = patch[4][valid_mask]
    ndvi = float(np.mean((nir - red) / (nir + red + eps)))
    ndbi = float(np.mean((swir1 - nir) / (swir1 + nir + eps)))
    return ndbi, ndvi, valid_frac


def _persist_s2_indices(region_id: str, new_rows: list[dict[str, Any]]) -> int:
    if not new_rows:
        return 0
    new_df = pd.DataFrame(new_rows)
    out_path = PROCESSED_DIR / f"{region_id}_s2_indices.parquet"
    if out_path.exists():
        old_df = pd.read_parquet(out_path)
        merged = pd.concat([old_df, new_df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["h3_id", "quarter"], keep="last")
    else:
        merged = new_df
    merged = merged.sort_values(["h3_id", "quarter"]).reset_index(drop=True)
    merged.to_parquet(out_path, index=False)
    return len(merged)


def export_sentinel2(
    region_id: str,
    hex_gdf: gpd.GeoDataFrame,
    quarters: list[tuple[str, str, str]],
    bands: tuple[str, ...],
    patch_px: int,
    scale_m: float,
    workers: int,
    s2_collection: str,
    cs_collection: str,
    cs_threshold: float,
    monsoon_cs_threshold: float,
    overwrite: bool = False,
) -> None:
    utm_crs = REGION_UTM_CRS[region_id]
    pts_utm = gpd.GeoSeries.from_xy(hex_gdf["lon"], hex_gdf["lat"], crs="EPSG:4326").to_crs(utm_crs)
    utm_xs = pts_utm.x.to_numpy()
    utm_ys = pts_utm.y.to_numpy()

    minx, miny, maxx, maxy = hex_gdf.total_bounds
    pad = 0.05
    roi = ee.Geometry.Rectangle([float(minx - pad), float(miny - pad), float(maxx + pad), float(maxy + pad)])

    print(
        f"[{region_id}] Sentinel-2 export: {len(hex_gdf)} hexes x {len(quarters)} quarters "
        f"(crs={utm_crs}, shape=({len(bands)},{patch_px},{patch_px}), scale={scale_m}m, workers={workers})",
        flush=True,
    )

    for q_label, s_date, e_date in quarters:
        t0 = time.perf_counter()
        q_dir = SAT_DIR / q_label
        q_dir.mkdir(parents=True, exist_ok=True)

        all_items = [
            (str(hid), float(ux), float(uy), q_dir / f"{hid}.npy")
            for hid, ux, uy in zip(hex_gdf["h3_id"], utm_xs, utm_ys)
        ]
        uncached = all_items if overwrite else [item for item in all_items if not item[3].exists()]

        dl_count = 0
        cache_count = len(all_items) - len(uncached)
        fail_count = 0
        sample_errors: list[str] = []

        if uncached:
            print(f"  {q_label}: building Cloud Score+ composite ({len(uncached)} to fetch, {cache_count} cached)...", flush=True)
            composite = _s2_quarterly_composite(
                q_label=q_label,
                start_date=s_date,
                end_date=e_date,
                bands=bands,
                roi=roi,
                s2_collection=s2_collection,
                cs_collection=cs_collection,
                cs_threshold=cs_threshold,
                monsoon_cs_threshold=monsoon_cs_threshold,
            )
            if composite is None:
                print(f"  {q_label}: 0 Sentinel-2 scenes in GEE (skipped)", flush=True)
                continue

            # Fail-fast probe on the first uncached patch
            probe_item = uncached[0]
            hid, ux, uy, p = probe_item
            _, ok, status = _download_one_patch(
                composite, hid, ux, uy, utm_crs, p, bands, patch_px, scale_m, overwrite=overwrite, retries=2
            )
            if not ok:
                raise RuntimeError(f"[{region_id}] {q_label} probe failed on {hid}: {status}")
            dl_count = 1
            remaining = uncached[1:]

            done_in_pool = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    pool.submit(
                        _download_one_patch,
                        composite,
                        hid,
                        ux,
                        uy,
                        utm_crs,
                        p,
                        bands,
                        patch_px,
                        scale_m,
                        overwrite,
                    )
                    for hid, ux, uy, p in remaining
                ]
                for f in as_completed(futs):
                    hid, ok, status = f.result()
                    done_in_pool += 1
                    if not ok:
                        fail_count += 1
                        if len(sample_errors) < 3:
                            sample_errors.append(f"{hid}: {status}")
                    elif status == "cached":
                        cache_count += 1
                    else:
                        dl_count += 1
                    if done_in_pool % 60 == 0:
                        print(
                            f"    {q_label} progress: {dl_count + cache_count + fail_count}/{len(all_items)} "
                            f"(dl={dl_count}, fail={fail_count}, {time.perf_counter() - t0:.0f}s)",
                            flush=True,
                        )

            if sample_errors:
                print(f"  [WARN] {q_label} sample errors: " + " | ".join(sample_errors), flush=True)

        q_rows: list[dict[str, Any]] = []
        for hid, _, _, p in all_items:
            if not p.exists():
                continue
            ndbi, ndvi, valid_frac = _compute_patch_indices(np.load(p, allow_pickle=False))
            q_rows.append(
                {
                    "h3_id": hid,
                    "region_id": region_id,
                    "quarter": q_label,
                    "ndbi_mean": ndbi,
                    "ndvi_mean": ndvi,
                    "valid_pixel_frac": valid_frac,
                    "patch_path": str(p),
                }
            )

        total_rows = _persist_s2_indices(region_id, q_rows)
        elapsed = time.perf_counter() - t0
        print(
            f"  {q_label}: downloaded={dl_count}, cached={cache_count}, failed={fail_count} "
            f"({elapsed:.1f}s | index_rows={total_rows})",
            flush=True,
        )


def _hex_gdf_to_ee_fc(hex_gdf: gpd.GeoDataFrame) -> ee.FeatureCollection:
    feats = []
    for r in hex_gdf.itertuples(index=False):
        coords = [[float(x), float(y)] for x, y in r.geometry.exterior.coords]
        feats.append(ee.Feature(ee.Geometry.Polygon([coords]), {"h3_id": str(r.h3_id)}))
    return ee.FeatureCollection(feats)


def export_viirs(region_id: str, hex_gdf: gpd.GeoDataFrame, quarters: list[tuple[str, str, str]]) -> None:
    print(f"[{region_id}] VIIRS nightlights export ({len(quarters)} quarterly reduceRegions calls)...", flush=True)
    fc = _hex_gdf_to_ee_fc(hex_gdf)
    rows: list[dict[str, Any]] = []

    for q_label, s_date, e_date in quarters:
        col = (
            ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG")
            .filterDate(s_date, e_date)
            .select("avg_rad")
        )
        n_imgs = int(_get_info_with_retry(col.size()))
        src_name = "VCMSLCFG"
        if n_imgs == 0:
            col = (
                ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG")
                .filterDate(s_date, e_date)
                .select("avg_rad")
            )
            n_imgs = int(_get_info_with_retry(col.size()))
            src_name = "VCMCFG"

        if n_imgs == 0:
            for hid in hex_gdf["h3_id"]:
                rows.append(
                    {
                        "h3_id": str(hid),
                        "region_id": region_id,
                        "quarter": q_label,
                        "viirs_rad_mean": np.nan,
                    }
                )
            print(f"  VIIRS {q_label}: 0 images published yet in GEE (recorded NaN)", flush=True)
            continue

        img = col.median()
        reduced = _get_info_with_retry(img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=500))
        for f in reduced.get("features", []):
            props = f["properties"]
            rows.append(
                {
                    "h3_id": props["h3_id"],
                    "region_id": region_id,
                    "quarter": q_label,
                    "viirs_rad_mean": props.get("mean"),
                }
            )
        print(f"  VIIRS {q_label} ({src_name}, {n_imgs} imgs): {len(reduced.get('features', []))} hexes", flush=True)

    vdf = pd.DataFrame(rows).sort_values(["h3_id", "quarter"]).reset_index(drop=True)
    vdf["viirs_rad_mean"] = pd.to_numeric(vdf["viirs_rad_mean"], errors="coerce")
    vdf["viirs_rad_yoy_growth"] = vdf.groupby("h3_id")["viirs_rad_mean"].pct_change(4, fill_method=None)
    out_path = PROCESSED_DIR / f"{region_id}_viirs_quarterly.parquet"
    vdf.to_parquet(out_path, index=False)
    print(f"[{region_id}] Saved VIIRS quarterly -> {out_path.name} ({len(vdf)} rows)", flush=True)


def export_terrain_and_flood(region_id: str, hex_gdf: gpd.GeoDataFrame) -> None:
    print(f"[{region_id}] SRTM elevation + JRC Global Surface Water export...", flush=True)
    fc = _hex_gdf_to_ee_fc(hex_gdf)
    srtm = ee.Image("USGS/SRTMGL1_003").select("elevation")
    jrc = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select(["occurrence", "seasonality", "max_extent"])
    stacked = srtm.addBands(jrc)

    reduced = _get_info_with_retry(stacked.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=30))
    rows = []
    for f in reduced.get("features", []):
        p = f["properties"]
        elev = float(p.get("elevation") or 0.0)
        occ = float(p.get("occurrence") or 0.0) / 100.0
        max_ext = float(p.get("max_extent") or 0.0)
        low_elev_pen = max(0.0, min(1.0, (15.0 - elev) / 15.0)) if elev < 15.0 else 0.0
        flood_idx = float(np.clip(0.55 * occ + 0.35 * max_ext + 0.10 * low_elev_pen, 0.0, 1.0))
        rows.append(
            {
                "h3_id": p["h3_id"],
                "region_id": region_id,
                "elev_mean_m": elev,
                "jrc_occurrence_pct": float(p.get("occurrence") or 0.0),
                "jrc_max_extent": max_ext,
                "flood_risk_index": flood_idx,
            }
        )

    tdf = pd.DataFrame(rows)
    out_path = PROCESSED_DIR / f"{region_id}_terrain_flood.parquet"
    tdf.to_parquet(out_path, index=False)
    print(f"[{region_id}] Saved terrain & flood -> {out_path.name} ({len(tdf)} rows)", flush=True)


def main() -> None:
    base_cfg = load_base_satellite_cfg()
    default_proj = (base_cfg.get("project") or {}).get("gee_project_id")
    sat_cfg = base_cfg.get("satellite") or {}
    default_px = int(sat_cfg.get("patch_size_px", 128))
    default_scale = float(sat_cfg.get("pixel_scale_m", 10.0))
    default_workers = int(sat_cfg.get("max_workers", 8))
    default_bands = list(sat_cfg.get("bands", DEFAULT_BANDS))
    s2_collection = str(sat_cfg.get("collection", "COPERNICUS/S2_SR_HARMONIZED"))
    cs_collection = str(sat_cfg.get("cloud_score_collection", "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"))
    cs_threshold = float(sat_cfg.get("cs_threshold", 0.55))
    monsoon_cs_threshold = float(sat_cfg.get("monsoon_cs_threshold", 0.30))

    parser = argparse.ArgumentParser(description="Download GEE Sentinel-2, VIIRS, SRTM & JRC data for a region.")
    parser.add_argument("--region", required=True, choices=["pmr", "nagpur", "nashik", "sambhajinagar"])
    parser.add_argument("--project", default=default_proj, help="GCP project ID (auto-read from configs/config.yaml).")
    parser.add_argument("--layers", nargs="+", default=["terrain", "viirs", "s2"], choices=["terrain", "viirs", "s2"])
    parser.add_argument("--bands", nargs="+", default=default_bands)
    parser.add_argument("--patch-px", type=int, default=default_px)
    parser.add_argument("--scale-m", type=float, default=default_scale)
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument("--start-year", type=int, default=2019)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true", help="Re-download existing cached .npy patches.")
    args = parser.parse_args()

    hex_path = PROCESSED_DIR / f"{args.region}_hexes.parquet"
    if not hex_path.exists():
        raise FileNotFoundError(f"{hex_path} not found. Run: uv run python -m src.ingestion.region_grid --region {args.region}")

    hex_gdf = gpd.read_parquet(hex_path)
    quarters = build_quarters(args.start_year, args.end_year)
    init_ee(args.project)

    if "terrain" in args.layers:
        export_terrain_and_flood(args.region, hex_gdf)
    if "viirs" in args.layers:
        export_viirs(args.region, hex_gdf, quarters)
    if "s2" in args.layers:
        export_sentinel2(
            region_id=args.region,
            hex_gdf=hex_gdf,
            quarters=quarters,
            bands=tuple(args.bands),
            patch_px=args.patch_px,
            scale_m=args.scale_m,
            workers=args.workers,
            s2_collection=s2_collection,
            cs_collection=cs_collection,
            cs_threshold=cs_threshold,
            monsoon_cs_threshold=monsoon_cs_threshold,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()