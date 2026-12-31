"""Multi-region OSRM road commute & circuity extractor matching MMR's hex_road_commute.parquet schema."""

from __future__ import annotations

import argparse
import math
import time
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from src.config.regions import REPO_ROOT, compute_universal_hub_commutes, get_region

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OSRM_TABLE_URL = "https://router.project-osrm.org/table/v1/driving/{coords}"
CONGESTION_FACTOR = 1.35
FALLBACK_SPEED_KMPH = 26.0
FALLBACK_CIRCUITY = 1.35
BATCH_SIZE = 40


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def _query_osrm_batch(
    origins: list[tuple[float, float]],
    dests: list[tuple[float, float]],
    retries: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Query OSRM Table API for (len(origins), len(dests)) durations_sec and distances_m."""
    all_pts = origins + dests
    coords_str = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in all_pts)
    sources = ";".join(str(i) for i in range(len(origins)))
    destinations = ";".join(str(len(origins) + j) for j in range(len(dests)))

    url = OSRM_TABLE_URL.format(coords=coords_str)
    params = {
        "sources": sources,
        "destinations": destinations,
        "annotations": "duration,distance",
    }

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if data.get("code") != "Ok":
                raise RuntimeError(f"OSRM returned code={data.get('code')}: {data.get('message')}")
            durs = np.array(
                [[np.nan if v is None else float(v) for v in row] for row in data["durations"]],
                dtype=float,
            )
            dists = np.array(
                [[np.nan if v is None else float(v) for v in row] for row in data["distances"]],
                dtype=float,
            )
            return durs, dists
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(2.0 * (attempt + 1))

    raise RuntimeError(f"OSRM batch failed after {retries} attempts: {last_err}") from last_err


def build_region_road_commute(region_id: str) -> pd.DataFrame:
    reg = get_region(region_id)
    hex_path = PROCESSED_DIR / f"{region_id}_hexes.parquet"
    if not hex_path.exists():
        raise FileNotFoundError(f"Missing {hex_path}. Run region_grid first.")

    hex_gdf = gpd.read_parquet(hex_path)[["h3_id", "lat", "lon"]].reset_index(drop=True)
    hubs = list(reg.hubs)
    dests = [(h.lat, h.lon) for h in hubs]

    n_hex = len(hex_gdf)
    n_hubs = len(hubs)
    dur_min_mat = np.full((n_hex, n_hubs), np.nan, dtype=float)
    dist_km_mat = np.full((n_hex, n_hubs), np.nan, dtype=float)
    hav_km_mat = np.zeros((n_hex, n_hubs), dtype=float)

    for i, r in enumerate(hex_gdf.itertuples(index=False)):
        for j, h in enumerate(hubs):
            hav_km_mat[i, j] = max(0.2, _haversine_km(float(r.lat), float(r.lon), h.lat, h.lon))

    print(f"[{region_id}] Querying OSRM for {n_hex} hexes x {n_hubs} hubs (congestion={CONGESTION_FACTOR}x)...", flush=True)
    fallback_pairs = 0
    for start in range(0, n_hex, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_hex)
        origins = [(float(hex_gdf.loc[k, "lat"]), float(hex_gdf.loc[k, "lon"])) for k in range(start, end)]
        durs_s, dists_m = _query_osrm_batch(origins, dests)

        for local_i in range(end - start):
            gi = start + local_i
            for j in range(n_hubs):
                d_sec = durs_s[local_i, j]
                d_m = dists_m[local_i, j]
                if np.isfinite(d_sec) and np.isfinite(d_m) and d_sec > 0:
                    dur_min_mat[gi, j] = (d_sec / 60.0) * CONGESTION_FACTOR
                    dist_km_mat[gi, j] = d_m / 1000.0
                else:
                    fallback_pairs += 1
                    est_km = hav_km_mat[gi, j] * FALLBACK_CIRCUITY
                    dist_km_mat[gi, j] = est_km
                    dur_min_mat[gi, j] = (est_km / FALLBACK_SPEED_KMPH) * 60.0 * CONGESTION_FACTOR

        print(f"  OSRM batch {end}/{n_hex} done", flush=True)
        time.sleep(0.6)

    rows: list[dict[str, Any]] = []
    job_hub_indices = [j for j, h in enumerate(hubs) if h.role != "airport"] or list(range(n_hubs))
    for i, hid in enumerate(hex_gdf["h3_id"]):
        rec: dict[str, Any] = {"h3_id": str(hid)}
        for j, h in enumerate(hubs):
            rec[h.commute_col] = round(float(dur_min_mat[i, j]), 2)
        rec["road_avg_hub_min"] = round(float(np.mean(dur_min_mat[i, :])), 2)
        rec["road_min_job_hub_min"] = round(float(np.min(dur_min_mat[i, job_hub_indices])), 2)
        circ_ratios = np.clip(dist_km_mat[i, :] / hav_km_mat[i, :], 1.05, 3.0)
        rec["road_circuity_ratio"] = round(float(np.mean(circ_ratios)), 4)
        rec["region_id"] = region_id
        rows.append(rec)

    out_df = compute_universal_hub_commutes(pd.DataFrame(rows), region_id)
    out_path = PROCESSED_DIR / f"{region_id}_road_commute.parquet"
    out_df.to_parquet(out_path, index=False)
    print(
        f"[{region_id}] Saved {out_path.name} ({out_df.shape}) | fallback_pairs={fallback_pairs} | "
        f"road_avg_hub_min={out_df['road_avg_hub_min'].min():.1f}..{out_df['road_avg_hub_min'].max():.1f} min",
        flush=True,
    )
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch OSRM road commute times for a Maharashtra region.")
    parser.add_argument("--region", required=True, choices=["pmr", "nagpur", "nashik", "sambhajinagar"])
    args = parser.parse_args()
    build_region_road_commute(args.region)


if __name__ == "__main__":
    main()