import time
import argparse
from pathlib import Path

import yaml
import requests
import numpy as np
import pandas as pd
import geopandas as gpd


OSRM_TABLE_URL = "https://router.project-osrm.org/table/v1/driving"
HEADERS = {"User-Agent": "UrbanAlpha-MMR-Research/1.0 (+https://github.com/urbanalpha-local)"}

# Major MMR employment & transit anchors (lat, lon)
MMR_HUBS = {
    "bkc": (19.0653, 72.8687),
    "lower_parel": (18.9977, 72.8295),
    "thane_wagle": (19.1973, 72.9547),
    "airoli": (19.1568, 72.9986),
    "belapur": (19.0189, 73.0395),
    "nmia": (18.9902, 73.0695),
}

# Multiply OSRM free-flow minutes by 1.35 to approximate typical daytime MMR road conditions
CONGESTION_FACTOR = 1.35


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: float, lon2: float) -> np.ndarray:
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def fetch_osrm_batch(
    src_latlon: list[tuple[float, float]],
    dst_latlon: list[tuple[float, float]],
    batch_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fetch (n_src, n_dst) driving durations (minutes) and distances (km) via OSRM Table API."""
    # OSRM expects lon,lat ordering
    coords = [f"{lon:.5f},{lat:.5f}" for lat, lon in (src_latlon + dst_latlon)]
    n_s = len(src_latlon)
    n_d = len(dst_latlon)

    url = f"{OSRM_TABLE_URL}/{';'.join(coords)}"
    params = {
        "sources": ";".join(str(i) for i in range(n_s)),
        "destinations": ";".join(str(n_s + j) for j in range(n_d)),
        "annotations": "duration,distance",
    }

    last_err = None
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=45)
            if r.status_code == 200:
                payload = r.json()
                if payload.get("code") == "Ok":
                    dur_s = np.array(
                        [[np.nan if v is None else float(v) for v in row] for row in payload["durations"]],
                        dtype=np.float64,
                    )
                    dist_m = np.array(
                        [[np.nan if v is None else float(v) for v in row] for row in payload["distances"]],
                        dtype=np.float64,
                    )
                    print(f"  [batch {batch_id}] OK ({n_s} hexes x {n_d} hubs)")
                    return (dur_s / 60.0) * CONGESTION_FACTOR, dist_m / 1000.0
                last_err = f"OSRM code={payload.get('code')}"
            else:
                last_err = f"HTTP {r.status_code}"
        except Exception as e:
            last_err = str(e)
        wait_s = 2 + 2 * attempt
        print(f"  [batch {batch_id}] retry ({last_err}) in {wait_s}s...")
        time.sleep(wait_s)

    raise RuntimeError(f"OSRM Table API failed on batch {batch_id}: {last_err}")


def build_road_commutes(cfg: dict, batch_size: int = 35) -> pd.DataFrame:
    hex_gdf = gpd.read_parquet(cfg["paths"]["hexes_parquet"]).sort_values("h3_id").reset_index(drop=True)
    hub_names = list(MMR_HUBS.keys())
    hub_coords = [MMR_HUBS[k] for k in hub_names]

    n_hex = len(hex_gdf)
    n_hub = len(hub_names)
    dur_mat = np.full((n_hex, n_hub), np.nan, dtype=np.float64)
    dist_mat = np.full((n_hex, n_hub), np.nan, dtype=np.float64)

    print(f"Querying OSRM real road-network travel times for {n_hex} MMR hexes x {n_hub} hubs...")
    lat_arr = hex_gdf["lat"].to_numpy(dtype=float)
    lon_arr = hex_gdf["lon"].to_numpy(dtype=float)

    for b_idx, start in enumerate(range(0, n_hex, batch_size), start=1):
        end = min(start + batch_size, n_hex)
        src_pts = list(zip(lat_arr[start:end], lon_arr[start:end]))
        d_min, d_km = fetch_osrm_batch(src_pts, hub_coords, batch_id=b_idx)
        dur_mat[start:end] = d_min
        dist_mat[start:end] = d_km
        if end < n_hex:
            time.sleep(1.1)

    # Straight-line haversine distances for circuity calculation & rare wetland/creek null fallback
    hav_mat = np.column_stack([haversine_km(lat_arr, lon_arr, h_lat, h_lon) for h_lat, h_lon in hub_coords])
    missing = ~np.isfinite(dur_mat) | ~np.isfinite(dist_mat)
    if missing.any():
        print(f"  Imputing {int(missing.sum())} unroutable creek/wetland pairs with 1.45x haversine @ 24 km/h...")
        dist_mat = np.where(missing, hav_mat * 1.45, dist_mat)
        dur_mat = np.where(missing, (dist_mat / 24.0) * 60.0, dur_mat)

    circuity_mat = dist_mat / np.maximum(hav_mat, 1.0)

    out = pd.DataFrame({"h3_id": hex_gdf["h3_id"].to_numpy()})
    for j, h_name in enumerate(hub_names):
        out[f"road_tt_{h_name}_min"] = np.round(dur_mat[:, j], 2)

    job_cols = [f"road_tt_{k}_min" for k in ("bkc", "lower_parel", "thane_wagle", "airoli", "belapur")]
    out["road_avg_hub_min"] = np.round(np.mean(dur_mat, axis=1), 2)
    out["road_min_job_hub_min"] = np.round(out[job_cols].min(axis=1), 2)
    out["road_circuity_ratio"] = np.round(np.clip(np.median(circuity_mat, axis=1), 1.05, 3.0), 3)

    out_path = Path("data/processed/hex_road_commute.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)

    print(f"\nSaved real OSRM road travel times ({out.shape[0]} hexes x {out.shape[1]} cols) -> {out_path}")
    summary = out.merge(hex_gdf[["h3_id", "corridor"]], on="h3_id")
    print("\nMedian Real Road Commute (min) & Circuity Ratio by Corridor:")
    print(
        summary.groupby("corridor")[
            ["road_tt_bkc_min", "road_tt_thane_wagle_min", "road_tt_belapur_min", "road_min_job_hub_min", "road_circuity_ratio"]
        ]
        .median()
        .round(2)
        .to_string()
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch real OSRM road-network travel times for MMR H3 hexes.")
    parser.parse_args()
    build_road_commutes(load_config())