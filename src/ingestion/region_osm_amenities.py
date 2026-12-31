"""Multi-region OpenStreetMap urban amenity extractor matching MMR's exact 19 OSM columns.

Uses a single combined `out tags center;` Overpass query per region (4 total requests across
PMR, Nagpur, Nashik, and Sambhajinagar) and classifies the 7 POI/road categories locally.
"""

from __future__ import annotations

import argparse
import json
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from sklearn.neighbors import BallTree

from src.config.regions import REPO_ROOT, get_region

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RAW_OSM_DIR = REPO_ROOT / "data" / "raw" / "osm"
EARTH_RADIUS_KM = 6371.0

HEADERS = {
    "User-Agent": "UrbanAlpha-Research/2.2 (+https://github.com/HansalBhangale/UrbanAlpha)",
    "Accept": "application/json",
}

OVERPASS_MIRRORS = [
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.vk.com/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]


def _build_combined_query(bbox: tuple[float, float, float, float]) -> str:
    min_lon, min_lat, max_lon, max_lat = bbox
    pad = 0.04
    b = f"{min_lat - pad:.5f},{min_lon - pad:.5f},{max_lat + pad:.5f},{max_lon + pad:.5f}"
    return (
        "[out:json][timeout:90][maxsize:67108864];("
        f'nwr["railway"~"^(station|halt|subway_entrance)$"]({b});'
        f'node["station"="subway"]({b});'
        f'nwr["shop"="mall"]({b});'
        f'node["amenity"="marketplace"]({b});'
        f'nwr["office"]({b});'
        f'way["landuse"="commercial"]({b});'
        f'way["building"="commercial"]({b});'
        f'nwr["amenity"~"^(hospital|clinic|school|college|university)$"]({b});'
        f'nwr["leisure"~"^(park|garden|playground)$"]({b});'
        f'way["highway"~"^(motorway|trunk|primary)$"]({b});'
        ");out tags center;"
    )


def _fetch_region_osm(region_id: str, bbox: tuple[float, float, float, float]) -> dict:
    RAW_OSM_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_OSM_DIR / f"{region_id}_all.json"
    if cache_path.exists():
        print(f"  Loaded cached OSM dump -> {cache_path.name}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    query = _build_combined_query(bbox)
    last_err = ""

    for attempt in range(len(OVERPASS_MIRRORS) * 2):
        mirror = OVERPASS_MIRRORS[attempt % len(OVERPASS_MIRRORS)]
        try:
            resp = requests.post(mirror, data={"data": query}, headers=HEADERS, timeout=105)
            if resp.status_code != 200:
                snippet = resp.text[:160].replace("\n", " ")
                raise RuntimeError(f"HTTP {resp.status_code}: {snippet}")
            data = resp.json()
            if "elements" not in data:
                raise RuntimeError("Missing 'elements' in Overpass JSON response")
            cache_path.write_text(json.dumps(data), encoding="utf-8")
            print(f"  Fetched {len(data['elements'])} OSM elements from {mirror}", flush=True)
            time.sleep(2.0)
            return data
        except Exception as exc:  # noqa: BLE001
            last_err = f"{mirror} -> {type(exc).__name__}: {exc}"
            print(f"  [WARN] Attempt {attempt + 1} failed ({last_err}); trying next mirror...", flush=True)
            time.sleep(4.0 * (attempt + 1))

    raise RuntimeError(f"All Overpass mirrors failed for {region_id}: {last_err}")


def _classify_elements(data: dict) -> dict[str, list[tuple[float, float]]]:
    buckets: dict[str, list[tuple[float, float]]] = {
        "rail": [],
        "mall": [],
        "commercial": [],
        "hospital": [],
        "edu": [],
        "park": [],
        "arterial": [],
    }

    for el in data.get("elements", []):
        if "lat" in el and "lon" in el:
            pt = (float(el["lat"]), float(el["lon"]))
        elif "center" in el:
            pt = (float(el["center"]["lat"]), float(el["center"]["lon"]))
        else:
            continue

        tags = el.get("tags") or {}
        el_type = el.get("type")
        amenity = tags.get("amenity")

        if tags.get("railway") in ("station", "halt", "subway_entrance") or tags.get("station") == "subway":
            buckets["rail"].append(pt)
        if tags.get("shop") == "mall" or amenity == "marketplace":
            buckets["mall"].append(pt)
        if "office" in tags or tags.get("landuse") == "commercial" or tags.get("building") == "commercial":
            buckets["commercial"].append(pt)
        if amenity in ("hospital", "clinic"):
            buckets["hospital"].append(pt)
        if amenity in ("school", "college", "university"):
            buckets["edu"].append(pt)
        if tags.get("leisure") in ("park", "garden", "playground"):
            buckets["park"].append(pt)
        if el_type == "way" and tags.get("highway") in ("motorway", "trunk", "primary"):
            buckets["arterial"].append(pt)

    return buckets


def _tree_metrics(
    hex_rad: np.ndarray,
    poi_pts: list[tuple[float, float]],
    radii_km: list[float],
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    n = len(hex_rad)
    if not poi_pts:
        return np.full(n, 25.0, dtype=float), {r: np.zeros(n, dtype=int) for r in radii_km}

    poi_rad = np.radians(np.array(poi_pts, dtype=float))
    tree = BallTree(poi_rad, metric="haversine")
    dists_rad, _ = tree.query(hex_rad, k=1)
    nearest_km = np.clip(dists_rad[:, 0] * EARTH_RADIUS_KM, 0.05, 50.0)

    counts: dict[float, np.ndarray] = {}
    for r_km in radii_km:
        counts[r_km] = tree.query_radius(hex_rad, r=r_km / EARTH_RADIUS_KM, count_only=True).astype(int)
    return nearest_km, counts


def _minmax01(series: pd.Series) -> pd.Series:
    lo, hi = float(series.min()), float(series.max())
    if hi <= lo:
        return pd.Series(0.5, index=series.index)
    return (series - lo) / (hi - lo)


def build_region_osm_amenities(region_id: str) -> pd.DataFrame:
    reg = get_region(region_id)
    hex_path = PROCESSED_DIR / f"{region_id}_hexes.parquet"
    if not hex_path.exists():
        raise FileNotFoundError(f"Missing {hex_path}. Run region_grid first.")

    hex_gdf = gpd.read_parquet(hex_path)[["h3_id", "lat", "lon"]].reset_index(drop=True)
    hex_rad = np.radians(hex_gdf[["lat", "lon"]].to_numpy(dtype=float))

    print(f"[{region_id}] Fetching combined OSM amenities (1 query)...", flush=True)
    raw_osm = _fetch_region_osm(region_id, reg.bbox)
    pois = _classify_elements(raw_osm)
    for cat, pts in pois.items():
        print(f"  OSM {cat}: {len(pts)} features", flush=True)

    d_rail, c_rail = _tree_metrics(hex_rad, pois["rail"], [2.0, 4.0])
    d_mall, c_mall = _tree_metrics(hex_rad, pois["mall"], [3.0])
    d_comm, c_comm = _tree_metrics(hex_rad, pois["commercial"], [2.0, 5.0])
    d_hosp, c_hosp = _tree_metrics(hex_rad, pois["hospital"], [2.0])
    d_edu, c_edu = _tree_metrics(hex_rad, pois["edu"], [2.0])
    _, c_park = _tree_metrics(hex_rad, pois["park"], [2.0])
    d_art, c_art = _tree_metrics(hex_rad, pois["arterial"], [1.5])

    df = pd.DataFrame(
        {
            "h3_id": hex_gdf["h3_id"].astype(str),
            "region_id": region_id,
            "dist_nearest_rail_km": np.round(d_rail, 3),
            "osm_rail_2km": c_rail[2.0],
            "osm_rail_4km": c_rail[4.0],
            "dist_nearest_mall_km": np.round(d_mall, 3),
            "osm_malls_3km": c_mall[3.0],
            "dist_nearest_office_km": np.round(d_comm, 3),
            "osm_commercial_2km": c_comm[2.0],
            "osm_commercial_5km": c_comm[5.0],
            "dist_nearest_hospital_km": np.round(d_hosp, 3),
            "osm_hospitals_2km": c_hosp[2.0],
            "dist_nearest_edu_km": np.round(d_edu, 3),
            "osm_edu_2km": c_edu[2.0],
            "osm_parks_2km": c_park[2.0],
            "dist_nearest_arterial_km": np.round(d_art, 3),
            "osm_arterial_1500m": c_art[1.5],
        }
    )

    df["osm_rail_access_score"] = np.round(
        0.65 * np.exp(-df["dist_nearest_rail_km"] / 2.5) + 0.35 * _minmax01(np.log1p(df["osm_rail_4km"])),
        4,
    )
    df["osm_civic_index"] = np.round(
        0.40 * _minmax01(np.log1p(df["osm_hospitals_2km"]))
        + 0.40 * _minmax01(np.log1p(df["osm_edu_2km"]))
        + 0.20 * _minmax01(np.log1p(df["osm_parks_2km"])),
        4,
    )
    df["osm_commercial_index"] = np.round(
        0.45 * _minmax01(np.log1p(df["osm_commercial_2km"]))
        + 0.30 * _minmax01(np.log1p(df["osm_commercial_5km"]))
        + 0.25 * _minmax01(np.log1p(df["osm_malls_3km"])),
        4,
    )
    df["osm_livability_index"] = np.round(
        0.35 * df["osm_rail_access_score"]
        + 0.35 * df["osm_civic_index"]
        + 0.30 * df["osm_commercial_index"],
        4,
    )

    out_path = PROCESSED_DIR / f"{region_id}_osm_amenities.parquet"
    df.to_parquet(out_path, index=False)
    print(f"[{region_id}] Saved {out_path.name} ({df.shape})", flush=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch OSM amenities for a Maharashtra region.")
    parser.add_argument("--region", required=True, choices=["pmr", "nagpur", "nashik", "sambhajinagar"])
    args = parser.parse_args()
    build_region_osm_amenities(args.region)


if __name__ == "__main__":
    main()