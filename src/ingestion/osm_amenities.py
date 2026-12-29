import time
import argparse
from pathlib import Path

import yaml
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from scipy.spatial import cKDTree


OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

OVERPASS_HEADERS = {
    "User-Agent": "UrbanAlpha-MMR-Research/1.0 (+https://github.com/urbanalpha-local)",
    "Accept": "application/json, */*;q=0.8",
    "Accept-Encoding": "gzip, deflate",
    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
}


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def query_overpass(ql: str, label: str, timeout: int = 120) -> list[dict]:
    """Run an Overpass QL query with explicit OSM-compliant headers and mirror failover."""
    last_err = None
    for attempt in range(len(OVERPASS_MIRRORS) * 2):
        url = OVERPASS_MIRRORS[attempt % len(OVERPASS_MIRRORS)]
        try:
            r = requests.post(
                url,
                data={"data": ql.strip()},
                headers=OVERPASS_HEADERS,
                timeout=timeout,
            )
            if r.status_code == 200:
                data = r.json()
                elems = data.get("elements", [])
                print(f"  [{label:16s}] OK via {url.split('/')[2]} -> {len(elems):,} features")
                return elems
            last_err = f"HTTP {r.status_code}"
        except Exception as e:
            last_err = str(e)
        wait_s = 3 + 2 * (attempt % 3)
        print(f"  [{label:16s}] retry ({last_err}) via next mirror in {wait_s}s...")
        time.sleep(wait_s)
    raise RuntimeError(f"All Overpass mirrors failed for '{label}': {last_err}")


def elements_to_utm_xy(elements: list[dict], metric_crs: str) -> np.ndarray:
    """Convert Overpass node/way/relation centers into (M, 2) UTM coordinates (meters)."""
    pts = []
    for el in elements:
        if "lat" in el and "lon" in el:
            pts.append((float(el["lon"]), float(el["lat"])))
        elif "center" in el and "lat" in el["center"] and "lon" in el["center"]:
            pts.append((float(el["center"]["lon"]), float(el["center"]["lat"])))
    if not pts:
        return np.empty((0, 2), dtype=np.float64)

    gdf = gpd.GeoDataFrame(
        geometry=[Point(lon, lat) for lon, lat in pts],
        crs="EPSG:4326",
    ).to_crs(metric_crs)
    return np.column_stack([gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy()])


def dist_and_count(
    hex_xy: np.ndarray,
    poi_xy: np.ndarray,
    radii_m: tuple[float, ...] = (2000.0,),
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    """Compute nearest distance (km) and counts within specified radii (meters) via KDTree."""
    n = len(hex_xy)
    if len(poi_xy) == 0:
        return np.full(n, 25.0, dtype=np.float64), {r: np.zeros(n, dtype=np.float64) for r in radii_m}

    tree = cKDTree(poi_xy)
    dists_m, _ = tree.query(hex_xy, k=1)
    dists_km = np.clip(dists_m / 1000.0, 0.05, 25.0)
    counts = {
        r: np.array([len(idx) for idx in tree.query_ball_point(hex_xy, r=r)], dtype=np.float64)
        for r in radii_m
    }
    return dists_km, counts


def build_osm_amenities(cfg: dict) -> pd.DataFrame:
    hex_gdf = gpd.read_parquet(cfg["paths"]["hexes_parquet"])
    metric_crs = cfg["spatial"]["crs_metric"]

    min_lon, min_lat, max_lon, max_lat = hex_gdf.total_bounds
    bbox = f"{min_lat - 0.04:.4f},{min_lon - 0.04:.4f},{max_lat + 0.04:.4f},{max_lon + 0.04:.4f}"
    print(f"Fetching OpenStreetMap MMR urban fabric for bbox ({bbox})...")

    # Batched Call 1: Rail, malls, offices/commercial, hospitals, schools/colleges, parks
    q_pois = f"""
    [out:json][timeout:90];
    (
      nwr["railway"~"^(station|halt)$"]({bbox});
      nwr["shop"="mall"]({bbox});
      nwr["office"]({bbox});
      way["landuse"="commercial"]({bbox});
      way["building"="commercial"]({bbox});
      nwr["amenity"~"^(hospital|school|college|university)$"]({bbox});
      way["leisure"~"^(park|garden)$"]({bbox});
    );
    out center tags;
    """

    # Batched Call 2: Arterial highways (motorway, trunk, primary)
    q_roads = f"""
    [out:json][timeout:90];
    (
      way["highway"~"^(motorway|trunk|primary)$"]({bbox});
    );
    out center tags;
    """

    poi_el = query_overpass(q_pois, "mmr_pois")
    time.sleep(3.0)
    road_el = query_overpass(q_roads, "arterial_roads")

    # Bucket POIs cleanly by OSM tag
    rail_el, suburban_rail_el = [], []
    mall_el, office_el, hosp_el, edu_el, park_el = [], [], [], [], []

    for e in poi_el:
        tags = e.get("tags", {})
        if tags.get("railway") in ("station", "halt"):
            rail_el.append(e)
            if tags.get("station") != "subway" and tags.get("subway") != "yes":
                suburban_rail_el.append(e)
        if tags.get("shop") == "mall":
            mall_el.append(e)
        if "office" in tags or tags.get("landuse") == "commercial" or tags.get("building") == "commercial":
            office_el.append(e)
        if tags.get("amenity") == "hospital":
            hosp_el.append(e)
        if tags.get("amenity") in ("school", "college", "university"):
            edu_el.append(e)
        if tags.get("leisure") in ("park", "garden"):
            park_el.append(e)

    print("\nCategorized OSM POI counts across MMR:")
    print(
        f"  Suburban Rail={len(suburban_rail_el):,} | All Rail={len(rail_el):,} | "
        f"Malls={len(mall_el):,} | Offices/Comm={len(office_el):,} | "
        f"Hospitals={len(hosp_el):,} | Schools/Colleges={len(edu_el):,} | "
        f"Parks={len(park_el):,} | Arterial Segments={len(road_el):,}"
    )

    hex_xy = np.column_stack([hex_gdf["utm_x"].to_numpy(dtype=float), hex_gdf["utm_y"].to_numpy(dtype=float)])

    d_rail, c_rail = dist_and_count(hex_xy, elements_to_utm_xy(suburban_rail_el or rail_el, metric_crs), radii_m=(2000.0, 4000.0))
    d_mall, c_mall = dist_and_count(hex_xy, elements_to_utm_xy(mall_el, metric_crs), radii_m=(3000.0,))
    d_off, c_off = dist_and_count(hex_xy, elements_to_utm_xy(office_el, metric_crs), radii_m=(2000.0, 5000.0))
    d_hosp, c_hosp = dist_and_count(hex_xy, elements_to_utm_xy(hosp_el, metric_crs), radii_m=(2000.0,))
    d_edu, c_edu = dist_and_count(hex_xy, elements_to_utm_xy(edu_el, metric_crs), radii_m=(2000.0,))
    d_park, c_park = dist_and_count(hex_xy, elements_to_utm_xy(park_el, metric_crs), radii_m=(2000.0,))
    d_road, c_road = dist_and_count(hex_xy, elements_to_utm_xy(road_el, metric_crs), radii_m=(1500.0,))

    out = pd.DataFrame({
        "h3_id": hex_gdf["h3_id"].to_numpy(),
        "dist_nearest_rail_km": np.round(d_rail, 3),
        "osm_rail_2km": c_rail[2000.0].astype(int),
        "osm_rail_4km": c_rail[4000.0].astype(int),
        "dist_nearest_mall_km": np.round(d_mall, 3),
        "osm_malls_3km": c_mall[3000.0].astype(int),
        "dist_nearest_office_km": np.round(d_off, 3),
        "osm_commercial_2km": c_off[2000.0].astype(int),
        "osm_commercial_5km": c_off[5000.0].astype(int),
        "dist_nearest_hospital_km": np.round(d_hosp, 3),
        "osm_hospitals_2km": c_hosp[2000.0].astype(int),
        "dist_nearest_edu_km": np.round(d_edu, 3),
        "osm_edu_2km": c_edu[2000.0].astype(int),
        "osm_parks_2km": c_park[2000.0].astype(int),
        "dist_nearest_arterial_km": np.round(d_road, 3),
        "osm_arterial_1500m": c_road[1500.0].astype(int),
    })

    rail_access = np.exp(-out["dist_nearest_rail_km"] / 3.0)
    civic_density = (
        np.log1p(out["osm_hospitals_2km"]).rank(pct=True) * 0.35
        + np.log1p(out["osm_edu_2km"]).rank(pct=True) * 0.35
        + np.log1p(out["osm_parks_2km"]).rank(pct=True) * 0.15
        + np.log1p(out["osm_malls_3km"]).rank(pct=True) * 0.15
    )
    comm_density = (
        np.log1p(out["osm_commercial_2km"]).rank(pct=True) * 0.50
        + np.log1p(out["osm_commercial_5km"]).rank(pct=True) * 0.30
        + np.log1p(out["osm_arterial_1500m"]).rank(pct=True) * 0.20
    )
    out["osm_rail_access_score"] = np.round(rail_access, 4)
    out["osm_civic_index"] = np.round(civic_density, 4)
    out["osm_commercial_index"] = np.round(comm_density, 4)
    out["osm_livability_index"] = np.round(0.40 * rail_access + 0.30 * civic_density + 0.30 * comm_density, 4)

    out_path = Path("data/processed/hex_osm_amenities.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)

    print(f"\nSaved OSM urban fabric ({out.shape[0]} hexes x {out.shape[1]} cols) -> {out_path}")
    summary = out.merge(hex_gdf[["h3_id", "corridor"]], on="h3_id")
    print("\nMedian OSM Access & Livability by Corridor:")
    print(
        summary.groupby("corridor")[
            ["dist_nearest_rail_km", "osm_commercial_2km", "osm_hospitals_2km", "osm_edu_2km", "osm_livability_index"]
        ]
        .median()
        .round(2)
        .to_string()
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch OpenStreetMap rail, commercial, and civic features for MMR H3 hexes.")
    parser.parse_args()
    build_osm_amenities(load_config())