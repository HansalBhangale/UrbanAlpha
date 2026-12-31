"""Phase 1: Unbiased Statewide Maharashtra H3 Res-6 Radar Grid & Gravity Features.

Builds ~8,500 H3 Res-6 hexes covering all Maharashtra districts with zero hardcoded corridors:
  1. Fetches & caches Maharashtra district polygons via GEE (FAO/GAUL_SIMPLIFIED_500m/2025/level2)
  2. Tiles the state into H3 Res-6 cells and assigns each cell to its district
  3. Flags cells overlapping the existing 5-region Res-7 coverage (maharashtra_hexes.parquet)
  4. Computes haversine distances (km) to operational expressways, 2026-2030 pipeline catalysts,
     MIDC/SEZ/Dry-Port nodes, and Tier-1/Tier-2 urban cores
"""

from __future__ import annotations

import json
import os
from typing import Any

import ee
import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely.geometry import Polygon
import yaml

from src.config.regions import REPO_ROOT

DISCOVERY_DIR = REPO_ROOT / "data" / "processed" / "discovery"
DISTRICTS_CACHE = DISCOVERY_DIR / "maharashtra_districts.geojson"
GRID_OUT = DISCOVERY_DIR / "maharashtra_res6_grid.parquet"
EXISTING_HEXES_PATH = REPO_ROOT / "data" / "processed" / "maharashtra_hexes.parquet"

H3_RES = 6

# Operational expressway / major highway interchanges (lat, lon)
OPERATIONAL_CORRIDOR_NODES: list[tuple[str, float, float]] = [
    # Samruddhi Mahamarg (Nagpur -> Igatpuri -> Amane/Bhiwandi)
    ("SAMRUDDHI_NAGPUR", 21.055, 79.025),
    ("SAMRUDDHI_WARDHA", 20.785, 78.610),
    ("SAMRUDDHI_AMRAVATI", 20.895, 77.785),
    ("SAMRUDDHI_KARANJA", 20.485, 77.485),
    ("SAMRUDDHI_MEHKAR", 20.155, 76.575),
    ("SAMRUDDHI_JALNA", 19.865, 75.885),
    ("SAMRUDDHI_SAMBHAJINAGAR", 19.895, 75.425),
    ("SAMRUDDHI_VAIJAPUR", 19.925, 74.735),
    ("SAMRUDDHI_SHIRDI", 19.765, 74.475),
    ("SAMRUDDHI_SINNAR", 19.845, 74.005),
    ("SAMRUDDHI_IGATPURI", 19.695, 73.565),
    ("SAMRUDDHI_AMANE_BHIWANDI", 19.315, 73.115),
    # Mumbai-Pune Expressway + Missing Link (Khopoli-Kusgaon)
    ("MPEW_KALAMBOLI", 19.035, 73.105),
    ("MPEW_KHALAPUR", 18.825, 73.285),
    ("MPEW_LONAVALA", 18.755, 73.405),
    ("MPEW_TALEGAON", 18.735, 73.675),
    ("MPEW_KIWALE", 18.675, 73.735),
    # NH-48 / NH-53 / NH-60 / NH-65 / NH-66 key junctions
    ("NH48_PALGHAR_MANOR", 19.735, 72.915),
    ("NH48_SATARA", 17.685, 74.015),
    ("NH48_KARAD", 17.285, 74.185),
    ("NH48_KOLHAPUR", 16.705, 74.245),
    ("NH65_SOLAPUR", 17.675, 75.905),
    ("NH53_JALGAON", 21.005, 75.565),
    ("NH53_AKOLA", 20.705, 77.005),
    ("NH53_BHANDARA", 21.175, 79.655),
    ("NH66_MAHAD", 18.085, 73.425),
    ("NH66_RATNAGIRI", 16.995, 73.315),
]

# Forward 2026-2030 mega-catalysts (lat, lon)
PIPELINE_CATALYST_NODES: list[tuple[str, float, float]] = [
    # Vadhavan Port & 32 km NH-48/NE-4 Expressway link (targeted 2029)
    ("VADHAVAN_PORT", 19.935, 72.665),
    ("VADHAVAN_TAVA_NH48", 19.955, 72.935),
    # Virar-Alibaug Multimodal Corridor (Phase 1: Navghar -> Balavali)
    ("VAMC_VIRAR", 19.455, 72.835),
    ("VAMC_BHIWANDI_EAST", 19.295, 73.145),
    ("VAMC_PANVEL_CHIRNER", 18.925, 73.085),
    ("VAMC_PEN_ALIBAUG", 18.735, 73.045),
    # Pune Ring Road (East & West)
    ("PRR_URSE_WEST", 18.715, 73.655),
    ("PRR_HINJEWADI_WEST", 18.595, 73.685),
    ("PRR_PURANDAR_SOUTH", 18.365, 74.025),
    ("PRR_WAGHOLI_EAST", 18.585, 74.015),
    ("PRR_CHAKAN_NORTH", 18.765, 73.865),
    # Jalna-Nanded Expressway (179 km)
    ("JNE_JALNA", 19.835, 75.885),
    ("JNE_PARBHANI", 19.265, 76.775),
    ("JNE_NANDED", 19.155, 77.315),
    # Pune-Nashik Semi-High-Speed / Expressway corridor
    ("PNE_NASHIK_NARAYANGAON", 19.115, 73.975),
    ("PNE_NASHIK_SANGAMNER", 19.575, 74.205),
    # Shaktipeeth Expressway (Nagpur -> Wardha -> Yavatmal -> Hingoli -> Solapur -> Sangli -> Kolhapur)
    ("SHAKTI_YAVATMAL", 20.385, 78.125),
    ("SHAKTI_HINGOLI", 19.715, 77.145),
    ("SHAKTI_LATUR", 18.405, 76.565),
    ("SHAKTI_SANGLI", 16.855, 74.575),
]

# Major MIDC, SEZ, Logistics & Dry Port nodes (lat, lon)
INDUSTRIAL_MIDC_NODES: list[tuple[str, float, float]] = [
    ("MIDC_BHIWANDI_LOGISTICS", 19.305, 73.065),
    ("MIDC_TALOJA_PATALGANGA", 19.065, 73.115),
    ("MIDC_TARAPUR_BOISAR", 19.805, 72.735),
    ("MIDC_CHAKAN", 18.760, 73.860),
    ("MIDC_RANJANGAON", 18.755, 74.245),
    ("MIDC_HINJEWADI_IT", 18.591, 73.738),
    ("MIDC_KURKUMBH", 18.415, 74.525),
    ("MIDC_SUPA_AHMEDNAGAR", 18.995, 74.565),
    ("MIDC_MIHAN_SEZ", 21.052, 79.048),
    ("MIDC_BUTIBORI", 20.925, 78.995),
    ("DRYPORT_WARDHA", 20.745, 78.605),
    ("MIDC_SHENDRA_AURIC", 19.865, 75.495),
    ("MIDC_WALUJ", 19.835, 75.235),
    ("DRYPORT_JALNA", 19.845, 75.915),
    ("MIDC_SATPUR_AMBAD", 19.995, 73.735),
    ("MIDC_SINNAR_SEZ", 19.845, 74.025),
    ("DRYPORT_NIPHAD", 20.075, 74.105),
    ("MIDC_KAGAL_SHIROLI_KOLHAPUR", 16.655, 74.315),
    ("DRYPORT_SANGLI_RANJANI", 17.025, 74.825),
    ("MIDC_CHINCHOLI_SOLAPUR", 17.755, 75.795),
    ("MIDC_JALGAON", 21.015, 75.595),
    ("MIDC_AMRAVATI_NANDGAON", 21.025, 77.815),
    ("MIDC_LOTE_PARSHURAM_KONKAN", 17.605, 73.515),
]

# Tier-1 & Tier-2 Urban Cores (spillover pressure origins)
URBAN_CORE_NODES: list[tuple[str, float, float]] = [
    ("CORE_MUMBAI_BKC", 19.065, 72.868),
    ("CORE_THANE", 19.218, 72.978),
    ("CORE_PUNE_CBD", 18.520, 73.856),
    ("CORE_NAGPUR_CBD", 21.145, 79.088),
    ("CORE_NASHIK_CBD", 19.997, 73.789),
    ("CORE_SAMBHAJINAGAR_CBD", 19.876, 75.343),
    ("CORE_KOLHAPUR", 16.705, 74.243),
    ("CORE_SOLAPUR", 17.659, 75.906),
    ("CORE_AMRAVATI", 20.932, 77.752),
    ("CORE_JALGAON", 21.007, 75.562),
    ("CORE_SANGLI", 16.852, 74.581),
    ("CORE_NANDED", 19.138, 77.321),
    ("CORE_AHILYANAGAR", 19.094, 74.748),
]


def _min_haversine_km(
    lats: np.ndarray, lons: np.ndarray, nodes: list[tuple[str, float, float]]
) -> tuple[np.ndarray, list[str]]:
    """Vectorized minimum Haversine distance (km) and nearest node name."""
    r_earth = 6371.0
    lat1 = np.radians(lats)[:, None]
    lon1 = np.radians(lons)[:, None]
    lat2 = np.radians(np.array([n[1] for n in nodes], dtype=np.float64))[None, :]
    lon2 = np.radians(np.array([n[2] for n in nodes], dtype=np.float64))[None, :]

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    dist = 2.0 * r_earth * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    idx = np.argmin(dist, axis=1)
    min_d = dist[np.arange(len(lats)), idx]
    nearest = [nodes[i][0] for i in idx]
    return np.round(min_d, 2), nearest


def _resolve_gee_project() -> str | None:
    """Resolve registered GEE GCP project ID from environment or configs/config.yaml."""
    for env_key in ("GEE_PROJECT", "GOOGLE_CLOUD_PROJECT", "EE_PROJECT"):
        val = os.getenv(env_key, "").strip()
        if val:
            return val
    cfg_path = REPO_ROOT / "configs" / "config.yaml"
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        for path in (("gee", "project"), ("earth_engine", "project"), ("gee_project",)):
            cur: Any = cfg
            for k in path:
                cur = cur.get(k) if isinstance(cur, dict) else None
            if isinstance(cur, str) and cur.strip():
                return cur.strip()
    return None


def _fetch_maharashtra_districts() -> gpd.GeoDataFrame:
    """Load cached Maharashtra 2025 district polygons, or export once from GEE GAUL Level-2."""
    DISCOVERY_DIR.mkdir(parents=True, exist_ok=True)
    if DISTRICTS_CACHE.exists():
        cached = gpd.read_file(DISTRICTS_CACHE)
        if "GAUL2_NAME" in cached.columns:
            return cached
        print("Stale 2015 GAUL cache detected; refreshing from 2025 GAUL Level-2...", flush=True)

    project_id = _resolve_gee_project()
    if not project_id:
        raise RuntimeError(
            "GEE project ID not found. Set $env:GEE_PROJECT='your-gcp-project-id' and re-run."
        )

    print(f"Fetching Maharashtra district boundaries from GEE 2025 GAUL (project={project_id})...", flush=True)
    ee.Initialize(project=project_id)

    fc = (
        ee.FeatureCollection("FAO/GAUL_SIMPLIFIED_500m/2025/level2")
        .filter(ee.Filter.eq("GAUL1_NAME", "Maharashtra"))
        .select(["GAUL2_NAME", "GAUL1_NAME"])
    )
    geojson = fc.getInfo()
    DISTRICTS_CACHE.write_text(json.dumps(geojson), encoding="utf-8")
    return gpd.read_file(DISTRICTS_CACHE)


def _extract_polygons(geom: Any) -> list[Polygon]:
    """Recursively unwrap Polygon, MultiPolygon, and GeometryCollection into Polygons."""
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        polys: list[Polygon] = []
        for sub in geom.geoms:
            polys.extend(_extract_polygons(sub))
        return polys
    return []


def _polyfill_polygon_res6(geom: Any) -> set[str]:
    """Polyfill any Shapely geometry into H3 Res-6 cells (h3 v4 compatible)."""
    cells: set[str] = set()
    for poly in _extract_polygons(geom):
        outer = [(lat, lon) for lon, lat in poly.exterior.coords]
        if len(outer) < 4:
            continue
        holes = [
            [(lat, lon) for lon, lat in interior.coords]
            for interior in poly.interiors
            if len(interior.coords) >= 4
        ]
        h3_poly = h3.LatLngPoly(outer, *holes)
        cells.update(h3.polygon_to_cells(h3_poly, H3_RES))
    return cells


def _cell_to_polygon(h3_id: str) -> Polygon:
    boundary = h3.cell_to_boundary(h3_id)
    return Polygon([(lon, lat) for lat, lon in boundary])


def build_statewide_grid() -> gpd.GeoDataFrame:
    districts_gdf = _fetch_maharashtra_districts().to_crs("EPSG:4326")
    print(f"Loaded {len(districts_gdf)} Maharashtra district polygons.", flush=True)

    cell_to_district: dict[str, str] = {}
    for row in districts_gdf.itertuples(index=False):
        dname = str(
            getattr(row, "GAUL2_NAME", None) or getattr(row, "ADM2_NAME", "Unknown")
        ).strip()
        for cid in _polyfill_polygon_res6(row.geometry):
            if cid not in cell_to_district:
                cell_to_district[cid] = dname

    h3_ids = sorted(cell_to_district.keys())
    print(f"Generated {len(h3_ids):,} statewide H3 Res-{H3_RES} hexagons.", flush=True)

    coords = [h3.cell_to_latlng(c) for c in h3_ids]
    lats = np.array([c[0] for c in coords], dtype=np.float64)
    lons = np.array([c[1] for c in coords], dtype=np.float64)
    geoms = [_cell_to_polygon(c) for c in h3_ids]

    known_res6: set[str] = set()
    if EXISTING_HEXES_PATH.exists():
        existing = gpd.read_parquet(EXISTING_HEXES_PATH)
        for h7 in existing["h3_id"].astype(str):
            known_res6.add(h3.cell_to_parent(h7, H3_RES))

    dist_op_km, nearest_op = _min_haversine_km(lats, lons, OPERATIONAL_CORRIDOR_NODES)
    dist_pipe_km, nearest_pipe = _min_haversine_km(lats, lons, PIPELINE_CATALYST_NODES)
    dist_midc_km, nearest_midc = _min_haversine_km(lats, lons, INDUSTRIAL_MIDC_NODES)
    dist_core_km, nearest_core = _min_haversine_km(lats, lons, URBAN_CORE_NODES)

    df = pd.DataFrame({
        "h3_res6": h3_ids,
        "district": [cell_to_district[c] for c in h3_ids],
        "lat": np.round(lats, 5),
        "lon": np.round(lons, 5),
        "in_known_5_regions": [c in known_res6 for c in h3_ids],
        "dist_operational_corridor_km": dist_op_km,
        "nearest_operational_node": nearest_op,
        "dist_pipeline_catalyst_km": dist_pipe_km,
        "nearest_pipeline_node": nearest_pipe,
        "dist_midc_sez_km": dist_midc_km,
        "nearest_midc_node": nearest_midc,
        "dist_urban_core_km": dist_core_km,
        "nearest_urban_core": nearest_core,
        # Spillover sweet-spot indicator (12-40 km outside an urban core)
        "in_spillover_ring": ((dist_core_km >= 12.0) & (dist_core_km <= 40.0)).astype(int),
    })

    gdf = gpd.GeoDataFrame(df, geometry=geoms, crs="EPSG:4326")
    DISCOVERY_DIR.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(GRID_OUT, index=False)

    print(f"Saved statewide Res-6 radar grid -> {GRID_OUT}", flush=True)
    print(f"  Districts covered: {gdf['district'].nunique()}", flush=True)
    print(f"  Overlap with existing 5-region Res-7 grid: {int(gdf['in_known_5_regions'].sum())} Res-6 cells", flush=True)
    print(f"  New unmapped statewide cells: {int((~gdf['in_known_5_regions']).sum()):,}", flush=True)
    return gdf


if __name__ == "__main__":
    build_statewide_grid()