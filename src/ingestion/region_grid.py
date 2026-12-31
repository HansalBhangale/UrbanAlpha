"""Build urban-corridor H3 Res-7 hex grids and k=1 base neighbor edges for Maharashtra regions."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import h3
import pandas as pd
from shapely.geometry import Polygon

from src.config.regions import REPO_ROOT, get_region, get_stamp_duty_rates

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
H3_RES = 7

# Corridor-anchored urban nodes: (corridor_slug, locality_label, lat, lon, disk_k)
# disk_k=1 yields a 7-hex cluster (~36 km^2); disk_k=2 yields 19 hexes (~98 km^2).
REGION_ANCHORS: dict[str, list[tuple[str, str, float, float, int]]] = {
    "pmr": [
        # Hinjewadi - Wakad - Punawale (West IT)
        ("hinjewadi_wakad", "Hinjewadi Phase 1-2", 18.5913, 73.7389, 1),
        ("hinjewadi_wakad", "Hinjewadi Phase 3 / Maan", 18.5830, 73.6940, 1),
        ("hinjewadi_wakad", "Wakad", 18.5990, 73.7630, 1),
        ("hinjewadi_wakad", "Tathawade", 18.6180, 73.7520, 1),
        ("hinjewadi_wakad", "Punawale", 18.6300, 73.7430, 1),
        ("hinjewadi_wakad", "Marunji", 18.6060, 73.7190, 1),
        # Baner - Balewadi - Bavdhan - Kothrud
        ("baner_balewadi", "Baner", 18.5590, 73.7870, 1),
        ("baner_balewadi", "Balewadi", 18.5760, 73.7790, 1),
        ("baner_balewadi", "Mahalunge", 18.5740, 73.7510, 1),
        ("baner_balewadi", "Sus / Pashan", 18.5450, 73.7750, 1),
        ("baner_balewadi", "Bavdhan", 18.5140, 73.7800, 1),
        ("baner_balewadi", "Kothrud / Warje", 18.4980, 73.8070, 1),
        ("baner_balewadi", "Shivajinagar / Aundh", 18.5480, 73.8280, 1),
        # Kharadi - Wagholi - Viman Nagar - Dhanori (East IT)
        ("kharadi_wagholi", "Kharadi EON", 18.5515, 73.9477, 1),
        ("kharadi_wagholi", "Wagholi", 18.5810, 73.9790, 1),
        ("kharadi_wagholi", "Viman Nagar", 18.5679, 73.9143, 1),
        ("kharadi_wagholi", "Lohegaon", 18.6020, 73.9260, 1),
        ("kharadi_wagholi", "Dhanori", 18.5940, 73.8960, 1),
        ("kharadi_wagholi", "Keshav Nagar / Mundhwa", 18.5340, 73.9490, 1),
        ("kharadi_wagholi", "Kesnand", 18.5670, 74.0120, 1),
        # Hadapsar - Magarpatta - Undri - Manjri (South-East)
        ("hadapsar_magarpatta", "Magarpatta / Hadapsar", 18.5158, 73.9272, 1),
        ("hadapsar_magarpatta", "Manjri", 18.5260, 73.9780, 1),
        ("hadapsar_magarpatta", "Phursungi", 18.4770, 73.9630, 1),
        ("hadapsar_magarpatta", "Undri / NIBM", 18.4640, 73.9040, 1),
        ("hadapsar_magarpatta", "Kondhwa / Pisoli", 18.4580, 73.8920, 1),
        ("hadapsar_magarpatta", "Katraj / Ambegaon", 18.4530, 73.8540, 1),
        # PCMC - Pimpri - Ravet - Moshi - Charholi (North)
        ("pcmc_pimpri", "Pimpri / Chinchwad", 18.6285, 73.7950, 1),
        ("pcmc_pimpri", "Pimple Saudagar / Sangvi", 18.5950, 73.8020, 1),
        ("pcmc_pimpri", "Ravet / Akurdi", 18.6510, 73.7540, 1),
        ("pcmc_pimpri", "Kiwale / Mamurdi", 18.6720, 73.7260, 1),
        ("pcmc_pimpri", "Moshi", 18.6760, 73.8480, 1),
        ("pcmc_pimpri", "Bhosari / Chikhali", 18.6470, 73.8350, 1),
        ("pcmc_pimpri", "Charholi / Dudulgaon", 18.6420, 73.8960, 1),
        # Chakan - Talegaon - Dehu Road (North-West Industrial & Express)
        ("chakan_talegaon", "Chakan MIDC", 18.7606, 73.8636, 1),
        ("chakan_talegaon", "Mahalunge Ingale", 18.7450, 73.7980, 1),
        ("chakan_talegaon", "Talegaon Dabhade", 18.7350, 73.6750, 1),
        ("chakan_talegaon", "Somatane / Dehu Road", 18.6930, 73.7150, 1),
        ("chakan_talegaon", "Alandi", 18.6770, 73.8980, 1),
        # Purandar - Saswad - Loni Kalbhor (South-East Airport / Ring Road)
        ("purandar_saswad", "Loni Kalbhor", 18.4870, 74.0220, 1),
        ("purandar_saswad", "Wadki / Dive", 18.4320, 73.9880, 1),
        ("purandar_saswad", "Saswad / Purandar", 18.3520, 74.0250, 1),
    ],
    "nagpur": [
        ("wardha_road_mihan", "MIHAN SEZ", 21.0556, 79.0439, 1),
        ("wardha_road_mihan", "Wardha Road / Somalwada", 21.0950, 79.0620, 1),
        ("wardha_road_mihan", "Jamtha / Buttibori Gate", 21.0180, 79.0350, 1),
        ("besa_pipla", "Besa / Pipla", 21.0840, 79.1050, 1),
        ("besa_pipla", "Beltarodi / Manish Nagar", 21.0890, 79.0820, 1),
        ("hingna_wanadongri", "Hingna MIDC", 21.1112, 78.9950, 1),
        ("hingna_wanadongri", "Wanadongri / Jaitala", 21.1060, 79.0180, 1),
        ("koradi_manish_nagar", "Koradi Road / Zingabai Takli", 21.1980, 79.0760, 1),
        ("koradi_manish_nagar", "Kamptee Road / Nari", 21.1910, 79.1240, 1),
        ("central_nagpur", "Sitabuldi / Dharampeth", 21.1449, 79.0750, 1),
        ("central_nagpur", "Nandanvan / Umred Road", 21.1320, 79.1280, 1),
    ],
    "nashik": [
        ("gangapur_road", "Gangapur Road / College Road", 20.0080, 73.7580, 1),
        ("gangapur_road", "Serene Meadows / Makhmalabad", 20.0280, 73.7650, 1),
        ("pathardi_indira_nagar", "Indira Nagar / Pathardi", 19.9620, 73.7760, 1),
        ("pathardi_indira_nagar", "Govind Nagar / Mumbai Naka", 19.9850, 73.7780, 1),
        ("nashik_road", "Nashik Road / Deolali", 19.9480, 73.8380, 1),
        ("nashik_road", "Adgaon / Panchavati", 20.0220, 73.8250, 1),
        ("satpur_ambad", "Satpur MIDC", 20.0012, 73.7279, 1),
        ("satpur_ambad", "Ambad MIDC / Cidco", 19.9547, 73.7433, 1),
        ("sinnar_igatpuri", "Sinnar SEZ / Shinde", 19.8650, 73.9200, 1),
    ],
    "sambhajinagar": [
        ("cidco_jalna_road", "CIDCO / Jalna Road", 19.8762, 75.3620, 1),
        ("cidco_jalna_road", "Kranti Chowk / Osmanpura", 19.8710, 75.3278, 1),
        ("cidco_jalna_road", "Chikalthana", 19.8680, 75.4050, 1),
        ("waluj_paithan_road", "Waluj MIDC", 19.8398, 75.2361, 1),
        ("waluj_paithan_road", "Bajajnagar / Ranjangaon", 19.8520, 75.2650, 1),
        ("shendra_auric_dmic", "Shendra AURIC DMIC", 19.8691, 75.5023, 1),
        ("shendra_auric_dmic", "Karmad / Shendra West", 19.8670, 75.4580, 1),
        ("beed_bypass_satara", "Beed Bypass / Satara Parisar", 19.8380, 75.3480, 1),
    ],
}


# Compatibility wrappers for h3-py v4 and v3
def _latlng_to_cell(lat: float, lon: float, res: int) -> str:
    if hasattr(h3, "latlng_to_cell"):
        return str(h3.latlng_to_cell(lat, lon, res))
    return str(h3.geo_to_h3(lat, lon, res))


def _grid_disk(cell: str, k: int) -> set[str]:
    if hasattr(h3, "grid_disk"):
        return set(h3.grid_disk(cell, k))
    return set(h3.k_ring(cell, k))


def _grid_ring_1(cell: str) -> set[str]:
    if hasattr(h3, "grid_ring"):
        return set(h3.grid_ring(cell, 1))
    return set(h3.hex_ring(cell, 1))


def _cell_to_latlng(cell: str) -> tuple[float, float]:
    if hasattr(h3, "cell_to_latlng"):
        lat, lon = h3.cell_to_latlng(cell)
        return float(lat), float(lon)
    lat, lon = h3.h3_to_geo(cell)
    return float(lat), float(lon)


def _cell_to_polygon(cell: str) -> Polygon:
    if hasattr(h3, "cell_to_boundary"):
        pts = h3.cell_to_boundary(cell)  # (lat, lon)
    else:
        pts = h3.h3_to_geo_boundary(cell)
    coords = [(float(lon), float(lat)) for lat, lon in pts]
    coords.append(coords[0])
    return Polygon(coords)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def build_region_grid(region_id: str) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    reg = get_region(region_id)
    if region_id not in REGION_ANCHORS:
        raise ValueError(f"No urban anchors defined for '{region_id}'. Available: {sorted(REGION_ANCHORS)}")

    anchors = REGION_ANCHORS[region_id]
    cells: set[str] = set()
    for _, _, lat, lon, disk_k in anchors:
        center_cell = _latlng_to_cell(lat, lon, H3_RES)
        cells.update(_grid_disk(center_cell, disk_k))

    # Assign each cell to its nearest anchor for clean corridor & initial locality label
    rows: list[dict[str, Any]] = []
    for cell in sorted(cells):
        lat, lon = _cell_to_latlng(cell)
        best_corr, best_label, _ = min(
            ((corr, label, _haversine_km(lat, lon, alat, alon)) for corr, label, alat, alon, _ in anchors),
            key=lambda x: x[2],
        )
        sd = get_stamp_duty_rates(reg.region_id, best_corr, "male")
        rows.append(
            {
                "h3_id": cell,
                "region_id": reg.region_id,
                "corridor": best_corr,
                "locality_label": best_label,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "stamp_duty_male_pct": sd.male_base_pct,
                "geometry": _cell_to_polygon(cell),
            }
        )

    hex_gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")

    # Build k=1 spatial adjacency edges strictly within this region
    cell_set = set(hex_gdf["h3_id"])
    edge_rows: list[dict[str, Any]] = []
    for cell in sorted(cell_set):
        lat1, lon1 = _cell_to_latlng(cell)
        for nb in sorted(_grid_ring_1(cell)):
            if nb in cell_set:
                lat2, lon2 = _cell_to_latlng(nb)
                edge_rows.append(
                    {
                        "src_h3": cell,
                        "dst_h3": nb,
                        "region_id": reg.region_id,
                        "edge_type": "spatial_k1",
                        "distance_km": round(_haversine_km(lat1, lon1, lat2, lon2), 4),
                    }
                )
    edges_df = pd.DataFrame(edge_rows)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    hex_path = PROCESSED_DIR / f"{region_id}_hexes.parquet"
    edge_path = PROCESSED_DIR / f"{region_id}_base_edges.parquet"
    hex_gdf.to_parquet(hex_path, index=False)
    edges_df.to_parquet(edge_path, index=False)

    print(f"[{region_id}] Saved {len(hex_gdf)} H3 Res-{H3_RES} hexes -> {hex_path.name}")
    print(f"[{region_id}] Saved {len(edges_df)} k=1 base edges -> {edge_path.name}")
    print(hex_gdf["corridor"].value_counts().to_string())
    return hex_gdf, edges_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build urban H3 grids for Maharashtra expansion regions.")
    parser.add_argument(
        "--region",
        default="pmr",
        choices=["pmr", "nagpur", "nashik", "sambhajinagar", "all"],
        help="Target region to build (default: pmr).",
    )
    args = parser.parse_args()
    targets = list(REGION_ANCHORS.keys()) if args.region == "all" else [args.region]
    for rid in targets:
        build_region_grid(rid)


if __name__ == "__main__":
    main()