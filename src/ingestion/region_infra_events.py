"""Multi-region Maharashtra infrastructure milestone catalog, quarterly hex features, and dynamic transit graphs."""

from __future__ import annotations

import argparse
import math
from typing import Any

import geopandas as gpd
import h3
import numpy as np
import pandas as pd

from src.config.regions import REPO_ROOT, get_region

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
H3_RES = 7

REGION_UTM_CRS: dict[str, str] = {
    "pmr": "EPSG:32643",
    "nashik": "EPSG:32643",
    "sambhajinagar": "EPSG:32643",
    "nagpur": "EPSG:32644",
}


def _latlng_to_cell(lat: float, lon: float) -> str:
    if hasattr(h3, "latlng_to_cell"):
        return str(h3.latlng_to_cell(lat, lon, H3_RES))
    return str(h3.geo_to_h3(lat, lon, H3_RES))


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def _q_to_int(q: str | None) -> int | None:
    if not q or pd.isna(q):
        return None
    s = str(q).strip()
    return int(s[:4]) * 4 + int(s[-1])


def build_quarters(start_year: int = 2019, end_year: int = 2026) -> list[str]:
    return [f"{y}Q{q}" for y in range(start_year, end_year + 1) for q in (1, 2, 3, 4)]


REGION_PROJECTS: dict[str, list[dict[str, Any]]] = {
    "pmr": [
        {
            "project_id": "PMR_METRO_L1",
            "project_name": "Pune Metro Line 1 (Purple: PCMC–Swargate)",
            "mode": "metro",
            "announced_q": "2016Q4",
            "construction_start_q": "2017Q2",
            "planned_open_q": "2024Q3",
            "actual_open_q": "2024Q3",
            "speed_kmph": 34.0,
            "hub_time_reduction_pct": 0.28,
            "hub_links": ["shivajinagar"],
            "stations": [
                ("PCMC Bhavan", 18.6285, 73.8030),
                ("Sant Tukaram Nagar", 18.6152, 73.8205),
                ("Bhosari / Nashik Phata", 18.6054, 73.8240),
                ("Dapodi", 18.5844, 73.8331),
                ("Shivajinagar", 18.5320, 73.8509),
                ("District Court Interchange", 18.5285, 73.8562),
                ("Swargate", 18.5018, 73.8636),
            ],
        },
        {
            "project_id": "PMR_METRO_L1_NIGDI",
            "project_name": "Pune Metro Line 1 Extension (PCMC–Nigdi)",
            "mode": "metro",
            "announced_q": "2023Q4",
            "construction_start_q": "2024Q2",
            "planned_open_q": "2027Q3",
            "actual_open_q": None,
            "speed_kmph": 34.0,
            "hub_time_reduction_pct": 0.18,
            "hub_links": ["shivajinagar", "hinjewadi"],
            "stations": [
                ("Chinchwad", 18.6378, 73.7924),
                ("Akurdi", 18.6476, 73.7764),
                ("Nigdi Bhakti Shakti", 18.6602, 73.7654),
            ],
        },
        {
            "project_id": "PMR_METRO_L2",
            "project_name": "Pune Metro Line 2 (Aqua: Vanaz–Ramwadi)",
            "mode": "metro",
            "announced_q": "2016Q4",
            "construction_start_q": "2017Q3",
            "planned_open_q": "2024Q1",
            "actual_open_q": "2024Q1",
            "speed_kmph": 34.0,
            "hub_time_reduction_pct": 0.26,
            "hub_links": ["shivajinagar", "pune_airport", "kharadi_eon"],
            "stations": [
                ("Vanaz", 18.5105, 73.8054),
                ("Anand Nagar", 18.5082, 73.8165),
                ("Deccan Gymkhana", 18.5159, 73.8414),
                ("Pune Railway Station", 18.5289, 73.8744),
                ("Kalyani Nagar", 18.5469, 73.9033),
                ("Ramwadi", 18.5562, 73.9165),
            ],
        },
        {
            "project_id": "PMR_METRO_L2_WAGHOLI",
            "project_name": "Pune Metro Line 2 East Ext (Ramwadi–Wagholi)",
            "mode": "metro",
            "announced_q": "2024Q1",
            "construction_start_q": "2025Q4",
            "planned_open_q": "2029Q2",
            "actual_open_q": None,
            "speed_kmph": 34.0,
            "hub_time_reduction_pct": 0.24,
            "hub_links": ["kharadi_eon", "pune_airport", "shivajinagar"],
            "stations": [
                ("Viman Nagar", 18.5640, 73.9195),
                ("Kharadi Bypass", 18.5595, 73.9380),
                ("Ubale Nagar", 18.5730, 73.9610),
                ("Wagholi", 18.5810, 73.9805),
            ],
        },
        {
            "project_id": "PMR_METRO_L3",
            "project_name": "Pune Metro Line 3 (Pink: Hinjewadi–Shivajinagar)",
            "mode": "metro",
            "announced_q": "2018Q3",
            "construction_start_q": "2021Q4",
            "planned_open_q": "2026Q4",
            "actual_open_q": "2026Q4",
            "speed_kmph": 36.0,
            "hub_time_reduction_pct": 0.35,
            "hub_links": ["hinjewadi", "shivajinagar"],
            "stations": [
                ("Maan Depot / Phase 3", 18.5835, 73.6945),
                ("Hinjewadi Phase 2", 18.5905, 73.7195),
                ("Hinjewadi Phase 1", 18.5913, 73.7389),
                ("Wakad Chowk", 18.5980, 73.7605),
                ("Balewadi Stadium", 18.5750, 73.7650),
                ("Baner", 18.5605, 73.7885),
                ("University Chowk", 18.5388, 73.8295),
                ("Shivajinagar / District Court", 18.5308, 73.8475),
            ],
        },
        {
            "project_id": "PMR_MISSING_LINK",
            "project_name": "Mumbai–Pune Expressway Missing Link",
            "mode": "expressway",
            "announced_q": "2018Q1",
            "construction_start_q": "2019Q2",
            "planned_open_q": "2026Q2",
            "actual_open_q": "2026Q2",
            "speed_kmph": 90.0,
            "hub_time_reduction_pct": 0.16,
            "hub_links": ["hinjewadi", "chakan_midc"],
            "stations": [
                ("Talegaon Toll Plaza", 18.7310, 73.6790),
                ("Somatane Interchange", 18.6950, 73.7040),
                ("Kiwale / Ravet Gateway", 18.6680, 73.7290),
            ],
        },
        {
            "project_id": "PMR_RING_ROAD_WEST",
            "project_name": "MSRDC Pune Outer Ring Road (West: Urse–Varve)",
            "mode": "expressway",
            "announced_q": "2021Q2",
            "construction_start_q": "2024Q4",
            "planned_open_q": "2027Q4",
            "actual_open_q": None,
            "speed_kmph": 85.0,
            "hub_time_reduction_pct": 0.25,
            "hub_links": ["hinjewadi", "chakan_midc", "shivajinagar"],
            "stations": [
                ("Urse Expressway Interchange", 18.7120, 73.6940),
                ("Marunji / Hinjewadi West", 18.6040, 73.6920),
                ("Ghotavade Phata", 18.5320, 73.7040),
                ("Khadakwasla / Varve", 18.4310, 73.8160),
            ],
        },
        {
            "project_id": "PMR_RING_ROAD_EAST",
            "project_name": "MSRDC Pune Outer Ring Road (East: Urse–Chakan–Wagholi–Saswad)",
            "mode": "expressway",
            "announced_q": "2021Q3",
            "construction_start_q": "2025Q2",
            "planned_open_q": "2028Q4",
            "actual_open_q": None,
            "speed_kmph": 85.0,
            "hub_time_reduction_pct": 0.24,
            "hub_links": ["kharadi_eon", "magarpatta", "chakan_midc", "pune_airport"],
            "stations": [
                ("Kuruli / Chakan Interchange", 18.7320, 73.8520),
                ("Solu / Alandi Link", 18.6620, 73.9220),
                ("Lonikand / Wagholi East", 18.5970, 73.9980),
                ("Sortapwadi / Loni Kalbhor", 18.4870, 74.0280),
                ("Saswad / Purandar Link", 18.3740, 74.0180),
            ],
        },
        {
            "project_id": "PMR_METRO_L4",
            "project_name": "Pune Metro Line 4 (Khadakwasla–Hadapsar–Kharadi)",
            "mode": "metro",
            "announced_q": "2024Q4",
            "construction_start_q": "2027Q1",
            "planned_open_q": "2030Q4",
            "actual_open_q": None,
            "speed_kmph": 34.0,
            "hub_time_reduction_pct": 0.26,
            "hub_links": ["kharadi_eon", "magarpatta", "shivajinagar"],
            "stations": [
                ("Warje / Sinhagad Rd", 18.4810, 73.8160),
                ("Swargate South", 18.5005, 73.8640),
                ("Hadapsar Gadital", 18.5020, 73.9380),
                ("Magarpatta", 18.5158, 73.9272),
                ("Mundhwa / Keshav Nagar", 18.5345, 73.9460),
                ("Kharadi EON", 18.5515, 73.9477),
            ],
        },
        {
            "project_id": "PMR_PURANDAR_AIRPORT",
            "project_name": "Chhatrapati Sambhajiraje Intl Airport (Purandar)",
            "mode": "airport",
            "announced_q": "2019Q1",
            "construction_start_q": "2027Q2",
            "planned_open_q": "2030Q2",
            "actual_open_q": None,
            "speed_kmph": 70.0,
            "hub_time_reduction_pct": 0.20,
            "hub_links": ["pune_airport", "magarpatta"],
            "stations": [
                ("Purandar Airport Terminal", 18.3580, 74.0320),
                ("Saswad Airport Access", 18.3480, 74.0220),
            ],
        },
    ],
    "nagpur": [
        {
            "project_id": "NGP_METRO_P1_ORANGE",
            "project_name": "Nagpur Metro Phase 1 (Orange: Automotive Sq–Khapri)",
            "mode": "metro",
            "announced_q": "2014Q3",
            "construction_start_q": "2015Q2",
            "planned_open_q": "2022Q4",
            "actual_open_q": "2022Q4",
            "speed_kmph": 34.0,
            "hub_time_reduction_pct": 0.30,
            "hub_links": ["sitabuldi", "mihan_sez", "nagpur_airport"],
            "stations": [
                ("Automotive Square", 21.1865, 79.1180),
                ("Kasturchand Park", 21.1538, 79.0825),
                ("Sitabuldi Interchange", 21.1449, 79.0820),
                ("Airport South", 21.0910, 79.0540),
                ("New Airport / MIHAN", 21.0710, 79.0525),
                ("Khapri", 21.0510, 79.0565),
            ],
        },
        {
            "project_id": "NGP_METRO_P1_AQUA",
            "project_name": "Nagpur Metro Phase 1 (Aqua: Lokmanyanagar–Prajapati Nagar)",
            "mode": "metro",
            "announced_q": "2014Q3",
            "construction_start_q": "2015Q2",
            "planned_open_q": "2022Q4",
            "actual_open_q": "2022Q4",
            "speed_kmph": 34.0,
            "hub_time_reduction_pct": 0.28,
            "hub_links": ["sitabuldi", "hingna_midc"],
            "stations": [
                ("Lokmanyanagar", 21.1060, 79.0075),
                ("Subhash Nagar", 21.1230, 79.0445),
                ("Sitabuldi Interchange", 21.1449, 79.0820),
                ("Central Avenue / Dosar Vaisya", 21.1495, 79.1030),
                ("Prajapati Nagar", 21.1475, 79.1460),
            ],
        },
        {
            "project_id": "NGP_METRO_P2_BUTIBORI",
            "project_name": "Nagpur Metro Phase 2 Reach 1A/1B (MIHAN–Butibori MIDC)",
            "mode": "metro",
            "announced_q": "2022Q4",
            "construction_start_q": "2024Q2",
            "planned_open_q": "2028Q3",
            "actual_open_q": None,
            "speed_kmph": 36.0,
            "hub_time_reduction_pct": 0.26,
            "hub_links": ["mihan_sez", "sitabuldi", "nagpur_airport"],
            "stations": [
                ("Eco Park / MIHAN South", 21.0440, 79.0490),
                ("National Cancer Institute (NCI)", 21.0310, 79.0385),
                ("Jamtha / Dongargaon", 21.0140, 79.0345),
                ("Butibori MIDC Gate", 20.9620, 79.0090),
            ],
        },
        {
            "project_id": "NGP_METRO_P2_HINGNA",
            "project_name": "Nagpur Metro Phase 2 Reach 3A (Lokmanyanagar–Hingna)",
            "mode": "metro",
            "announced_q": "2022Q4",
            "construction_start_q": "2024Q3",
            "planned_open_q": "2028Q4",
            "actual_open_q": None,
            "speed_kmph": 34.0,
            "hub_time_reduction_pct": 0.24,
            "hub_links": ["hingna_midc", "sitabuldi"],
            "stations": [
                ("Wanadongri", 21.1020, 78.9990),
                ("Hingna MIDC", 21.1040, 78.9850),
                ("Hingna Town", 21.0910, 78.9690),
            ],
        },
        {
            "project_id": "NGP_METRO_P2_KAMPTEE",
            "project_name": "Nagpur Metro Phase 2 Reach 2A/4A (Kamptee & Transport Nagar)",
            "mode": "metro",
            "announced_q": "2022Q4",
            "construction_start_q": "2024Q2",
            "planned_open_q": "2028Q2",
            "actual_open_q": None,
            "speed_kmph": 34.0,
            "hub_time_reduction_pct": 0.22,
            "hub_links": ["sitabuldi"],
            "stations": [
                ("Pili Nadi / Kamptee Rd", 21.1990, 79.1320),
                ("Kanhan / Kamptee", 21.2240, 79.1980),
                ("Pardi / Transport Nagar", 21.1505, 79.1720),
            ],
        },
        {
            "project_id": "NGP_SAMRUDDHI_TERM",
            "project_name": "Samruddhi Mahamarg Nagpur Terminus & MIHAN Link",
            "mode": "expressway",
            "announced_q": "2017Q2",
            "construction_start_q": "2019Q1",
            "planned_open_q": "2022Q4",
            "actual_open_q": "2022Q4",
            "speed_kmph": 100.0,
            "hub_time_reduction_pct": 0.18,
            "hub_links": ["mihan_sez", "nagpur_airport"],
            "stations": [
                ("Shivmadka Zero Mile", 21.0355, 79.0445),
                ("Wardha Road Samruddhi Circle", 21.0465, 79.0555),
            ],
        },
    ],
    "nashik": [
        {
            "project_id": "NSK_SAMRUDDHI_LINK",
            "project_name": "Samruddhi Mahamarg (Sinnar–Bharvir–Igatpuri–Mumbai)",
            "mode": "expressway",
            "announced_q": "2017Q2",
            "construction_start_q": "2019Q1",
            "planned_open_q": "2025Q2",
            "actual_open_q": "2025Q2",
            "speed_kmph": 100.0,
            "hub_time_reduction_pct": 0.25,
            "hub_links": ["sinnar_sez", "cbs_nashik"],
            "stations": [
                ("Sinnar Samruddhi Interchange", 19.8390, 73.9980),
                ("Bharvir Khurd Interchange", 19.7760, 73.7620),
                ("Igatpuri Interchange", 19.7010, 73.5710),
            ],
        },
        {
            "project_id": "NSK_BORKHIND_FEEDER",
            "project_name": "Nashik–Samruddhi Borkhind Interchange & 9.3 km Feeder",
            "mode": "expressway",
            "announced_q": "2026Q3",
            "construction_start_q": "2027Q1",
            "planned_open_q": "2028Q4",
            "actual_open_q": None,
            "speed_kmph": 80.0,
            "hub_time_reduction_pct": 0.20,
            "hub_links": ["sinnar_sez", "ambad_midc", "cbs_nashik"],
            "stations": [
                ("Bhagur / Deolali Feeder", 19.9080, 73.8420),
                ("Shinde / Sinnar Connector", 19.8720, 73.9080),
                ("Borkhind Interchange", 19.8450, 73.9520),
            ],
        },
        {
            "project_id": "NSK_OUTER_RING_2027",
            "project_name": "Nashik Outer Ring Road & Kumbh 2027 Arterial Upgrade",
            "mode": "expressway",
            "announced_q": "2023Q3",
            "construction_start_q": "2025Q1",
            "planned_open_q": "2027Q3",
            "actual_open_q": None,
            "speed_kmph": 70.0,
            "hub_time_reduction_pct": 0.22,
            "hub_links": ["cbs_nashik", "satpur_midc", "ambad_midc", "ozar_airport"],
            "stations": [
                ("Trimbak–Satpur Link", 20.0020, 73.7190),
                ("Makhmalabad–Gangapur Ring", 20.0360, 73.7680),
                ("Adgaon NH-160 Interchange", 20.0320, 73.8450),
                ("Pathardi–Ambad Bypass", 19.9460, 73.7690),
            ],
        },
        {
            "project_id": "NSK_PUNE_CORRIDOR",
            "project_name": "Nashik–Pune Semi-HSR / Greenfield Rail Corridor (Revised DPR)",
            "mode": "rail",
            "announced_q": "2020Q4",
            "construction_start_q": "2027Q3",
            "planned_open_q": "2030Q4",
            "actual_open_q": None,
            "speed_kmph": 160.0,
            "hub_time_reduction_pct": 0.22,
            "hub_links": ["sinnar_sez", "cbs_nashik"],
            "stations": [
                ("Nashik Road Terminal", 19.9480, 73.8420),
                ("Sinnar Industrial Station", 19.8520, 73.9920),
            ],
        },
    ],
    "sambhajinagar": [
        {
            "project_id": "CSN_SAMRUDDHI",
            "project_name": "Samruddhi Mahamarg (Sawangi & Maliwada Interchanges)",
            "mode": "expressway",
            "announced_q": "2017Q2",
            "construction_start_q": "2019Q1",
            "planned_open_q": "2022Q4",
            "actual_open_q": "2022Q4",
            "speed_kmph": 100.0,
            "hub_time_reduction_pct": 0.24,
            "hub_links": ["kranti_chowk", "waluj_midc", "shendra_auric"],
            "stations": [
                ("Maliwada / Waluj Interchange", 19.8980, 75.2380),
                ("Sawangi / Jalna Road Interchange", 19.9260, 75.3820),
            ],
        },
        {
            "project_id": "CSN_AURIC_SHENDRA",
            "project_name": "AURIC Shendra DMIC Smart Industrial City",
            "mode": "industrial_hub",
            "announced_q": "2015Q4",
            "construction_start_q": "2016Q3",
            "planned_open_q": "2021Q4",
            "actual_open_q": "2021Q4",
            "speed_kmph": 60.0,
            "hub_time_reduction_pct": 0.20,
            "hub_links": ["shendra_auric", "chikalthana_airport"],
            "stations": [
                ("AURIC Hall / Shendra Core", 19.8691, 75.5023),
                ("Karmad DMIC Gateway", 19.8670, 75.4680),
            ],
        },
        {
            "project_id": "CSN_SHENDRA_BIDKIN_EXP",
            "project_name": "Shendra–Bidkin–Dhoregaon 6-Lane Industrial Greenfield Highway",
            "mode": "expressway",
            "announced_q": "2025Q4",
            "construction_start_q": "2027Q1",
            "planned_open_q": "2029Q1",
            "actual_open_q": None,
            "speed_kmph": 85.0,
            "hub_time_reduction_pct": 0.28,
            "hub_links": ["shendra_auric", "waluj_midc", "chikalthana_airport"],
            "stations": [
                ("Karmad / Shendra Start", 19.8675, 75.4890),
                ("Satara–Paithan Road Link", 19.8180, 75.3620),
                ("Bidkin DMIC Node", 19.7350, 75.3240),
                ("Waluj–Dhoregaon Link", 19.8140, 75.2240),
            ],
        },
        {
            "project_id": "CSN_JALNA_NANDED_LINK",
            "project_name": "Jalna–Nanded Samruddhi Connector (Eastern Gateway)",
            "mode": "expressway",
            "announced_q": "2023Q1",
            "construction_start_q": "2025Q3",
            "planned_open_q": "2028Q2",
            "actual_open_q": None,
            "speed_kmph": 95.0,
            "hub_time_reduction_pct": 0.16,
            "hub_links": ["shendra_auric", "chikalthana_airport"],
            "stations": [
                ("Shendra East / Jalna Connector", 19.8720, 75.5350),
                ("Chikalthana Bypass Link", 19.8680, 75.4250),
            ],
        },
    ],
}


def build_region_infra(region_id: str) -> None:
    if region_id not in REGION_PROJECTS:
        raise ValueError(f"No infra catalog defined for '{region_id}'")

    reg = get_region(region_id)
    projects = REGION_PROJECTS[region_id]
    utm_crs = REGION_UTM_CRS[region_id]

    hex_path = PROCESSED_DIR / f"{region_id}_hexes.parquet"
    edge_path = PROCESSED_DIR / f"{region_id}_base_edges.parquet"
    comm_path = PROCESSED_DIR / f"{region_id}_road_commute.parquet"

    if not hex_path.exists():
        raise FileNotFoundError(f"Missing {hex_path}. Run region_grid first.")
    hex_gdf = gpd.read_parquet(hex_path)
    base_edges = pd.read_parquet(edge_path)
    comm_df = pd.read_parquet(comm_path).set_index("h3_id") if comm_path.exists() else None

    # 1. Build {region_id}_infra_events.parquet (exact 17 columns matching MMR)
    ev_rows: list[dict[str, Any]] = []
    for proj in projects:
        for order_idx, (st_name, lat, lon) in enumerate(proj["stations"], start=1):
            ev_rows.append(
                {
                    "project_id": proj["project_id"],
                    "project_name": proj["project_name"],
                    "mode": proj["mode"],
                    "station_order": order_idx,
                    "station_name": st_name,
                    "lat": float(lat),
                    "lon": float(lon),
                    "h3_id": _latlng_to_cell(float(lat), float(lon)),
                    "announced_q": proj["announced_q"],
                    "construction_start_q": proj["construction_start_q"],
                    "planned_open_q": proj["planned_open_q"],
                    "actual_open_q": proj["actual_open_q"],
                    "speed_kmph": float(proj["speed_kmph"]),
                    "hub_time_reduction_pct": float(proj["hub_time_reduction_pct"]),
                    "region_id": region_id,
                }
            )
    ev_df = pd.DataFrame(ev_rows)
    pts_utm = gpd.GeoSeries.from_xy(ev_df["lon"], ev_df["lat"], crs="EPSG:4326").to_crs(utm_crs)
    ev_df.insert(7, "utm_x", np.round(pts_utm.x.to_numpy(), 2))
    ev_df.insert(8, "utm_y", np.round(pts_utm.y.to_numpy(), 2))

    ev_out = PROCESSED_DIR / f"{region_id}_infra_events.parquet"
    ev_df.to_parquet(ev_out, index=False)
    print(
        f"[{region_id}] Saved {ev_out.name} ({ev_df.shape}) across {ev_df['project_id'].nunique()} projects",
        flush=True,
    )

    # Hex-to-station distance matrix
    hex_ids = hex_gdf["h3_id"].astype(str).tolist()
    hex_coords = list(zip(hex_gdf["lat"].astype(float), hex_gdf["lon"].astype(float)))
    st_coords = list(zip(ev_df["lat"].astype(float), ev_df["lon"].astype(float)))
    dist_mat = np.zeros((len(hex_coords), len(st_coords)), dtype=float)
    for i, (hlat, hlon) in enumerate(hex_coords):
        for j, (slat, slon) in enumerate(st_coords):
            dist_mat[i, j] = _haversine_km(hlat, hlon, slat, slon)

    hub_list = list(reg.hubs)
    proj_meta = {p["project_id"]: p for p in projects}
    proj_station_idxs: dict[str, list[int]] = {}
    for j, pid in enumerate(ev_df["project_id"]):
        proj_station_idxs.setdefault(str(pid), []).append(j)

    # 2. Quarterly infra features & dynamic transit graph
    quarters = build_quarters(2019, 2026)
    q_rows: list[dict[str, Any]] = []
    dyn_edges: list[dict[str, Any]] = []
    valid_hex_set = set(hex_ids)

    for q_str in quarters:
        qi = _q_to_int(q_str)
        assert qi is not None

        open_mask = np.array(
            [(_q_to_int(a) is not None and _q_to_int(a) <= qi) for a in ev_df["actual_open_q"]],
            dtype=bool,
        )
        uc_mask = np.array(
            [
                (not is_open) and (_q_to_int(ann) is not None and _q_to_int(ann) <= qi)
                for is_open, ann in zip(open_mask, ev_df["announced_q"])
            ],
            dtype=bool,
        )

        for r in base_edges.itertuples(index=False):
            dyn_edges.append(
                {
                    "quarter": q_str,
                    "src_h3": str(r.src_h3),
                    "dst_h3": str(r.dst_h3),
                    "edge_type": "spatial_k1",
                    "weight": 1.0,
                    "region_id": region_id,
                }
            )

        open_projects = [
            pid
            for pid, p in proj_meta.items()
            if _q_to_int(p["actual_open_q"]) is not None and _q_to_int(p["actual_open_q"]) <= qi
        ]
        seen_transit: set[tuple[str, str]] = set()
        for pid in open_projects:
            p_df = ev_df[ev_df["project_id"] == pid].sort_values("station_order")
            st_hexes = [h for h in p_df["h3_id"].astype(str).tolist() if h in valid_hex_set]
            for a, b in zip(st_hexes[:-1], st_hexes[1:]):
                if a != b:
                    for u, v in ((a, b), (b, a)):
                        if (u, v) not in seen_transit:
                            seen_transit.add((u, v))
                            dyn_edges.append(
                                {
                                    "quarter": q_str,
                                    "src_h3": u,
                                    "dst_h3": v,
                                    "edge_type": f"transit_{proj_meta[pid]['mode']}",
                                    "weight": 1.5,
                                    "region_id": region_id,
                                }
                            )

        for i, hid in enumerate(hex_ids):
            d_row = dist_mat[i]
            d_open = float(np.min(d_row[open_mask])) if open_mask.any() else 25.0
            d_uc = float(np.min(d_row[uc_mask])) if uc_mask.any() else 25.0

            op_score = float(np.sum(np.exp(-d_row[open_mask] / 3.0))) if open_mask.any() else 0.0
            pipe_score = float(np.sum(np.exp(-d_row[uc_mask] / 3.5))) if uc_mask.any() else 0.0

            hub_base: dict[str, float] = {}
            for h in hub_list:
                if comm_df is not None and hid in comm_df.index and h.commute_col in comm_df.columns:
                    hub_base[h.id] = float(comm_df.loc[hid, h.commute_col])
                else:
                    hlat, hlon = hex_coords[i]
                    hub_base[h.id] = (_haversine_km(hlat, hlon, h.lat, h.lon) * 1.35 / 26.0) * 60.0 * 1.35

            hub_eff = dict(hub_base)
            for pid in open_projects:
                idxs = proj_station_idxs[pid]
                min_d = float(np.min(d_row[idxs]))
                if min_d <= 5.0:
                    prox = math.exp(-min_d / 2.5)
                    red = float(proj_meta[pid]["hub_time_reduction_pct"]) * prox
                    for hid_hub in proj_meta[pid].get("hub_links", []):
                        if hid_hub in hub_eff:
                            hub_eff[hid_hub] = hub_eff[hid_hub] * (1.0 - min(0.45, red))

            avg_base = float(np.mean(list(hub_base.values())))
            avg_eff = float(np.mean(list(hub_eff.values())))
            rec: dict[str, Any] = {
                "h3_id": hid,
                "region_id": region_id,
                "quarter": q_str,
                "dist_nearest_open_infra_km": round(d_open, 3),
                "dist_nearest_uc_infra_km": round(d_uc, 3),
                "infra_operational_score": round(op_score, 4),
                "infra_pipeline_score": round(pipe_score, 4),
                "avg_hub_commute_min": round(avg_eff, 2),
                "commute_time_saved_min": round(max(0.0, avg_base - avg_eff), 2),
            }
            for h in hub_list:
                rec[f"tt_{h.id}_min"] = round(hub_eff[h.id], 2)
            q_rows.append(rec)

    q_df = pd.DataFrame(q_rows)
    q_out = PROCESSED_DIR / f"{region_id}_infra_quarterly.parquet"
    q_df.to_parquet(q_out, index=False)

    e_df = pd.DataFrame(dyn_edges).drop_duplicates(subset=["quarter", "src_h3", "dst_h3"], keep="last")
    e_out = PROCESSED_DIR / f"{region_id}_dynamic_edges.parquet"
    e_df.to_parquet(e_out, index=False)

    print(f"[{region_id}] Saved {q_out.name} ({q_df.shape})", flush=True)
    print(f"[{region_id}] Saved {e_out.name} ({e_df.shape})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build regional infrastructure milestones and dynamic graphs.")
    parser.add_argument(
        "--region",
        default="all",
        choices=["pmr", "nagpur", "nashik", "sambhajinagar", "all"],
    )
    args = parser.parse_args()
    targets = list(REGION_PROJECTS.keys()) if args.region == "all" else [args.region]
    for rid in targets:
        build_region_infra(rid)


if __name__ == "__main__":
    main()