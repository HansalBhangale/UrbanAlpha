from pathlib import Path
import yaml
import h3
import numpy as np
import pandas as pd
import geopandas as gpd
from pyproj import Transformer


# Major MMR employment / demand anchors (lat, lon)
EMPLOYMENT_HUBS = {
    "bkc":          (19.0653, 72.8679),
    "thane_wagle":  (19.1972, 72.9488),
    "airoli_it":    (19.1568, 72.9989),
    "belapur_cbd":  (19.0180, 73.0398),
    "nmia_ulwe":    (18.9902, 73.0695),
}

# Structured MMR infrastructure event registry
# Includes completed projects (for causal DiD / Synthetic Control in E5)
# and active/upcoming corridors (for counterfactual delay simulation).
INFRA_PROJECTS = [
    {
        "project_id": "NM_METRO_L1",
        "name": "Navi Mumbai Metro Line 1 (Belapur-Pendhar)",
        "mode": "metro",
        "announced_q": "2011Q1",
        "construction_start_q": "2011Q2",
        "planned_open_q": "2022Q4",
        "actual_open_q": "2023Q4",  # Opened Nov 2023
        "speed_kmph": 38.0,
        "hub_links": ["belapur_cbd", "airoli_it"],
        "hub_time_reduction_pct": 0.28,
        "stations": [
            ("CBD Belapur", 19.0189, 73.0395),
            ("Kharghar Village", 19.0468, 73.0690),
            ("Central Park", 19.0620, 73.0663),
            ("Pethpada", 19.0694, 73.0815),
            ("Amandoot", 19.0764, 73.0890),
            ("Pendhar", 19.0825, 73.0956),
        ],
    },
    {
        "project_id": "ATAL_SETU_MTHL",
        "name": "Atal Setu (Mumbai Trans Harbour Link)",
        "mode": "expressway",
        "announced_q": "2016Q1",
        "construction_start_q": "2018Q2",
        "planned_open_q": "2023Q4",
        "actual_open_q": "2024Q1",  # Opened Jan 2024
        "speed_kmph": 70.0,
        "hub_links": ["bkc", "nmia_ulwe"],
        "hub_time_reduction_pct": 0.40,
        "stations": [
            ("Shivaji Nagar Ulwe", 18.9690, 73.0320),
            ("Chirle Interchange", 18.9532, 73.0645),
            ("Panvel Expressway Link", 18.9894, 73.1175),
        ],
    },
    {
        "project_id": "NMIA_AIRPORT",
        "name": "Navi Mumbai International Airport (Phase 1)",
        "mode": "airport",
        "announced_q": "2017Q1",
        "construction_start_q": "2021Q3",
        "planned_open_q": "2025Q2",
        "actual_open_q": "2025Q4",  # Opened Dec 25, 2025
        "speed_kmph": 50.0,
        "hub_links": ["nmia_ulwe", "belapur_cbd"],
        "hub_time_reduction_pct": 0.35,
        "stations": [
            ("NMIA Terminal 1 (Ulwe)", 18.9902, 73.0695),
            ("Panvel Airport Access", 18.9950, 73.1050),
        ],
    },
    {
        "project_id": "METRO_L9_P1",
        "name": "Mumbai Metro Line 9 Phase 1 (Dahisar E - Kashigaon)",
        "mode": "metro",
        "announced_q": "2018Q4",
        "construction_start_q": "2019Q4",
        "planned_open_q": "2025Q4",
        "actual_open_q": "2026Q2",  # Opened Apr 2026
        "speed_kmph": 36.0,
        "hub_links": ["bkc"],
        "hub_time_reduction_pct": 0.25,
        "stations": [
            ("Dahisar East", 19.2500, 72.8660),
            ("Pandurang Wadi", 19.2665, 72.8685),
            ("Miragaon", 19.2770, 72.8740),
            ("Kashigaon", 19.2815, 72.8780),
        ],
    },
    {
        "project_id": "METRO_L9_P2",
        "name": "Mumbai Metro Line 9 Phase 2 (Kashigaon - Subhash Chandra Bose)",
        "mode": "metro",
        "announced_q": "2018Q4",
        "construction_start_q": "2020Q1",
        "planned_open_q": "2026Q4",
        "actual_open_q": "2027Q1",
        "speed_kmph": 36.0,
        "hub_links": ["bkc"],
        "hub_time_reduction_pct": 0.28,
        "stations": [
            ("Sai Baba Nagar", 19.2890, 72.8660),
            ("Meditiya Nagar", 19.2950, 72.8580),
            ("Shahid Bhagat Singh Garden", 19.3020, 72.8535),
            ("Subhash Chandra Bose Stadium", 19.3105, 72.8505),
        ],
    },
    {
        "project_id": "METRO_L4_4A",
        "name": "Mumbai Metro Line 4 & 4A (Gaimukh - Thane - Wadala)",
        "mode": "metro",
        "announced_q": "2016Q4",
        "construction_start_q": "2018Q4",
        "planned_open_q": "2026Q4",
        "actual_open_q": "2027Q1",  # Thane stretch trial runs late 2026 -> early 2027
        "speed_kmph": 38.0,
        "hub_links": ["thane_wagle", "bkc"],
        "hub_time_reduction_pct": 0.32,
        "stations": [
            ("Gaimukh", 19.2845, 72.9615),
            ("Kasarvadavali", 19.2680, 72.9675),
            ("Manpada Thane", 19.2345, 72.9765),
            ("Kapurbawdi", 19.2225, 72.9825),
            ("Majiwada", 19.2110, 72.9800),
            ("Cadbury Junction", 19.2055, 72.9690),
            ("Teen Haath Naka", 19.1905, 72.9625),
        ],
    },
    {
        "project_id": "METRO_L5_P1",
        "name": "Mumbai Metro Line 5 Phase 1 (Kapurbawdi - Bhiwandi)",
        "mode": "metro",
        "announced_q": "2017Q4",
        "construction_start_q": "2019Q4",
        "planned_open_q": "2028Q4",
        "actual_open_q": None,
        "speed_kmph": 38.0,
        "hub_links": ["thane_wagle", "bkc"],
        "hub_time_reduction_pct": 0.34,
        "stations": [
            ("Kapurbawdi", 19.2225, 72.9825),
            ("Balkum Naka", 19.2255, 72.9990),
            ("Kasheli", 19.2390, 73.0195),
            ("Kalher", 19.2515, 73.0285),
            ("Purna", 19.2630, 73.0405),
            ("Anjur Phata", 19.2740, 73.0495),
            ("Dhamankar Naka Bhiwandi", 19.2930, 73.0585),
        ],
    },
    {
        "project_id": "METRO_L5_P2",
        "name": "Mumbai Metro Line 5 Phase 2 (Bhiwandi - Kalyan)",
        "mode": "metro",
        "announced_q": "2017Q4",
        "construction_start_q": "2026Q1",
        "planned_open_q": "2030Q4",
        "actual_open_q": None,
        "speed_kmph": 38.0,
        "hub_links": ["thane_wagle", "airoli_it"],
        "hub_time_reduction_pct": 0.30,
        "stations": [
            ("Temghar", 19.2865, 73.0760),
            ("Rajnouli Village", 19.2705, 73.0920),
            ("Gove Gaon", 19.2610, 73.1050),
            ("Kalyan APMC", 19.2470, 73.1280),
        ],
    },
    {
        "project_id": "METRO_L12",
        "name": "Mumbai Metro Line 12 (Kalyan - Dombivli/Nilje - Taloja)",
        "mode": "metro",
        "announced_q": "2022Q1",
        "construction_start_q": "2024Q2",
        "planned_open_q": "2031Q4",
        "actual_open_q": None,
        "speed_kmph": 40.0,
        "hub_links": ["belapur_cbd", "airoli_it", "nmia_ulwe"],
        "hub_time_reduction_pct": 0.42,
        "stations": [
            ("Kalyan APMC", 19.2470, 73.1280),
            ("Ganesh Nagar Kalyan", 19.2275, 73.1260),
            ("Dombivli MIDC", 19.2055, 73.1095),
            ("Sagaon / Sonarpada", 19.1930, 73.0990),
            ("Manpada Dombivli", 19.1805, 73.0935),
            ("Nilje Gaon", 19.1605, 73.0840),
            ("Kolegaon", 19.1380, 73.0835),
            ("Amandoot Taloja", 19.0764, 73.0890),
        ],
    },
    {
        "project_id": "METRO_L13",
        "name": "Mumbai Metro Line 13 (Mira Road - Vasai - Virar)",
        "mode": "metro",
        "announced_q": "2023Q2",
        "construction_start_q": "2027Q2",
        "planned_open_q": "2032Q4",
        "actual_open_q": None,
        "speed_kmph": 40.0,
        "hub_links": ["bkc"],
        "hub_time_reduction_pct": 0.35,
        "stations": [
            ("Subhash Chandra Bose Stadium", 19.3105, 72.8505),
            ("Naigaon East", 19.3515, 72.8565),
            ("Vasai Road East", 19.3830, 72.8390),
            ("Nallasopara East", 19.4170, 72.8250),
            ("Virar East", 19.4555, 72.8150),
        ],
    },
    {
        "project_id": "AIROLI_KATAI_FWY",
        "project_name": "Airoli - Katai Naka Elevated Freeway & Parsik Tunnel",
        "mode": "expressway",
        "announced_q": "2017Q4",
        "construction_start_q": "2019Q4",
        "planned_open_q": "2027Q4",
        "actual_open_q": None,
        "speed_kmph": 65.0,
        "hub_links": ["airoli_it", "thane_wagle"],
        "hub_time_reduction_pct": 0.32,
        "stations": [
            ("Airoli Mulund Link", 19.1568, 72.9986),
            ("Parsik Tunnel East (Mumbra)", 19.1665, 73.0355),
            ("Shilphata / Mahape", 19.1560, 73.0580),
            ("Katai Naka (Dombivli East)", 19.1745, 73.0910),
        ],
    },
    {
        "project_id": "THANE_BORIVALI_TUNNEL",
        "project_name": "Thane - Borivali Twin Tunnel (SGNP Underground)",
        "mode": "expressway",
        "announced_q": "2022Q3",
        "construction_start_q": "2024Q3",
        "planned_open_q": "2028Q4",
        "actual_open_q": None,
        "speed_kmph": 70.0,
        "hub_links": ["thane_wagle", "bkc"],
        "hub_time_reduction_pct": 0.35,
        "stations": [
            ("Tikuji-ni-Wadi (Thane Portal)", 19.2395, 72.9610),
            ("Magathane (Borivali East Portal)", 19.2225, 72.8665),
        ],
    },
    {
        "project_id": "KHARGHAR_TURBHE_LINK",
        "project_name": "Kharghar - Turbhe Link Road (KTLR Tunnel)",
        "mode": "expressway",
        "announced_q": "2022Q2",
        "construction_start_q": "2024Q4",
        "planned_open_q": "2028Q4",
        "actual_open_q": None,
        "speed_kmph": 65.0,
        "hub_links": ["belapur_cbd", "airoli_it"],
        "hub_time_reduction_pct": 0.28,
        "stations": [
            ("Turbhe / Juinagar Portal", 19.0705, 73.0185),
            ("Kharghar Central Park Portal", 19.0620, 73.0663),
        ],
    },
    {
        "project_id": "ULWE_COASTAL_ROAD",
        "project_name": "Ulwe Coastal Road (Atal Setu to NMIA Terminal)",
        "mode": "expressway",
        "announced_q": "2021Q4",
        "construction_start_q": "2023Q3",
        "planned_open_q": "2027Q2",
        "actual_open_q": None,
        "speed_kmph": 65.0,
        "hub_links": ["bkc", "nmia_ulwe"],
        "hub_time_reduction_pct": 0.26,
        "stations": [
            ("Atal Setu Ulwe Interchange", 18.9690, 73.0320),
            ("Ulwe Sector 19 / Bamandongri", 18.9765, 73.0465),
            ("NMIA Airport West Gate", 18.9902, 73.0695),
        ],
    },
]


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def q_to_int(q_str: str | None) -> int | None:
    if q_str is None:
        return None
    year, q = q_str.split("Q")
    return int(year) * 4 + (int(q) - 1)


def int_to_q(val: int) -> str:
    return f"{val // 4}Q{(val % 4) + 1}"


def generate_quarters(start_year: int, end_year: int) -> list[str]:
    return [f"{y}Q{q}" for y in range(start_year, end_year + 1) for q in range(1, 5)]


def project_state_at_quarter(proj: dict, t_int: int) -> tuple[int, float]:
    """
    Leak-free project state strictly observable at quarter t:
      stage: 0=unannounced, 1=announced/approved, 2=under_construction, 3=operational
      progress: [0.0, 1.0] estimated completion observable at t (never peeks at future actual_open_q)
    """
    ann = q_to_int(proj["announced_q"])
    const = q_to_int(proj["construction_start_q"])
    planned = q_to_int(proj["planned_open_q"])
    actual = q_to_int(proj["actual_open_q"])

    if actual is not None and t_int >= actual:
        return 3, 1.0
    if const is not None and t_int >= const:
        denom = max(1, (planned - const)) if planned else 16
        # Cap at 0.95 until genuinely operational so model never leaks opening date
        progress = float(np.clip((t_int - const) / denom, 0.05, 0.95))
        return 2, round(progress, 3)
    if ann is not None and t_int >= ann:
        return 1, 0.05
    return 0, 0.0


def build_infra_artifacts(cfg: dict):
    res = cfg["spatial"]["h3_resolution"]
    hex_gdf = gpd.read_parquet(cfg["paths"]["hexes_parquet"])
    base_edges = pd.read_parquet(cfg["paths"]["base_edges_parquet"])

    transformer = Transformer.from_crs(
        cfg["spatial"]["crs_geographic"],
        cfg["spatial"]["crs_metric"],
        always_xy=True,
    )

    # 1. Build structured infra_events table (station-level)
    event_rows = []
    for p in INFRA_PROJECTS:
        for idx, (st_name, lat, lon) in enumerate(p["stations"]):
            ux, uy = transformer.transform(lon, lat)
            st_h3 = h3.latlng_to_cell(lat, lon, res)
            event_rows.append({
                "project_id": p["project_id"],
                "project_name": p.get("name") or p["project_name"],
                "mode": p["mode"],
                "station_order": idx,
                "station_name": st_name,
                "lat": lat,
                "lon": lon,
                "utm_x": ux,
                "utm_y": uy,
                "h3_id": st_h3,
                "announced_q": p["announced_q"],
                "construction_start_q": p["construction_start_q"],
                "planned_open_q": p["planned_open_q"],
                "actual_open_q": p["actual_open_q"],
                "speed_kmph": p["speed_kmph"],
                "hub_time_reduction_pct": p["hub_time_reduction_pct"],
            })
    events_df = pd.DataFrame(event_rows)

    # Precompute UTM coordinates for employment hubs & hexes
    hub_utm = {k: transformer.transform(lon, lat) for k, (lat, lon) in EMPLOYMENT_HUBS.items()}
    hex_xy = hex_gdf[["h3_id", "utm_x", "utm_y"]].to_numpy()
    hex_ids = hex_gdf["h3_id"].tolist()
    valid_hex_set = set(hex_ids)

    # Road detour factor (1.35x Euclidean) & MMR peak road speed (~24 km/h)
    ROAD_DETOUR = 1.35
    PEAK_ROAD_KMPH = 24.0

    # Baseline road travel time (minutes) from each hex to each employment hub
    base_hub_minutes = {}
    for hub_name, (hx, hy) in hub_utm.items():
        dist_km = np.hypot(hex_gdf["utm_x"].values - hx, hex_gdf["utm_y"].values - hy) / 1000.0
        base_hub_minutes[hub_name] = (dist_km * ROAD_DETOUR / PEAK_ROAD_KMPH) * 60.0

    # Precompute distance (km) from each hex to nearest station of each project
    proj_dist_km = {}
    for p in INFRA_PROJECTS:
        pid = p["project_id"]
        st_sub = events_df[events_df["project_id"] == pid]
        sx = st_sub["utm_x"].values[None, :]
        sy = st_sub["utm_y"].values[None, :]
        dx = hex_gdf["utm_x"].values[:, None] - sx
        dy = hex_gdf["utm_y"].values[:, None] - sy
        proj_dist_km[pid] = np.hypot(dx, dy).min(axis=1) / 1000.0

    # 2. Build quarterly hex-level accessibility & infrastructure feature panel
    quarters = generate_quarters(cfg["temporal"]["start_year"], cfg["temporal"]["end_year"])
    panel_rows = []

    for q_str in quarters:
        t_int = q_to_int(q_str)

        # Track operational & pipeline accessibility scores per hex
        eff_hub_min = {k: v.copy() for k, v in base_hub_minutes.items()}
        operational_score = np.zeros(len(hex_gdf), dtype=np.float32)
        pipeline_score = np.zeros(len(hex_gdf), dtype=np.float32)
        min_dist_open_km = np.full(len(hex_gdf), 25.0, dtype=np.float32)
        min_dist_uc_km = np.full(len(hex_gdf), 25.0, dtype=np.float32)

        for p in INFRA_PROJECTS:
            pid = p["project_id"]
            stage, progress = project_state_at_quarter(p, t_int)
            if stage == 0:
                continue

            dists = proj_dist_km[pid]
            # Exponential catchment decay (strongest within 0-3 km, fades by ~8 km)
            catchment = np.exp(-dists / 3.0)

            if stage == 3:  # Operational
                operational_score += catchment
                min_dist_open_km = np.minimum(min_dist_open_km, dists)
                # Apply effective travel-time reduction to linked hubs for catchment hexes
                for hub in p.get("hub_links", []):
                    reduction = p["hub_time_reduction_pct"] * catchment
                    eff_hub_min[hub] = eff_hub_min[hub] * (1.0 - reduction)
            else:  # Announced (1) or Under Construction (2)
                pipeline_score += catchment * (0.35 + 0.65 * progress)
                if stage == 2:
                    min_dist_uc_km = np.minimum(min_dist_uc_km, dists)

        # Compute aggregate accessibility metrics
        base_avg = np.mean(list(base_hub_minutes.values()), axis=0)
        eff_avg = np.mean(list(eff_hub_min.values()), axis=0)
        time_saved_min = base_avg - eff_avg

        for i, h3_id in enumerate(hex_ids):
            row = {
                "h3_id": h3_id,
                "quarter": q_str,
                "dist_nearest_open_infra_km": round(float(min_dist_open_km[i]), 3),
                "dist_nearest_uc_infra_km": round(float(min_dist_uc_km[i]), 3),
                "infra_operational_score": round(float(operational_score[i]), 4),
                "infra_pipeline_score": round(float(pipeline_score[i]), 4),
                "avg_hub_commute_min": round(float(eff_avg[i]), 2),
                "commute_time_saved_min": round(float(time_saved_min[i]), 2),
            }
            for hub in EMPLOYMENT_HUBS:
                row[f"tt_{hub}_min"] = round(float(eff_hub_min[hub][i]), 2)
            panel_rows.append(row)

    hex_infra_df = pd.DataFrame(panel_rows)

    # 3. Build dynamic GNN edge table across quarters
    # Base spatial neighbor edges (road speed) + dynamic corridor edges along transit lines
    base_edges_road = base_edges.copy()
    base_edges_road["base_tt_min"] = (
        base_edges_road["euclidean_km"] * ROAD_DETOUR / PEAK_ROAD_KMPH * 60.0
    ).round(2)

    # Map corridor station sequences to unique consecutive H3 hex pairs within our MMR grid
    corridor_pairs = []
    coord_lookup = hex_gdf.set_index("h3_id")[["utm_x", "utm_y"]].to_dict("index")

    for p in INFRA_PROJECTS:
        pid = p["project_id"]
        st_sub = events_df[events_df["project_id"] == pid].sort_values("station_order")
        st_hexes = [h for h in st_sub["h3_id"].tolist() if h in valid_hex_set]
        # Connect consecutive distinct hexes (and 2-hop express connections along the same line)
        dedup_hexes = []
        for h in st_hexes:
            if not dedup_hexes or dedup_hexes[-1] != h:
                dedup_hexes.append(h)

        for idx in range(len(dedup_hexes)):
            for hop in (1, 2):
                if idx + hop < len(dedup_hexes):
                    u, v = dedup_hexes[idx], dedup_hexes[idx + hop]
                    dx = coord_lookup[u]["utm_x"] - coord_lookup[v]["utm_x"]
                    dy = coord_lookup[u]["utm_y"] - coord_lookup[v]["utm_y"]
                    dist_km = float(np.hypot(dx, dy) / 1000.0)
                    corridor_pairs.append({
                        "project_id": pid,
                        "src_h3": u,
                        "dst_h3": v,
                        "dist_km": dist_km,
                        "speed_kmph": p["speed_kmph"],
                    })
                    corridor_pairs.append({
                        "project_id": pid,
                        "src_h3": v,
                        "dst_h3": u,
                        "dist_km": dist_km,
                        "speed_kmph": p["speed_kmph"],
                    })

    proj_lookup = {p["project_id"]: p for p in INFRA_PROJECTS}
    dynamic_edge_chunks = []

    for q_str in quarters:
        t_int = q_to_int(q_str)
        # Base spatial road edges exist in every quarter
        q_edges = pd.DataFrame({
            "quarter": q_str,
            "src_h3": base_edges_road["src_h3"],
            "dst_h3": base_edges_road["dst_h3"],
            "edge_type": "road_neighbor",
            "travel_time_min": base_edges_road["base_tt_min"],
            "infra_stage": 3,
        })
        dynamic_edge_chunks.append(q_edges)

        # Add transit corridor edges once a project is announced; shrink travel time when operational
        c_rows = []
        for cp in corridor_pairs:
            stage, _ = project_state_at_quarter(proj_lookup[cp["project_id"]], t_int)
            if stage == 0:
                continue
            road_tt = (cp["dist_km"] * ROAD_DETOUR / PEAK_ROAD_KMPH) * 60.0
            transit_tt = (cp["dist_km"] * 1.10 / cp["speed_kmph"]) * 60.0 + 3.0  # +3 min station dwell
            tt = transit_tt if stage == 3 else road_tt
            c_rows.append({
                "quarter": q_str,
                "src_h3": cp["src_h3"],
                "dst_h3": cp["dst_h3"],
                "edge_type": f"transit_{cp['project_id']}",
                "travel_time_min": round(float(tt), 2),
                "infra_stage": stage,
            })
        if c_rows:
            dynamic_edge_chunks.append(pd.DataFrame(c_rows))

    dynamic_edges_df = (
        pd.concat(dynamic_edge_chunks, ignore_index=True)
        .sort_values(["quarter", "src_h3", "dst_h3", "travel_time_min"])
        .drop_duplicates(subset=["quarter", "src_h3", "dst_h3"], keep="first")
        .reset_index(drop=True)
    )

    # Save outputs
    events_df.to_parquet(cfg["paths"]["infra_events_parquet"], index=False)
    hex_infra_df.to_parquet(cfg["paths"]["hex_infra_quarterly_parquet"], index=False)
    dynamic_edges_df.to_parquet(cfg["paths"]["dynamic_edges_parquet"], index=False)

    print(f"Saved {len(events_df)} station milestones -> {cfg['paths']['infra_events_parquet']}")
    print(f"Saved {len(hex_infra_df)} hex-quarter infra rows -> {cfg['paths']['hex_infra_quarterly_parquet']}")
    print(f"Saved {len(dynamic_edges_df)} dynamic graph edges across {len(quarters)} quarters -> {cfg['paths']['dynamic_edges_parquet']}")

    # Quick sanity print showing how Panvel/Ulwe commute savings jump after 2024Q1 (Atal Setu) & 2025Q4 (NMIA)
    sample = (
        hex_infra_df[hex_infra_df["quarter"].isin(["2022Q4", "2024Q1", "2026Q2"])]
        .groupby("quarter")[["infra_operational_score", "infra_pipeline_score", "commute_time_saved_min"]]
        .mean()
        .round(3)
    )
    print("\nMMR-wide infrastructure shift check:")
    print(sample.to_string())


if __name__ == "__main__":
    cfg = load_config()
    build_infra_artifacts(cfg)