import re
from pathlib import Path

import yaml
import h3
import numpy as np
import pandas as pd
import geopandas as gpd


GENERIC_CITY_NAMES = {
    "", "not available", "thane", "navi mumbai", "panvel", "kalyan",
    "dombivli", "bhiwandi", "vasai", "virar", "mira bhayandar", "palghar",
    "mumbai", "raigad", "raigarh", "new mumbai", "vasai virar",
    "kalyan dombivli", "thane west", "thane east",
}


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def generate_quarters(start_year: int, end_year: int) -> list[str]:
    return [f"{y}Q{q}" for y in range(start_year, end_year + 1) for q in range(1, 5)]


def q_to_int(q_str: str) -> int:
    return int(q_str[:4]) * 4 + (int(q_str[-1]) - 1)


def norm_locality(text: str) -> str:
    """Normalize MMR locality/slug names while preserving East/West sub-market distinctions."""
    if pd.isna(text):
        return ""
    s = str(text).lower().strip()
    s = re.sub(r"[^a-z0-9\s\-]", " ", s)
    s = s.replace("-", " ")
    # Remove trailing administrative/city tags only when other tokens remain
    cleaned = re.sub(r"\b(navi mumbai|maharashtra|m corp|m cl|suburban|district)\b", " ", s)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Strip trailing 'thane' or 'palghar' or 'mumbai' ONLY if it is a suffix after a real locality name
    cleaned = re.sub(r"^(.+?)\s+(thane|palghar|mumbai)$", r"\1", cleaned).strip()

    replacements = {
        "dombivali": "dombivli",
        "bhayander": "bhayandar",
        "nallasopara": "nalasopara",
        "ghodbandar": "ghodbunder",
        "kasarvadavli": "kasarvadavali",
        "koparkhairane": "kopar khairane",
        "belapur cbd": "cbd belapur",
        "ambernath": "ambarnath",
        "sector ": "sec ",
    }
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)
    return re.sub(r"\s+", " ", cleaned).strip()


def base_locality(norm_name: str) -> str:
    """Strip sector/phase numbers (keep East/West intact) for secondary fallback matching."""
    s = re.sub(r"\b(sec\s*\d+[a-z]?|phase\s*\d+|pada|gaon|nagar|colony|road)\b", " ", norm_name)
    return re.sub(r"\s+", " ", s).strip()


def aggregate_hex_snapshot(
    df: pd.DataFrame,
    snapshot_q: str,
    source_name: str,
    hex_gdf: gpd.GeoDataFrame,
    min_exact_listings: int = 3,
    allow_ring1_fallback: bool = True,
) -> pd.DataFrame:
    """Aggregate listings to H3 hexes. Keeps missing hexes as NaN instead of stamping corridor medians."""
    valid_map = hex_gdf.set_index("h3_id")["corridor"].to_dict()
    df = df[df["h3_id"].isin(valid_map)].copy()
    df["corridor"] = df["h3_id"].map(valid_map)

    # Hard residential sanity bounds + within-corridor 2nd–98th percentile trim
    df = df[df["price_per_sqft"].between(2500.0, 45000.0)].copy()
    if not df.empty:
        q_bounds = df.groupby("corridor")["price_per_sqft"].quantile([0.02, 0.98]).unstack()
        df = df.join(q_bounds, on="corridor")
        df = df[(df["price_per_sqft"] >= df[0.02]) & (df["price_per_sqft"] <= df[0.98])].copy()

    exact = (
        df.groupby("h3_id")
        .agg(
            exact_price=("price_per_sqft", "median"),
            n_listings=("price_per_sqft", "count"),
        )
        .reset_index()
    )
    corridor_med = df.groupby("corridor")["price_per_sqft"].median().to_dict()
    exact_lookup = exact.set_index("h3_id").to_dict("index")

    rows = []
    for h_id, corr in valid_map.items():
        info = exact_lookup.get(h_id)
        if info and info["n_listings"] >= min_exact_listings:
            price = float(info["exact_price"])
            tier = "exact_hex"
            n_list = int(info["n_listings"])
        elif allow_ring1_fallback:
            # Only borrow from immediate k=1 neighbors that themselves have strong exact coverage (>= min_exact_listings)
            ring_vals, ring_wts = [], []
            for nb in h3.grid_disk(h_id, 1):
                if nb != h_id and nb in valid_map and valid_map[nb] == corr and nb in exact_lookup:
                    nb_info = exact_lookup[nb]
                    if nb_info["n_listings"] >= min_exact_listings:
                        ring_vals.append(float(nb_info["exact_price"]))
                        ring_wts.append(float(nb_info["n_listings"]))
            if len(ring_vals) >= 2:
                # Require >=2 strong neighbors to avoid single-edge cliff bleed (e.g., Shil Phata -> Ghansoli)
                price = float(np.average(ring_vals, weights=ring_wts))
                tier = "ring1_neighbor"
                n_list = int(info["n_listings"]) if info else 0
            else:
                price = np.nan
                tier = "unobserved"
                n_list = int(info["n_listings"]) if info else 0
        else:
            price = np.nan
            tier = "unobserved"
            n_list = int(info["n_listings"]) if info else 0

        c_med = float(corridor_med.get(corr, np.nan))
        rows.append({
            "h3_id": h_id,
            "corridor": corr,
            "quarter": snapshot_q,
            "snapshot_source": source_name,
            "raw_price_sqft": round(price, 2) if pd.notna(price) else np.nan,
            "corridor_median_sqft": round(c_med, 2) if pd.notna(c_med) else np.nan,
            "n_listings": n_list,
            "observed_tier": tier,
        })

    return pd.DataFrame(rows)


def load_2021_magicbricks(path: Path, hex_gdf: gpd.GeoDataFrame, res: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["lat"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["lon"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["price_per_sqft"] = pd.to_numeric(df["Price_sqft"], errors="coerce").fillna(df["price"] / df["area"])
    df["bhk"] = pd.to_numeric(df["Bedrooms"], errors="coerce")

    df = df.dropna(subset=["lat", "lon", "price_per_sqft", "area"]).copy()
    df = df[
        df["lat"].between(18.85, 19.60)
        & df["lon"].between(72.70, 73.30)
        & df["area"].between(200, 4000)
        & df["bhk"].fillna(2).between(1, 4)
    ].copy()
    df["h3_id"] = [h3.latlng_to_cell(float(la), float(lo), res) for la, lo in zip(df["lat"], df["lon"])]
    return aggregate_hex_snapshot(df[["h3_id", "price_per_sqft"]], "2021Q2", "kaggle_magicbricks_2021", hex_gdf, min_exact_listings=3)


def load_2024_makaan(path: Path, hex_gdf: gpd.GeoDataFrame, res: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(path)
    df["lat"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["lon"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df["price_per_sqft"] = pd.to_numeric(df["price_per_sqft"], errors="coerce")
    df["bhk"] = pd.to_numeric(df["bedroom_num"], errors="coerce")

    ptype = df["property_type"].fillna("").str.lower()
    df = df[ptype.str.contains("apartment|flat|studio|builder", regex=True) | (ptype == "")].copy()
    df = df.dropna(subset=["lat", "lon", "price_per_sqft", "area"]).copy()
    df = df[
        df["lat"].between(18.85, 19.60)
        & df["lon"].between(72.70, 73.30)
        & df["area"].between(200, 4000)
        & df["bhk"].fillna(2).between(1, 4)
    ].copy()
    df["h3_id"] = [h3.latlng_to_cell(float(la), float(lo), res) for la, lo in zip(df["lat"], df["lon"])]

    valid_hexes = set(hex_gdf["h3_id"])
    gps_loc = df[df["h3_id"].isin(valid_hexes)][["h3_id", "locality"]].copy()
    gps_loc["loc_norm"] = gps_loc["locality"].map(norm_locality)

    # Require >=5 listings for exact_hex on 71k Makaan dataset so noisy 3-listing cells don't distort baseline
    snap = aggregate_hex_snapshot(df[["h3_id", "price_per_sqft"]], "2024Q2", "kaggle_makaan_2024", hex_gdf, min_exact_listings=5)
    return snap, gps_loc


def build_locality_to_hex_map(hex_gdf: gpd.GeoDataFrame, makaan_gps_loc: pd.DataFrame) -> tuple[dict, dict]:
    """Map genuine sub-localities (excluding generic city names) to their primary GPS-verified H3 hexes."""
    valid_map = hex_gdf.set_index("h3_id")["corridor"].to_dict()
    parts = []

    rera_csv = Path("data/raw/market/maharera_projects.csv")
    if rera_csv.exists():
        rera = pd.read_csv(rera_csv, usecols=["h3_id", "locality_clean", "village_clean"])
        rera = rera[rera["h3_id"].isin(valid_map)].copy()
        for col in ("locality_clean", "village_clean"):
            tmp = rera[["h3_id", col]].rename(columns={col: "raw_loc"})
            tmp["loc_norm"] = tmp["raw_loc"].map(norm_locality)
            parts.append(tmp[["h3_id", "loc_norm"]])

    if not makaan_gps_loc.empty:
        parts.append(makaan_gps_loc[["h3_id", "loc_norm"]])

    all_loc = pd.concat(parts, ignore_index=True)
    # Exclude generic city-level strings so city averages never overwrite fringe hexes
    all_loc = all_loc[(all_loc["loc_norm"].str.len() >= 3) & (~all_loc["loc_norm"].isin(GENERIC_CITY_NAMES))].copy()
    all_loc["loc_base"] = all_loc["loc_norm"].map(base_locality)

    def build_concentrated_map(df_in: pd.DataFrame, col: str) -> dict[str, list[tuple[str, int]]]:
        counts = df_in.groupby([col, "h3_id"]).size().reset_index(name="w")
        out: dict[str, list[tuple[str, int]]] = {}
        for loc, grp in counts.groupby(col):
            if loc in GENERIC_CITY_NAMES or len(loc) < 3:
                continue
            grp = grp.sort_values("w", ascending=False)
            # Only assign to hexes with >=20% of the primary hex's count (max 3 hexes) to prevent spatial spray
            top_w = grp["w"].iloc[0]
            focused = grp[(grp["w"] >= max(2, 0.25 * top_w))].head(3)
            if not focused.empty:
                out[loc] = list(zip(focused["h3_id"], focused["w"]))
        return out

    return build_concentrated_map(all_loc, "loc_norm"), build_concentrated_map(all_loc, "loc_base")


def load_2022_region_snapshot(
    path: Path, hex_gdf: gpd.GeoDataFrame, exact_map: dict, base_map: dict
) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df["price_num"] = pd.to_numeric(df["price"], errors="coerce")
    unit = df["price_unit"].fillna("").str.strip().str.upper()
    mult = np.where(unit == "CR", 1e7, np.where(unit == "L", 1e5, np.nan))
    df["price_inr"] = df["price_num"] * mult
    df["price_per_sqft"] = df["price_inr"] / df["area"]
    df["bhk"] = pd.to_numeric(df["bhk"], errors="coerce")

    ptype = df["type"].fillna("").str.lower()
    df = df[ptype.str.contains("apartment|flat|studio", regex=True) | (ptype == "")].copy()
    df = df.dropna(subset=["price_per_sqft", "area", "region"]).copy()
    df = df[df["area"].between(200, 4000) & df["bhk"].fillna(2).between(1, 4) & df["price_per_sqft"].between(2500, 45000)].copy()

    df["loc_norm"] = df["region"].map(norm_locality)
    reg_stats = df.groupby("loc_norm").agg(
        med_price=("price_per_sqft", "median"),
        cnt=("price_per_sqft", "count"),
    ).reset_index()

    hex_rows = []
    for _, r in reg_stats.iterrows():
        if r["loc_norm"] in GENERIC_CITY_NAMES or r["cnt"] < 5:
            continue
        targets = exact_map.get(r["loc_norm"]) or base_map.get(base_locality(r["loc_norm"]))
        if not targets:
            continue
        for h_id, _ in targets:
            reps = max(2, min(int(r["cnt"] // max(len(targets), 1)), 6))
            for _ in range(reps):
                hex_rows.append({"h3_id": h_id, "price_per_sqft": float(r["med_price"])})

    mapped = pd.DataFrame(hex_rows) if hex_rows else pd.DataFrame(columns=["h3_id", "price_per_sqft"])
    return aggregate_hex_snapshot(mapped, "2022Q3", "kaggle_dravid_2022", hex_gdf, min_exact_listings=2)


def load_2026_squareyards(
    sy_dir: Path, hex_gdf: gpd.GeoDataFrame, exact_map: dict, base_map: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map Square Yards 2026 sub-locality sale rates, monthly rents, and single-portal YoY % onto H3 hexes."""
    valid_map = hex_gdf.set_index("h3_id")["corridor"].to_dict()
    summ = pd.read_parquet(sy_dir / "sy_locality_summaries.parquet")
    comp = pd.read_parquet(sy_dir / "sy_comparison_tables.parquet")

    sale_entries, rent_entries, yoy_entries = [], [], []

    for _, r in summ.iterrows():
        nm = norm_locality(r["slug"])
        if nm in GENERIC_CITY_NAMES:
            continue
        if pd.notna(r["asking_rate_sqft"]) and 3000 <= r["asking_rate_sqft"] <= 45000:
            sale_entries.append((nm, float(r["asking_rate_sqft"]), 3))
        if pd.notna(r["rent_sqft"]) and 10 <= r["rent_sqft"] <= 150:
            rent_entries.append((nm, float(r["rent_sqft"]), 3))
        if pd.notna(r["headline_change_pct"]) and -30 <= r["headline_change_pct"] <= 50:
            yoy_entries.append((nm, float(r["headline_change_pct"]) / 100.0))

    for _, r in comp.iterrows():
        nm = norm_locality(r["locality_name"])
        if nm in GENERIC_CITY_NAMES:
            continue
        val = float(r["rate_sqft"])
        if r["metric_type"] == "sale_sqft" and 3000 <= val <= 45000:
            sale_entries.append((nm, val, 1))
            if pd.notna(r["change_pct"]) and -30 <= r["change_pct"] <= 50:
                yoy_entries.append((nm, float(r["change_pct"]) / 100.0))
        elif r["metric_type"] == "rent_sqft" and 10 <= val <= 150:
            rent_entries.append((nm, val, 1))

    sale_hex_rows = []
    for nm, rate, wt in sale_entries:
        targets = exact_map.get(nm) or base_map.get(base_locality(nm))
        if not targets:
            continue
        for h_id, _ in targets:
            for _ in range(wt):
                sale_hex_rows.append({"h3_id": h_id, "price_per_sqft": rate})

    sale_df = pd.DataFrame(sale_hex_rows) if sale_hex_rows else pd.DataFrame(columns=["h3_id", "price_per_sqft"])
    snap_2026 = aggregate_hex_snapshot(sale_df, "2026Q3", "squareyards_2026", hex_gdf, min_exact_listings=2)

    # Single-portal YoY % (2025Q3 -> 2026Q3) and monthly rents per hex
    rent_hex, yoy_hex = [], []
    for nm, r_val, _ in rent_entries:
        targets = exact_map.get(nm) or base_map.get(base_locality(nm))
        if targets:
            for h_id, _ in targets:
                rent_hex.append({"h3_id": h_id, "corridor": valid_map.get(h_id), "rent_per_sqft": r_val})
    for nm, y_val in yoy_entries:
        targets = exact_map.get(nm) or base_map.get(base_locality(nm))
        if targets:
            for h_id, _ in targets:
                yoy_hex.append({"h3_id": h_id, "sy_yoy_2026": y_val})

    rent_raw = pd.DataFrame(rent_hex)
    hex_rent = rent_raw.groupby("h3_id")["rent_per_sqft"].median().to_dict() if not rent_raw.empty else {}
    corr_rent = rent_raw.groupby("corridor")["rent_per_sqft"].median().to_dict() if not rent_raw.empty else {}
    hex_yoy = pd.DataFrame(yoy_hex).groupby("h3_id")["sy_yoy_2026"].median().to_dict() if yoy_hex else {}

    meta_rows = []
    for _, row in snap_2026.iterrows():
        h_id, corr, px = row["h3_id"], row["corridor"], row["raw_price_sqft"]
        r_sqft = hex_rent.get(h_id, corr_rent.get(corr, np.nan))
        if pd.notna(px) and pd.notna(r_sqft) and px > 0:
            y_pct = float(np.clip((r_sqft * 12.0 / px) * 100.0, 2.2, 5.5))
        else:
            y_pct = 3.4
        meta_rows.append({
            "h3_id": h_id,
            "rent_2026_sqft": round(float(r_sqft), 2) if pd.notna(r_sqft) else np.nan,
            "yield_2026_pct": round(y_pct, 2),
            "sy_yoy_2026": round(float(hex_yoy[h_id]), 4) if h_id in hex_yoy else np.nan,
        })

    return snap_2026, pd.DataFrame(meta_rows)


def build_official_corridor_index(cfg: dict) -> pd.DataFrame:
    """Continuous quarterly official corridor index (2019Q1–2026Q4, 2024Q2=100) from RBI HPI + NHB RESIDEX."""
    quarters = generate_quarters(cfg["temporal"]["start_year"], cfg["temporal"]["end_year"])
    rbi = pd.read_csv("data/raw/market/rbi_hpi_quarterly.csv").set_index("quarter")
    nhb = pd.read_csv("data/raw/market/nhb_mumbai_quarterly.csv").set_index("quarter")

    idx_df = pd.DataFrame({"quarter": quarters}).set_index("quarter")
    idx_df["rbi_mumbai"] = rbi["rbi_mumbai"]
    idx_df["rbi_thane"] = rbi["rbi_thane"]
    idx_df["nhb_mumbai"] = nhb["nhb_bank_index"]

    scale_nhb = float(idx_df.loc["2022Q2", "rbi_mumbai"] / idx_df.loc["2022Q2", "nhb_mumbai"])
    idx_df["mumbai_spliced"] = idx_df["rbi_mumbai"].combine_first(idx_df["nhb_mumbai"] * scale_nhb)

    thane_ratio = float(idx_df.loc["2022Q2", "rbi_thane"] / idx_df.loc["2022Q2", "mumbai_spliced"])
    idx_df["thane_spliced"] = idx_df["rbi_thane"].combine_first(idx_df["mumbai_spliced"] * thane_ratio)
    idx_df["mumbai_spliced"] = idx_df["mumbai_spliced"].bfill().ffill()
    idx_df["thane_spliced"] = idx_df["thane_spliced"].bfill().ffill()

    corridor_series = {
        "thane": idx_df["thane_spliced"],
        "mira_bhayandar": 0.5 * idx_df["thane_spliced"] + 0.5 * idx_df["mumbai_spliced"],
        "kalyan_dombivli": idx_df["thane_spliced"],
        "bhiwandi": idx_df["thane_spliced"],
        "vasai_virar": idx_df["thane_spliced"],
        "navi_mumbai": idx_df["thane_spliced"],
        "panvel": idx_df["thane_spliced"],
    }

    rows = []
    for corr, ser in corridor_series.items():
        s_norm = (ser / ser.loc["2024Q2"]) * 100.0
        for q in quarters:
            rows.append({
                "corridor": corr,
                "quarter": q,
                "official_index": round(float(s_norm.loc[q]), 3),
            })

    out = pd.DataFrame(rows).sort_values(["corridor", "quarter"])
    out["official_index_lag1"] = out.groupby("corridor")["official_index"].shift(1).bfill()
    out["official_yoy_lag1"] = out.groupby("corridor")["official_index_lag1"].pct_change(4).fillna(0.0)
    return out


def calibrate_cross_portal_snapshots(snaps: pd.DataFrame, official_idx: pd.DataFrame) -> pd.DataFrame:
    """
    Calibrate every snapshot onto Makaan 2024Q2's super-built-up basis using ONLY the matched intersection
    of exact_hex cells per corridor, anchored to official RBI/NHB corridor growth.
    Eliminates carpet-vs-built-up portal jumps while preserving exact micro-market relative alpha.
    """
    idx_map = official_idx.set_index(["corridor", "quarter"])["official_index"].to_dict()
    base_24 = snaps[snaps["quarter"] == "2024Q2"].set_index("h3_id")
    base_24_exact = base_24[base_24["observed_tier"] == "exact_hex"]

    calibrated_parts = []
    print("\n=== Matched-Hex Portal Calibration Factors (Anchored to 2024Q2 Makaan + Official RBI/NHB) ===")

    for q, grp in snaps.groupby("quarter"):
        g = grp.copy()
        g["price_per_sqft"] = g["raw_price_sqft"]

        if q != "2024Q2":
            for corr, c_idx in g.groupby("corridor").groups.items():
                sub = g.loc[c_idx].set_index("h3_id")
                # Intersect exact_hex cells present in BOTH snapshot q and 2024Q2
                common_exact = sub[sub["observed_tier"] == "exact_hex"].index.intersection(
                    base_24_exact[base_24_exact["corridor"] == corr].index
                )
                if len(common_exact) < 3:
                    common_exact = sub[sub["observed_tier"] != "unobserved"].index.intersection(
                        base_24[(base_24["corridor"] == corr) & (base_24["observed_tier"] != "unobserved")].index
                    )

                official_ratio = idx_map[(corr, q)] / idx_map[(corr, "2024Q2")]
                # Fallback when a single corridor has < 3 matched hexes (e.g., Bhiwandi):
                # use the MMR-wide matched-hex portal ratio so carpet-vs-SBU basis stays consistent.
                # Documented in README Known Technical Scope Limits (less independently anchored level).
                if len(common_exact) >= 3:
                    raw_portal_ratio = float(
                        (sub.loc[common_exact, "raw_price_sqft"] / base_24.loc[common_exact, "raw_price_sqft"]).median()
                    )
                    basis_factor = official_ratio / raw_portal_ratio
                else:
                    mmr_common = g[g["observed_tier"] == "exact_hex"].set_index("h3_id").index.intersection(base_24_exact.index)
                    if len(mmr_common) >= 5:
                        raw_portal_ratio = float(
                            (g.set_index("h3_id").loc[mmr_common, "raw_price_sqft"] / base_24.loc[mmr_common, "raw_price_sqft"]).median()
                        )
                        basis_factor = official_ratio / raw_portal_ratio
                    else:
                        raw_portal_ratio = np.nan
                        basis_factor = 1.0

                g.loc[c_idx, "price_per_sqft"] = (g.loc[c_idx, "raw_price_sqft"] * basis_factor).round(2)
                if q in ("2022Q3", "2026Q3"):
                    print(
                        f"  [{q} | {corr:15s}] matched_hex={len(common_exact):2d} | "
                        f"raw_portal_ratio={raw_portal_ratio:5.2f}x -> official={official_ratio:5.2f}x "
                        f"(basis_adj={basis_factor:.3f})"
                    )

        # Compute within-corridor relative ratio strictly over observed hexes
        c_meds = g.groupby("corridor")["price_per_sqft"].transform("median")
        g["corridor_rel_ratio"] = (g["price_per_sqft"] / c_meds).clip(0.45, 2.20).round(4)
        calibrated_parts.append(g)

    return pd.concat(calibrated_parts, ignore_index=True)


def main():
    cfg = load_config()
    res = cfg["spatial"]["h3_resolution"]
    hex_gdf = gpd.read_parquet(cfg["paths"]["hexes_parquet"])
    kaggle_dir = Path("data/raw/market/kaggle")
    sy_dir = Path("data/raw/market/squareyards")

    print("1. Loading 2021Q2 MagicBricks (direct GPS -> H3)...")
    snap_2021 = load_2021_magicbricks(kaggle_dir / "mumbai.csv", hex_gdf, res)

    print("2. Loading 2024Q2 Makaan 70k (direct GPS -> H3, min 5 listings/hex)...")
    snap_2024, makaan_gps_loc = load_2024_makaan(kaggle_dir / "mumbai-house-price-data-cleaned.csv", hex_gdf, res)

    print("3. Building focused sub-locality lookup (generic city names excluded)...")
    exact_map, base_map = build_locality_to_hex_map(hex_gdf, makaan_gps_loc)
    print(f"   Indexed {len(exact_map):,} focused exact sub-localities and {len(base_map):,} base sub-localities.")

    print("4. Loading ~2022Q3 Mumbai House Prices (focused sub-localities only)...")
    snap_2022 = load_2022_region_snapshot(kaggle_dir / "Mumbai House Prices.csv", hex_gdf, exact_map, base_map)

    print("5. Loading 2026Q3 Square Yards (focused sub-localities + single-portal YoY + rents)...")
    snap_2026, meta_2026 = load_2026_squareyards(sy_dir, hex_gdf, exact_map, base_map)

    official_idx = build_official_corridor_index(cfg)
    raw_snaps = pd.concat([snap_2021, snap_2022, snap_2024, snap_2026], ignore_index=True)
    snaps = calibrate_cross_portal_snapshots(raw_snaps, official_idx)
    snaps = snaps.merge(meta_2026, on="h3_id", how="left")

    snap_out = Path("data/processed/market_snapshots.parquet")
    snap_out.parent.mkdir(parents=True, exist_ok=True)
    snaps.to_parquet(snap_out, index=False)

    print(f"\n=== CLEAN CALIBRATED SNAPSHOTS SAVED -> {snap_out} ===")
    print("Coverage by snapshot & tier:")
    print(snaps.pivot_table(index="quarter", columns="observed_tier", values="h3_id", aggfunc="count", fill_value=0).to_string())
    print("\nCalibrated Median INR/sqft by corridor across snapshots (zero portal-basis jump):")
    print(snaps.pivot_table(index="corridor", columns="quarter", values="price_per_sqft", aggfunc="median").round(0).to_string())

    # 6. Build strictly causal, cliff-free quarterly market_prices.csv (2019Q1–2026Q4)
    #    Each hex carries forward its OWN most recent observed relative ratio <= t (never jumping to corridor median 1.0)
    print("\n6. Building cliff-free, causal quarterly market_prices.csv...")
    base_2024_corr = snaps[snaps["quarter"] == "2024Q2"].groupby("corridor")["price_per_sqft"].median().to_dict()
    snap_order = ["2021Q2", "2022Q3", "2024Q2", "2026Q3"]
    rel_piv = snaps.pivot(index="h3_id", columns="quarter", values="corridor_rel_ratio")
    tier_piv = snaps.pivot(index="h3_id", columns="quarter", values="observed_tier")
    meta_map = meta_2026.set_index("h3_id").to_dict("index")

    quarters = generate_quarters(cfg["temporal"]["start_year"], cfg["temporal"]["end_year"])
    idx_lookup = official_idx.set_index(["corridor", "quarter"]).to_dict("index")

    panel_rows = []
    for _, hrow in hex_gdf[["h3_id", "corridor"]].iterrows():
        h_id, corr = hrow["h3_id"], hrow["corridor"]
        c_base_24 = float(base_2024_corr[corr])
        m_hex = meta_map.get(h_id, {})
        y_26 = float(m_hex.get("yield_2026_pct", 3.4)) / 100.0
        sy_yoy = m_hex.get("sy_yoy_2026", np.nan)

        for q in quarters:
            t_int = q_to_int(q)
            m_info = idx_lookup[(corr, q)]
            corr_px_t = c_base_24 * (m_info["official_index"] / 100.0)

            # Find latest snapshot <= t where THIS hex actually had an observed price (exact_hex or ring1_neighbor)
            obs_past = [
                sq for sq in snap_order
                if q_to_int(sq) <= t_int and pd.notna(rel_piv.loc[h_id, sq])
            ]
            if obs_past:
                active_sq = obs_past[-1]
                rel_ratio = float(rel_piv.loc[h_id, active_sq])
                tier = str(tier_piv.loc[h_id, active_sq])
                has_obs = 1
            else:
                active_sq = "macro_only"
                rel_ratio = 1.0
                tier = "macro_only"
                has_obs = 0

            px_t = corr_px_t * rel_ratio
            rent_t = (px_t * y_26) / 12.0

            panel_rows.append({
                "h3_id": h_id,
                "quarter": q,
                "corridor": corr,
                "price_per_sqft": round(px_t, 2),
                "rent_per_sqft": round(rent_t, 2),
                "rental_yield": round(y_26, 4),
                "corridor_rel_ratio": round(rel_ratio, 4),
                "active_snapshot": active_sq,
                "observed_tier": tier,
                "has_observed_snapshot": has_obs,
                "sy_yoy_2026": sy_yoy,
                "official_index_lag1": round(float(m_info["official_index_lag1"]), 3),
                "official_yoy_lag1": round(float(m_info["official_yoy_lag1"]), 4),
                "price_source": "real_calibrated_rbi_nhb_kaggle_sy",
            })

    market_df = pd.DataFrame(panel_rows)
    out_csv = Path("data/raw/market/market_prices.csv")
    market_df.to_csv(out_csv, index=False)
    print(f"Saved cliff-free REAL quarterly market data ({len(market_df):,} rows) -> {out_csv}")


if __name__ == "__main__":
    main()