import argparse
from pathlib import Path

import yaml
import h3
import numpy as np
import pandas as pd
import geopandas as gpd


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def quarter_to_int(q_series: pd.Series) -> pd.Series:
    return q_series.str[:4].astype(int) * 4 + (q_series.str[-1].astype(int) - 1)


def q_str_to_int(q_str: str) -> int:
    return int(q_str[:4]) * 4 + (int(q_str[-1]) - 1)


def load_real_market_prices(csv_path: Path, hex_gdf: gpd.GeoDataFrame, cfg: dict) -> pd.DataFrame:
    """Ingest real causal quarterly MMR price & rent data while preserving all metadata columns."""
    res = cfg["spatial"]["h3_resolution"]
    valid_hexes = set(hex_gdf["h3_id"])
    df = pd.read_csv(csv_path)

    if "h3_id" not in df.columns:
        if {"lat", "lon"}.issubset(df.columns):
            df["h3_id"] = [h3.latlng_to_cell(float(la), float(lo), res) for la, lo in zip(df["lat"], df["lon"])]
        else:
            raise ValueError("market_prices.csv must include either 'h3_id' or ('lat', 'lon').")

    required = {"h3_id", "quarter", "price_per_sqft"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"market_prices.csv missing required columns: {sorted(missing)}")

    df = df[df["h3_id"].isin(valid_hexes)].copy()
    if "rent_per_sqft" not in df.columns:
        df["rent_per_sqft"] = (df["price_per_sqft"] * 0.034) / 12.0

    # Drop corridor to avoid duplicate corridor_x/corridor_y when merging onto hex_gdf
    df = df.drop(columns=["corridor"], errors="ignore")

    agg_spec = {
        "price_per_sqft": ("price_per_sqft", "median"),
        "rent_per_sqft": ("rent_per_sqft", "median"),
        "txn_count": ("price_per_sqft", "count"),
    }
    optional_first = [
        "corridor_rel_ratio", "active_snapshot", "observed_tier",
        "has_observed_snapshot", "sy_yoy_2026",
        "official_index_lag1", "official_yoy_lag1", "price_source",
    ]
    for col in optional_first:
        if col in df.columns:
            agg_spec[col] = (col, "first")

    agg = df.groupby(["h3_id", "quarter"], as_index=False).agg(**agg_spec)
    agg["market_source"] = agg.get("price_source", "real_market_csv")
    return agg


def attach_real_snapshot_targets(panel: pd.DataFrame, snaps_path: Path) -> pd.DataFrame:
    """
    Attach strictly observed, leak-free snapshot-to-snapshot return targets.
    - 8q (24m-equivalent standardized horizon):
        2021Q2 -> 2022Q3 (5Q), 2022Q3 -> 2024Q2 (7Q), 2024Q2 -> 2026Q3 (9Q)
      Only populated on exact origin quarters for hexes observed at BOTH origin & target snapshots.
    - 12q (36m exact): 2021Q2 -> 2024Q2 (12Q)
    - 4q (12m zero-portal-drift audit): 2025Q3 -> 2026Q3 via Square Yards single-portal sy_yoy_2026
    """
    snaps = pd.read_parquet(snaps_path)
    px_piv = snaps.pivot(index="h3_id", columns="quarter", values="price_per_sqft")
    tier_piv = snaps.pivot(index="h3_id", columns="quarter", values="observed_tier")

    for label in ("4q", "8q", "12q"):
        panel[f"target_price_ret_{label}"] = np.nan
        panel[f"target_rent_ret_{label}"] = np.nan
        panel[f"target_net_total_ret_{label}"] = np.nan
        panel[f"target_excess_ret_{label}"] = np.nan
        panel[f"target_downside_{label}"] = np.nan
        panel[f"target_realized_q_idx_{label}"] = np.nan
        panel[f"target_snap_tier_{label}"] = pd.Series(pd.NA, index=panel.index, dtype="object")

    # 1. Standardized 24-month equivalent targets (8q) from true observed snapshot transitions
    transitions_8q = [
        ("2021Q2", "2022Q3", 5.0),
        ("2022Q3", "2024Q2", 7.0),
        ("2024Q2", "2026Q3", 9.0),
    ]
    for q0, q1, dq in transitions_8q:
        if q0 not in px_piv.columns or q1 not in px_piv.columns:
            continue
        mask_q = panel["quarter"] == q0
        h_ids = panel.loc[mask_q, "h3_id"]

        p0 = h_ids.map(px_piv[q0])
        p1 = h_ids.map(px_piv[q1])
        t0 = h_ids.map(tier_piv[q0])
        t1 = h_ids.map(tier_piv[q1])

        valid_obs = (
            p0.notna() & p1.notna() & (p0 > 0) & (p1 > 0)
            & (t0 != "unobserved") & (t1 != "unobserved")
        )
        valid_idx = panel.index[mask_q][valid_obs.to_numpy()]

        ratio = (p1[valid_obs] / p0[valid_obs]).to_numpy(dtype=float)
        # Standardize 5Q/7Q/9Q holding period to exact 24-month (8Q) equivalent growth
        ret_24m = np.clip(ratio ** (8.0 / dq) - 1.0, -0.40, 0.80)
        yld = panel.loc[valid_idx, "gross_rental_yield"].fillna(0.034).to_numpy(dtype=float)
        net_ret = ret_24m + yld * 0.85 * 2.0 - 0.07

        tier_label = np.where(
            (t0[valid_obs].to_numpy() == "exact_hex") & (t1[valid_obs].to_numpy() == "exact_hex"),
            "exact_both",
            "exact_or_ring1",
        )

        panel.loc[valid_idx, "target_price_ret_8q"] = ret_24m
        panel.loc[valid_idx, "target_rent_ret_8q"] = ret_24m
        panel.loc[valid_idx, "target_net_total_ret_8q"] = net_ret
        panel.loc[valid_idx, "target_excess_ret_8q"] = net_ret - float(np.nanmedian(net_ret))
        panel.loc[valid_idx, "target_downside_8q"] = (net_ret < 0.0).astype(float)
        panel.loc[valid_idx, "target_realized_q_idx_8q"] = float(q_str_to_int(q1))
        panel.loc[valid_idx, "target_snap_tier_8q"] = tier_label

    # 2. Exact 36-month transition (12q): 2021Q2 -> 2024Q2
    if "2021Q2" in px_piv.columns and "2024Q2" in px_piv.columns:
        mask_q = panel["quarter"] == "2021Q2"
        h_ids = panel.loc[mask_q, "h3_id"]
        p0, p1 = h_ids.map(px_piv["2021Q2"]), h_ids.map(px_piv["2024Q2"])
        t0, t1 = h_ids.map(tier_piv["2021Q2"]), h_ids.map(tier_piv["2024Q2"])
        valid_obs = p0.notna() & p1.notna() & (p0 > 0) & (p1 > 0) & (t0 != "unobserved") & (t1 != "unobserved")
        valid_idx = panel.index[mask_q][valid_obs.to_numpy()]

        ret_36m = np.clip((p1[valid_obs] / p0[valid_obs]).to_numpy(dtype=float) - 1.0, -0.45, 1.20)
        yld = panel.loc[valid_idx, "gross_rental_yield"].fillna(0.034).to_numpy(dtype=float)
        net_ret = ret_36m + yld * 0.85 * 3.0 - 0.07

        panel.loc[valid_idx, "target_price_ret_12q"] = ret_36m
        panel.loc[valid_idx, "target_rent_ret_12q"] = ret_36m
        panel.loc[valid_idx, "target_net_total_ret_12q"] = net_ret
        panel.loc[valid_idx, "target_excess_ret_12q"] = net_ret - float(np.nanmedian(net_ret))
        panel.loc[valid_idx, "target_downside_12q"] = (net_ret < 0.0).astype(float)
        panel.loc[valid_idx, "target_realized_q_idx_12q"] = float(q_str_to_int("2024Q2"))
        panel.loc[valid_idx, "target_snap_tier_12q"] = np.where(
            (t0[valid_obs].to_numpy() == "exact_hex") & (t1[valid_obs].to_numpy() == "exact_hex"),
            "exact_both",
            "exact_or_ring1",
        )

    # 3. Single-portal 12-month audit target (4q): 2025Q3 -> 2026Q3 using Square Yards sy_yoy_2026
    if "sy_yoy_2026" in panel.columns:
        mask_4q = (panel["quarter"] == "2025Q3") & panel["sy_yoy_2026"].notna()
        valid_idx = panel.index[mask_4q]
        if len(valid_idx) > 0:
            ret_12m = np.clip(panel.loc[valid_idx, "sy_yoy_2026"].to_numpy(dtype=float), -0.30, 0.50)
            yld = panel.loc[valid_idx, "gross_rental_yield"].fillna(0.034).to_numpy(dtype=float)
            net_ret = ret_12m + yld * 0.85 * 1.0 - 0.07

            panel.loc[valid_idx, "target_price_ret_4q"] = ret_12m
            panel.loc[valid_idx, "target_rent_ret_4q"] = ret_12m
            panel.loc[valid_idx, "target_net_total_ret_4q"] = net_ret
            panel.loc[valid_idx, "target_excess_ret_4q"] = net_ret - float(np.nanmedian(net_ret))
            panel.loc[valid_idx, "target_downside_4q"] = (net_ret < 0.0).astype(float)
            panel.loc[valid_idx, "target_realized_q_idx_4q"] = float(q_str_to_int("2026Q3"))
            panel.loc[valid_idx, "target_snap_tier_4q"] = "single_portal_sy"

    return panel


def assemble_master_panel(cfg: dict) -> pd.DataFrame:
    hex_gdf = gpd.read_parquet(cfg["paths"]["hexes_parquet"])
    infra_df = pd.read_parquet(cfg["paths"]["hex_infra_quarterly_parquet"])
    static_df = pd.read_parquet(cfg["paths"]["hex_static_risk_parquet"])
    viirs_df = pd.read_parquet(cfg["paths"]["hex_viirs_quarterly_parquet"])
    rera_df = pd.read_parquet(cfg["paths"]["hex_rera_quarterly_parquet"])
    sat_df = pd.read_parquet(cfg["paths"]["sat_embeddings_parquet"])

    raw_market_csv = Path(cfg["paths"]["raw_market_dir"]) / "market_prices.csv"
    snaps_path = Path("data/processed/market_snapshots.parquet")
    if not raw_market_csv.exists() or not snaps_path.exists():
        raise FileNotFoundError(f"Missing {raw_market_csv} or {snaps_path}. Run build_real_market.py first.")

    print(f"Loading REAL market dataset: {raw_market_csv}")
    market_df = load_real_market_prices(raw_market_csv, hex_gdf, cfg)

    panel = (
        infra_df[["h3_id", "quarter"]]
        .merge(hex_gdf[["h3_id", "corridor", "lat", "lon", "utm_x", "utm_y"]], on="h3_id", how="left")
        .merge(static_df, on="h3_id", how="left")
        .merge(infra_df, on=["h3_id", "quarter"], how="left")
        .merge(viirs_df, on=["h3_id", "quarter"], how="left")
        .merge(rera_df, on=["h3_id", "quarter"], how="left")
        .merge(sat_df, on=["h3_id", "quarter"], how="left")
        .merge(market_df, on=["h3_id", "quarter"], how="left")
    )

    # --- NEW BLOCK 1: Merge OSM amenities & OSRM real road travel times ---
    osm_path = Path("data/processed/hex_osm_amenities.parquet")
    if osm_path.exists():
        panel = panel.merge(pd.read_parquet(osm_path), on="h3_id", how="left")
        print(f"Merged OSM amenities: {osm_path}")

    road_path = Path("data/processed/hex_road_commute.parquet")
    if road_path.exists():
        panel = panel.merge(pd.read_parquet(road_path), on="h3_id", how="left")
        print(f"Merged OSRM real road travel times: {road_path}")
    # --- END NEW BLOCK 1 ---

    panel["year"] = panel["quarter"].str[:4].astype(int)
    panel["q_num"] = panel["quarter"].str[-1].astype(int)
    panel["quarter_idx"] = quarter_to_int(panel["quarter"])
    panel = panel.sort_values(["h3_id", "quarter_idx"]).reset_index(drop=True)
    panel["has_sat_emb"] = panel["sat_emb_00"].notna()

    # --- NEW BLOCK 2: k=1 H3 spatial ring context (strictly same-quarter t) ---
    hex_ids = sorted(panel["h3_id"].unique().tolist())
    hex_set = set(hex_ids)
    h2i = {h: i for i, h in enumerate(hex_ids)}
    W1 = np.zeros((len(hex_ids), len(hex_ids)), dtype=np.float64)
    for i, h in enumerate(hex_ids):
        nbs = [h2i[nb] for nb in (set(h3.grid_disk(h, 1)) - {h}) if nb in hex_set]
        if nbs:
            W1[i, nbs] = 1.0 / len(nbs)
        else:
            W1[i, i] = 1.0

    nbr_src_cols = [
        c for c in ["ndbi_mean", "viirs_rad_mean", "osm_livability_index", "road_avg_hub_min"]
        if c in panel.columns
    ]
    for c in nbr_src_cols:
        panel[f"nbr1_{c}"] = np.nan
    for _, idx in panel.groupby("quarter").groups.items():
        sub = panel.loc[idx].set_index("h3_id").reindex(hex_ids)
        mat = sub[nbr_src_cols].fillna(sub[nbr_src_cols].median()).to_numpy(dtype=np.float64)
        n1 = W1 @ mat
        row_pos = panel.loc[idx, "h3_id"].map(h2i).to_numpy()
        for k, c in enumerate(nbr_src_cols):
            panel.loc[idx, f"nbr1_{c}"] = n1[row_pos, k]
    # --- END NEW BLOCK 2 ---

    # Leak-free backward valuation & momentum features (with cliff-jump guard)
    panel["gross_rental_yield"] = (panel["rent_per_sqft"] * 12.0) / panel["price_per_sqft"]
    corridor_med_price = panel.groupby(["corridor", "quarter"])["price_per_sqft"].transform("median")
    mmr_med_price = panel.groupby("quarter")["price_per_sqft"].transform("median")
    panel["price_to_corridor_ratio"] = panel["price_per_sqft"] / corridor_med_price
    panel["price_to_mmr_ratio"] = panel["price_per_sqft"] / mmr_med_price

    grp = panel.groupby("h3_id", sort=False)
    raw_1q = grp["price_per_sqft"].pct_change(1)
    raw_4q = grp["price_per_sqft"].pct_change(4)
    raw_rent_4q = grp["rent_per_sqft"].pct_change(4)

    if "active_snapshot" in panel.columns and "official_yoy_lag1" in panel.columns:
        prev_snap_1 = grp["active_snapshot"].shift(1)
        prev_snap_4 = grp["active_snapshot"].shift(4)
        cliff_1q = (prev_snap_1 == "macro_only") & (panel["active_snapshot"] != "macro_only")
        cliff_4q = (prev_snap_4 == "macro_only") & (panel["active_snapshot"] != "macro_only")

        panel["price_ret_1q_lag"] = np.where(cliff_1q, panel["official_yoy_lag1"] / 4.0, raw_1q)
        panel["price_ret_4q_lag"] = np.where(cliff_4q, panel["official_yoy_lag1"], raw_4q)
        panel["rent_ret_4q_lag"] = np.where(cliff_4q, panel["official_yoy_lag1"], raw_rent_4q)
    else:
        panel["price_ret_1q_lag"] = raw_1q
        panel["price_ret_4q_lag"] = raw_4q
        panel["rent_ret_4q_lag"] = raw_rent_4q

    panel["price_ret_1q_lag"] = panel["price_ret_1q_lag"].clip(-0.25, 0.25)
    panel["price_ret_4q_lag"] = panel["price_ret_4q_lag"].clip(-0.40, 0.60)
    panel["rent_ret_4q_lag"] = panel["rent_ret_4q_lag"].clip(-0.40, 0.60)
    panel["price_vol_4q_lag"] = grp["price_ret_1q_lag"].transform(lambda s: s.rolling(4, min_periods=2).std())

    # Attach strictly observed, leak-free snapshot-to-snapshot targets
    panel = attach_real_snapshot_targets(panel, snaps_path)

    out_path = Path(cfg["paths"]["master_panel_parquet"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out_path, index=False)

    print(f"\nSaved REAL master panel: {panel.shape[0]} rows x {panel.shape[1]} cols -> {out_path}")
    print(f"Market source: {panel['market_source'].dropna().unique().tolist()} | RERA source: {panel['rera_source'].dropna().unique().tolist()}")
    print("\nObserved snapshot target counts (with Sat CNN embeddings):")
    for label in ("8q", "12q", "4q"):
        sub = panel[panel["has_sat_emb"] & panel[f"target_net_total_ret_{label}"].notna()]
        by_q = sub.groupby(["quarter", f"target_snap_tier_{label}"]).size().unstack(fill_value=0)
        print(f"  Horizon {label} (total={len(sub)}):")
        if not by_q.empty:
            print("    " + by_q.to_string().replace("\n", "\n    "))
    return panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assemble unified 100% REAL MMR spatiotemporal panel.")
    args = parser.parse_args()
    assemble_master_panel(load_config())