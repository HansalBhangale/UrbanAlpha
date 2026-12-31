"""Assemble unified 5-region Maharashtra master panel (544 hexes x 32 quarters = 17,408 rows).

Combines existing MMR artifacts (untouched) with PMR, Nagpur, Nashik, and Chhatrapati Sambhajinagar
while maintaining strict 1:1 schema parity, isolated per-region graphs, and zero cross-region leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from src.config.regions import (
    REPO_ROOT,
    compute_universal_hub_commutes,
    get_stamp_duty_rates,
)

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RAW_MARKET_DIR = REPO_ROOT / "data" / "raw" / "market"

EXPANSION_REGIONS = ("pmr", "nagpur", "nashik", "sambhajinagar")
REGION_UTM_CRS: dict[str, str] = {
    "mmr": "EPSG:32643",
    "pmr": "EPSG:32643",
    "nashik": "EPSG:32643",
    "sambhajinagar": "EPSG:32643",
    "nagpur": "EPSG:32644",
}

NBR_COLS = ("ndbi_mean", "viirs_rad_mean", "osm_livability_index", "road_avg_hub_min")


def _compute_neighbor_averages(panel: pd.DataFrame, base_edges: pd.DataFrame) -> pd.DataFrame:
    """Compute k=1 spatial neighbor averages strictly within one region per quarter."""
    src_col = "src_h3" if "src_h3" in base_edges.columns else base_edges.columns[0]
    dst_col = "dst_h3" if "dst_h3" in base_edges.columns else base_edges.columns[1]

    adj: dict[str, list[str]] = {}
    for u, v in zip(base_edges[src_col].astype(str), base_edges[dst_col].astype(str)):
        adj.setdefault(u, []).append(v)

    for c in NBR_COLS:
        panel[f"nbr1_{c}"] = np.nan

    for _, q_grp in panel.groupby("quarter"):
        lookup = q_grp.set_index("h3_id")[[c for c in NBR_COLS if c in q_grp.columns]]
        for idx, hid in zip(q_grp.index, q_grp["h3_id"]):
            nbs = [n for n in adj.get(str(hid), []) if n in lookup.index]
            if not nbs:
                continue
            sub = lookup.loc[nbs]
            for c in NBR_COLS:
                if c in sub.columns:
                    val = sub[c].mean()
                    if pd.notna(val):
                        panel.at[idx, f"nbr1_{c}"] = float(val)

    # Fallback to own value for isolated boundary hexes with 0 in-grid neighbors
    for c in NBR_COLS:
        if c in panel.columns:
            panel[f"nbr1_{c}"] = panel[f"nbr1_{c}"].fillna(panel[c])
    return panel


def _build_expansion_region_panel(
    region_id: str,
    q_to_idx: dict[str, int],
) -> tuple[pd.DataFrame, gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hex_gdf = gpd.read_parquet(PROCESSED_DIR / f"{region_id}_hexes.parquet").copy()
    base_edges = pd.read_parquet(PROCESSED_DIR / f"{region_id}_base_edges.parquet").copy()
    dyn_edges = pd.read_parquet(PROCESSED_DIR / f"{region_id}_dynamic_edges.parquet").copy()
    infra_ev = pd.read_parquet(PROCESSED_DIR / f"{region_id}_infra_events.parquet").copy()

    static_risk = pd.read_parquet(PROCESSED_DIR / f"{region_id}_static_risk.parquet").copy()
    infra_q = pd.read_parquet(PROCESSED_DIR / f"{region_id}_infra_quarterly.parquet").copy()
    viirs_q = pd.read_parquet(PROCESSED_DIR / f"{region_id}_viirs_quarterly.parquet").copy()
    rera_q = pd.read_parquet(PROCESSED_DIR / f"{region_id}_rera_quarterly.parquet").copy()
    sat_emb = pd.read_parquet(PROCESSED_DIR / f"{region_id}_sat_embeddings.parquet").copy()
    s2_idx = pd.read_parquet(PROCESSED_DIR / f"{region_id}_s2_indices.parquet").copy()
    osm = pd.read_parquet(PROCESSED_DIR / f"{region_id}_osm_amenities.parquet").copy()
    road = pd.read_parquet(PROCESSED_DIR / f"{region_id}_road_commute.parquet").copy()
    market = pd.read_csv(RAW_MARKET_DIR / f"{region_id}_market_prices.csv")

    # Add UTM coordinates to hex_gdf for full MMR parity
    utm_crs = REGION_UTM_CRS[region_id]
    pts_utm = gpd.GeoSeries.from_xy(hex_gdf["lon"], hex_gdf["lat"], crs="EPSG:4326").to_crs(utm_crs)
    hex_gdf["utm_x"] = np.round(pts_utm.x.to_numpy(), 2)
    hex_gdf["utm_y"] = np.round(pts_utm.y.to_numpy(), 2)
    hex_gdf["region_id"] = region_id

    # Base spine: hex x quarter
    quarters = sorted(q_to_idx.keys(), key=lambda q: q_to_idx[q])
    spine = hex_gdf[["h3_id", "region_id", "corridor", "lat", "lon", "utm_x", "utm_y", "stamp_duty_male_pct"]].merge(
        pd.DataFrame({"quarter": quarters}),
        how="cross",
    )

    # 1. Static demographics & flood risk
    sr_cols = [c for c in static_risk.columns if c not in ("region_id",)]
    panel = spine.merge(static_risk[sr_cols], on="h3_id", how="left")

    # 2. Quarterly infrastructure (keep universal summary columns; hub-specific tt_* are kept too)
    iq_cols = [c for c in infra_q.columns if c != "region_id"]
    panel = panel.merge(infra_q[iq_cols], on=["h3_id", "quarter"], how="left")

    # 3. Quarterly VIIRS nightlights
    vq = viirs_q[[c for c in viirs_q.columns if c != "region_id"]].copy()
    vq["viirs_available"] = vq["viirs_rad_mean"].notna().astype(int)
    panel = panel.merge(vq, on=["h3_id", "quarter"], how="left")
    panel["viirs_available"] = panel["viirs_available"].fillna(0).astype(int)
    # Forward-fill unpublished 2026Q4 VIIRS from 2026Q3 so latest quarter has finite nightlight signal
    panel = panel.sort_values(["h3_id", "quarter"]).reset_index(drop=True)
    panel["viirs_rad_mean"] = panel.groupby("h3_id")["viirs_rad_mean"].ffill().bfill()
    panel["viirs_rad_yoy_growth"] = panel.groupby("h3_id")["viirs_rad_yoy_growth"].ffill().fillna(0.0)

    # 4. Quarterly MahaRERA supply
    rq_cols = [c for c in rera_q.columns if c != "region_id"]
    panel = panel.merge(rera_q[rq_cols], on=["h3_id", "quarter"], how="left")

    # 5. Sentinel-2 CNN embeddings + raw 2019 S2 NDBI/NDVI fallback for pre-YoY quarters
    se_cols = [c for c in sat_emb.columns if c != "region_id"]
    panel = panel.merge(sat_emb[se_cols], on=["h3_id", "quarter"], how="left")
    panel["has_sat_emb"] = panel["sat_emb_00"].notna()

    # Fill 2019Q1..2019Q4 ndbi_mean, ndvi_mean, valid_pixel_ratio from s2_indices so nbr1_ndbi_mean is populated
    s2_clean = s2_idx.rename(columns={"valid_pixel_frac": "valid_pixel_ratio"})[
        ["h3_id", "quarter", "ndbi_mean", "ndvi_mean", "valid_pixel_ratio"]
    ].rename(
        columns={
            "ndbi_mean": "_s2_ndbi",
            "ndvi_mean": "_s2_ndvi",
            "valid_pixel_ratio": "_s2_vpr",
        }
    )
    panel = panel.merge(s2_clean, on=["h3_id", "quarter"], how="left")
    panel["ndbi_mean"] = panel["ndbi_mean"].fillna(panel["_s2_ndbi"])
    panel["ndvi_mean"] = panel["ndvi_mean"].fillna(panel["_s2_ndvi"])
    panel["valid_pixel_ratio"] = panel["valid_pixel_ratio"].fillna(panel["_s2_vpr"])
    panel = panel.drop(columns=["_s2_ndbi", "_s2_ndvi", "_s2_vpr"])
    panel["sat_pair_clean"] = panel["sat_pair_clean"].fillna(False).astype(bool)

    # 6. Market prices, rents & macro indices
    mkt_cols = [c for c in market.columns if c not in ("corridor", "region_id", "rental_yield")]
    panel = panel.merge(market[mkt_cols], on=["h3_id", "quarter"], how="left")
    panel["txn_count"] = np.where(panel["has_observed_snapshot"] == 1, 10.0, 0.0)
    panel["market_source"] = panel["price_source"]

    # 7. OSM urban amenities
    osm_cols = [c for c in osm.columns if c != "region_id"]
    panel = panel.merge(osm[osm_cols], on="h3_id", how="left")

    # 8. OSRM road commutes + 4 universal hub commute columns
    road = compute_universal_hub_commutes(road, region_id)
    road_cols = [c for c in road.columns if c != "region_id"]
    panel = panel.merge(road[road_cols], on="h3_id", how="left")

    # 9. Temporal indices matching MMR exactly
    panel["year"] = panel["quarter"].str[:4].astype(int)
    panel["q_num"] = panel["quarter"].str[-1].astype(int)
    panel["quarter_idx"] = panel["quarter"].map(q_to_idx).astype(int)

    # 10. Intra-region spatial neighbor aggregates (k=1)
    panel = _compute_neighbor_averages(panel, base_edges)

    # 11. Valuation ratios & lagged returns (strictly within region/corridor)
    panel["gross_rental_yield"] = (panel["rent_per_sqft"] * 12.0) / panel["price_per_sqft"].clip(lower=1.0)
    corr_med = panel.groupby(["quarter", "corridor"])["price_per_sqft"].transform("median")
    reg_med = panel.groupby("quarter")["price_per_sqft"].transform("median")
    panel["price_to_corridor_ratio"] = panel["price_per_sqft"] / corr_med.clip(lower=1.0)
    panel["price_to_region_ratio"] = panel["price_per_sqft"] / reg_med.clip(lower=1.0)
    panel["price_to_mmr_ratio"] = panel["price_to_region_ratio"]  # compatibility alias

    panel = panel.sort_values(["h3_id", "quarter_idx"]).reset_index(drop=True)
    panel["price_ret_1q_lag"] = panel.groupby("h3_id")["price_per_sqft"].pct_change(1).shift(0)
    panel["price_ret_4q_lag"] = panel.groupby("h3_id")["price_per_sqft"].pct_change(4)
    panel["rent_ret_4q_lag"] = panel.groupby("h3_id")["rent_per_sqft"].pct_change(4)
    panel["price_vol_4q_lag"] = (
        panel.groupby("h3_id")["price_ret_1q_lag"]
        .transform(lambda s: s.rolling(4, min_periods=2).std())
        .fillna(0.0)
    )
    panel["price_ret_1q_lag"] = panel["price_ret_1q_lag"].fillna(0.0)
    panel["price_ret_4q_lag"] = panel["price_ret_4q_lag"].fillna(0.0)
    panel["rent_ret_4q_lag"] = panel["rent_ret_4q_lag"].fillna(0.0)

    # 12. Empty historical multi-year target columns (expansion regions train cross-sectionally on 2026Q3 snapshots)
    for label in ("4q", "8q", "12q"):
        panel[f"target_price_ret_{label}"] = np.nan
        panel[f"target_rent_ret_{label}"] = np.nan
        panel[f"target_net_total_ret_{label}"] = np.nan
        panel[f"target_excess_ret_{label}"] = np.nan
        panel[f"target_downside_{label}"] = np.nan
        panel[f"target_realized_q_idx_{label}"] = np.nan
        panel[f"target_snap_tier_{label}"] = pd.Series(pd.NA, index=panel.index, dtype="object")

    return panel, hex_gdf, base_edges, dyn_edges, infra_ev


def _normalize_edges(df: pd.DataFrame, region_id: str, dynamic: bool) -> pd.DataFrame:
    out = df.copy()
    if "src_h3" not in out.columns:
        c0, c1 = out.columns[0], out.columns[1]
        out = out.rename(columns={c0: "src_h3", c1: "dst_h3"})
    out["region_id"] = region_id
    if dynamic:
        keep = [c for c in ("quarter", "src_h3", "dst_h3", "edge_type", "weight", "region_id") if c in out.columns]
    else:
        keep = [c for c in ("src_h3", "dst_h3", "region_id", "edge_type", "distance_km") if c in out.columns]
    return out[keep]


def build_maharashtra_master() -> None:
    mmr_panel = pd.read_parquet(PROCESSED_DIR / "mmr_panel.parquet").copy()
    mmr_hexes = gpd.read_parquet(PROCESSED_DIR / "mmr_hexes.parquet").copy()
    mmr_base = pd.read_parquet(PROCESSED_DIR / "mmr_base_edges.parquet").copy()
    mmr_dyn = pd.read_parquet(PROCESSED_DIR / "mmr_dynamic_edges.parquet").copy()
    mmr_infra = pd.read_parquet(PROCESSED_DIR / "infra_events.parquet").copy()

    # Ensure MMR has region_id, stamp_duty_male_pct, and price_to_region_ratio
    mmr_panel["region_id"] = "mmr"
    if "price_to_region_ratio" not in mmr_panel.columns:
        mmr_panel["price_to_region_ratio"] = mmr_panel["price_to_mmr_ratio"]
    mmr_hexes["region_id"] = "mmr"
    if "stamp_duty_male_pct" not in mmr_hexes.columns:
        mmr_hexes["stamp_duty_male_pct"] = mmr_hexes["corridor"].map(
            lambda c: get_stamp_duty_rates("mmr", str(c), "male").male_base_pct
        )
    if "locality_label" not in mmr_hexes.columns:
        mmr_hexes["locality_label"] = mmr_hexes["corridor"].astype(str).str.replace("_", " ").str.title()
    mmr_infra["region_id"] = "mmr"

    q_to_idx = (
        mmr_panel[["quarter", "quarter_idx"]]
        .drop_duplicates()
        .set_index("quarter")["quarter_idx"]
        .to_dict()
    )

    panels: list[pd.DataFrame] = [mmr_panel]
    hex_gdfs: list[gpd.GeoDataFrame] = [mmr_hexes]
    base_edges_all: list[pd.DataFrame] = [_normalize_edges(mmr_base, "mmr", dynamic=False)]
    dyn_edges_all: list[pd.DataFrame] = [_normalize_edges(mmr_dyn, "mmr", dynamic=True)]
    infra_all: list[pd.DataFrame] = [mmr_infra]

    for rid in EXPANSION_REGIONS:
        p, h, be, de, ie = _build_expansion_region_panel(rid, q_to_idx)
        panels.append(p)
        hex_gdfs.append(h)
        base_edges_all.append(_normalize_edges(be, rid, dynamic=False))
        dyn_edges_all.append(_normalize_edges(de, rid, dynamic=True))
        infra_all.append(ie)
        print(
            f"[{rid:13s}] panel={p.shape} | 2026Q3 obs={int(p.loc[p['quarter']=='2026Q3', 'has_observed_snapshot'].sum())}/{len(h)} | "
            f"sat_emb={int(p['has_sat_emb'].sum())}",
            flush=True,
        )

    master_panel = pd.concat(panels, ignore_index=True, sort=False)
    master_hexes = gpd.GeoDataFrame(pd.concat(hex_gdfs, ignore_index=True, sort=False), geometry="geometry", crs="EPSG:4326")
    master_base = pd.concat(base_edges_all, ignore_index=True, sort=False)
    master_dyn = pd.concat(dyn_edges_all, ignore_index=True, sort=False)
    master_infra = pd.concat(infra_all, ignore_index=True, sort=False)

    # Sanity checks: zero duplicate (h3_id, quarter), zero cross-region edges
    assert not master_panel.duplicated(subset=["h3_id", "quarter"]).any(), "Duplicate (h3_id, quarter) found!"
    assert len(master_hexes) == master_hexes["h3_id"].nunique(), "Duplicate h3_id in master_hexes!"
    hex_to_reg = master_hexes.set_index("h3_id")["region_id"].to_dict()
    cross_edges = (
        master_dyn["src_h3"].map(hex_to_reg) != master_dyn["dst_h3"].map(hex_to_reg)
    ).sum()
    assert int(cross_edges) == 0, f"Found {cross_edges} cross-region edges!"

    # Save unified Maharashtra artifacts
    p_out = PROCESSED_DIR / "maharashtra_panel.parquet"
    h_out = PROCESSED_DIR / "maharashtra_hexes.parquet"
    b_out = PROCESSED_DIR / "maharashtra_base_edges.parquet"
    d_out = PROCESSED_DIR / "maharashtra_dynamic_edges.parquet"
    i_out = PROCESSED_DIR / "maharashtra_infra_events.parquet"

    master_panel.to_parquet(p_out, index=False)
    master_hexes.to_parquet(h_out, index=False)
    master_base.to_parquet(b_out, index=False)
    master_dyn.to_parquet(d_out, index=False)
    master_infra.to_parquet(i_out, index=False)

    print("\n=== UNIFIED MAHARASHTRA MASTER PANEL READY ===", flush=True)
    print(f"  {p_out.name:36s}: {master_panel.shape} ({master_panel['h3_id'].nunique()} hexes x {master_panel['quarter'].nunique()}Q)")
    print(f"  {h_out.name:36s}: {master_hexes.shape}")
    print(f"  {b_out.name:36s}: {master_base.shape}")
    print(f"  {d_out.name:36s}: {master_dyn.shape} (0 cross-region edges)")
    print(f"  {i_out.name:36s}: {master_infra.shape} ({master_infra['project_id'].nunique()} projects)")

    # Print universal-feature completeness check at 2026Q3
    q26 = master_panel[master_panel["quarter"] == "2026Q3"]
    univ_check = [
        "price_per_sqft", "rent_per_sqft", "pop_density_per_km2", "flood_risk_index",
        "infra_operational_score", "infra_pipeline_score", "viirs_rad_mean", "ndbi_mean",
        "sat_emb_00", "osm_livability_index", "road_avg_hub_min",
        "road_tt_primary_cbd_min", "road_tt_nearest_it_hub_min", "road_tt_airport_min",
        "road_avg_top3_hubs_min", "stamp_duty_male_pct", "liquidity_risk_score",
    ]
    nulls = {c: int(q26[c].isna().sum()) for c in univ_check if c in q26.columns and q26[c].isna().any()}
    print(f"\n2026Q3 universal-feature nulls: {nulls or 'NONE (100% populated across all 544 hexes)'}")
    print("\n2026Q3 summary by region:")
    print(
        q26.groupby("region_id")
        .agg(
            hexes=("h3_id", "count"),
            obs=("has_observed_snapshot", "sum"),
            med_price=("price_per_sqft", "median"),
            med_rent=("rent_per_sqft", "median"),
            med_cbd_min=("road_tt_primary_cbd_min", "median"),
            med_livability=("osm_livability_index", "median"),
        )
        .round(2)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    build_maharashtra_master()