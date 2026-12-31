"""Spatial join of data/raw/market/maharera_all_mh.json onto Maharashtra expansion H3 hex grids."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import h3
import pandas as pd

from src.config.regions import REPO_ROOT, get_region

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RAW_MARKET_DIR = REPO_ROOT / "data" / "raw" / "market"
ALL_MH_JSON = RAW_MARKET_DIR / "maharera_all_mh.json"
EXPANSION_REGIONS = ("pmr", "nagpur", "nashik", "sambhajinagar")
H3_RES = 7


def _load_all_mh() -> pd.DataFrame:
    if not ALL_MH_JSON.exists():
        raise FileNotFoundError(f"Missing {ALL_MH_JSON}")
    data = json.loads(ALL_MH_JSON.read_text(encoding="utf-8"))
    df = pd.DataFrame(data)
    df["lat"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["lon"] = pd.to_numeric(df["Longitude"], errors="coerce")
    df = df.dropna(subset=["lat", "lon"]).copy()
    print(f"Loaded maharera_all_mh.json: {len(df):,} geocoded Maharashtra projects", flush=True)
    print(f"Columns: {list(df.columns)}", flush=True)
    return df


def map_gis_to_region(all_df: pd.DataFrame, region_id: str) -> None:
    reg = get_region(region_id)
    hex_path = PROCESSED_DIR / f"{region_id}_hexes.parquet"
    if not hex_path.exists():
        raise FileNotFoundError(f"Missing {hex_path}. Run region_grid first.")

    hex_gdf = gpd.read_parquet(hex_path)
    valid_hex_map = hex_gdf.set_index("h3_id")["corridor"].to_dict()

    min_lon, min_lat, max_lon, max_lat = reg.bbox
    pad = 0.08
    sub = all_df[
        all_df["lat"].between(min_lat - pad, max_lat + pad)
        & all_df["lon"].between(min_lon - pad, max_lon + pad)
    ].copy()

    sub["h3_id"] = [
        str(h3.latlng_to_cell(float(la), float(lo), H3_RES))
        for la, lo in zip(sub["lat"], sub["lon"])
    ]
    sub = sub[sub["h3_id"].isin(valid_hex_map)].copy()
    sub["region_id"] = region_id
    sub["corridor"] = sub["h3_id"].map(valid_hex_map)

    sub["project_id"] = sub["CertificateNo"].astype(str).str.strip().str.upper()
    sub["id_prefix"] = sub["project_id"].str[:4]
    sub["locality_clean"] = sub["locality"].fillna("").astype(str).str.strip()
    sub["village_clean"] = sub["project_Village"].fillna("").astype(str).str.strip()
    sub["district_clean"] = sub["project_District"].fillna("").astype(str).str.strip()
    sub["pincode_clean"] = sub["pincode"].fillna("").astype(str).str.strip()

    sub = sub.drop_duplicates(subset=["project_id"], keep="first").reset_index(drop=True)

    out_gis = RAW_MARKET_DIR / f"maharera_{region_id}_gis.parquet"
    sub.to_parquet(out_gis, index=False)

    hex_localities = (
        sub[sub["locality_clean"].str.len() > 2]
        .groupby(["h3_id", "corridor", "locality_clean"], as_index=False)["project_id"]
        .count()
        .rename(columns={"project_id": "proj_count"})
        .sort_values(["h3_id", "proj_count"], ascending=[True, False])
    )
    hex_localities["region_id"] = region_id
    loc_out = PROCESSED_DIR / f"{region_id}_locality_lookup.parquet"
    hex_localities.to_parquet(loc_out, index=False)

    print(
        f"\n=== [{region_id}] MahaRERA Spatial Join: {len(sub):,} projects | "
        f"Active hexes: {sub['h3_id'].nunique()} / {len(hex_gdf)} ===",
        flush=True,
    )
    if len(sub) > 0:
        print(
            sub.groupby("corridor")
            .agg(projects=("project_id", "count"), active_hexes=("h3_id", "nunique"))
            .to_string(),
            flush=True,
        )
    print(f"Saved -> {out_gis.name} & {loc_out.name} ({len(hex_localities):,} locality pairs)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Map MahaRERA all-MH GIS JSON onto expansion region hexes.")
    parser.add_argument("--region", default="all", choices=[*EXPANSION_REGIONS, "all"])
    args = parser.parse_args()

    all_df = _load_all_mh()
    targets = EXPANSION_REGIONS if args.region == "all" else (args.region,)
    for rid in targets:
        map_gis_to_region(all_df, rid)


if __name__ == "__main__":
    main()