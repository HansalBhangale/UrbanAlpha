"""Multi-region static demographics & flood-risk exporter reusing MMR's exact GEE logic."""

from __future__ import annotations

import argparse
import socket

import geopandas as gpd

from src.config.regions import REPO_ROOT
from src.ingestion.demographics_risk import (
    fetch_static_demographics_and_risk,
    gdf_to_ee_fc,
    init_gee,
    load_config,
)

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
EXPANSION_REGIONS = ("pmr", "nagpur", "nashik", "sambhajinagar")


def export_region_static_risk(region_id: str) -> None:
    hex_path = PROCESSED_DIR / f"{region_id}_hexes.parquet"
    if not hex_path.exists():
        raise FileNotFoundError(f"Missing {hex_path}. Run region_grid first.")

    hex_gdf = gpd.read_parquet(hex_path)
    hex_fc = gdf_to_ee_fc(hex_gdf)
    print(f"[{region_id}] Fetching WorldPop 100m + SRTM/JRC static risk for {len(hex_gdf)} hexes...", flush=True)
    df = fetch_static_demographics_and_risk(hex_gdf, hex_fc)
    df["region_id"] = region_id

    out_path = PROCESSED_DIR / f"{region_id}_static_risk.parquet"
    df.to_parquet(out_path, index=False)
    print(
        f"[{region_id}] Saved {out_path.name} ({df.shape}) | "
        f"pop_total={df['pop_total'].sum():,.0f} | flood_risk={df['flood_risk_index'].min():.3f}..{df['flood_risk_index'].max():.3f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export WorldPop + SRTM/JRC static risk for Maharashtra regions.")
    parser.add_argument(
        "--region",
        default="all",
        choices=[*EXPANSION_REGIONS, "all"],
    )
    args = parser.parse_args()

    socket.setdefaulttimeout(90.0)
    cfg = load_config()
    init_gee(cfg["project"]["gee_project_id"])

    targets = EXPANSION_REGIONS if args.region == "all" else (args.region,)
    for rid in targets:
        export_region_static_risk(rid)


if __name__ == "__main__":
    main()