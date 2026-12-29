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


def generate_quarters(start_year: int, end_year: int) -> list[str]:
    return [f"{y}Q{q}" for y in range(start_year, end_year + 1) for q in range(1, 5)]


def q_to_int(q_str: str) -> int:
    return int(q_str[:4]) * 4 + (int(q_str[-1]) - 1)


def parse_real_maharera(csv_path: Path, hex_gdf: gpd.GeoDataFrame, cfg: dict) -> pd.DataFrame:
    res = cfg["spatial"]["h3_resolution"]
    valid_hexes = set(hex_gdf["h3_id"])

    raw = pd.read_csv(csv_path)
    if "h3_id" not in raw.columns:
        raw = raw.dropna(subset=["lat", "lon"]).copy()
        raw["h3_id"] = [h3.latlng_to_cell(float(la), float(lo), res) for la, lo in zip(raw["lat"], raw["lon"])]

    raw = raw[raw["h3_id"].isin(valid_hexes)].copy()
    raw["reg_dt"] = pd.to_datetime(raw["registration_date"], errors="coerce")
    raw["lm_dt"] = pd.to_datetime(raw.get("last_modified"), errors="coerce")
    raw["reg_dt"] = raw["reg_dt"].fillna(raw["lm_dt"])
    raw = raw.dropna(subset=["reg_dt"]).copy()

    raw["reg_q"] = raw["reg_dt"].dt.to_period("Q").astype(str)
    raw["reg_q_int"] = (raw["reg_dt"].dt.year * 4 + (raw["reg_dt"].dt.quarter - 1)).astype(int)
    raw["lm_q_int"] = raw["lm_dt"].dt.year * 4 + (raw["lm_dt"].dt.quarter - 1)
    raw["has_extension"] = pd.to_numeric(raw.get("has_extension", 0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
    raw["promoter_norm"] = raw.get("promoter_name", "").fillna("").astype(str).str.strip().str.upper()

    # Leak-free extension observation quarter: only count a project's extension once it is observable
    # (at its last_modified quarter, or 12 quarters after registration if last_modified is missing)
    raw["ext_obs_q_int"] = np.where(
        raw["has_extension"] > 0.5,
        raw["lm_q_int"].fillna(raw["reg_q_int"] + 12),
        np.inf,
    )

    quarters = generate_quarters(cfg["temporal"]["start_year"], cfg["temporal"]["end_year"])
    hex_ids = sorted(valid_hexes)
    rows = []

    for q_str in quarters:
        t_int = q_to_int(q_str)

        # Strictly leak-free: only projects registered on or before t_int
        known = raw[raw["reg_q_int"] <= t_int].copy()
        known["ext_known_at_t"] = (known["ext_obs_q_int"] <= t_int).astype(float)

        # Typical MMR construction window: active if launched in last 16Q (4 yrs) or extended within 24Q (6 yrs)
        active = known[
            ((t_int - known["reg_q_int"]) <= 16)
            | ((known["ext_known_at_t"] > 0.5) & ((t_int - known["reg_q_int"]) <= 24))
        ]
        new_q = known[known["reg_q_int"] == t_int]
        roll_4q = known[(known["reg_q_int"] > t_int - 4) & (known["reg_q_int"] <= t_int)]
        prev_4q = known[(known["reg_q_int"] > t_int - 8) & (known["reg_q_int"] <= t_int - 4)]

        q_df = pd.DataFrame({"h3_id": hex_ids, "quarter": q_str})

        cum_agg = known.groupby("h3_id").agg(
            cum_projects=("project_id", "count"),
            extension_rate=("ext_known_at_t", "mean"),
        )
        act_agg = active.groupby("h3_id").agg(
            active_projects=("project_id", "count"),
            active_extended_projects=("ext_known_at_t", "sum"),
        )
        new_agg = new_q.groupby("h3_id").agg(new_projects_launched=("project_id", "count"))
        r4_agg = roll_4q.groupby("h3_id").agg(launches_4q_rolling=("project_id", "count"))
        p4_agg = prev_4q.groupby("h3_id").agg(prev_4q_launches=("project_id", "count"))

        # Promoter HHI (concentration in [0, 1]) among active projects
        if not active.empty:
            p_counts = active[active["promoter_norm"] != ""].groupby(["h3_id", "promoter_norm"]).size()
            hhi = (
                p_counts.groupby(level=0)
                .apply(lambda s: float(((s / s.sum()) ** 2).sum()))
                .rename("promoter_hhi")
            )
        else:
            hhi = pd.Series(dtype=float, name="promoter_hhi")

        for agg in (cum_agg, act_agg, new_agg, r4_agg, p4_agg, hhi):
            q_df = q_df.merge(agg, on="h3_id", how="left")

        q_df = q_df.fillna(0.0)

        # Launch acceleration & supply overhang relative to MMR cross-section at time t
        q_df["launch_velocity_yoy"] = (
            (q_df["launches_4q_rolling"] - q_df["prev_4q_launches"]) / (q_df["prev_4q_launches"] + 2.0)
        ).clip(-1.0, 3.0)

        p90_active = max(float(q_df["active_projects"].quantile(0.90)), 1.0)
        q_df["supply_pressure_index"] = np.clip(q_df["active_projects"] / p90_active, 0.0, 1.5)

        # Compatibility aliases so downstream models & dashboard keep exact schema
        q_df["new_units_launched"] = q_df["new_projects_launched"] * 65.0
        q_df["active_supply_units"] = q_df["active_projects"] * 65.0
        q_df["avg_delay_months"] = q_df["extension_rate"] * 18.0
        q_df["lapsed_ratio"] = q_df["extension_rate"]
        q_df["unsold_inventory_ratio"] = np.clip(
            0.25 + 0.35 * np.clip(q_df["supply_pressure_index"], 0.0, 1.0) + 0.25 * q_df["extension_rate"],
            0.0,
            0.95,
        )
        q_df["absorption_rate"] = 1.0 - q_df["unsold_inventory_ratio"]
        q_df["complaints_total"] = q_df["active_extended_projects"]

        # Real composite execution & liquidity risk L_i in [0, 1]
        # High active supply surge + high real MahaRERA extension rate + thin/concentrated promoter base
        q_df["liquidity_risk_score"] = np.clip(
            0.45 * q_df["extension_rate"]
            + 0.35 * np.clip(q_df["supply_pressure_index"], 0.0, 1.0)
            + 0.20 * q_df["promoter_hhi"],
            0.0,
            1.0,
        )
        rows.append(q_df)

    out = pd.concat(rows, ignore_index=True)
    out["rera_source"] = "real_maharera_scraped"
    return out


def main():
    parser = argparse.ArgumentParser(description="Build quarterly H3 real MahaRERA supply & risk table.")
    parser.add_argument("--csv", type=str, default="data/raw/market/maharera_projects.csv")
    args = parser.parse_args()

    cfg = load_config()
    hex_gdf = gpd.read_parquet(cfg["paths"]["hexes_parquet"])
    raw_csv = Path(args.csv)
    if not raw_csv.exists():
        raise FileNotFoundError(f"Missing {raw_csv}. Run collect_maharera_meta.py first.")

    rera_df = parse_real_maharera(raw_csv, hex_gdf, cfg)
    out_path = Path(cfg["paths"]["hex_rera_quarterly_parquet"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rera_df.to_parquet(out_path, index=False)

    print(f"Saved {len(rera_df)} REAL hex-quarter RERA rows -> {out_path}")
    latest = rera_df[rera_df["quarter"] == "2026Q4"].merge(hex_gdf[["h3_id", "corridor"]], on="h3_id")
    print("\n2026Q4 Real MahaRERA summary by corridor:")
    print(
        latest.groupby("corridor")[["cum_projects", "active_projects", "extension_rate", "liquidity_risk_score"]]
        .mean()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()