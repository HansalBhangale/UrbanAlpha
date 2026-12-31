"""Multi-region MahaRERA metadata collector & quarterly supply builder (exact MMR schema parity)."""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from src.config.regions import REPO_ROOT
from src.ingestion.collect_maharera_meta import collect_district
from src.ingestion.rera_parser import load_config, parse_real_maharera

RAW_MARKET_DIR = REPO_ROOT / "data" / "raw" / "market"
CARDS_DIR = RAW_MARKET_DIR / "maharera_cards"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

REGION_RERA_CFG: dict[str, dict] = {
    "pmr": {
        "districts": {"pune": 521},
        "valid_keywords": ("pune",),
        "allowed_prefixes": ("P521", "PR12", "PM12", "PC12"),
    },
    "nagpur": {
        "districts": {"nagpur": 505},
        "valid_keywords": ("nagpur",),
        "allowed_prefixes": ("P505", "PR11", "PM11", "PC11"),
    },
    "nashik": {
        "districts": {"nashik": 516},
        "valid_keywords": ("nashik", "nasik"),
        "allowed_prefixes": ("P516", "PR12", "PM12", "PC12"),
    },
    "sambhajinagar": {
        "districts": {"sambhajinagar": 515},
        "valid_keywords": ("aurangabad", "sambhajinagar", "chhatrapati sambhajinagar"),
        "allowed_prefixes": ("P515", "PR10", "PM10", "PC10"),
    },
}


def _to_unix_sec(series: pd.Series) -> pd.Series:
    epoch = pd.Timestamp("1970-01-01")
    return (series - epoch) / pd.Timedelta(seconds=1)


def build_region_maharera(region_id: str, cfg: dict) -> pd.DataFrame:
    rcfg = REGION_RERA_CFG[region_id]
    gis_path = RAW_MARKET_DIR / f"maharera_{region_id}_gis.parquet"
    hex_path = PROCESSED_DIR / f"{region_id}_hexes.parquet"
    if not gis_path.exists():
        raise FileNotFoundError(f"Missing {gis_path}. Run region_maharera_gis first.")

    gis = pd.read_parquet(gis_path)
    before = len(gis)
    gis["dist_lower"] = gis["district_clean"].fillna("").astype(str).str.lower().str.strip()
    valid_dist = gis["dist_lower"].apply(lambda s: any(k in s for k in rcfg["valid_keywords"]))
    valid_pref = gis["project_id"].astype(str).str.startswith(rcfg["allowed_prefixes"])
    gis = gis[valid_dist | valid_pref].copy()
    # Strictly drop projects explicitly tagged to an unrelated district
    gis = gis[valid_dist].copy()
    print(
        f"\n[{region_id}] Filtered GIS to valid district: {len(gis):,} projects (dropped {before - len(gis)} mis-geocodes)",
        flush=True,
    )

    # Load scraped cards for this region's district(s)
    card_frames = []
    for dname in rcfg["districts"]:
        cpath = CARDS_DIR / f"{dname}_cards.parquet"
        if cpath.exists():
            card_frames.append(pd.read_parquet(cpath))

    if card_frames:
        cards = pd.concat(card_frames, ignore_index=True).drop_duplicates(subset=["project_id"], keep="last")
        merged = gis.merge(
            cards[["project_id", "last_modified", "has_extension", "extension_text", "promoter_name"]],
            on="project_id",
            how="left",
        )
    else:
        print(f"  [WARN] [{region_id}] No scraped cards found in {CARDS_DIR}; estimating dates from IDs only.", flush=True)
        merged = gis.copy()
        merged["last_modified"] = pd.NA
        merged["has_extension"] = 0
        merged["extension_text"] = pd.NA
        merged["promoter_name"] = merged["projectName"]

    merged["promoter_name"] = (
        merged["promoter_name"].fillna("").astype(str).str.strip().replace("", np.nan).fillna(merged["projectName"])
    )
    merged["last_modified_dt"] = pd.to_datetime(merged["last_modified"], errors="coerce")
    merged["has_extension"] = merged["has_extension"].fillna(0).astype(int)
    merged["id_prefix"] = merged["project_id"].str[:4]
    merged["id_num"] = pd.to_numeric(merged["project_id"].str[4:], errors="coerce")

    epoch = pd.Timestamp("1970-01-01")
    legacy_start_sec = float((pd.Timestamp("2017-07-01") - epoch) / pd.Timedelta(seconds=1))
    legacy_cap_sec = float((pd.Timestamp("2024-09-30") - epoch) / pd.Timedelta(seconds=1))
    mahacriti_start_sec = float((pd.Timestamp("2024-10-01") - epoch) / pd.Timedelta(seconds=1))
    mahacriti_end_sec = float((pd.Timestamp("2026-12-15") - epoch) / pd.Timedelta(seconds=1))

    reg_sec = pd.Series(np.nan, index=merged.index, dtype="float64")

    for prefix, grp in merged.groupby("id_prefix"):
        lm_sec = _to_unix_sec(grp["last_modified_dt"])

        if prefix.startswith(("PR", "PM", "PC")):
            valid_nums = grp["id_num"].dropna()
            if len(valid_nums) >= 2 and valid_nums.max() > valid_nums.min():
                frac = (
                    ((grp["id_num"] - valid_nums.min()) / (valid_nums.max() - valid_nums.min()))
                    .fillna(0.5)
                    .clip(0.0, 1.0)
                )
                est_sec = mahacriti_start_sec + frac * (mahacriti_end_sec - mahacriti_start_sec)
            else:
                est_sec = pd.Series((mahacriti_start_sec + mahacriti_end_sec) / 2.0, index=grp.index)
            reg_sec.loc[grp.index] = lm_sec.fillna(est_sec)
            continue

        anchors = grp[(grp["has_extension"] == 0) & grp["last_modified_dt"].notna() & grp["id_num"].notna()].copy()
        if len(anchors) >= 20:
            anchors["lm_sec"] = _to_unix_sec(anchors["last_modified_dt"])
            anchors = anchors.sort_values("id_num")
            anchors["bin"] = pd.qcut(anchors["id_num"], q=min(25, len(anchors) // 5), duplicates="drop")
            curve = (
                anchors.groupby("bin", observed=True)
                .agg(id_med=("id_num", "median"), sec_q15=("lm_sec", lambda s: s.quantile(0.15)))
                .dropna()
                .sort_values("id_med")
            )

            x_curve = curve["id_med"].to_numpy(dtype=float)
            y_mono = np.maximum.accumulate(curve["sec_q15"].to_numpy(dtype=float))

            x_vals = grp["id_num"].fillna(np.median(x_curve)).to_numpy(dtype=float)
            interp_sec = np.interp(x_vals, x_curve, y_mono)

            above_mask = x_vals > x_curve[-1]
            if above_mask.any() and x_vals.max() > x_curve[-1]:
                span_sec = max(legacy_cap_sec - y_mono[-1], 0.0)
                frac_above = (x_vals[above_mask] - x_curve[-1]) / (x_vals.max() - x_curve[-1])
                interp_sec[above_mask] = y_mono[-1] + frac_above * span_sec

            interp_series = pd.Series(interp_sec, index=grp.index)
            reg_sec.loc[grp.index] = np.where(lm_sec.notna(), np.minimum(interp_series, lm_sec), interp_series)
        else:
            # Monotonic ID fallback for sparse/unmatched legacy prefixes
            valid_nums = grp["id_num"].dropna()
            if len(valid_nums) >= 2 and valid_nums.max() > valid_nums.min():
                frac = (
                    ((grp["id_num"] - valid_nums.min()) / (valid_nums.max() - valid_nums.min()))
                    .fillna(0.5)
                    .clip(0.0, 1.0)
                )
                est_sec = legacy_start_sec + frac * (legacy_cap_sec - legacy_start_sec)
            else:
                est_sec = pd.Series((legacy_start_sec + legacy_cap_sec) / 2.0, index=grp.index)
            reg_sec.loc[grp.index] = np.where(lm_sec.notna(), np.minimum(est_sec, lm_sec), est_sec)

    reg_dates = pd.to_datetime(reg_sec, unit="s", errors="coerce")
    bad_years = int((reg_dates.dt.year < 2016).sum())
    assert bad_years == 0, f"[{region_id}] Date bug: {bad_years} rows have year < 2016"

    merged["registration_date"] = reg_dates.dt.strftime("%Y-%m-%d")
    merged["last_modified_str"] = merged["last_modified_dt"].dt.strftime("%Y-%m-%d")

    out_cols = [
        "project_id",
        "h3_id",
        "corridor",
        "lat",
        "lon",
        "projectName",
        "promoter_name",
        "locality_clean",
        "village_clean",
        "district_clean",
        "pincode_clean",
        "registration_date",
        "last_modified_str",
        "has_extension",
        "extension_text",
    ]
    out_df = merged[out_cols].rename(columns={"last_modified_str": "last_modified"}).copy()

    out_csv = RAW_MARKET_DIR / f"maharera_{region_id}_projects.csv"
    out_df.to_csv(out_csv, index=False)

    matched_mask = out_df["last_modified"].notna()
    ext_pct = float(out_df.loc[matched_mask, "has_extension"].mean() * 100.0) if matched_mask.any() else 0.0
    print(
        f"[{region_id}] Saved {out_csv.name} ({len(out_df):,} projects | "
        f"card-matched={int(matched_mask.sum()):,} | extension_rate={ext_pct:.2f}%)",
        flush=True,
    )

    # Reuse MMR's exact quarterly supply parser for 1:1 schema parity
    hex_gdf = gpd.read_parquet(hex_path)
    rera_q = parse_real_maharera(out_csv, hex_gdf, cfg)
    if "rera_source" not in rera_q.columns:
        rera_q["rera_source"] = "real_maharera"
    rera_q["region_id"] = region_id

    q_out = PROCESSED_DIR / f"{region_id}_rera_quarterly.parquet"
    rera_q.to_parquet(q_out, index=False)
    print(f"[{region_id}] Saved {q_out.name} ({rera_q.shape})", flush=True)
    return rera_q


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect MahaRERA metadata and build quarterly supply for expansion regions.")
    parser.add_argument("--region", default="all", choices=[*REGION_RERA_CFG.keys(), "all"])
    parser.add_argument("--max-pages", type=int, default=500, help="Max MahaRERA search pages per district (default 500).")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--delay", type=float, default=0.35)
    parser.add_argument("--build-only", action="store_true", help="Skip scraping and rebuild parquets from cached cards.")
    args = parser.parse_args()

    cfg = load_config()
    targets = list(REGION_RERA_CFG.keys()) if args.region == "all" else [args.region]

    if not args.build_only:
        for rid in targets:
            for dname, dcode in REGION_RERA_CFG[rid]["districts"].items():
                collect_district(dname, dcode, max_pages=args.max_pages, workers=args.workers, batch_delay=args.delay)

    for rid in targets:
        build_region_maharera(rid, cfg)


if __name__ == "__main__":
    main()