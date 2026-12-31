"""Idempotent Phase-A enricher: adds region_id, stamp_duty_male_pct, and universal hub-commute features."""

from __future__ import annotations

import json

import pandas as pd

from src.config.regions import (
    DEFAULT_REGION_ID,
    REPO_ROOT,
    compute_universal_hub_commutes,
    get_stamp_duty_rates,
    resolve_region_for_corridor,
)

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
PRED_DIR = REPO_ROOT / "artifacts" / "predictions"


def _add_region_and_tax(df: pd.DataFrame, default_region: str = DEFAULT_REGION_ID) -> pd.DataFrame:
    out = df.copy()
    if "corridor" in out.columns:
        out["region_id"] = out["corridor"].map(lambda c: resolve_region_for_corridor(c, fallback=default_region))
        out["stamp_duty_male_pct"] = [
            get_stamp_duty_rates(rid, corr, "male").male_base_pct
            for rid, corr in zip(out["region_id"], out["corridor"])
        ]
    else:
        out["region_id"] = default_region
        out["stamp_duty_male_pct"] = get_stamp_duty_rates(default_region, None, "male").male_base_pct
    return out


def enrich_all() -> dict[str, int]:
    summary: dict[str, int] = {}

    commute_path = PROCESSED_DIR / "hex_road_commute.parquet"
    panel_path = PROCESSED_DIR / "mmr_panel.parquet"
    h3_to_corridor: dict[str, str] = {}
    if panel_path.exists():
        panel_df = pd.read_parquet(panel_path)
        if {"h3_id", "corridor"}.issubset(panel_df.columns):
            h3_to_corridor = (
                panel_df.drop_duplicates("h3_id").set_index("h3_id")["corridor"].astype(str).to_dict()
            )
        panel_df = _add_region_and_tax(panel_df)
        enriched_parts = [
            compute_universal_hub_commutes(grp, rid)
            for rid, grp in panel_df.groupby("region_id", sort=False)
        ]
        panel_df = pd.concat(enriched_parts, axis=0).sort_index()
        panel_df.to_parquet(panel_path, index=False)
        summary["mmr_panel_rows"] = len(panel_df)

    if commute_path.exists():
        cdf = pd.read_parquet(commute_path)
        if "region_id" not in cdf.columns:
            cdf["region_id"] = cdf["h3_id"].map(
                lambda h: resolve_region_for_corridor(h3_to_corridor.get(str(h)), fallback=DEFAULT_REGION_ID)
            )
        enriched_c = [
            compute_universal_hub_commutes(grp, rid)
            for rid, grp in cdf.groupby("region_id", sort=False)
        ]
        cdf = pd.concat(enriched_c, axis=0).sort_index()
        cdf.to_parquet(commute_path, index=False)
        summary["hex_road_commute_rows"] = len(cdf)

    infra_path = PROCESSED_DIR / "infra_events.parquet"
    if infra_path.exists():
        idf = pd.read_parquet(infra_path)
        if "region_id" not in idf.columns:
            idf["region_id"] = DEFAULT_REGION_ID
        idf.to_parquet(infra_path, index=False)
        summary["infra_events_rows"] = len(idf)

    live_path = PRED_DIR / "urban_alpha_live_2026q3.parquet"
    if live_path.exists():
        ldf = pd.read_parquet(live_path)
        ldf = _add_region_and_tax(ldf)
        ldf.to_parquet(live_path, index=False)
        summary["live_hexes"] = len(ldf)

    exp_path = PRED_DIR / "urban_alpha_explainability_2026q3.json"
    if exp_path.exists():
        payload = json.loads(exp_path.read_text(encoding="utf-8"))
        hex_map = payload.get("hexes", {})
        for h3_id, entry in hex_map.items():
            if "region_id" not in entry:
                entry["region_id"] = resolve_region_for_corridor(h3_to_corridor.get(str(h3_id)), fallback=DEFAULT_REGION_ID)
        exp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        summary["explainability_hexes"] = len(hex_map)

    return summary


if __name__ == "__main__":
    result = enrich_all()
    print("Phase A region enrichment complete:", json.dumps(result, indent=2))
