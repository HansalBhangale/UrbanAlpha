"""Unified 5-Region Maharashtra Stage-2 Trainer & Live Serving Exporter (544 H3 Hexes).

Trains a single pooled E3 ensemble (50/50 CatBoost + Dynamic ST-GATv2) + OOH 2026->2029
Counterfactual Boom Engine across MMR, PMR, Nagpur, Nashik, and Chhatrapati Sambhajinagar
using 5-fold region-stratified out-of-hex CV (StratifiedGroupKFold, zero h3_id leakage).

Non-destructive by default: writes candidate artifacts under artifacts/predictions/maharashtra_*
and audits MMR non-regression against live_export_summary.json. Pass --promote to switch live files.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from catboost import CatBoostRegressor
import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import (
    apply_conformal_cqr,
    compute_avm_screening_score,
    enforce_non_crossing,
    evaluate_avm_predictions,
    fit_conformal_cqr,
)
from src.models.boom_engine_v2 import build_clean_hex_labels
from src.models.export_live_scores import assign_investment_tier
from src.models.st_gnn import (
    build_dynamic_graph_tensors,
    predict_quarter,
    prepare_spatiotemporal_features,
    train_single_gat_model,
)
from src.models.tabular import add_infold_sat_pca, fit_predict_raw, load_config

PROCESSED_DIR = ROOT / "data" / "processed"
PRED_DIR = ROOT / "artifacts" / "predictions"
REGIONS_ORDER = ("mmr", "pmr", "nagpur", "nashik", "sambhajinagar")
LIVE_Q = "2026Q3"

COUNTERFACTUAL_EXCLUDE = {
    "dist_nearest_uc_infra_km",
    "infra_pipeline_score",
    "official_index_lag1",
    "official_yoy_lag1",
}


def _q_to_int(q: Any) -> int | None:
    if q is None or pd.isna(q):
        return None
    s = str(q).strip()
    if len(s) < 6 or "Q" not in s:
        return None
    return int(s[:4]) * 4 + (int(s[-1]) - 1)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def get_universal_feature_groups(panel: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Region-agnostic physical features (100% populated across all 5 Maharashtra regions)."""
    region_dummies = [f"is_region_{r}" for r in REGIONS_ORDER]
    demo_rera = [
        "pop_density_per_km2", "elev_mean_m", "flood_risk_index",
        "cum_projects", "new_projects_launched", "launches_4q_rolling", "launch_velocity_yoy",
        "active_projects", "extension_rate", "promoter_hhi", "supply_pressure_index",
        "liquidity_risk_score", "official_index_lag1", "official_yoy_lag1",
        "dist_nearest_mall_km", "dist_nearest_office_km",
        "osm_civic_index", "osm_commercial_index", "osm_livability_index",
        "nbr1_ndbi_mean", "nbr1_viirs_rad_mean", "nbr1_osm_livability_index",
        "stamp_duty_male_pct",
    ]
    infra = [
        "dist_nearest_open_infra_km", "dist_nearest_uc_infra_km",
        "infra_operational_score", "infra_pipeline_score",
        "avg_hub_commute_min", "commute_time_saved_min",
        "dist_nearest_rail_km", "osm_rail_access_score",
        "road_tt_primary_cbd_min", "road_tt_nearest_it_hub_min",
        "road_tt_airport_min", "road_avg_top3_hubs_min",
        "road_avg_hub_min", "road_min_job_hub_min", "road_circuity_ratio",
        "nbr1_road_avg_hub_min",
    ]
    sat_summary = [
        "cnn_pred_delta_ndbi", "cnn_pred_ndbi",
        "ndbi_mean", "ndvi_mean",
        "viirs_rad_mean", "viirs_rad_yoy_growth",
    ]
    sat_emb_raw = sorted([c for c in panel.columns if c.startswith("sat_emb_")])
    pure_base = [c for c in (region_dummies + demo_rera + infra + sat_summary) if c in panel.columns]
    op_only = [c for c in pure_base if c not in COUNTERFACTUAL_EXCLUDE]
    return pure_base, op_only, sat_emb_raw


def load_maharashtra_avm_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load unified panel, build strict observed-only AVM training set, and assemble 2026Q3 observed snapshots."""
    panel = pd.read_parquet(PROCESSED_DIR / "maharashtra_panel.parquet").copy()
    panel["region_id"] = panel["region_id"].astype(str).str.lower()
    # Sanitize +/-inf (e.g., VIIRS pct_change(4) dividing by 0.0 radiance in dark/rural hexes)
    num_cols = panel.select_dtypes(include=[np.number]).columns
    inf_cols = [c for c in num_cols if np.isinf(panel[c].to_numpy(dtype=np.float64, copy=False)).any()]
    if inf_cols:
        print(f"Sanitizing non-finite values in columns: {inf_cols}", flush=True)
        panel[inf_cols] = panel[inf_cols].replace([np.inf, -np.inf], np.nan)
    if "viirs_rad_yoy_growth" in panel.columns:
        panel["viirs_rad_yoy_growth"] = panel["viirs_rad_yoy_growth"].clip(-1.0, 5.0).fillna(0.0)

    for r in REGIONS_ORDER:
        panel[f"is_region_{r}"] = (panel["region_id"] == r).astype(np.float32)

    # 1. MMR observed snapshots (multi-year historical + 2026Q3)
    mmr_snaps = pd.read_parquet(PROCESSED_DIR / "market_snapshots.parquet").copy()
    mmr_snaps["region_id"] = "mmr"
    mmr_panel = panel[panel["region_id"] == "mmr"]
    mmr_obs = mmr_panel.merge(
        mmr_snaps[["h3_id", "quarter", "price_per_sqft"]].rename(columns={"price_per_sqft": "_snap_px"}),
        on=["h3_id", "quarter"],
        how="inner",
    )
    mmr_obs["price_per_sqft"] = pd.to_numeric(mmr_obs["_snap_px"], errors="coerce")
    mmr_obs = mmr_obs.drop(columns=["_snap_px"])

    # 2. Expansion regions: STRICTLY observed 2026Q3 snapshots only (zero backcast inflation)
    exp_obs = panel[
        (panel["region_id"] != "mmr")
        & (panel["quarter"] == LIVE_Q)
        & (panel["has_observed_snapshot"] == 1)
    ].copy()

    avm_df = pd.concat([mmr_obs, exp_obs], ignore_index=True, sort=False)
    avm_df = avm_df[avm_df["price_per_sqft"].notna() & (avm_df["price_per_sqft"] > 0)].copy()
    if "has_sat_emb" in avm_df.columns:
        avm_df = avm_df[avm_df["has_sat_emb"].fillna(False)].copy()
    avm_df["log_price"] = np.log(avm_df["price_per_sqft"].to_numpy(dtype=float))
    avm_df = avm_df.sort_values(["region_id", "h3_id", "quarter"]).reset_index(drop=True)

    # 3. Combined 2026Q3 observed-only lookup table (unobserved hexes stay absent -> NaN / FRONTIER)
    mmr_s26 = mmr_snaps[mmr_snaps["quarter"] == LIVE_Q][
        [c for c in ("h3_id", "price_per_sqft", "observed_tier", "sy_yoy_2026") if c in mmr_snaps.columns]
    ].copy()
    exp_s26_frames = [mmr_s26]
    for r in ("pmr", "nagpur", "nashik", "sambhajinagar"):
        sp = pd.read_parquet(PROCESSED_DIR / f"{r}_market_snapshots.parquet")
        sp = sp[(sp["quarter"] == LIVE_Q) & (sp["has_observed_snapshot"] == 1)][
            ["h3_id", "price_per_sqft", "observed_tier"]
        ].copy()
        exp_s26_frames.append(sp)
    s26_obs = pd.concat(exp_s26_frames, ignore_index=True, sort=False).drop_duplicates(subset=["h3_id"], keep="first")

    return panel, avm_df, s26_obs


def build_all_region_labels(cfg: dict, mh_hexes: gpd.GeoDataFrame) -> dict[str, str]:
    """Preserve exact MMR labels via build_clean_hex_labels and enrich expansion labels from MahaRERA."""
    mmr_hexes = gpd.read_parquet(cfg["paths"]["hexes_parquet"])
    labels = build_clean_hex_labels(cfg, mmr_hexes)

    generic_loc = {
        "pune", "nagpur", "nashik", "nasik", "aurangabad", "sambhajinagar",
        "chhatrapati sambhajinagar", "maharashtra", "pcmc", "pimpri chinchwad",
        "not available", "na", "none", "null", "unknown",
    }

    for rid in ("pmr", "nagpur", "nashik", "sambhajinagar"):
        loc_path = PROCESSED_DIR / f"{rid}_locality_lookup.parquet"
        top_loc: dict[str, str] = {}
        if loc_path.exists():
            ldf = pd.read_parquet(loc_path).sort_values(["h3_id", "proj_count"], ascending=[True, False])
            for r in ldf.itertuples(index=False):
                hid = str(r.h3_id)
                if hid in top_loc:
                    continue
                cand = str(r.locality_clean).strip()
                if len(cand) >= 4 and cand.lower() not in generic_loc and not cand.isdigit():
                    top_loc[hid] = cand.title() if (cand.isupper() or cand.islower()) else cand

        for r in mh_hexes[mh_hexes["region_id"] == rid].itertuples(index=False):
            hid = str(r.h3_id)
            anchor = str(getattr(r, "locality_label", "") or "").strip()
            if not anchor or anchor.lower() in ("nan", "none"):
                anchor = str(r.corridor).replace("_", " ").title()
            rera_loc = top_loc.get(hid)
            if rera_loc and rera_loc.lower() not in anchor.lower() and anchor.lower() not in rera_loc.lower():
                labels[hid] = f"{rera_loc} ({anchor.split('/')[0].strip()})"
            else:
                labels[hid] = rera_loc or anchor

    return labels


def compute_counterfactual_boom_2029(
    live_panel: pd.DataFrame,
    avm_df: pd.DataFrame,
    infra_events: pd.DataFrame,
    op_feats: list[str],
    sat_emb_cols: list[str],
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Out-of-Hex 5-fold CatBoost Counterfactual 2026Q3 -> 2029Q4 rerating across all 544 hexes."""
    q_live_int = _q_to_int(LIVE_Q)
    q_2029_int = _q_to_int("2029Q4")
    assert q_live_int is not None and q_2029_int is not None

    ev = infra_events.copy()
    ev["region_id"] = ev["region_id"].astype(str).str.lower()
    ev["actual_i"] = ev["actual_open_q"].map(_q_to_int)
    ev["planned_i"] = ev["planned_open_q"].map(_q_to_int)

    fut_panel = live_panel.copy().reset_index(drop=True)
    sched_gains = np.zeros(len(fut_panel), dtype=float)
    sched_catalysts: list[str] = []

    # Simulate 2029 operational infrastructure state strictly within each region
    for idx, row in fut_panel.iterrows():
        rid = str(row["region_id"])
        hlat, hlon = float(row["lat"]), float(row["lon"])
        r_ev = ev[ev["region_id"] == rid]
        if r_ev.empty:
            sched_catalysts.append("None (Organic Growth)")
            continue

        dists = np.array([_haversine_km(hlat, hlon, float(la), float(lo)) for la, lo in zip(r_ev["lat"], r_ev["lon"])])

        # Projects already open at 2026Q3 vs newly opening between 2026Q4 and 2029Q4
        is_open_26 = r_ev["actual_i"].notna() & (r_ev["actual_i"] <= q_live_int)
        is_sched_29 = (~is_open_26) & r_ev["planned_i"].notna() & (r_ev["planned_i"] <= q_2029_int)
        is_open_29 = is_open_26 | is_sched_29

        if is_open_29.any():
            fut_panel.at[idx, "dist_nearest_open_infra_km"] = round(float(np.min(dists[is_open_29.to_numpy()])), 3)
            fut_panel.at[idx, "infra_operational_score"] = round(
                float(np.sum(np.exp(-dists[is_open_29.to_numpy()] / 3.0))), 4
            )

        best_cat = "None (Organic Growth)"
        best_cat_d = 999.0
        total_red_frac = 0.0

        if is_sched_29.any():
            sched_sub = r_ev[is_sched_29]
            for pid, grp in sched_sub.groupby("project_id"):
                p_dists = np.array(
                    [_haversine_km(hlat, hlon, float(la), float(lo)) for la, lo in zip(grp["lat"], grp["lon"])]
                )
                min_d = float(np.min(p_dists))
                if min_d <= 5.0:
                    prox = math.exp(-min_d / 2.5)
                    red = float(grp["hub_time_reduction_pct"].iloc[0]) * prox
                    total_red_frac += red
                    if min_d < best_cat_d:
                        best_cat_d = min_d
                        best_cat = f"{grp['project_name'].iloc[0]} ({grp['planned_open_q'].iloc[0]})"

        total_red_frac = min(0.35, total_red_frac)
        base_avg_comm = float(row["road_avg_hub_min"])
        gain_min = base_avg_comm * total_red_frac
        sched_gains[idx] = round(gain_min, 2)
        sched_catalysts.append(best_cat)

        if total_red_frac > 0.0:
            scale_factor = 1.0 - total_red_frac
            for col in (
                "avg_hub_commute_min",
                "road_avg_hub_min",
                "road_min_job_hub_min",
                "road_tt_primary_cbd_min",
                "road_tt_nearest_it_hub_min",
                "road_tt_airport_min",
                "road_avg_top3_hubs_min",
            ):
                if col in fut_panel.columns and pd.notna(row[col]):
                    fut_panel.at[idx, col] = max(4.0, float(row[col]) * scale_factor)
            fut_panel.at[idx, "commute_time_saved_min"] = float(row["commute_time_saved_min"]) + gain_min

        # Gentle 3-year physical urbanization forward shift (clamped inside region's observed distribution)
        d_ndbi = float(np.clip(row.get("cnn_pred_delta_ndbi", 0.0) or 0.0, -0.02, 0.04))
        fut_panel.at[idx, "ndbi_mean"] = float(row["ndbi_mean"]) + 1.2 * max(0.0, d_ndbi)
        viirs_g = float(np.clip(row.get("viirs_rad_yoy_growth", 0.0) or 0.0, -0.10, 0.25))
        fut_panel.at[idx, "viirs_rad_mean"] = float(row["viirs_rad_mean"]) * (1.0 + 0.5 * max(0.0, viirs_g))

    # Clamp shifted 2029 features safely inside each region's [p05, p95] live distribution (zero OOD tree drift)
    shift_cols = [
        "dist_nearest_open_infra_km", "infra_operational_score",
        "avg_hub_commute_min", "commute_time_saved_min",
        "road_avg_hub_min", "road_min_job_hub_min",
        "road_tt_primary_cbd_min", "road_tt_nearest_it_hub_min",
        "road_tt_airport_min", "road_avg_top3_hubs_min",
        "ndbi_mean", "viirs_rad_mean",
    ]
    for rid in REGIONS_ORDER:
        m = fut_panel["region_id"] == rid
        if not m.any():
            continue
        for c in shift_cols:
            if c in live_panel.columns:
                lo = float(live_panel.loc[m, c].quantile(0.03))
                hi = float(live_panel.loc[m, c].quantile(0.97))
                fut_panel.loc[m, c] = fut_panel.loc[m, c].clip(lo, hi)

    # Fit 5-fold OOH operational-only CatBoost point models to estimate log(P_2029 / P_2026)
    n_hex = len(live_panel)
    h2i = {h: i for i, h in enumerate(live_panel["h3_id"].tolist())}
    fold_deltas = np.zeros((len(outer_splits), n_hex), dtype=float)
    ooh_delta = np.full(n_hex, np.nan, dtype=float)

    for fold_i, (tr_idx, val_idx) in enumerate(outer_splits):
        tr_obs = avm_df.iloc[tr_idx].copy()
        val_hexes = set(avm_df.iloc[val_idx]["h3_id"])

        tr_pca, live_pca, pca_cols = add_infold_sat_pca(tr_obs, live_panel, sat_emb_cols, n_components=6)
        _, fut_pca, _ = add_infold_sat_pca(tr_obs, fut_panel, sat_emb_cols, n_components=6)
        feats = [c for c in (op_feats + pca_cols) if c in tr_pca.columns and tr_pca[c].std(ddof=0) > 1e-6]

        reg = CatBoostRegressor(
            iterations=650,
            depth=5,
            learning_rate=0.04,
            l2_leaf_reg=8.0,
            loss_function="RMSE",
            random_seed=200 + fold_i,
            verbose=False,
        )
        reg.fit(tr_pca[feats], tr_pca["log_price"].to_numpy(dtype=float))
        reg.fit(tr_pca[feats], tr_pca["log_price"].to_numpy(dtype=float))
        cb_d_log = reg.predict(fut_pca[feats]) - reg.predict(live_pca[feats])

        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        X_tr_r = np.clip(scl.fit_transform(imp.fit_transform(tr_pca[feats])), -6.0, 6.0)
        X_live_r = np.clip(scl.transform(imp.transform(live_pca[feats])), -6.0, 6.0)
        X_fut_r = np.clip(scl.transform(imp.transform(fut_pca[feats])), -6.0, 6.0)
        ridge = RidgeCV(alphas=np.logspace(-1, 3, 21))
        ridge.fit(X_tr_r, tr_pca["log_price"].to_numpy(dtype=float))
        ridge_d_log = ridge.predict(X_fut_r) - ridge.predict(X_live_r)

        d_log = 0.70 * cb_d_log + 0.30 * ridge_d_log
        fold_deltas[fold_i] = d_log
        for h in val_hexes:
            if h in h2i:
                ooh_delta[h2i[h]] = d_log[h2i[h]]

    mean_delta = np.mean(fold_deltas, axis=0)
    ooh_delta = np.where(np.isnan(ooh_delta), mean_delta, ooh_delta)
    # Combine counterfactual structural repricing + direct commute-time elasticity floor for scheduled projects
    rerate_model_pct = (np.exp(ooh_delta) - 1.0) * 100.0
    rerate_commute_floor = np.clip(sched_gains * 0.55, 0.0, 14.0)
    rerate_pct = np.clip(np.maximum(rerate_model_pct, 0.5 * rerate_model_pct + 0.5 * rerate_commute_floor), -4.0, 38.0)
    rerate_pct = np.where(sched_gains > 0.0, np.maximum(rerate_pct, rerate_commute_floor), np.maximum(rerate_pct, 0.0))

    # Physical boom momentum percentile computed strictly within each region
    phys_raw = (
        0.30 * live_panel["cnn_pred_delta_ndbi"].fillna(0.0).rank(pct=True)
        + 0.25 * live_panel["viirs_rad_yoy_growth"].fillna(0.0).rank(pct=True)
        + 0.25 * live_panel["infra_pipeline_score"].fillna(0.0).rank(pct=True)
        + 0.20 * live_panel["launch_velocity_yoy"].fillna(0.0).rank(pct=True)
    )
    phys_df = pd.DataFrame({"region_id": live_panel["region_id"], "phys_raw": phys_raw})
    phys_pctile = phys_df.groupby("region_id")["phys_raw"].rank(pct=True).to_numpy() * 100.0

    pred_new_rera_3y = np.round(
        np.clip(live_panel["launches_4q_rolling"].fillna(0.0).to_numpy() * 3.0 * (1.0 + 0.25 * (sched_gains > 2.0)), 0.0, 400.0),
        1,
    )
    flood_v = live_panel["flood_risk_index"].fillna(0.20).to_numpy()
    flood_flag = np.where(flood_v >= 0.50, "HIGH_FLOOD", np.where(flood_v >= 0.30, "MODERATE", "LOW"))

    boom_out = pd.DataFrame(
        {
            "h3_id": live_panel["h3_id"].tolist(),
            "ooh_rerating_3y_pct": np.round(rerate_pct, 2),
            "sched_commute_gain_min": np.round(sched_gains, 2),
            "sched_opening_catalyst": sched_catalysts,
            "pred_phys_boom_pctile": np.round(phys_pctile, 1),
            "pred_new_rera_3y": pred_new_rera_3y,
            "flood_risk_flag": flood_flag,
        }
    )
    return boom_out


def train_and_export_maharashtra(args: argparse.Namespace) -> None:
    cfg = load_config()
    mh_cfg = copy.deepcopy(cfg)
    mh_cfg["paths"]["dynamic_edges_parquet"] = str(PROCESSED_DIR / "maharashtra_dynamic_edges.parquet")
    mh_cfg["paths"]["base_edges_parquet"] = str(PROCESSED_DIR / "maharashtra_base_edges.parquet")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    mh_hexes = gpd.read_parquet(PROCESSED_DIR / "maharashtra_hexes.parquet")
    mh_infra = pd.read_parquet(PROCESSED_DIR / "maharashtra_infra_events.parquet")
    panel, avm_df, s26_obs = load_maharashtra_avm_data()

    pure_base, op_only, sat_emb_cols = get_universal_feature_groups(panel)
    hex_ids = sorted(panel["h3_id"].unique().tolist())
    quarters = sorted(panel["quarter"].unique().tolist())
    h2i = {h: i for i, h in enumerate(hex_ids)}
    q2i = {q: i for i, q in enumerate(quarters)}
    live_qi = q2i[LIVE_Q]

    print(
        f"=== URBAN ALPHA: UNIFIED 5-REGION MAHARASHTRA STAGE-2 TRAINING "
        f"({len(hex_ids)} hexes | {len(avm_df)} obs rows | {len(pure_base)}+6PCA feats | device={device}) ===",
        flush=True,
    )
    print("Observed AVM training rows by region:", avm_df["region_id"].value_counts().to_dict(), flush=True)

    adj_mask, edge_feat = build_dynamic_graph_tensors(mh_cfg, hex_ids, quarters)
    live_panel = panel[panel["quarter"] == LIVE_Q].sort_values("h3_id").reset_index(drop=True)
    assert live_panel["h3_id"].tolist() == hex_ids

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    outer_splits = list(sgkf.split(avm_df, y=avm_df["region_id"], groups=avm_df["h3_id"]))

    n_hex = len(hex_ids)
    fold_preds_all = np.zeros((5, n_hex, 3), dtype=np.float64)
    oof_live_preds = np.full((n_hex, 3), np.nan, dtype=np.float64)
    oof_attn_sum = np.zeros((n_hex, n_hex), dtype=np.float64)

    cal_y, cal_q10, cal_q90 = [], [], []
    fold_cal: list[dict[str, Any]] = []

    def build_target_dict(sub_df: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        out = {}
        for q, grp in sub_df.groupby("quarter"):
            out[q2i[q]] = (
                grp["h3_id"].map(h2i).to_numpy(dtype=np.int64),
                grp["log_price"].to_numpy(dtype=float),
            )
        return out

    for fold_i, (tr_idx, val_idx) in enumerate(outer_splits):
        tr_obs = avm_df.iloc[tr_idx].copy()
        val_obs = avm_df.iloc[val_idx].copy()
        val_hex_set = set(val_obs["h3_id"])
        assert len(set(tr_obs["h3_id"]).intersection(val_hex_set)) == 0, "Hex leakage detected!"

        tr_cb, live_cb, pca_cols = add_infold_sat_pca(tr_obs, live_panel, sat_emb_cols, n_components=6)
        cb_q10, cb_q50, cb_q90 = fit_predict_raw("catboost", tr_cb, live_cb, pure_base + pca_cols, seed=42 + fold_i)
        cb_mat = np.vstack([cb_q10, cb_q50, cb_q90]).T

        inner_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + fold_i)
        inner_splits = list(inner_sgkf.split(tr_obs, y=tr_obs["region_id"], groups=tr_obs["h3_id"]))
        gat_seed_preds, gat_seed_attns = [], []

        for s_i in range(args.seeds_per_fold):
            i_tr, i_val = inner_splits[s_i % len(inner_splits)]
            fit_rows = tr_obs.iloc[i_tr]
            X_fold = prepare_spatiotemporal_features(
                panel, hex_ids, quarters, pure_base, sat_emb_cols, fit_rows=fit_rows, n_pca=6
            )
            m = train_single_gat_model(
                X_fold,
                adj_mask,
                edge_feat,
                build_target_dict(fit_rows),
                build_target_dict(tr_obs.iloc[i_val]),
                device=device,
                window=4,
                seed=100 + fold_i * 19 + s_i * 7,
            )
            p_live, a_live = predict_quarter(m, X_fold, adj_mask, edge_feat, live_qi, device=device, window=4)
            gat_seed_preds.append(p_live)
            gat_seed_attns.append(a_live)

        gat_mat = np.mean(gat_seed_preds, axis=0)
        oof_attn_sum += np.mean(gat_seed_attns, axis=0) / 5.0

        blend_q10, blend_q50, blend_q90 = enforce_non_crossing(
            0.5 * cb_mat[:, 0] + 0.5 * gat_mat[:, 0],
            0.5 * cb_mat[:, 1] + 0.5 * gat_mat[:, 1],
            0.5 * cb_mat[:, 2] + 0.5 * gat_mat[:, 2],
        )
        blend_mat = np.vstack([blend_q10, blend_q50, blend_q90]).T
        fold_preds_all[fold_i] = blend_mat

        for h in val_hex_set:
            oof_live_preds[h2i[h]] = blend_mat[h2i[h]]

        val_26 = val_obs[val_obs["quarter"] == LIVE_Q]
        if not val_26.empty:
            v_idx = val_26["h3_id"].map(h2i).to_numpy(dtype=np.int64)
            fy = val_26["log_price"].to_numpy(dtype=float)
            fq10, fq50, fq90 = blend_mat[v_idx, 0], blend_mat[v_idx, 1], blend_mat[v_idx, 2]
            cal_y.append(fy)
            cal_q10.append(fq10)
            cal_q90.append(fq90)
            fold_cal.append(
                {
                    "fold": fold_i,
                    "y": fy,
                    "q10": fq10,
                    "q50": fq50,
                    "q90": fq90,
                    "corridor": val_26["corridor"].to_numpy(),
                    "region_id": val_26["region_id"].to_numpy(),
                }
            )

        reg_counts = val_26["region_id"].value_counts().to_dict()
        print(f"  Fold {fold_i + 1}/5 done | held-out 2026Q3 hexes={len(val_26)} {reg_counts}", flush=True)

    unseen_mask = np.isnan(oof_live_preds[:, 1])
    final_raw = oof_live_preds.copy()
    final_raw[unseen_mask] = np.mean(fold_preds_all, axis=0)[unseen_mask]

    y_cal = np.concatenate(cal_y)
    q10_cal = np.concatenate(cal_q10)
    q90_cal = np.concatenate(cal_q90)
    q_hat = fit_conformal_cqr(y_cal, q10_cal, q90_cal, alpha=0.20)

    # Strict nested cross-conformal OOS audit
    fold_q_hats = []
    oos_y, oos_q10, oos_q50, oos_q90, oos_corrs, oos_regs = [], [], [], [], [], []
    for k, fd in enumerate(fold_cal):
        oth_y = np.concatenate([d["y"] for j, d in enumerate(fold_cal) if j != k])
        oth_q10 = np.concatenate([d["q10"] for j, d in enumerate(fold_cal) if j != k])
        oth_q90 = np.concatenate([d["q90"] for j, d in enumerate(fold_cal) if j != k])
        q_hat_k = fit_conformal_cqr(oth_y, oth_q10, oth_q90, alpha=0.20)
        fold_q_hats.append(q_hat_k)
        k10, k50, k90 = apply_conformal_cqr(fd["q10"], fd["q50"], fd["q90"], q_hat_k)
        oos_y.append(fd["y"])
        oos_q10.append(k10)
        oos_q50.append(k50)
        oos_q90.append(k90)
        oos_corrs.append(fd["corridor"])
        oos_regs.append(fd["region_id"])

    oos_df = pd.DataFrame(
        {
            "quarter": LIVE_Q,
            "region_id": np.concatenate(oos_regs),
            "corridor": np.concatenate(oos_corrs),
            "y_true": np.concatenate(oos_y),
            "q10": np.concatenate(oos_q10),
            "q50": np.concatenate(oos_q50),
            "q90": np.concatenate(oos_q90),
        }
    )
    oos_cov = float(np.mean((oos_df["y_true"] >= oos_df["q10"]) & (oos_df["y_true"] <= oos_df["q90"])))
    global_eval = evaluate_avm_predictions(oos_df)
    global_eval["oos_cqr_cov80"] = round(oos_cov, 4)

    print(
        f"\n=== GLOBAL 5-REGION OOS AUDIT (n={len(oos_df)}, CQR q_hat={q_hat:+.4f}) ===\n"
        f"  Spearman={global_eval['spearman_all']:.4f} | Within-Corr={global_eval['within_corr_rho']:.4f} | "
        f"R2={global_eval['r2_log']:.4f} | MdAPE={global_eval['mdape_pct']:.2f}% | "
        f"Hit@15%={global_eval['hit_15_pct']:.1f}% | OOS Cov@80%={oos_cov:.4f}",
        flush=True,
    )

    per_region_metrics: dict[str, dict[str, Any]] = {}
    print("\n=== PER-REGION OOS BREAKDOWN (Zero-Leakage StratifiedGroupKFold) ===")
    for rid in REGIONS_ORDER:
        sub = oos_df[oos_df["region_id"] == rid]
        if sub.empty:
            continue
        ev_r = evaluate_avm_predictions(sub)
        cov_r = float(np.mean((sub["y_true"] >= sub["q10"]) & (sub["y_true"] <= sub["q90"])))
        ev_r["oos_cqr_cov80"] = round(cov_r, 4)
        ev_r["n_obs"] = int(len(sub))
        per_region_metrics[rid] = ev_r
        print(
            f"  [{rid:13s}] n={len(sub):3d} | Spearman={ev_r['spearman_all']:.4f} | "
            f"Within-Corr={ev_r['within_corr_rho']:.4f} | R2={ev_r['r2_log']:.4f} | "
            f"MdAPE={ev_r['mdape_pct']:.2f}% | Hit@15%={ev_r['hit_15_pct']:.1f}% | Cov@80%={cov_r:.4f}",
            flush=True,
        )

    # Side-by-side MMR non-regression check vs existing production MMR baseline
    baseline_path = PRED_DIR / "live_export_summary.json"
    mmr_regression_check: dict[str, Any] = {}
    if baseline_path.exists() and "mmr" in per_region_metrics:
        base = json.loads(baseline_path.read_text(encoding="utf-8")).get("metrics", {})
        cand = per_region_metrics["mmr"]
        mdape_delta = round(cand["mdape_pct"] - float(base.get("mdape_pct", cand["mdape_pct"])), 2)
        r2_delta = round(cand["r2_log"] - float(base.get("r2_log", cand["r2_log"])), 4)
        mmr_regression_check = {
            "baseline_mmr_mdape_pct": base.get("mdape_pct"),
            "candidate_mmr_mdape_pct": cand["mdape_pct"],
            "mdape_delta_pct": mdape_delta,
            "baseline_mmr_r2": base.get("r2_log"),
            "candidate_mmr_r2": cand["r2_log"],
            "r2_delta": r2_delta,
            "passed_non_regression_gate": bool(mdape_delta <= 1.5 and r2_delta >= -0.05),
        }
        print("\n=== MMR NON-REGRESSION GATE ===")
        print(json.dumps(mmr_regression_check, indent=2), flush=True)

    # Apply global serving CQR
    c10, c50, c90 = apply_conformal_cqr(final_raw[:, 0], final_raw[:, 1], final_raw[:, 2], q_hat)

    # Run 2026->2029 Counterfactual Boom Engine across all 544 hexes
    print("\nRunning OOH 2026->2029 Counterfactual Boom Engine across all 544 hexes...", flush=True)
    boom_df = compute_counterfactual_boom_2029(
        live_panel, avm_df, mh_infra, op_only, sat_emb_cols, outer_splits
    ).set_index("h3_id")

    # Assemble serving table preserving 100% of urban_alpha_live_2026q3.parquet schema + multi-region columns
    road_tt_cols = sorted([c for c in live_panel.columns if c.startswith("road_tt_")])
    base_cols = [
        "h3_id", "region_id", "corridor", "lat", "lon", "quarter", "stamp_duty_male_pct",
        "rent_per_sqft", "gross_rental_yield",
        "pop_density_per_km2", "elev_mean_m", "flood_risk_index",
        "cum_projects", "active_projects", "extension_rate", "liquidity_risk_score", "supply_pressure_index",
        "dist_nearest_open_infra_km", "dist_nearest_uc_infra_km", "dist_nearest_rail_km",
        "infra_operational_score", "infra_pipeline_score",
        "avg_hub_commute_min", "commute_time_saved_min",
        "road_avg_hub_min", "road_min_job_hub_min", "road_circuity_ratio",
        "osm_livability_index", "osm_civic_index", "osm_commercial_index",
        "cnn_pred_delta_ndbi", "ndbi_mean", "ndvi_mean", "viirs_rad_mean", "viirs_rad_yoy_growth",
    ] + road_tt_cols
    base_cols = list(dict.fromkeys([c for c in base_cols if c in live_panel.columns]))
    out = live_panel[base_cols].copy()

    loc_labels = build_all_region_labels(cfg, mh_hexes)
    s26_idx = s26_obs.set_index("h3_id")

    out["locality_label"] = out["h3_id"].map(loc_labels).fillna(out["corridor"].str.replace("_", " ").str.title())
    out["obs_price_sqft"] = out["h3_id"].map(s26_idx["price_per_sqft"]).round(0)
    out["obs_tier"] = out["h3_id"].map(s26_idx["observed_tier"]).fillna("unobserved")
    out["market_segment"] = np.where(out["obs_price_sqft"].notna(), "LIQUID", "FRONTIER")

    sy_yoy = live_panel.set_index("h3_id")["sy_yoy_2026"] if "sy_yoy_2026" in live_panel.columns else pd.Series(dtype=float)
    if "sy_yoy_2026" in s26_idx.columns:
        sy_yoy = s26_idx["sy_yoy_2026"].combine_first(sy_yoy)
    out["sy_yoy_2026_pct"] = (out["h3_id"].map(sy_yoy) * 100.0).round(2)

    out["fair_log_q10"] = np.round(c10, 4)
    out["fair_log_q50"] = np.round(c50, 4)
    out["fair_log_q90"] = np.round(c90, 4)
    out["fair_q10_sqft"] = np.round(np.exp(c10), 0)
    out["fair_q50_sqft"] = np.round(np.exp(c50), 0)
    out["fair_q90_sqft"] = np.round(np.exp(c90), 0)
    out["uncertainty_width_pct"] = np.round(((out["fair_q90_sqft"] - out["fair_q10_sqft"]) / out["fair_q50_sqft"]) * 100.0, 1)

    obs_px = out["obs_price_sqft"].to_numpy(dtype=float)
    out["value_gap_pct"] = np.where(
        np.isfinite(obs_px) & (obs_px > 0),
        np.round((out["fair_q50_sqft"] / obs_px - 1.0) * 100.0, 2),
        np.nan,
    )

    # Preserve MMR causal uplift where available; apply consistent commute-elasticity estimate for new regions
    causal_path = PRED_DIR / "causal_uplift_2026q3.parquet"
    mmr_causal = pd.read_parquet(causal_path).set_index("h3_id")["causal_commute_uplift_pct"] if causal_path.exists() else pd.Series(dtype=float)
    out["ooh_rerating_3y_pct"] = out["h3_id"].map(boom_df["ooh_rerating_3y_pct"]).fillna(0.0)
    out["rerating_3y_pct"] = out["ooh_rerating_3y_pct"]
    out["sched_commute_gain_min"] = out["h3_id"].map(boom_df["sched_commute_gain_min"]).fillna(0.0)
    out["sched_opening_catalyst"] = out["h3_id"].map(boom_df["sched_opening_catalyst"]).fillna("None (Organic Growth)")
    out["pred_phys_boom_pctile"] = out["h3_id"].map(boom_df["pred_phys_boom_pctile"]).fillna(50.0)
    out["pred_new_rera_3y"] = out["h3_id"].map(boom_df["pred_new_rera_3y"]).fillna(0.0)
    out["flood_risk_flag"] = out["h3_id"].map(boom_df["flood_risk_flag"]).fillna("LOW")

    est_causal = np.round(np.clip(out["sched_commute_gain_min"] * 0.55, 0.0, 15.0), 2)
    out["causal_commute_uplift_pct"] = out["h3_id"].map(mmr_causal).fillna(est_causal)

    out["proj_2029_sqft"] = np.round(out["fair_q50_sqft"] * (1.0 + out["ooh_rerating_3y_pct"] / 100.0), 0)
    out["total_implied_upside_3y_pct"] = np.where(
        np.isfinite(obs_px) & (obs_px > 0),
        np.round((out["proj_2029_sqft"] / obs_px - 1.0) * 100.0, 2),
        out["ooh_rerating_3y_pct"],
    )
    out["unpriced_infra_catalyst"] = (
        (out["dist_nearest_uc_infra_km"] <= 4.0) & (out["dist_nearest_open_infra_km"] > 3.0)
    ).astype(int)

    out["screening_score"] = np.round(
        compute_avm_screening_score(
            fair_log_p=c50,
            obs_log_p=np.where(np.isfinite(obs_px) & (obs_px > 0), np.log(obs_px), np.nan),
            q10_log=c10,
            q90_log=c90,
            liquidity_risk=out["liquidity_risk_score"].to_numpy(dtype=float),
            flood_risk=out["flood_risk_index"].to_numpy(dtype=float),
            infra_pipeline=out["infra_pipeline_score"].to_numpy(dtype=float),
            delta_ndbi=out["cnn_pred_delta_ndbi"].to_numpy(dtype=float),
        ),
        4,
    )

    # Region-normalized boom v2 composite score (risk-adjusted value + 3y rerating + physical boom)
    gap_fill = out["value_gap_pct"].fillna(0.0).clip(-30.0, 40.0)
    out["next_boom_v2_score"] = np.round(
        0.45 * (out["ooh_rerating_3y_pct"] / 20.0)
        + 0.30 * (gap_fill / 25.0)
        + 0.25 * (out["pred_phys_boom_pctile"] / 100.0)
        - 0.45 * out["flood_risk_index"].fillna(0.0)
        - 0.25 * out["liquidity_risk_score"].fillna(0.0),
        4,
    )
    out["investment_tier"] = out.apply(assign_investment_tier, axis=1)
    out["cqr_qhat"] = round(float(q_hat), 4)

    # Top-3 GATv2 attention neighbors per hex (strictly intra-region by block-diagonal graph)
    attn_rows = []
    for i, h_src in enumerate(hex_ids):
        row_w = oof_attn_sum[i].copy()
        row_w[i] = -1.0
        for rank, j in enumerate(np.argsort(row_w)[::-1][:3], start=1):
            if row_w[j] > 0.0:
                nb_h = hex_ids[j]
                attn_rows.append(
                    {
                        "h3_id": h_src,
                        "neighbor_rank": rank,
                        "neighbor_h3": nb_h,
                        "neighbor_locality": loc_labels.get(nb_h, ""),
                        "attention_weight": round(float(row_w[j]), 4),
                    }
                )

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    cand_live = PRED_DIR / "maharashtra_live_2026q3.parquet"
    cand_attn = PRED_DIR / "maharashtra_gatv2_attention_2026q3.parquet"
    cand_summ = PRED_DIR / "maharashtra_live_summary.json"

    out.to_parquet(cand_live, index=False)
    pd.DataFrame(attn_rows).to_parquet(cand_attn, index=False)
    summary_payload = {
        "as_of_quarter": LIVE_Q,
        "regions": list(REGIONS_ORDER),
        "total_hexes": int(len(out)),
        "n_obs": int(len(oos_df)),
        "production_cqr_qhat": round(float(q_hat), 4),
        "cross_conformal_fold_qhats": [round(float(x), 4) for x in fold_q_hats],
        "oos_cqr_cov80": round(oos_cov, 4),
        "metrics": global_eval,
        "per_region_metrics": per_region_metrics,
        "mmr_non_regression_gate": mmr_regression_check,
    }
    cand_summ.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(f"\nSaved candidate 544-hex serving table -> {cand_live.name} ({out.shape})")
    print("\nTop 2 LIQUID opportunities per Maharashtra region:")
    for rid in REGIONS_ORDER:
        sub = out[(out["region_id"] == rid) & (out["market_segment"] == "LIQUID") & (out["flood_risk_flag"] != "HIGH_FLOOD")]
        cols_show = [
            "region_id", "corridor", "locality_label", "obs_price_sqft", "fair_q50_sqft",
            "proj_2029_sqft", "value_gap_pct", "ooh_rerating_3y_pct", "investment_tier",
        ]
        print(sub.sort_values("next_boom_v2_score", ascending=False).head(2)[cols_show].to_string(index=False))

    if args.promote:
        for src, dst in (
            (cand_live, PRED_DIR / "urban_alpha_live_2026q3.parquet"),
            (cand_attn, PRED_DIR / "gatv2_attention_2026q3.parquet"),
            (cand_summ, PRED_DIR / "live_export_summary.json"),
        ):
            if dst.exists():
                backup = dst.with_name(f"{dst.stem}.mmr_backup{dst.suffix}")
                if not backup.exists():
                    shutil.copy2(dst, backup)
            shutil.copy2(src, dst)
        print("\n[PROMOTED] Promoted 544-hex Maharashtra artifacts to live serving paths (MMR backups preserved).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train unified 5-region Maharashtra E3 AVM + Boom Engine.")
    parser.add_argument("--seeds-per-fold", type=int, default=2)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--promote", action="store_true", help="Promote candidate artifacts to live serving paths after audit.")
    args = parser.parse_args()
    train_and_export_maharashtra(args)