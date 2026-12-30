import sys
import json
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import geopandas as gpd
import torch
from sklearn.model_selection import GroupKFold

from src.evaluation.metrics import (
    apply_conformal_cqr,
    compute_avm_screening_score,
    enforce_non_crossing,
    evaluate_avm_predictions,
    fit_conformal_cqr,
)
from src.models.tabular import (
    add_infold_sat_pca,
    build_avm_dataset,
    fit_predict_raw,
    get_physical_feature_groups,
    load_config,
)
from src.models.st_gnn import (
    build_dynamic_graph_tensors,
    predict_quarter,
    prepare_spatiotemporal_features,
    train_single_gat_model,
)
from src.models.boom_engine_v2 import build_clean_hex_labels


def assign_investment_tier(row: pd.Series) -> str:
    if pd.isna(row["obs_price_sqft"]):
        return "Unpriced Frontier Discovery"
    gap = float(row["value_gap_pct"])
    rerate = float(row.get("ooh_rerating_3y_pct", 0.0) or 0.0)
    risk_high = (float(row["flood_risk_index"]) >= 0.50) or (float(row["liquidity_risk_score"]) >= 0.50)
    has_catalyst = (rerate >= 12.0) or (float(row.get("sched_commute_gain_min", 0.0) or 0.0) >= 5.0)

    if risk_high:
        return "High-Risk Caution (Flood / Delay)"
    if (gap >= 5.0 and has_catalyst) or (gap >= -3.0 and rerate >= 18.0):
        return "High-Conviction Boom + Value"
    if gap >= 8.0:
        return "Undervalued Fundamental"
    if gap <= -10.0 and rerate < 10.0:
        return "Rich / Overpriced"
    return "Fairly Valued / Hold"


def export_live_e3(args):
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    hex_gdf = gpd.read_parquet(cfg["paths"]["hexes_parquet"])
    panel, avm_df = build_avm_dataset(cfg)
    groups = get_physical_feature_groups(panel)
    pure_base = groups["demo_rera"] + groups["infra"] + groups["sat_summary"]
    sat_emb_cols = groups["sat_emb_raw"]

    hex_ids = sorted(panel["h3_id"].unique().tolist())
    quarters = sorted(panel["quarter"].unique().tolist())
    h2i = {h: i for i, h in enumerate(hex_ids)}
    q2i = {q: i for i, q in enumerate(quarters)}
    live_q = "2026Q3"
    live_qi = q2i[live_q]

    print(f"=== URBAN ALPHA Phase 6: UNIFIED 209-HEX LIVE EXPORT ({live_q}, device={device}) ===")
    adj_mask, edge_feat = build_dynamic_graph_tensors(cfg, hex_ids, quarters)

    live_panel = panel[panel["quarter"] == live_q].sort_values("h3_id").reset_index(drop=True)
    assert live_panel["h3_id"].tolist() == hex_ids

    gkf = GroupKFold(n_splits=5)
    n_hex = len(hex_ids)
    fold_preds_all = np.zeros((5, n_hex, 3), dtype=np.float64)
    oof_live_preds = np.full((n_hex, 3), np.nan, dtype=np.float64)
    oof_attn_sum = np.zeros((n_hex, n_hex), dtype=np.float64)

    cal_y, cal_q10, cal_q90 = [], [], []
    fold_cal: list[dict] = []

    def build_target_dict(sub_df: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        out = {}
        for q, grp in sub_df.groupby("quarter"):
            out[q2i[q]] = (
                grp["h3_id"].map(h2i).to_numpy(dtype=np.int64),
                grp["log_price"].to_numpy(dtype=float),
            )
        return out

    for fold_i, (tr_idx, val_idx) in enumerate(gkf.split(avm_df, groups=avm_df["h3_id"])):
        tr_obs = avm_df.iloc[tr_idx].copy()
        val_obs = avm_df.iloc[val_idx].copy()
        val_hex_set = set(val_obs["h3_id"])

        tr_cb, live_cb, pca_cols = add_infold_sat_pca(tr_obs, live_panel, sat_emb_cols, n_components=6)
        cb_q10, cb_q50, cb_q90 = fit_predict_raw("catboost", tr_cb, live_cb, pure_base + pca_cols, seed=42 + fold_i)
        cb_mat = np.vstack([cb_q10, cb_q50, cb_q90]).T

        inner_gkf = GroupKFold(n_splits=5)
        inner_splits = list(inner_gkf.split(tr_obs, groups=tr_obs["h3_id"]))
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

        val_26 = val_obs[val_obs["quarter"] == live_q]
        if not val_26.empty:
            v_idx = val_26["h3_id"].map(h2i).to_numpy(dtype=np.int64)
            fy = val_26["log_price"].to_numpy(dtype=float)
            fq10 = blend_mat[v_idx, 0]
            fq50 = blend_mat[v_idx, 1]
            fq90 = blend_mat[v_idx, 2]
            cal_y.append(fy)
            cal_q10.append(fq10)
            cal_q90.append(fq90)
            fold_cal.append({
                "fold": fold_i,
                "y": fy,
                "q10": fq10,
                "q50": fq50,
                "q90": fq90,
                "corridor": val_26["corridor"].to_numpy(),
            })

        print(f"  Completed out-of-hex CV fold {fold_i + 1}/5 (held-out hexes: {len(val_hex_set)})")

    mean_5fold = np.mean(fold_preds_all, axis=0)
    unseen_mask = np.isnan(oof_live_preds[:, 1])
    final_raw = oof_live_preds.copy()
    final_raw[unseen_mask] = mean_5fold[unseen_mask]

    y_cal = np.concatenate(cal_y)
    q10_cal = np.concatenate(cal_q10)
    q90_cal = np.concatenate(cal_q90)
    q_hat = fit_conformal_cqr(y_cal, q10_cal, q90_cal, alpha=0.20)

    # Nested / cross-conformal OOS CQR: fold k's offset is fitted strictly on the other 4 folds' residuals
    assert len(fold_cal) == 5, f"Expected 5 folds with 2026Q3 OOF rows, got {len(fold_cal)}"
    fold_q_hats = []
    oos_y, oos_q10, oos_q50, oos_q90, oos_corrs = [], [], [], [], []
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
        fold_cov = float(np.mean((fd["y"] >= k10) & (fd["y"] <= k90)))
        print(f"  Fold {k + 1} cross-conformal q_hat={q_hat_k:+.4f} | OOS Cov@80%={fold_cov:.4f} (n={len(fd['y'])})")

    oos_y_all = np.concatenate(oos_y)
    oos_q10_all = np.concatenate(oos_q10)
    oos_q50_all = np.concatenate(oos_q50)
    oos_q90_all = np.concatenate(oos_q90)
    oos_cov = float(np.mean((oos_y_all >= oos_q10_all) & (oos_y_all <= oos_q90_all)))

    c10, c50, c90 = apply_conformal_cqr(final_raw[:, 0], final_raw[:, 1], final_raw[:, 2], q_hat)

    cv_eval = evaluate_avm_predictions(
        pd.DataFrame({
            "quarter": live_q,
            "corridor": np.concatenate(oos_corrs),
            "y_true": oos_y_all,
            "q10": oos_q10_all,
            "q50": oos_q50_all,
            "q90": oos_q90_all,
        })
    )
    cv_eval["oos_cqr_cov80"] = round(oos_cov, 4)
    print(
        f"\nLive Out-of-Hex 2026Q3 E3 Audit (n={len(oos_y_all)}, serving CQR q_hat={q_hat:+.4f}, "
        f"cross-conformal q_hats={[round(x, 4) for x in fold_q_hats]}):"
    )
    print(
        f"  Spearman={cv_eval['spearman_all']:.4f} | Within-Corr={cv_eval['within_corr_rho']:.4f} | "
        f"R2={cv_eval['r2_log']:.4f} | MdAPE={cv_eval['mdape_pct']:.2f}% | "
        f"Hit@15%={cv_eval['hit_15_pct']:.1f}% | OOS Cov@80%={oos_cov:.4f}"
    )
    summary = {
        "as_of_quarter": live_q,
        "n_obs": int(len(oos_y_all)),
        "production_cqr_qhat": round(float(q_hat), 4),
        "cross_conformal_fold_qhats": [round(float(x), 4) for x in fold_q_hats],
        "oos_cqr_cov80": round(oos_cov, 4),
        "metrics": cv_eval,
    }
    summary_path = ROOT / "artifacts" / "predictions" / "live_export_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    snaps = pd.read_parquet("data/processed/market_snapshots.parquet")
    s26 = snaps[snaps["quarter"] == live_q].set_index("h3_id")
    causal_df = pd.read_parquet("artifacts/predictions/causal_uplift_2026q3.parquet").set_index("h3_id")
    boom_path = ROOT / "artifacts" / "predictions" / "next_boom_v2_2026_2029.parquet"
    boom_df = pd.read_parquet(boom_path).set_index("h3_id") if boom_path.exists() else None
    loc_labels = build_clean_hex_labels(cfg, hex_gdf)

    base_cols = [
        "h3_id", "corridor", "lat", "lon", "quarter",
        "rent_per_sqft", "gross_rental_yield",
        "pop_density_per_km2", "elev_mean_m", "flood_risk_index",
        "cum_projects", "active_projects", "extension_rate", "liquidity_risk_score", "supply_pressure_index",
        "dist_nearest_open_infra_km", "dist_nearest_uc_infra_km", "dist_nearest_rail_km",
        "infra_operational_score", "infra_pipeline_score",
        "avg_hub_commute_min", "commute_time_saved_min",
        "road_avg_hub_min", "road_min_job_hub_min", "road_circuity_ratio",
        "osm_livability_index", "osm_civic_index", "osm_commercial_index",
        "cnn_pred_delta_ndbi", "ndbi_mean", "ndvi_mean", "viirs_rad_mean", "viirs_rad_yoy_growth",
    ]
    out = live_panel[[c for c in base_cols if c in live_panel.columns]].copy()

    out["locality_label"] = out["h3_id"].map(loc_labels).fillna(out["corridor"].str.replace("_", " ").str.title())
    out["obs_price_sqft"] = out["h3_id"].map(s26["price_per_sqft"]).round(0)
    out["obs_tier"] = out["h3_id"].map(s26["observed_tier"]).fillna("unobserved")
    out["market_segment"] = np.where(out["obs_price_sqft"].notna(), "LIQUID", "FRONTIER")
    out["sy_yoy_2026_pct"] = (out["h3_id"].map(s26["sy_yoy_2026"]) * 100.0).round(2)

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
    out["causal_commute_uplift_pct"] = out["h3_id"].map(causal_df["causal_commute_uplift_pct"]).fillna(0.0)

    # Merge Mitigated Boom Engine v2.2 (OOH Trees 2026->2029 Re-Rating + Flood Flags)
    if boom_df is not None:
        for col in [
            "ooh_rerating_3y_pct",
            "sched_commute_gain_min",
            "sched_opening_catalyst",
            "pred_phys_boom_pctile",
            "pred_new_rera_3y",
            "flood_risk_flag",
            "next_boom_v2_score",
        ]:
            if col in boom_df.columns:
                out[col] = out["h3_id"].map(boom_df[col])

        # Re-anchor proj_2029_sqft to strict out-of-hex fair_q50_sqft for complete consistency
        out["proj_2029_sqft"] = np.round(
            out["fair_q50_sqft"] * (1.0 + out["ooh_rerating_3y_pct"].fillna(0.0) / 100.0), 0
        )
        out["total_implied_upside_3y_pct"] = np.where(
            np.isfinite(obs_px) & (obs_px > 0),
            np.round((out["proj_2029_sqft"] / obs_px - 1.0) * 100.0, 2),
            out["ooh_rerating_3y_pct"],
        )
    else:
        flood_v = out["flood_risk_index"].fillna(0.25)
        out["flood_risk_flag"] = np.where(flood_v >= 0.50, "HIGH_FLOOD", np.where(flood_v >= 0.30, "MODERATE", "LOW"))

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
    out["investment_tier"] = out.apply(assign_investment_tier, axis=1)
    out["cqr_qhat"] = round(q_hat, 4)

    attn_rows = []
    for i, h_src in enumerate(hex_ids):
        row_w = oof_attn_sum[i].copy()
        row_w[i] = -1.0
        for rank, j in enumerate(np.argsort(row_w)[::-1][:3], start=1):
            if row_w[j] > 0.0:
                nb_h = hex_ids[j]
                attn_rows.append({
                    "h3_id": h_src,
                    "neighbor_rank": rank,
                    "neighbor_h3": nb_h,
                    "neighbor_locality": loc_labels.get(nb_h, ""),
                    "attention_weight": round(float(row_w[j]), 4),
                })

    pred_dir = ROOT / "artifacts" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out_path = pred_dir / "urban_alpha_live_2026q3.parquet"
    attn_path = pred_dir / "gatv2_attention_2026q3.parquet"
    out.to_parquet(out_path, index=False)
    pd.DataFrame(attn_rows).to_parquet(attn_path, index=False)

    print(f"\nSaved unified 209-hex serving table ({out.shape[0]} rows x {out.shape[1]} cols) -> {out_path}")
    print("\nInvestment Tier Breakdown across 209 MMR Hexes:")
    print(out["investment_tier"].value_counts().to_string())

    print("\nTop 10 LIQUID Boom + Value Opportunities (Excluding HIGH_FLOOD):")
    core = out[(out["market_segment"] == "LIQUID") & (out["flood_risk_flag"] != "HIGH_FLOOD")]
    sort_col = "next_boom_v2_score" if "next_boom_v2_score" in core.columns else "screening_score"
    cols_show = [
        "corridor", "locality_label", "obs_price_sqft", "fair_q50_sqft", "proj_2029_sqft",
        "value_gap_pct", "ooh_rerating_3y_pct", "flood_risk_flag", sort_col, "investment_tier",
    ]
    print(core.sort_values(sort_col, ascending=False).head(10)[[c for c in cols_show if c in core.columns]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export unified 209-hex E3 AVM + Boom Engine v2.2 serving table.")
    parser.add_argument("--seeds-per-fold", type=int, default=2, help="GATv2 inner seeds per CV fold")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    args = parser.parse_args()
    export_live_e3(args)