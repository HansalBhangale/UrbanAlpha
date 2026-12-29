import sys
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


def build_hex_locality_labels() -> dict[str, str]:
    """Attach the dominant real MahaRERA locality/village label to each H3 hex."""
    rera_csv = Path("data/raw/market/maharera_projects.csv")
    if not rera_csv.exists():
        return {}

    rera = pd.read_csv(rera_csv, usecols=["h3_id", "locality_clean", "village_clean"])
    loc = rera["locality_clean"].fillna("").str.strip()
    bad = loc.str.lower().isin(["", "not available", "na", "none"])
    loc = loc.where(~bad, rera["village_clean"].fillna("").str.strip())
    rera["label"] = loc.str.title()
    rera = rera[rera["label"].str.len() >= 3]

    top = (
        rera.groupby(["h3_id", "label"])
        .size()
        .reset_index(name="n")
        .sort_values(["h3_id", "n"], ascending=[True, False])
        .drop_duplicates("h3_id")
    )
    return top.set_index("h3_id")["label"].to_dict()


def assign_investment_tier(row: pd.Series) -> str:
    if pd.isna(row["obs_price_sqft"]):
        return "Unpriced Frontier Discovery"
    gap = float(row["value_gap_pct"])
    risk_high = (float(row["flood_risk_index"]) > 0.45) or (float(row["liquidity_risk_score"]) > 0.45)
    has_catalyst = (float(row["causal_commute_uplift_pct"]) >= 4.0) or (float(row["dist_nearest_uc_infra_km"]) <= 4.0)

    if gap >= 8.0 and not risk_high and has_catalyst:
        return "High-Conviction Value + Catalyst"
    if gap >= 8.0 and not risk_high:
        return "Undervalued Fundamental"
    if gap <= -10.0 or (gap < 0.0 and risk_high):
        return "Rich / Risk Caution"
    return "Fairly Valued / Hold"


def export_live_e3(args):
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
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

    print(f"=== URBAN ALPHA Phase 6: LIVE 209-HEX E3 ENSEMBLE EXPORT ({live_q}, device={device}) ===")
    adj_mask, edge_feat = build_dynamic_graph_tensors(cfg, hex_ids, quarters)

    # Zero-price physical feature tensor (no price targets used in scaler/PCA)
    all_obs_quarters = sorted(avm_df["quarter"].unique().tolist())
    X_tensor = prepare_spatiotemporal_features(
        panel, hex_ids, quarters, all_obs_quarters, pure_base, sat_emb_cols, n_pca=6
    )

    live_panel = panel[panel["quarter"] == live_q].sort_values("h3_id").reset_index(drop=True)
    assert live_panel["h3_id"].tolist() == hex_ids

    # Hex-grouped 5-fold out-of-hex CV across all observed snapshots so every observed hex
    # gets an unbiased out-of-hex fair value (zero in-sample Value Gap shrinkage)
    gkf = GroupKFold(n_splits=5)
    n_hex = len(hex_ids)
    fold_preds_all = np.zeros((5, n_hex, 3), dtype=np.float64)
    oof_live_preds = np.full((n_hex, 3), np.nan, dtype=np.float64)
    oof_attn_sum = np.zeros((n_hex, n_hex), dtype=np.float64)

    cal_y, cal_q10, cal_q50, cal_q90, cal_corrs = [], [], [], [], []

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

        # 1. CatBoost Pure-Physical + in-fold Sat PCA
        tr_cb, live_cb, pca_cols = add_infold_sat_pca(tr_obs, live_panel, sat_emb_cols, n_components=6)
        cb_q10, cb_q50, cb_q90 = fit_predict_raw("catboost", tr_cb, live_cb, pure_base + pca_cols, seed=42 + fold_i)
        cb_mat = np.vstack([cb_q10, cb_q50, cb_q90]).T  # (N, 3)

        # 2. ST-GATv2 (2-seed inner average with inner hex-grouped early stopping)
        inner_gkf = GroupKFold(n_splits=5)
        inner_splits = list(inner_gkf.split(tr_obs, groups=tr_obs["h3_id"]))
        gat_seed_preds, gat_seed_attns = [], []
        for s_i in range(args.seeds_per_fold):
            i_tr, i_val = inner_splits[s_i % len(inner_splits)]
            m = train_single_gat_model(
                X_tensor,
                adj_mask,
                edge_feat,
                build_target_dict(tr_obs.iloc[i_tr]),
                build_target_dict(tr_obs.iloc[i_val]),
                device=device,
                window=4,
                seed=100 + fold_i * 19 + s_i * 7,
            )
            p_live, a_live = predict_quarter(m, X_tensor, adj_mask, edge_feat, live_qi, device=device, window=4)
            gat_seed_preds.append(p_live)
            gat_seed_attns.append(a_live)

        gat_mat = np.mean(gat_seed_preds, axis=0)
        oof_attn_sum += np.mean(gat_seed_attns, axis=0) / 5.0

        # 3. 50/50 E3 Ensemble blend
        blend_q10, blend_q50, blend_q90 = enforce_non_crossing(
            0.5 * cb_mat[:, 0] + 0.5 * gat_mat[:, 0],
            0.5 * cb_mat[:, 1] + 0.5 * gat_mat[:, 1],
            0.5 * cb_mat[:, 2] + 0.5 * gat_mat[:, 2],
        )
        blend_mat = np.vstack([blend_q10, blend_q50, blend_q90]).T
        fold_preds_all[fold_i] = blend_mat

        # Record strict out-of-hex live predictions for hexes held out in this fold
        for h in val_hex_set:
            oof_live_preds[h2i[h]] = blend_mat[h2i[h]]

        # Collect unbiased out-of-hex 2026Q3 calibration residuals for CQR
        val_26 = val_obs[val_obs["quarter"] == live_q]
        if not val_26.empty:
            v_idx = val_26["h3_id"].map(h2i).to_numpy(dtype=np.int64)
            cal_y.append(val_26["log_price"].to_numpy(dtype=float))
            cal_q10.append(blend_mat[v_idx, 0])
            cal_q50.append(blend_mat[v_idx, 1])
            cal_q90.append(blend_mat[v_idx, 2])
            cal_corrs.append(val_26["corridor"].to_numpy())

        print(f"  Completed out-of-hex CV fold {fold_i + 1}/5 (held-out hexes: {len(val_hex_set)})")

    # Fill hexes never observed in any snapshot with the full 5-fold ensemble mean
    mean_5fold = np.mean(fold_preds_all, axis=0)
    unseen_mask = np.isnan(oof_live_preds[:, 1])
    final_raw = oof_live_preds.copy()
    final_raw[unseen_mask] = mean_5fold[unseen_mask]

    # Calibrate 80% conformal interval strictly from out-of-hex 2026Q3 residuals
    y_cal = np.concatenate(cal_y)
    q10_cal = np.concatenate(cal_q10)
    q50_cal = np.concatenate(cal_q50)
    q90_cal = np.concatenate(cal_q90)
    q_hat = fit_conformal_cqr(y_cal, q10_cal, q90_cal, alpha=0.20)

    c10, c50, c90 = apply_conformal_cqr(final_raw[:, 0], final_raw[:, 1], final_raw[:, 2], q_hat)
    cal_c10, cal_c50, cal_c90 = apply_conformal_cqr(q10_cal, q50_cal, q90_cal, q_hat)

    cv_eval = evaluate_avm_predictions(
        pd.DataFrame({
            "quarter": live_q,
            "corridor": np.concatenate(cal_corrs),
            "y_true": y_cal,
            "q10": cal_c10,
            "q50": cal_c50,
            "q90": cal_c90,
        })
    )
    print(f"\nLive Out-of-Hex 2026Q3 E3 Audit (n={len(y_cal)}, CQR q_hat={q_hat:+.4f}):")
    print(
        f"  Spearman={cv_eval['spearman_all']:.4f} | Within-Corr={cv_eval['within_corr_rho']:.4f} | "
        f"R2={cv_eval['r2_log']:.4f} | MdAPE={cv_eval['mdape_pct']:.2f}% | "
        f"Hit@15%={cv_eval['hit_15_pct']:.1f}% | Cov@80%={cv_eval['coverage_80']:.4f}"
    )

    # Assemble rich 209-hex serving table
    snaps = pd.read_parquet("data/processed/market_snapshots.parquet")
    s26 = snaps[snaps["quarter"] == live_q].set_index("h3_id")
    causal_df = pd.read_parquet("artifacts/predictions/causal_uplift_2026q3.parquet").set_index("h3_id")
    loc_labels = build_hex_locality_labels()

    out = live_panel[[
        "h3_id", "corridor", "lat", "lon", "quarter",
        "rent_per_sqft", "gross_rental_yield",
        "pop_density_per_km2", "elev_mean_m", "flood_risk_index",
        "cum_projects", "active_projects", "extension_rate", "liquidity_risk_score",
        "dist_nearest_open_infra_km", "dist_nearest_uc_infra_km",
        "infra_operational_score", "infra_pipeline_score",
        "avg_hub_commute_min", "commute_time_saved_min",
        "tt_bkc_min", "tt_thane_wagle_min", "tt_airoli_it_min", "tt_belapur_cbd_min", "tt_nmia_ulwe_min",
        "cnn_pred_delta_ndbi", "ndbi_mean", "ndvi_mean", "viirs_rad_mean", "viirs_rad_yoy_growth",
    ]].copy()

    out["locality_label"] = out["h3_id"].map(loc_labels).fillna(out["corridor"].str.replace("_", " ").str.title())
    out["obs_price_sqft"] = out["h3_id"].map(s26["price_per_sqft"])
    out["obs_tier"] = out["h3_id"].map(s26["observed_tier"]).fillna("unobserved")
    out["sy_yoy_2026_pct"] = (out["h3_id"].map(s26["sy_yoy_2026"]) * 100.0).round(2)

    out["fair_log_q10"] = np.round(c10, 4)
    out["fair_log_q50"] = np.round(c50, 4)
    out["fair_log_q90"] = np.round(c90, 4)
    out["fair_q10_sqft"] = np.round(np.exp(c10), 0)
    out["fair_q50_sqft"] = np.round(np.exp(c50), 0)
    out["fair_q90_sqft"] = np.round(np.exp(c90), 0)
    out["uncertainty_width_pct"] = np.round(((out["fair_q90_sqft"] - out["fair_q10_sqft"]) / out["fair_q50_sqft"]) * 100.0, 1)

    obs_px = out["obs_price_sqft"].to_numpy(dtype=float)
    out["value_gap_pct"] = np.where(np.isfinite(obs_px) & (obs_px > 0), np.round((out["fair_q50_sqft"] / obs_px - 1.0) * 100.0, 2), np.nan)
    out["causal_commute_uplift_pct"] = out["h3_id"].map(causal_df["causal_commute_uplift_pct"]).fillna(0.0)

    # Flag hexes in the unpriced completion re-rating window (within 4km of UC infra, >3km from open transit)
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

    # Save top-3 GATv2 neighbor spillovers with human-readable labels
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

    print(f"\nSaved live 209-hex E3 serving table -> {out_path}")
    print("\nInvestment Tier Breakdown across 209 MMR Hexes:")
    print(out["investment_tier"].value_counts().to_string())
    print("\nTop 10 Undervalued + Catalyst Opportunities (Observed Hexes Only):")
    top10 = (
        out[out["obs_price_sqft"].notna()]
        .sort_values("screening_score", ascending=False)
        .head(10)[["h3_id", "corridor", "locality_label", "obs_price_sqft", "fair_q50_sqft", "value_gap_pct", "causal_commute_uplift_pct", "flood_risk_index", "screening_score", "investment_tier"]]
    )
    print(top10.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export live 209-hex E3 Ensemble (GATv2 + CatBoost + CQR) scores for API serving.")
    parser.add_argument("--seeds-per-fold", type=int, default=2, help="GATv2 inner seeds per CV fold")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    args = parser.parse_args()
    export_live_e3(args)