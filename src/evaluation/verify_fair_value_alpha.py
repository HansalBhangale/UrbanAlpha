import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from catboost import CatBoostRegressor

from src.models.tabular import get_feature_groups, _detect_cat_cols, load_config


PRICE_COLS = {
    "price_per_sqft", "rent_per_sqft", "gross_rental_yield",
    "price_to_corridor_ratio", "price_to_mmr_ratio", "corridor_rel_ratio",
    "price_ret_1q_lag", "price_ret_4q_lag", "rent_ret_4q_lag", "price_vol_4q_lag",
    "official_index_lag1", "official_yoy_lag1",
}


def eval_fair_value(tr_df, te_df, feats, label):
    X_tr = tr_df[feats].copy()
    X_te = te_df[feats].copy()
    cat_cols = _detect_cat_cols(X_tr, feats)
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype(str).astype(object)
        X_te[c] = X_te[c].astype(str).astype(object)

    y_tr = tr_df["log_price"].to_numpy(dtype=float)
    y_te = te_df["log_price"].to_numpy(dtype=float)

    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=300,
        learning_rate=0.04,
        depth=4,
        l2_leaf_reg=12.0,
        random_seed=42,
        verbose=False,
    )
    model.fit(X_tr, y_tr, cat_features=cat_cols)
    pred = model.predict(X_te)

    rho_all = spearmanr(pred, y_te).statistic
    mae_log = float(np.mean(np.abs(pred - y_te)))
    mdape = float(np.median(np.abs(np.exp(pred) - np.exp(y_te)) / np.exp(y_te))) * 100.0
    r2 = 1.0 - float(np.sum((y_te - pred) ** 2) / np.sum((y_te - np.mean(y_te)) ** 2))

    # Within-corridor average Spearman (proves micro-market ranking, not just corridor averages)
    tmp = pd.DataFrame({"corridor": te_df["corridor"].to_numpy(), "pred": pred, "y": y_te})
    within_rhos = []
    for _, grp in tmp.groupby("corridor"):
        if len(grp) >= 6:
            r = spearmanr(grp["pred"], grp["y"]).statistic
            if np.isfinite(r):
                within_rhos.append(r)
    within_rho = float(np.mean(within_rhos)) if within_rhos else np.nan

    print(
        f"  {label:30s} | feats={len(feats):2d} | rho_all={rho_all:+.4f} | "
        f"within_corr_rho={within_rho:+.4f} | R2={r2:+.3f} | MdAPE={mdape:5.1f}% | logMAE={mae_log:.4f}"
    )
    return model, pred


def main():
    cfg = load_config()
    panel = pd.read_parquet(cfg["paths"]["master_panel_parquet"])
    snaps = pd.read_parquet("data/processed/market_snapshots.parquet")
    groups = get_feature_groups(panel)

    base_phys = [c for c in groups["market_rera_demo"] if c not in PRICE_COLS]
    infra_feats = groups["infra"]
    sat_feats = groups["satellite"]

    # Ablation sets — ALL strictly zero-price physical features
    ablations = [
        ("E1_rera_demo_coords", base_phys),
        ("E1b_plus_infra_graph", base_phys + infra_feats),
        ("E2_full_plus_sat_cnn", base_phys + infra_feats + sat_feats),
        ("E4_no_infra_with_sat", base_phys + sat_feats),
        # Strict spatial-generalization set: drop lat/lon/corridor so model must learn pure physical signals
        ("E5_pure_phys_no_geo_id", [c for c in (base_phys + infra_feats + sat_feats) if c not in {"corridor", "lat", "lon"}]),
    ]

    obs = snaps[snaps["observed_tier"] != "unobserved"][["h3_id", "quarter", "price_per_sqft", "observed_tier"]].copy()
    obs["log_price"] = np.log(obs["price_per_sqft"])
    df = panel.merge(obs[["h3_id", "quarter", "log_price", "observed_tier"]], on=["h3_id", "quarter"], how="inner")
    df = df[df["has_sat_emb"]].copy()

    print("=== 1. FAIR-VALUE ABLATION: Train 2022Q3 (n=128) -> OOS Test 2024Q2 Makaan (n=183) ===")
    tr_22 = df[df["quarter"] == "2022Q3"].copy()
    te_24 = df[df["quarter"] == "2024Q2"].copy()
    preds_24 = {}
    for name, feats in ablations:
        _, preds_24[name] = eval_fair_value(tr_22, te_24, feats, name)

    print("\n=== 2. FAIR-VALUE ABLATION: Train 2022Q3+2024Q2 (n=311) -> OOS Test 2026Q3 SquareYards (n=128) ===")
    tr_22_24 = df[df["quarter"].isin(["2022Q3", "2024Q2"])].copy()
    te_26 = df[df["quarter"] == "2026Q3"].copy()
    for name, feats in ablations:
        eval_fair_value(tr_22_24, te_26, feats, name)

    print("\n=== 3. UNSEEN CORRIDOR GENERALIZATION (Leave-One-Corridor-Out on 2024Q2 -> 2026Q3, NO corridor/lat/lon) ===")
    pure_feats = [c for c in (base_phys + infra_feats + sat_feats) if c not in {"corridor", "lat", "lon"}]
    for holdout in ["thane", "navi_mumbai", "panvel", "kalyan_dombivli", "vasai_virar"]:
        tr_g = tr_22_24[tr_22_24["corridor"] != holdout]
        te_g = te_26[te_26["corridor"] == holdout]
        if len(te_g) >= 8:
            eval_fair_value(tr_g, te_g, pure_feats, f"Unseen: {holdout}")

    print("\n=== 4. BOUNCE-FREE MISPRICING & CATALYST ALPHA TESTS ===")
    te_24 = te_24.copy()
    te_24["fair_log_p_24"] = preds_24["E2_full_plus_sat_cnn"]
    te_24["value_gap_24"] = te_24["fair_log_p_24"] - te_24["log_price"]

    # Test A: Does 2024 Value Gap predict independent Square Yards 2025Q3->2026Q3 YoY?
    sy_map = snaps[snaps["quarter"] == "2026Q3"].set_index("h3_id")["sy_yoy_2026"].dropna()
    m_a = te_24[te_24["h3_id"].isin(sy_map.index)].copy()
    m_a["sy_yoy_2026"] = m_a["h3_id"].map(sy_map)
    rho_a = spearmanr(m_a["value_gap_24"], m_a["sy_yoy_2026"]).statistic
    print(f"  Test A (ValueGap_2024 -> SY single-portal YoY 2026) : n={len(m_a):3d} | Spearman={rho_a:+.4f}")

    # Test B: Does Prior-Portal Value Gap (FairVal_2024 - Price_2022) predict 2024Q2->2026Q3 return?
    px_22 = snaps[(snaps["quarter"] == "2022Q3") & (snaps["observed_tier"] != "unobserved")].set_index("h3_id")["price_per_sqft"]
    m_b = te_24[te_24["h3_id"].isin(px_22.index) & te_24["target_net_total_ret_8q"].notna()].copy()
    m_b["value_gap_clean_22"] = m_b["fair_log_p_24"] - np.log(m_b["h3_id"].map(px_22))
    rho_b = spearmanr(m_b["value_gap_clean_22"], m_b["target_net_total_ret_8q"]).statistic
    print(f"  Test B (FairVal_24 - Price_22 -> 24Q2-26Q3 ret)     : n={len(m_b):3d} | Spearman={rho_b:+.4f}")

    # Test C: Individual physical catalyst correlations with single-portal sy_yoy_2026
    print("\n  Single-feature Spearman vs single-portal sy_yoy_2026 (n=77):")
    sy_panel = panel[(panel["quarter"] == "2025Q3") & panel["sy_yoy_2026"].notna()].copy()
    catalysts = [
        "infra_pipeline_score", "infra_operational_score", "commute_time_saved_min",
        "cnn_pred_delta_ndbi", "viirs_rad_yoy_growth", "launch_velocity_yoy",
        "extension_rate", "liquidity_risk_score", "flood_risk_index",
    ]
    for col in catalysts:
        if col in sy_panel.columns:
            sub = sy_panel[[col, "sy_yoy_2026"]].dropna()
            if len(sub) >= 15 and sub[col].nunique() > 2:
                r = spearmanr(sub[col], sub["sy_yoy_2026"]).statistic
                print(f"    {col:26s}: rho={r:+.4f} (n={len(sub)})")


if __name__ == "__main__":
    main()