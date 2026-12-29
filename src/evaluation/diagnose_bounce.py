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


PRICE_LEAK_COLS = {
    "price_per_sqft", "rent_per_sqft", "gross_rental_yield",
    "price_to_corridor_ratio", "price_to_mmr_ratio", "corridor_rel_ratio",
    "price_ret_1q_lag", "price_ret_4q_lag", "rent_ret_4q_lag", "price_vol_4q_lag",
}


def fit_eval(tr_df, te_df, feats, y_tr_col, y_te_col, label):
    X_tr = tr_df[feats].copy()
    X_te = te_df[feats].copy()
    cat_cols = _detect_cat_cols(X_tr, feats)
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype(str).astype(object)
        X_te[c] = X_te[c].astype(str).astype(object)

    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=250,
        learning_rate=0.035,
        depth=4,
        l2_leaf_reg=15.0,
        random_seed=42,
        verbose=False,
    )
    model.fit(X_tr, tr_df[y_tr_col].to_numpy(dtype=float), cat_features=cat_cols)
    pred = model.predict(X_te)
    y_te = te_df[y_te_col].to_numpy(dtype=float)
    rho = spearmanr(pred, y_te).statistic
    print(f"  {label:46s} | n_te={len(te_df):3d} | Spearman={rho:+.4f} | MAE={np.mean(np.abs(pred - y_te)):.4f}")
    return model, pred


def main():
    cfg = load_config()
    panel = pd.read_parquet(cfg["paths"]["master_panel_parquet"])
    groups = get_feature_groups(panel)

    all_feats = groups["market_rera_demo"] + groups["infra"] + groups["satellite"]
    phys_only_feats = [c for c in all_feats if c not in PRICE_LEAK_COLS]

    valid_8q = panel[panel["target_net_total_ret_8q"].notna() & panel["has_sat_emb"]].copy()
    tr = valid_8q[valid_8q["quarter"].isin(["2021Q2", "2022Q3"])].copy()
    te_24 = valid_8q[valid_8q["quarter"] == "2024Q2"].copy()
    te_sy = panel[(panel["quarter"] == "2025Q3") & panel["target_net_total_ret_4q"].notna() & panel["has_sat_emb"]].copy()

    print("=== 1. TOP 12 FEATURE IMPORTANCES OF FULL E2 MODEL (Checking for Bounce Dominance) ===")
    m_full, _ = fit_eval(tr, te_24, all_feats, "target_net_total_ret_8q", "target_net_total_ret_8q", "Full E2 (with origin price) -> 2024Q2->2026Q3")
    imp = pd.Series(m_full.get_feature_importance(), index=all_feats).sort_values(ascending=False)
    for f, v in imp.head(12).items():
        tag = " <-- ORIGIN PRICE BOUNCE" if f in PRICE_LEAK_COLS else ""
        print(f"    {f:30s}: {v:6.2f}%{tag}")

    print("\n=== 2. PHYSICAL-ONLY ABLATION (Zero Origin Price Features: Sat CNN + Infra + MahaRERA + VIIRS/Flood) ===")
    m_phys, _ = fit_eval(tr, te_24, phys_only_feats, "target_net_total_ret_8q", "target_net_total_ret_8q", "Physical-Only -> 2024Q2->2026Q3 (all)")
    te_24_ex = te_24[te_24["target_snap_tier_8q"] == "exact_both"]
    fit_eval(tr, te_24_ex, phys_only_feats, "target_net_total_ret_8q", "target_net_total_ret_8q", "Physical-Only -> 2024Q2->2026Q3 (exact_both)")
    fit_eval(tr, te_sy, phys_only_feats, "target_net_total_ret_8q", "target_net_total_ret_4q", "Physical-Only -> 2025Q3->2026Q3 (SY single-portal)")

    print("\n=== 3. CAN PHYSICAL FEATURES PREDICT CROSS-SECTIONAL FAIR VALUE (log price_per_sqft)? ===")
    # Spatial valuation check: train on 2022Q3 log(price), test on 2024Q2 & 2026Q3 log(price)
    snaps = pd.read_parquet("data/processed/market_snapshots.parquet")
    s_obs = snaps[snaps["observed_tier"] != "unobserved"][["h3_id", "quarter", "price_per_sqft"]].copy()
    s_obs["log_price"] = np.log(s_obs["price_per_sqft"])
    p_val = panel.merge(s_obs[["h3_id", "quarter", "log_price"]], on=["h3_id", "quarter"], how="inner")
    p_val = p_val[p_val["has_sat_emb"]].copy()

    tr_val = p_val[p_val["quarter"] == "2022Q3"]
    te_val_24 = p_val[p_val["quarter"] == "2024Q2"]
    te_val_26 = p_val[p_val["quarter"] == "2026Q3"]
    fit_eval(tr_val, te_val_24, phys_only_feats, "log_price", "log_price", "Physical-Only Fair Value (2022Q3 -> 2024Q2)")
    fit_eval(p_val[p_val["quarter"] == "2024Q2"], te_val_26, phys_only_feats, "log_price", "log_price", "Physical-Only Fair Value (2024Q2 -> 2026Q3)")

    print("\n=== 4. WHY E0 (SY) & PANVEL GEO HOLDOUT RETURNED NaN ===")
    print("  2025Q3 price_ret_4q_lag unique values:", te_sy["price_ret_4q_lag"].nunique(),
          "| std:", round(float(te_sy["price_ret_4q_lag"].std()), 6))
    print("  Panvel 2024Q2 observed count:", int((te_24["corridor"] == "panvel").sum()),
          "| unique y_true:", int(te_24.loc[te_24["corridor"] == "panvel", "target_net_total_ret_8q"].nunique()))


if __name__ == "__main__":
    main()