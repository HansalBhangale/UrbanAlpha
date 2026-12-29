import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.models.tabular import build_avm_dataset, get_physical_feature_groups, load_config
from src.models.boom_engine import (
    attach_physical_boom_targets,
    engineer_pre_boom_features,
    fit_avm_ensemble,
    fit_predict_regressor,
    simulate_future_physical_state,
)


def main():
    cfg = load_config()
    panel, avm_df = build_avm_dataset(cfg)
    groups = get_physical_feature_groups(panel)
    pure_base = groups["demo_rera"] + groups["infra"] + groups["sat_summary"]
    sat_emb_cols = groups["sat_emb_raw"]

    df_feat, boom_feats = engineer_pre_boom_features(panel)
    base_no_macro = [c for c in pure_base if c not in {"official_index_lag1", "official_yoy_lag1"}]
    s1_feats = list(dict.fromkeys(base_no_macro + boom_feats))

    d8 = attach_physical_boom_targets(df_feat, horizon_q=8)
    q_2022q3 = int(df_feat.loc[df_feat["quarter"] == "2022Q3", "quarter_idx"].iloc[0])
    tr_s1 = d8[(d8["fwd_realized_q_idx_8q"] <= q_2022q3) & d8["boom_composite_8q"].notna()].copy()
    orig_22 = df_feat[df_feat["quarter"] == "2022Q3"].sort_values("h3_id").reset_index(drop=True)

    p_ndbi = fit_predict_regressor("catboost", tr_s1, orig_22, s1_feats, "fwd_d_ndbi_8q")
    p_viirs = fit_predict_regressor("catboost", tr_s1, orig_22, s1_feats, "fwd_d_viirs_8q")
    p_rera = fit_predict_regressor("catboost", tr_s1, orig_22, s1_feats, "fwd_d_rera_8q")

    tr_avm = avm_df[avm_df["quarter"].isin(["2021Q2", "2022Q3"])].copy()
    avm_fn = fit_avm_ensemble(tr_avm, pure_base, sat_emb_cols)

    v_now = avm_fn(orig_22)
    # Decompose Stage 2 Structural Re-Rating into: (a) Physical-only shift vs (b) Infra-commissioning-only shift
    fut_phys_only = orig_22.copy()
    fut_phys_only["ndbi_mean"] = np.clip(fut_phys_only["ndbi_mean"].fillna(0.0) + p_ndbi * 1.5, -0.5, 0.5)
    fut_phys_only["viirs_rad_mean"] = np.expm1(np.clip(np.log1p(fut_phys_only["viirs_rad_mean"].clip(lower=0.0).fillna(0.0)) + p_viirs * 1.5, 0.0, 5.5))
    add_proj = np.maximum(np.expm1(np.clip(p_rera, 0.0, 4.5)) * 1.5, 0.0)
    fut_phys_only["cum_projects"] = fut_phys_only["cum_projects"].fillna(0.0) + add_proj

    fut_both = simulate_future_physical_state(orig_22, p_ndbi, p_viirs, p_rera, horizon_scale=1.5)
    fut_infra_only = simulate_future_physical_state(orig_22, np.zeros_like(p_ndbi), np.zeros_like(p_viirs), np.zeros_like(p_rera), horizon_scale=1.0)

    snaps = pd.read_parquet("data/processed/market_snapshots.parquet")
    s22 = snaps[snaps["quarter"] == "2022Q3"].set_index("h3_id")
    s26 = snaps[snaps["quarter"] == "2026Q3"].set_index("h3_id")

    bt = orig_22[["h3_id", "corridor", "commute_time_saved_min", "infra_pipeline_score"]].copy()
    bt["rerate_both"] = (np.exp(avm_fn(fut_both) - v_now) - 1.0) * 100.0
    bt["rerate_phys_only"] = (np.exp(avm_fn(fut_phys_only) - v_now) - 1.0) * 100.0
    bt["rerate_infra_only"] = (np.exp(avm_fn(fut_infra_only) - v_now) - 1.0) * 100.0
    bt["p22"] = bt["h3_id"].map(s22["price_per_sqft"])
    bt["p26"] = bt["h3_id"].map(s26["price_per_sqft"])
    bt["t22"] = bt["h3_id"].map(s22["observed_tier"])
    bt["t26"] = bt["h3_id"].map(s26["observed_tier"])
    bt["ret_4y"] = ((bt["p26"] / bt["p22"]) - 1.0) * 100.0

    obs = bt.dropna(subset=["ret_4y"]).copy()
    exact = obs[(obs["t22"] == "exact_hex") & (obs["t26"] == "exact_hex")].copy()

    print("=== 1. DECOMPOSITION OF BLIND 4-YEAR PRICE SIGNAL (2022Q3 -> 2026Q3) ===")
    for sub_name, sub in [("All Observed (n=110)", obs), (f"Strict exact_both (n={len(exact)})", exact)]:
        print(f"\n  [{sub_name}]")
        for col in ["rerate_both", "rerate_infra_only", "rerate_phys_only"]:
            rho_all = spearmanr(sub[col], sub["ret_4y"]).statistic
            # Demean both score and return within corridor to isolate pure micro-market selection
            s_dm = sub[col] - sub.groupby("corridor")[col].transform("mean")
            y_dm = sub["ret_4y"] - sub.groupby("corridor")["ret_4y"].transform("mean")
            rho_within = spearmanr(s_dm, y_dm).statistic
            s_ord = sub.sort_values(col, ascending=False)
            qn = max(len(s_ord) // 4, 1)
            spread = float(s_ord.head(qn)["ret_4y"].median() - s_ord.tail(qn)["ret_4y"].median())
            print(f"    {col:20s} | All rho={rho_all:+.4f} | Within-Corr rho={rho_within:+.4f} | Top-Bot Spread={spread:+.1f}pp")

    print("\n=== 2. CORRIDOR BREAKDOWN OF PREDICTED RE-RATING vs ACTUAL 4Y RETURN ===")
    corr_tbl = obs.groupby("corridor").agg(
        n=("h3_id", "count"),
        med_rerate=("rerate_both", "median"),
        med_ret_4y=("ret_4y", "median"),
        within_rho=("rerate_both", lambda s: float(spearmanr(s, obs.loc[s.index, "ret_4y"]).statistic) if len(s) >= 6 else np.nan),
    ).round(3)
    print(corr_tbl.to_string())


if __name__ == "__main__":
    main()