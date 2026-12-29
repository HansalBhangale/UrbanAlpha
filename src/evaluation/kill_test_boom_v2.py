import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd
import geopandas as gpd
import torch
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from src.models.tabular import build_avm_dataset, get_physical_feature_groups, load_config
from src.models.st_gnn import build_dynamic_graph_tensors
from src.models.boom_engine import (
    attach_physical_boom_targets,
    engineer_pre_boom_features,
    fit_predict_regressor,
)
from src.models.boom_engine_v2 import (
    COUNTERFACTUAL_EXCLUDE,
    SmoothE3CounterfactualAVM,
    eval_backtest_signal,
    q_str_to_int,
    simulate_causal_future_state_and_graph,
)


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Rank-based partial correlation of x and y controlling linearly for confounder z."""
    rx = pd.Series(x).rank().to_numpy(dtype=float)
    ry = pd.Series(y).rank().to_numpy(dtype=float)
    rz = pd.Series(z).rank().to_numpy(dtype=float)
    rz = (rz - rz.mean()) / (rz.std() + 1e-12)
    rx_res = rx - np.dot(rx - rx.mean(), rz) / len(rz) * rz
    ry_res = ry - np.dot(ry - ry.mean(), rz) / len(rz) * rz
    return float(spearmanr(rx_res, ry_res).statistic)


def main():
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hex_gdf = gpd.read_parquet(cfg["paths"]["hexes_parquet"])
    infra_events = pd.read_parquet(cfg["paths"]["infra_events_parquet"])
    snaps = pd.read_parquet("data/processed/market_snapshots.parquet")
    panel, avm_df = build_avm_dataset(cfg)

    groups = get_physical_feature_groups(panel)
    sat_emb_cols = groups["sat_emb_raw"]
    dyn_tt_cols = [c for c in ["tt_bkc_min", "tt_thane_wagle_min", "tt_airoli_it_min", "tt_belapur_cbd_min", "tt_nmia_ulwe_min"] if c in panel.columns]
    full_op_feats = list(dict.fromkeys(
        [c for c in (groups["demo_rera"] + groups["infra"] + groups["sat_summary"] + dyn_tt_cols) if c not in COUNTERFACTUAL_EXCLUDE]
    ))
    strict_2022_feats = [
        c for c in full_op_feats
        if not c.startswith("road_") and not c.startswith("osm_") and not c.startswith("nbr1_osm_") and not c.startswith("nbr1_road_")
        and c not in {"dist_nearest_rail_km", "dist_nearest_mall_km", "dist_nearest_office_km"}
    ]

    df_feat, boom_feats = engineer_pre_boom_features(panel)
    s1_feats_strict = list(dict.fromkeys(strict_2022_feats + boom_feats))

    hex_ids = sorted(panel["h3_id"].unique().tolist())
    quarters = sorted(panel["quarter"].unique().tolist())
    q2i = {q: i for i, q in enumerate(quarters)}
    h2i = {h: i for i, h in enumerate(hex_ids)}
    adj_mask, edge_feat = build_dynamic_graph_tensors(cfg, hex_ids, quarters)

    d8 = attach_physical_boom_targets(df_feat, horizon_q=8)
    q_22_idx = q_str_to_int("2022Q3")
    tr_s1_22 = d8[(d8["fwd_realized_q_idx_8q"] <= q_22_idx) & d8["boom_composite_8q"].notna()].copy()
    orig_22 = df_feat[df_feat["quarter"] == "2022Q3"].sort_values("h3_id").reset_index(drop=True)
    tr_avm_22 = avm_df[avm_df["quarter"].isin(["2021Q2", "2022Q3"])].copy()

    # Check training variance of operational infra features in 2021Q2 + 2022Q3
    print("=== 0. TRAINING VARIANCE CHECK IN 2021Q2 + 2022Q3 (Checking StandardScaler Blowup) ===")
    for col in ["infra_operational_score", "dist_nearest_open_infra_km", "commute_time_saved_min", "avg_hub_commute_min"]:
        s = tr_avm_22[col]
        print(f"  {col:28s}: min={s.min():.3f}, max={s.max():.3f}, std={s.std():.4f}, nunique={s.nunique()}")

    p_ndbi_22 = fit_predict_regressor("catboost", tr_s1_22, orig_22, s1_feats_strict, "fwd_d_ndbi_8q")
    p_viirs_22 = fit_predict_regressor("catboost", tr_s1_22, orig_22, s1_feats_strict, "fwd_d_viirs_8q")
    p_rera_22 = fit_predict_regressor("catboost", tr_s1_22, orig_22, s1_feats_strict, "fwd_d_rera_8q")

    qi_22 = q2i["2022Q3"]
    fut_26, adj_fut_26, edge_fut_26, _ = simulate_causal_future_state_and_graph(
        orig_22, infra_events, hex_gdf, adj_mask[qi_22], edge_feat[qi_22],
        hex_ids, "2022Q3", 16, p_ndbi_22, p_viirs_22, p_rera_22, phys_scale=1.5,
    )

    # A. Replicate v2.1 IN-SAMPLE AVM
    e3_ins = SmoothE3CounterfactualAVM(strict_2022_feats, sat_emb_cols, device=device, gat_seeds=3)
    e3_ins.fit(panel, tr_avm_22, hex_ids, quarters, adj_mask, edge_feat, train_quarters=["2021Q2", "2022Q3"])
    v_now_ins = e3_ins.predict_state(orig_22, "2022Q3", adj_mask[qi_22], edge_feat[qi_22], is_future_step=False)
    v_fut_ins = e3_ins.predict_state(fut_26, "2022Q3", adj_fut_26, edge_fut_26, is_future_step=True)

    # B. STRICT OUT-OF-HEX (5-fold GroupKFold) AVM: hex i's 2022Q3 price is NEVER in training when predicting hex i
    gkf = GroupKFold(n_splits=5)
    v_now_ooh = {k: np.full(len(hex_ids), np.nan) for k in ("trees", "gatv2", "e3")}
    v_fut_ooh = {k: np.full(len(hex_ids), np.nan) for k in ("trees", "gatv2", "e3")}
    for tr_idx, val_idx in gkf.split(tr_avm_22, groups=tr_avm_22["h3_id"]):
        tr_sub = tr_avm_22.iloc[tr_idx].copy()
        val_hexes = set(tr_avm_22.iloc[val_idx]["h3_id"])
        m_fold = SmoothE3CounterfactualAVM(strict_2022_feats, sat_emb_cols, device=device, gat_seeds=2)
        m_fold.fit(panel, tr_sub, hex_ids, quarters, adj_mask, edge_feat, train_quarters=["2021Q2", "2022Q3"])
        pn = m_fold.predict_state(orig_22, "2022Q3", adj_mask[qi_22], edge_feat[qi_22], is_future_step=False)
        pf = m_fold.predict_state(fut_26, "2022Q3", adj_fut_26, edge_fut_26, is_future_step=True)
        for h in val_hexes:
            idx = h2i[h]
            for k in ("trees", "gatv2", "e3"):
                v_now_ooh[k][idx] = pn[k][idx]
                v_fut_ooh[k][idx] = pf[k][idx]

    s22 = snaps[snaps["quarter"] == "2022Q3"].set_index("h3_id")
    s26 = snaps[snaps["quarter"] == "2026Q3"].set_index("h3_id")

    bt = orig_22[["h3_id", "corridor"]].copy()
    bt["p22"] = bt["h3_id"].map(s22["price_per_sqft"])
    bt["p26"] = bt["h3_id"].map(s26["price_per_sqft"])
    bt["t22"] = bt["h3_id"].map(s22["observed_tier"])
    bt["t26"] = bt["h3_id"].map(s26["observed_tier"])
    bt["log_p22"] = np.log(bt["p22"])
    bt["neg_log_p22"] = -bt["log_p22"]
    bt["ret_4y"] = ((bt["p26"] / bt["p22"]) - 1.0) * 100.0

    for tag, vn, vf in [("ins", v_now_ins, v_fut_ins), ("ooh", v_now_ooh, v_fut_ooh)]:
        for k in ("trees", "gatv2", "e3"):
            bt[f"vnow_{tag}_{k}"] = vn[k]
            bt[f"vfut_{tag}_{k}"] = vf[k]
            bt[f"rerate_{tag}_{k}"] = (np.exp(vf[k] - vn[k]) - 1.0) * 100.0

    obs = bt.dropna(subset=["ret_4y", "rerate_ooh_e3"]).copy()
    exact = obs[(obs["t22"] == "exact_hex") & (obs["t26"] == "exact_hex")].copy()

    print("\n=== 1. COMPRESSION & BOUNCE DIAGNOSTICS (All Observed n=%d) ===" % len(obs))
    for tag in ("ins", "ooh"):
        for k in ("trees", "gatv2", "e3"):
            sn = obs[f"vnow_{tag}_{k}"].std()
            sf = obs[f"vfut_{tag}_{k}"].std()
            c_vnow = spearmanr(obs[f"rerate_{tag}_{k}"], -obs[f"vnow_{tag}_{k}"]).statistic
            c_p22 = spearmanr(obs[f"rerate_{tag}_{k}"], obs["neg_log_p22"]).statistic
            fit_p22 = spearmanr(obs[f"vnow_{tag}_{k}"], obs["log_p22"]).statistic
            print(
                f"  [{tag.upper()} | {k:5s}] std(v_now)={sn:.3f} -> std(v_fut)={sf:.3f} | "
                f"corr(v_now,logP22)={fit_p22:+.3f} | corr(rerate,-v_now)={c_vnow:+.3f} | corr(rerate,-logP22)={c_p22:+.3f}"
            )

    print("\n=== 2. KILL-TEST: NAIVE -log(P22) BOUNCE vs IN-SAMPLE vs STRICT OUT-OF-HEX (2022Q3 -> 2026Q3) ===")
    for sub_name, sub in [(f"All Observed (n={len(obs)})", obs), (f"Strict exact_both (n={len(exact)})", exact)]:
        print(f"\n  [{sub_name}]")
        candidates = [
            ("PURE BOUNCE (-log_p22)", "neg_log_p22"),
            ("In-Sample E3 Re-Rating (v2.1)", "rerate_ins_e3"),
            ("OUT-OF-HEX Trees Re-Rating", "rerate_ooh_trees"),
            ("OUT-OF-HEX GATv2 Re-Rating", "rerate_ooh_gatv2"),
            ("OUT-OF-HEX E3 Re-Rating", "rerate_ooh_e3"),
        ]
        for label, col in candidates:
            m = eval_backtest_signal(sub, col)
            p_rho = partial_spearman(sub[col].to_numpy(), sub["ret_4y"].to_numpy(), sub["log_p22"].to_numpy())
            print(
                f"    {label:30s} | All={m['spearman_all']:+.4f} | Within={m['within_corr_rho']:+.4f} | "
                f"Partial(|logP22)={p_rho:+.4f} | Spread={m['spread_pp']:+.1f}pp | BeatMed={m['top_q_beat_med_pct']:.0f}%"
            )

    # C. ZERO-OVERLAP TEST: Predict 2024Q2 -> 2026Q3 using the <=2022Q3 AVM (ZERO exposure to p24 OR p26!)
    print("\n=== 3. DOUBLE-BLIND ZERO-OVERLAP TEST: AVM(<=2022Q3) -> 2024Q2..2026Q3 Return ===")
    orig_24 = df_feat[df_feat["quarter"] == "2024Q2"].sort_values("h3_id").reset_index(drop=True)
    qi_24 = q2i["2024Q2"]
    q_24_idx = q_str_to_int("2024Q2")
    tr_s1_24 = d8[(d8["fwd_realized_q_idx_8q"] <= q_24_idx) & d8["boom_composite_8q"].notna()].copy()
    p_ndbi_24 = fit_predict_regressor("catboost", tr_s1_24, orig_24, s1_feats_strict, "fwd_d_ndbi_8q")
    p_viirs_24 = fit_predict_regressor("catboost", tr_s1_24, orig_24, s1_feats_strict, "fwd_d_viirs_8q")
    p_rera_24 = fit_predict_regressor("catboost", tr_s1_24, orig_24, s1_feats_strict, "fwd_d_rera_8q")

    fut_26_from_24, adj_f26, edge_f26, _ = simulate_causal_future_state_and_graph(
        orig_24, infra_events, hex_gdf, adj_mask[qi_24], edge_feat[qi_24],
        hex_ids, "2024Q2", 9, p_ndbi_24, p_viirs_24, p_rera_24, phys_scale=1.125,
    )
    v_24_now = e3_ins.predict_state(orig_24, "2024Q2", adj_mask[qi_24], edge_feat[qi_24], is_future_step=False)
    v_24_fut = e3_ins.predict_state(fut_26_from_24, "2024Q2", adj_f26, edge_f26, is_future_step=True)

    s24 = snaps[snaps["quarter"] == "2024Q2"].set_index("h3_id")
    bt24 = orig_24[["h3_id", "corridor"]].copy()
    bt24["p24"] = bt24["h3_id"].map(s24["price_per_sqft"])
    bt24["p26"] = bt24["h3_id"].map(s26["price_per_sqft"])
    bt24["ret_2y"] = ((bt24["p26"] / bt24["p24"]) - 1.0) * 100.0
    for k in ("trees", "gatv2", "e3"):
        bt24[f"rerate_{k}"] = (np.exp(v_24_fut[k] - v_24_now[k]) - 1.0) * 100.0

    obs24 = bt24.dropna(subset=["ret_2y"]).copy()
    for label, col in [
        ("Double-Blind Trees (24->26)", "rerate_trees"),
        ("Double-Blind GATv2 (24->26)", "rerate_gatv2"),
        ("Double-Blind E3 (24->26)", "rerate_e3"),
    ]:
        m = eval_backtest_signal(obs24, col, y_col="ret_2y")
        p_rho = partial_spearman(obs24[col].to_numpy(), obs24["ret_2y"].to_numpy(), np.log(obs24["p24"].to_numpy()))
        print(
            f"  {label:30s} (n={len(obs24)}) | All={m['spearman_all']:+.4f} | Within={m['within_corr_rho']:+.4f} | "
            f"Partial(|logP24)={p_rho:+.4f} | Spread={m['spread_pp']:+.1f}pp"
        )


if __name__ == "__main__":
    main()