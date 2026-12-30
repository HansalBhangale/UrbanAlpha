import sys
import json
import warnings
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostRegressor, Pool
import lightgbm as lgb

from src.models.tabular import (
    add_infold_sat_pca,
    build_avm_dataset,
    get_physical_feature_groups,
    load_config,
)
from src.models.st_gnn import build_dynamic_graph_tensors
from src.models.boom_engine import (
    attach_physical_boom_targets,
    engineer_pre_boom_features,
    fit_predict_regressor,
)
from src.models.boom_engine_v2 import (
    COUNTERFACTUAL_EXCLUDE,
    q_str_to_int,
    simulate_causal_future_state_and_graph,
)


BUCKET_META = [
    ("road_access", "Job-Hub Road Access"),
    ("transit_rail", "Transit & Rail Proximity"),
    ("urban_satellite", "Urban Density & Satellite Build-Out"),
    ("civic_commercial", "Civic & Commercial Ecosystem"),
    ("developer_supply", "Developer Supply & RERA Execution"),
    ("terrain_flood", "Terrain & Flood Profile"),
    ("spatial_spillover", "ST-GATv2 Spatial Spillover"),
]


def _feature_to_bucket(col: str) -> str:
    if col.startswith(("road_", "nbr1_road_", "tt_")) or col in {"avg_hub_commute_min", "commute_time_saved_min"}:
        return "road_access"
    if "infra" in col or "rail" in col:
        return "transit_rail"
    if col in {"elev_mean_m", "flood_risk_index"}:
        return "terrain_flood"
    if "osm_" in col or col in {"dist_nearest_mall_km", "dist_nearest_office_km"}:
        return "civic_commercial"
    if col.startswith(("sat_pca_", "cnn_", "ndbi", "ndvi", "viirs", "nbr1_ndbi", "nbr1_viirs")) or col == "pop_density_per_km2":
        return "urban_satellite"
    return "developer_supply"


def compute_ooh_grouped_shap(
    avm_df: pd.DataFrame,
    live_panel: pd.DataFrame,
    live_scores: pd.DataFrame,
    pure_base: list[str],
    sat_emb_cols: list[str],
    hex_ids: list[str],
) -> dict[str, dict]:
    """
    5-fold Out-of-Hex CatBoost TreeSHAP grouped into 6 plain-English physical buckets
    plus the exact ST-GATv2 spatial spillover delta so the waterfall reconciles to
    fair_q50_sqft to the exact rupee.
    """
    h2i = {h: i for i, h in enumerate(hex_ids)}
    n_hex = len(hex_ids)
    n_phys_buckets = 6
    phys_keys = [k for k, _ in BUCKET_META[:n_phys_buckets]]
    key2idx = {k: i for i, k in enumerate(phys_keys)}

    gkf = GroupKFold(n_splits=5)
    fold_bucket_shap = np.zeros((5, n_hex, n_phys_buckets), dtype=np.float64)
    fold_base_log = np.zeros((5, n_hex), dtype=np.float64)
    fold_pred_log = np.zeros((5, n_hex), dtype=np.float64)

    ooh_bucket_shap = np.full((n_hex, n_phys_buckets), np.nan, dtype=np.float64)
    ooh_base_log = np.full(n_hex, np.nan, dtype=np.float64)
    ooh_pred_log = np.full(n_hex, np.nan, dtype=np.float64)

    for fi, (tr_idx, val_idx) in enumerate(gkf.split(avm_df, groups=avm_df["h3_id"])):
        tr_obs = avm_df.iloc[tr_idx].copy()
        val_hexes = set(avm_df.iloc[val_idx]["h3_id"])

        tr_cb, live_cb, pca_cols = add_infold_sat_pca(tr_obs, live_panel, sat_emb_cols, n_components=6)
        feats = pure_base + pca_cols
        y_tr = tr_cb["log_price"].to_numpy(dtype=float)

        cb = CatBoostRegressor(
            loss_function="RMSE",
            iterations=320,
            learning_rate=0.04,
            depth=4,
            l2_leaf_reg=12.0,
            random_seed=42 + fi,
            verbose=False,
        )
        cb.fit(tr_cb[feats], y_tr)

        shap_mat = cb.get_feature_importance(Pool(live_cb[feats]), type="ShapValues")
        feat_shap = shap_mat[:, :-1]
        base_v = shap_mat[:, -1]
        pred_v = base_v + feat_shap.sum(axis=1)

        grouped = np.zeros((n_hex, n_phys_buckets), dtype=np.float64)
        for col_i, col_name in enumerate(feats):
            grouped[:, key2idx[_feature_to_bucket(col_name)]] += feat_shap[:, col_i]

        fold_bucket_shap[fi] = grouped
        fold_base_log[fi] = base_v
        fold_pred_log[fi] = pred_v

        for h in val_hexes:
            idx = h2i[h]
            ooh_bucket_shap[idx] = grouped[idx]
            ooh_base_log[idx] = base_v[idx]
            ooh_pred_log[idx] = pred_v[idx]

    unseen = np.isnan(ooh_base_log)
    ooh_bucket_shap[unseen] = np.mean(fold_bucket_shap, axis=0)[unseen]
    ooh_base_log[unseen] = np.mean(fold_base_log, axis=0)[unseen]
    ooh_pred_log[unseen] = np.mean(fold_pred_log, axis=0)[unseen]

    live_map = live_scores.set_index("h3_id")
    out: dict[str, dict] = {}
    for i, h in enumerate(hex_ids):
        row = live_map.loc[h]
        fair_log = float(row["fair_log_q50"])
        fair_sqft = int(round(float(row["fair_q50_sqft"])))
        base_log = float(ooh_base_log[i])
        base_sqft = int(round(float(np.exp(base_log))))

        # Exact log-space decomposition including ST-GATv2 spatial adjustment
        log_deltas = [float(ooh_bucket_shap[i, b]) for b in range(n_phys_buckets)]
        spatial_delta = fair_log - float(ooh_pred_log[i])
        log_deltas.append(spatial_delta)

        total_log_diff = fair_log - base_log
        total_sqft_diff = fair_sqft - base_sqft
        if abs(total_log_diff) > 1e-6:
            scale = total_sqft_diff / total_log_diff
            raw_sqft_deltas = [d * scale for d in log_deltas]
        else:
            raw_sqft_deltas = [base_sqft * d for d in log_deltas]

        rounded_deltas = [int(round(v)) for v in raw_sqft_deltas]
        # Reconcile integer rounding residual cleanly onto the dominant driver
        residual = total_sqft_diff - sum(rounded_deltas)
        if residual != 0:
            dom_idx = int(np.argmax([abs(v) for v in raw_sqft_deltas]))
            rounded_deltas[dom_idx] += residual

        buckets = []
        for (key, label), d_log, d_sqft in zip(BUCKET_META, log_deltas, rounded_deltas):
            buckets.append({
                "key": key,
                "label": label,
                "delta_sqft": int(d_sqft),
                "pct_impact": round((float(np.exp(d_log)) - 1.0) * 100.0, 2),
                "direction": "positive" if d_sqft > 0 else ("negative" if d_sqft < 0 else "neutral"),
            })

        buckets_sorted = sorted(buckets, key=lambda b: abs(b["delta_sqft"]), reverse=True)
        out[h] = {
            "base_mmr_sqft": base_sqft,
            "fair_q50_sqft": fair_sqft,
            "buckets": buckets_sorted,
        }
    return out


def compute_project_catalysts_and_stress(
    avm_df: pd.DataFrame,
    df_feat: pd.DataFrame,
    live_26: pd.DataFrame,
    live_scores: pd.DataFrame,
    infra_events: pd.DataFrame,
    hex_gdf: gpd.GeoDataFrame,
    adj_26: np.ndarray,
    edge_26: np.ndarray,
    full_op_feats: list[str],
    s1_feats_full: list[str],
    sat_emb_cols: list[str],
    hex_ids: list[str],
) -> tuple[dict[str, dict], list[dict]]:
    """
    Fits the 5-fold OOH Trees counterfactual ensemble ONCE, then runs:
      1. Baseline 2026Q3 -> 2029Q3 replay (all 7 opening projects)
      2. Physical-only replay (0 opening projects)
      3. Leave-one-project-out (LOPO) replay for each of the 7 opening projects
    """
    h2i = {h: i for i, h in enumerate(hex_ids)}
    n_hex = len(hex_ids)

    d12 = attach_physical_boom_targets(df_feat, horizon_q=12)
    tr_s1_live = d12[d12["boom_composite_12q"].notna()].copy()
    p_ndbi_29 = fit_predict_regressor("catboost", tr_s1_live, live_26, s1_feats_full, "fwd_d_ndbi_12q")
    p_viirs_29 = fit_predict_regressor("catboost", tr_s1_live, live_26, s1_feats_full, "fwd_d_viirs_12q")
    p_rera_29 = fit_predict_regressor("catboost", tr_s1_live, live_26, s1_feats_full, "fwd_d_rera_12q")

    # Identify projects opening within 2026Q3 + 12Q (<= 2029Q4)
    t0 = q_str_to_int("2026Q3")
    t_fut = t0 + 12
    opening_meta = []
    for pid, grp in infra_events.groupby("project_id"):
        ann_q = q_str_to_int(grp["announced_q"].iloc[0])
        plan_q = q_str_to_int(grp["planned_open_q"].iloc[0])
        act_raw = grp["actual_open_q"].iloc[0]
        already_open = pd.notna(act_raw) and (q_str_to_int(str(act_raw)) <= t0)
        if ann_q <= t0 and (not already_open) and (plan_q <= t_fut + 1):
            opening_meta.append({
                "project_id": pid,
                "project_name": str(grp["project_name"].iloc[0]),
                "mode": str(grp["mode"].iloc[0]),
                "planned_open_q": str(grp["planned_open_q"].iloc[0]),
                "hub_time_reduction_pct": float(grp["hub_time_reduction_pct"].iloc[0]),
            })
    opening_pids = [m["project_id"] for m in opening_meta]
    print(f"  Running LOPO delay attribution across {len(opening_pids)} opening projects: {opening_pids}")

    # Fit 5-fold OOH Trees models ONCE so all counterfactuals share identical leaf splits
    valid_feats = [
        c for c in full_op_feats
        if c not in COUNTERFACTUAL_EXCLUDE
        and c in avm_df.columns
        and pd.api.types.is_numeric_dtype(avm_df[c])
        and avm_df[c].std(skipna=True) > 1e-6
    ]
    clamp_bounds = {
        col: (float(avm_df[col].quantile(0.01)), float(avm_df[col].quantile(0.99)))
        for col in valid_feats
    }
    orig_s = live_26.sort_values("h3_id").reset_index(drop=True).copy()
    gkf = GroupKFold(n_splits=5)
    folds = []
    for fi, (tr_idx, val_idx) in enumerate(gkf.split(avm_df, groups=avm_df["h3_id"])):
        tr_sub = avm_df.iloc[tr_idx].copy()
        val_hexes = set(avm_df.iloc[val_idx]["h3_id"])

        imp_s = SimpleImputer(strategy="median").fit(tr_sub[sat_emb_cols])
        scl_s = StandardScaler().fit(imp_s.transform(tr_sub[sat_emb_cols]))
        pca = PCA(n_components=min(6, len(sat_emb_cols)), random_state=42).fit(
            scl_s.transform(imp_s.transform(tr_sub[sat_emb_cols]))
        )
        pca_cols = [f"sat_pca_{i:02d}" for i in range(pca.n_components_)]
        feats = valid_feats + pca_cols

        Z_tr = pca.transform(scl_s.transform(imp_s.transform(tr_sub[sat_emb_cols])))
        for i, c in enumerate(pca_cols):
            tr_sub[c] = Z_tr[:, i]

        y_tr = tr_sub["log_price"].to_numpy(dtype=float)
        cb = CatBoostRegressor(
            loss_function="RMSE", iterations=320, learning_rate=0.04, depth=4,
            l2_leaf_reg=12.0, random_seed=42 + fi, verbose=False,
        )
        cb.fit(tr_sub[feats], y_tr)

        lg = lgb.LGBMRegressor(
            n_estimators=220, learning_rate=0.035, num_leaves=10, min_child_samples=10,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=8.0, random_state=42 + fi, n_jobs=-1, verbosity=-1,
        )
        lg.fit(tr_sub[feats], y_tr)
        folds.append((val_hexes, imp_s, scl_s, pca, pca_cols, feats, cb, lg))

    def score_ooh_state(df_state: pd.DataFrame, clamp_to_orig: bool) -> np.ndarray:
        s = df_state.sort_values("h3_id").reset_index(drop=True).copy()
        if clamp_to_orig:
            for col in valid_feats:
                lo, hi = clamp_bounds[col]
                if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                    ov = orig_s[col].to_numpy(dtype=float)
                    lb = np.where(np.isfinite(ov), np.minimum(ov, lo), lo)
                    hb = np.where(np.isfinite(ov), np.maximum(ov, hi), hi)
                    s[col] = np.clip(s[col].to_numpy(dtype=float), lb, hb)

        fold_p = np.zeros((5, n_hex), dtype=np.float64)
        ooh_p = np.full(n_hex, np.nan, dtype=np.float64)
        for fi, (val_hexes, imp_s, scl_s, pca, pca_cols, feats, cb, lg) in enumerate(folds):
            tmp = s.copy()
            Z = pca.transform(scl_s.transform(imp_s.transform(tmp[sat_emb_cols])))
            for i, c in enumerate(pca_cols):
                tmp[c] = Z[:, i]
            pred = 0.5 * cb.predict(tmp[feats]) + 0.5 * lg.predict(tmp[feats])
            fold_p[fi] = pred
            for h in val_hexes:
                ooh_p[h2i[h]] = pred[h2i[h]]
        unseen = np.isnan(ooh_p)
        ooh_p[unseen] = np.mean(fold_p, axis=0)[unseen]
        return ooh_p

    v_now = score_ooh_state(orig_s, clamp_to_orig=False)

    fut_base, _, _, diag_base = simulate_causal_future_state_and_graph(
        orig_s, infra_events, hex_gdf, adj_26, edge_26,
        hex_ids, "2026Q3", 12, p_ndbi_29, p_viirs_29, p_rera_29, phys_scale=1.0,
    )
    v_fut_base = score_ooh_state(fut_base, clamp_to_orig=True)
    rerate_base = (np.exp(v_fut_base - v_now) - 1.0) * 100.0
    commute_base = diag_base["sched_commute_gain_min"].to_numpy(dtype=float)

    # Physical-only (all 7 upcoming openings delayed past 2029)
    infra_phys = infra_events[~infra_events["project_id"].isin(opening_pids)].copy()
    fut_phys, _, _, _ = simulate_causal_future_state_and_graph(
        orig_s, infra_phys, hex_gdf, adj_26, edge_26,
        hex_ids, "2026Q3", 12, p_ndbi_29, p_viirs_29, p_rera_29, phys_scale=1.0,
    )
    v_fut_phys = score_ooh_state(fut_phys, clamp_to_orig=True)
    rerate_phys = (np.exp(v_fut_phys - v_now) - 1.0) * 100.0

    # LOPO per opening project + exact station distances
    hex_xy = hex_gdf.set_index("h3_id").loc[hex_ids, ["utm_x", "utm_y"]].to_numpy(dtype=np.float64)
    lopo_rerate: dict[str, np.ndarray] = {}
    lopo_commute: dict[str, np.ndarray] = {}
    proj_dist_km: dict[str, np.ndarray] = {}
    proj_station: dict[str, list[str]] = {}

    for meta in opening_meta:
        pid = meta["project_id"]
        grp = infra_events[infra_events["project_id"] == pid].reset_index(drop=True)
        st_xy = grp[["utm_x", "utm_y"]].to_numpy(dtype=np.float64)
        dmat = np.linalg.norm(hex_xy[:, None, :] - st_xy[None, :, :], axis=-1) / 1000.0
        min_idx = np.argmin(dmat, axis=1)
        proj_dist_km[pid] = dmat[np.arange(n_hex), min_idx]
        st_col = "station_name" if "station_name" in grp.columns else "project_name"
        proj_station[pid] = [str(grp.loc[j, st_col]) for j in min_idx]

        infra_wo = infra_events[infra_events["project_id"] != pid].copy()
        fut_wo, _, _, diag_wo = simulate_causal_future_state_and_graph(
            orig_s, infra_wo, hex_gdf, adj_26, edge_26,
            hex_ids, "2026Q3", 12, p_ndbi_29, p_viirs_29, p_rera_29, phys_scale=1.0,
        )
        v_fut_wo = score_ooh_state(fut_wo, clamp_to_orig=True)
        lopo_rerate[pid] = (np.exp(v_fut_wo - v_now) - 1.0) * 100.0
        lopo_commute[pid] = diag_wo["sched_commute_gain_min"].to_numpy(dtype=float)

    live_map = live_scores.set_index("h3_id")
    per_hex: dict[str, dict] = {}
    for i, h in enumerate(hex_ids):
        served_base_rerate = float(live_map.loc[h, "ooh_rerating_3y_pct"])
        served_base_commute = float(live_map.loc[h, "sched_commute_gain_min"])
        # Anchor physical-only baseline to the served ooh_rerating_3y_pct to avoid float drift
        phys_delta = float(rerate_base[i] - rerate_phys[i])
        phys_only_pct = round(served_base_rerate - phys_delta, 2)

        catalysts = []
        for meta in opening_meta:
            pid = meta["project_id"]
            dist_k = float(proj_dist_km[pid][i])
            comm_contrib = max(0.0, float(commute_base[i] - lopo_commute[pid][i]))
            rerate_contrib = float(rerate_base[i] - lopo_rerate[pid][i])
            rerate_if_delayed = round(served_base_rerate - rerate_contrib, 2)

            if dist_k <= 8.0 or comm_contrib >= 0.25 or abs(rerate_contrib) >= 0.25:
                catalysts.append({
                    "project_id": pid,
                    "project_name": meta["project_name"],
                    "mode": meta["mode"],
                    "planned_open_q": meta["planned_open_q"],
                    "nearest_station": proj_station[pid][i],
                    "distance_km": round(dist_k, 2),
                    "commute_saved_min": round(comm_contrib, 2),
                    "rerating_contrib_pct": round(rerate_contrib, 2),
                    "rerating_if_delayed_pct": rerate_if_delayed,
                })

        catalysts.sort(key=lambda c: (-c["rerating_contrib_pct"], c["distance_km"]))
        per_hex[h] = {
            "baseline_rerating_3y_pct": round(served_base_rerate, 2),
            "baseline_commute_gain_min": round(served_base_commute, 2),
            "physical_only_rerating_3y_pct": phys_only_pct,
            "infra_total_rerating_pct": round(served_base_rerate - phys_only_pct, 2),
            "catalysts": catalysts,
        }
    return per_hex, opening_meta


def compute_physical_comps(
    live_panel: pd.DataFrame,
    live_scores: pd.DataFrame,
    hex_gdf: gpd.GeoDataFrame,
    pure_base: list[str],
    sat_emb_cols: list[str],
    hex_ids: list[str],
    top_k: int = 3,
) -> dict[str, list[dict]]:
    """
    Cosine-similarity matcher over the standardized 51-feature physical + Sat-PCA vector
    returning the Top-3 physically closest OBSERVED (LIQUID) hexes for every hex.
    """
    num_feats = [c for c in pure_base if c in live_panel.columns and pd.api.types.is_numeric_dtype(live_panel[c])]
    imp_s = SimpleImputer(strategy="median").fit(live_panel[sat_emb_cols])
    scl_s = StandardScaler().fit(imp_s.transform(live_panel[sat_emb_cols]))
    pca = PCA(n_components=min(6, len(sat_emb_cols)), random_state=42).fit(
        scl_s.transform(imp_s.transform(live_panel[sat_emb_cols]))
    )
    Z_sat = pca.transform(scl_s.transform(imp_s.transform(live_panel[sat_emb_cols])))

    imp_f = SimpleImputer(strategy="median").fit(live_panel[num_feats])
    X_phys = StandardScaler().fit_transform(imp_f.transform(live_panel[num_feats]))
    X = np.hstack([X_phys, Z_sat])
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    X_norm = X / norms
    sim_mat = X_norm @ X_norm.T

    live_s = live_scores.set_index("h3_id").loc[hex_ids]
    obs_mask = live_s["obs_price_sqft"].notna().to_numpy()
    obs_indices = np.where(obs_mask)[0]
    hex_xy = hex_gdf.set_index("h3_id").loc[hex_ids, ["utm_x", "utm_y"]].to_numpy(dtype=np.float64)

    out: dict[str, list[dict]] = {}
    for i, h in enumerate(hex_ids):
        cands = []
        for j in obs_indices:
            if j == i:
                continue
            sim = float(sim_mat[i, j])
            cands.append((sim, j))
        cands.sort(key=lambda t: t[0], reverse=True)

        comps = []
        for sim, j in cands[:top_k]:
            hj = hex_ids[j]
            rj = live_s.loc[hj]
            dist_km = float(np.linalg.norm(hex_xy[i] - hex_xy[j]) / 1000.0)
            # Map cosine similarity [-1, 1] -> intuitive [0, 100] physical match score
            sim_pct = round(float(np.clip((sim + 1.0) / 2.0 * 100.0, 0.0, 100.0)), 1)
            comps.append({
                "h3_id": hj,
                "locality_label": str(rj["locality_label"]),
                "corridor": str(rj["corridor"]),
                "similarity_pct": sim_pct,
                "distance_km": round(dist_km, 2),
                "obs_price_sqft": int(round(float(rj["obs_price_sqft"]))),
                "fair_q50_sqft": int(round(float(rj["fair_q50_sqft"]))),
                "ooh_rerating_3y_pct": round(float(rj["ooh_rerating_3y_pct"]), 2),
            })
        out[h] = comps
    return out


def build_auto_thesis(row: pd.Series, shap_info: dict, catalyst_info: dict) -> str:
    """Deterministic 2-sentence plain-English buyer & investor brief (zero LLM hallucinations)."""
    loc = str(row["locality_label"])
    corr = str(row["corridor"]).replace("_", " ").title()
    fair = int(round(float(row["fair_q50_sqft"])))
    proj = int(round(float(row["proj_2029_sqft"])))
    rerate = float(row["ooh_rerating_3y_pct"])

    pos_drivers = [b for b in shap_info["buckets"] if b["delta_sqft"] > 0 and b["key"] != "spatial_spillover"]
    neg_drivers = [b for b in shap_info["buckets"] if b["delta_sqft"] < 0 and b["key"] != "spatial_spillover"]
    top_pos = pos_drivers[0] if pos_drivers else None
    top_neg = neg_drivers[0] if neg_drivers else None

    if pd.notna(row["obs_price_sqft"]):
        obs = int(round(float(row["obs_price_sqft"])))
        gap = float(row["value_gap_pct"])
        if gap >= 5.0:
            val_phrase = f"trades {gap:.1f}% below intrinsic fair value (₹{obs:,} ask vs. ₹{fair:,}/sqft fair)"
        elif gap <= -5.0:
            val_phrase = f"trades {abs(gap):.1f}% above intrinsic fair value (₹{obs:,} ask vs. ₹{fair:,}/sqft fair)"
        else:
            val_phrase = f"trades near intrinsic fair value (₹{obs:,} ask vs. ₹{fair:,}/sqft fair)"
    else:
        val_phrase = f"is an unpriced frontier micro-market with an estimated ₹{fair:,}/sqft fair value"

    driver_bits = []
    if top_pos:
        driver_bits.append(f"+₹{top_pos['delta_sqft']:,}/sqft from {top_pos['label'].lower()}")
    if top_neg:
        driver_bits.append(f"-₹{abs(top_neg['delta_sqft']):,}/sqft drag from {top_neg['label'].lower()}")
    driver_str = f", driven by {' and '.join(driver_bits)}" if driver_bits else ""
    subject = loc if loc.strip().lower() == corr.strip().lower() else f"{loc} ({corr})"
    s1 = f"{subject} {val_phrase}{driver_str}."

    cats = [c for c in catalyst_info["catalysts"] if c["rerating_contrib_pct"] > 0.25 or c["commute_saved_min"] >= 1.0]
    if cats:
        cat_names = ", ".join(f"{c['project_name']} ({c['planned_open_q']})" for c in cats[:2])
        s2_core = (
            f"Through 2029Q3, projected value reaches ₹{proj:,}/sqft ({rerate:+.1f}% structural re-rating) "
            f"anchored by {cat_names}"
        )
    else:
        s2_core = (
            f"Through 2029Q3, projected value reaches ₹{proj:,}/sqft ({rerate:+.1f}% structural re-rating) "
            f"primarily from organic build-out rather than near-term transit openings"
        )

    risk_notes = []
    flood_flag = str(row.get("flood_risk_flag", "LOW"))
    ext_rate = float(row.get("extension_rate", 0.0) or 0.0)
    if flood_flag == "HIGH_FLOOD":
        risk_notes.append(f"HIGH monsoon flood exposure ({float(row['flood_risk_index']):.2f})")
    elif flood_flag == "MODERATE":
        risk_notes.append(f"moderate flood risk ({float(row['flood_risk_index']):.2f})")
    if ext_rate >= 0.40:
        risk_notes.append(f"elevated RERA delay rate ({ext_rate * 100:.0f}%)")

    if risk_notes:
        s2 = f"{s2_core}; caution warranted for {' and '.join(risk_notes)}."
    else:
        s2 = f"{s2_core}, with low modeled flood and RERA execution risk."

    return f"{s1} {s2}"


def main():
    cfg = load_config()
    live_path = ROOT / "artifacts" / "predictions" / "urban_alpha_live_2026q3.parquet"
    if not live_path.exists():
        raise FileNotFoundError(f"Missing {live_path}. Run export_live_scores.py first.")

    live_scores = pd.read_parquet(live_path)
    hex_gdf = gpd.read_parquet(cfg["paths"]["hexes_parquet"])
    infra_events = pd.read_parquet(cfg["paths"]["infra_events_parquet"])
    panel, avm_df = build_avm_dataset(cfg)

    groups = get_physical_feature_groups(panel)
    pure_base = groups["demo_rera"] + groups["infra"] + groups["sat_summary"]
    sat_emb_cols = groups["sat_emb_raw"]

    dyn_tt_cols = [
        c for c in ["tt_bkc_min", "tt_thane_wagle_min", "tt_airoli_it_min", "tt_belapur_cbd_min", "tt_nmia_ulwe_min"]
        if c in panel.columns
    ]
    full_op_feats = list(dict.fromkeys(
        [c for c in (pure_base + dyn_tt_cols) if c not in COUNTERFACTUAL_EXCLUDE]
    ))

    df_feat, boom_feats = engineer_pre_boom_features(panel)
    if {"osm_livability_index", "nbr1_osm_livability_index"}.issubset(df_feat.columns):
        df_feat["spill_osm_livability_gap"] = df_feat["nbr1_osm_livability_index"] - df_feat["osm_livability_index"]
        boom_feats = boom_feats + ["spill_osm_livability_gap"]
    s1_feats_full = list(dict.fromkeys(full_op_feats + boom_feats))

    hex_ids = sorted(panel["h3_id"].unique().tolist())
    quarters = sorted(panel["quarter"].unique().tolist())
    q2i = {q: i for i, q in enumerate(quarters)}
    adj_mask, edge_feat = build_dynamic_graph_tensors(cfg, hex_ids, quarters)

    live_panel = panel[panel["quarter"] == "2026Q3"].sort_values("h3_id").reset_index(drop=True)
    live_26 = df_feat[df_feat["quarter"] == "2026Q3"].sort_values("h3_id").reset_index(drop=True)
    qi_26 = q2i["2026Q3"]

    print("=== URBAN ALPHA: PRECOMPUTING EXPLAINABILITY & SCENARIO ARTIFACTS (209 MMR Hexes) ===")
    print("  [1/4] Computing 5-fold Out-of-Hex Grouped TreeSHAP waterfalls...")
    shap_by_hex = compute_ooh_grouped_shap(avm_df, live_panel, live_scores, pure_base, sat_emb_cols, hex_ids)

    print("  [2/4] Computing leave-one-project-out catalyst attribution & delay stress-tests...")
    catalysts_by_hex, opening_meta = compute_project_catalysts_and_stress(
        avm_df, df_feat, live_26, live_scores, infra_events, hex_gdf,
        adj_mask[qi_26], edge_feat[qi_26], full_op_feats, s1_feats_full, sat_emb_cols, hex_ids,
    )

    print("  [3/4] Matching Top-3 physical comparables (comps) across observed MMR hexes...")
    comps_by_hex = compute_physical_comps(live_panel, live_scores, hex_gdf, pure_base, sat_emb_cols, hex_ids, top_k=3)

    print("  [4/4] Generating deterministic plain-English auto-theses...")
    live_map = live_scores.set_index("h3_id")
    hex_payload = {}
    for h in hex_ids:
        row = live_map.loc[h]
        hex_payload[h] = {
            "shap_waterfall": shap_by_hex[h],
            "catalyst_attribution": catalysts_by_hex[h],
            "physical_comps": comps_by_hex[h],
            "auto_thesis": build_auto_thesis(row, shap_by_hex[h], catalysts_by_hex[h]),
        }

    bundle = {
        "as_of_quarter": "2026Q3",
        "forecast_horizon": "2029Q3",
        "opening_projects_2026_2029": opening_meta,
        "hexes": hex_payload,
    }

    out_path = ROOT / "artifacts" / "predictions" / "urban_alpha_explainability_2026q3.json"
    out_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved explainability bundle ({len(hex_payload)} hexes, {out_path.stat().st_size / 1024:.1f} KB) -> {out_path}")

    # Quick sanity preview on top liquid boom hex
    top_row = (
        live_scores[(live_scores["market_segment"] == "LIQUID") & (live_scores["flood_risk_flag"] != "HIGH_FLOOD")]
        .sort_values("next_boom_v2_score", ascending=False)
        .iloc[0]
    )
    sample_h = top_row["h3_id"]
    print(f"\nSample Dossier Preview ({top_row['locality_label']} / {sample_h}):")
    print(f"  Thesis: {hex_payload[sample_h]['auto_thesis']}")
    wf = hex_payload[sample_h]["shap_waterfall"]
    recon = wf["base_mmr_sqft"] + sum(b["delta_sqft"] for b in wf["buckets"])
    print(f"  SHAP Waterfall: Base ₹{wf['base_mmr_sqft']:,} -> Sum ₹{recon:,} (Target Fair ₹{wf['fair_q50_sqft']:,})")
    print(f"  Top Catalyst: {hex_payload[sample_h]['catalyst_attribution']['catalysts'][:2]}")
    print(f"  Top Comp: {hex_payload[sample_h]['physical_comps'][0]}")


if __name__ == "__main__":
    main()