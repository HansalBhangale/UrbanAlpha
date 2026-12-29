import sys
import warnings
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore", category=RuntimeWarning)

import h3
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostRegressor
import lightgbm as lgb

from src.models.tabular import (
    add_infold_sat_pca,
    build_avm_dataset,
    get_physical_feature_groups,
    load_config,
)


def build_hex_locality_labels() -> dict[str, str]:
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


def engineer_pre_boom_features(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Engineer strictly causal (<= t) zero-price leading boom features across all 209 hexes:
      1. Spatial k=1 and k=2 H3 neighbor spillover gradients (urban frontier & economic bleed)
      2. Trailing 4Q & 8Q physical velocity (NDBI build-out, VIIRS surge, RERA launch acceleration)
      3. Peri-urban buildable headroom & unpriced UC-infra catalyst window
    """
    df = panel.sort_values(["h3_id", "quarter_idx"]).reset_index(drop=True).copy()
    hex_ids = sorted(df["h3_id"].unique().tolist())
    hex_set = set(hex_ids)
    h2i = {h: i for i, h in enumerate(hex_ids)}

    # Build sparse ring-1 and ring-2 adjacency lists inside the 209-hex MMR grid
    ring1 = {i: [] for i in range(len(hex_ids))}
    ring2 = {i: [] for i in range(len(hex_ids))}
    for i, h in enumerate(hex_ids):
        d1 = set(h3.grid_disk(h, 1)) - {h}
        d2 = set(h3.grid_disk(h, 2)) - d1 - {h}
        ring1[i] = [h2i[nb] for nb in d1 if nb in hex_set]
        ring2[i] = [h2i[nb] for nb in d2 if nb in hex_set]

    # Row-normalized neighbor averaging matrices (N x N)
    N = len(hex_ids)
    W1 = np.zeros((N, N), dtype=np.float64)
    W2 = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        if ring1[i]:
            W1[i, ring1[i]] = 1.0 / len(ring1[i])
        else:
            W1[i, i] = 1.0
        if ring2[i]:
            W2[i, ring2[i]] = 1.0 / len(ring2[i])
        else:
            W2[i, i] = 1.0

    # 1. Compute k=1 and k=2 neighbor averages per quarter (strictly same-quarter t, zero future info)
    df["log_viirs"] = np.log1p(df["viirs_rad_mean"].clip(lower=0.0).fillna(0.0))
    df["log_cum_proj"] = np.log1p(df["cum_projects"].clip(lower=0.0).fillna(0.0))
    df["log_launches_4q"] = np.log1p(df["launches_4q_rolling"].clip(lower=0.0).fillna(0.0))

    spill_cols = [
        "ndbi_mean",
        "log_viirs",
        "log_cum_proj",
        "log_launches_4q",
        "infra_operational_score",
        "infra_pipeline_score",
        "avg_hub_commute_min",
    ]

    for c in spill_cols:
        df[f"nbr1_{c}"] = np.nan
        df[f"nbr2_{c}"] = np.nan

    for q, idx in df.groupby("quarter").groups.items():
        sub = df.loc[idx].set_index("h3_id").reindex(hex_ids)
        mat = sub[spill_cols].fillna(sub[spill_cols].median()).to_numpy(dtype=np.float64)
        n1 = W1 @ mat
        n2 = W2 @ mat
        row_pos = df.loc[idx, "h3_id"].map(h2i).to_numpy()
        for k, c in enumerate(spill_cols):
            df.loc[idx, f"nbr1_{c}"] = n1[row_pos, k]
            df.loc[idx, f"nbr2_{c}"] = n2[row_pos, k]

    # Spatial Spillover Gradients: positive gap means neighbors are already denser/better-connected than self
    df["spill_ndbi_gap_r1"] = df["nbr1_ndbi_mean"] - df["ndbi_mean"]
    df["spill_ndbi_gap_r2"] = df["nbr2_ndbi_mean"] - df["ndbi_mean"]
    df["spill_viirs_gap_r1"] = df["nbr1_log_viirs"] - df["log_viirs"]
    df["spill_viirs_gap_r2"] = df["nbr2_log_viirs"] - df["log_viirs"]
    df["spill_rera_gap_r1"] = df["nbr1_log_cum_proj"] - df["log_cum_proj"]
    df["spill_commute_gap_r1"] = df["avg_hub_commute_min"] - df["nbr1_avg_hub_commute_min"]
    df["spill_infra_op_gap_r1"] = df["nbr1_infra_operational_score"] - df["infra_operational_score"]

    # 2. Strictly Backward Multi-Quarter Physical Velocity (<= t)
    grp = df.groupby("h3_id", sort=False)
    df["vel_ndbi_4q"] = df["ndbi_mean"] - grp["ndbi_mean"].shift(4)
    df["vel_ndbi_8q"] = df["ndbi_mean"] - grp["ndbi_mean"].shift(8)
    df["vel_ndvi_4q"] = df["ndvi_mean"] - grp["ndvi_mean"].shift(4)
    df["vel_viirs_4q"] = df["log_viirs"] - grp["log_viirs"].shift(4)
    df["vel_viirs_8q"] = df["log_viirs"] - grp["log_viirs"].shift(8)
    df["vel_rera_4q"] = np.log1p((df["cum_projects"] - grp["cum_projects"].shift(4)).clip(lower=0.0).fillna(0.0))
    df["vel_rera_8q"] = np.log1p((df["cum_projects"] - grp["cum_projects"].shift(8)).clip(lower=0.0).fillna(0.0))
    df["rera_new_share_4q"] = df["launches_4q_rolling"].fillna(0.0) / (df["cum_projects"].fillna(0.0) + 1.0)
    df["vel_infra_op_4q"] = df["infra_operational_score"] - grp["infra_operational_score"].shift(4)
    df["vel_commute_saved_4q"] = grp["avg_hub_commute_min"].shift(4) - df["avg_hub_commute_min"]

    # 3. Peri-Urban Sweet-Spot, Buildable Land Headroom & Unpriced Catalyst Window
    df["is_peri_urban_viirs"] = df["viirs_rad_mean"].between(3.0, 25.0).astype(float)
    urban_sat = np.clip((df["ndbi_mean"].fillna(0.0) + 0.30) / 0.60, 0.0, 1.0)
    df["buildable_headroom"] = (1.0 - urban_sat) * (1.0 - df["flood_risk_index"].fillna(0.25))
    df["unpriced_uc_catalyst"] = (
        (df["dist_nearest_uc_infra_km"] <= 4.0) & (df["dist_nearest_open_infra_km"] > 3.0)
    ).astype(float)
    df["frontier_catalyst_x_headroom"] = df["buildable_headroom"] * df["infra_pipeline_score"].fillna(0.0)
    df["spillover_x_catalyst"] = df["spill_viirs_gap_r1"].clip(lower=0.0) * df["infra_pipeline_score"].fillna(0.0)

    new_boom_feats = [
        "log_viirs", "log_cum_proj", "log_launches_4q",
        "nbr1_ndbi_mean", "nbr1_log_viirs", "nbr1_log_cum_proj", "nbr1_log_launches_4q",
        "nbr1_infra_operational_score", "nbr1_infra_pipeline_score", "nbr1_avg_hub_commute_min",
        "nbr2_ndbi_mean", "nbr2_log_viirs",
        "spill_ndbi_gap_r1", "spill_ndbi_gap_r2",
        "spill_viirs_gap_r1", "spill_viirs_gap_r2",
        "spill_rera_gap_r1", "spill_commute_gap_r1", "spill_infra_op_gap_r1",
        "vel_ndbi_4q", "vel_ndbi_8q", "vel_ndvi_4q",
        "vel_viirs_4q", "vel_viirs_8q",
        "vel_rera_4q", "vel_rera_8q", "rera_new_share_4q",
        "vel_infra_op_4q", "vel_commute_saved_4q",
        "is_peri_urban_viirs", "buildable_headroom",
        "unpriced_uc_catalyst", "frontier_catalyst_x_headroom", "spillover_x_catalyst",
    ]
    return df, new_boom_feats


def attach_physical_boom_targets(df: pd.DataFrame, horizon_q: int) -> pd.DataFrame:
    """
    Build strictly forward-looking Physical Boom targets over exact horizon_q (8Q=2Y or 12Q=3Y).
    Because horizon_q is a multiple of 4, same-season matching automatically cancels monsoon seasonality.
    Components:
      1. fwd_d_ndbi   : ndbi_mean(t+H) - ndbi_mean(t)            [Sentinel-2 urban build-out]
      2. fwd_d_viirs  : log1p(viirs(t+H)) - log1p(viirs(t))      [VIIRS economic activity surge]
      3. fwd_d_rera   : log1p(max(cum_proj(t+H) - cum_proj(t),0))[MahaRERA developer capital inflow]
    Composite Boom Index: cross-sectional percentile rank average per origin quarter (0 to 1).
    """
    out = df.sort_values(["h3_id", "quarter_idx"]).copy()
    grp = out.groupby("h3_id", sort=False)

    out[f"fwd_d_ndbi_{horizon_q}q"] = grp["ndbi_mean"].shift(-horizon_q) - out["ndbi_mean"]
    out[f"fwd_d_viirs_{horizon_q}q"] = grp["log_viirs"].shift(-horizon_q) - out["log_viirs"]
    raw_new_rera = (grp["cum_projects"].shift(-horizon_q) - out["cum_projects"]).clip(lower=0.0)
    out[f"fwd_d_rera_{horizon_q}q"] = np.log1p(raw_new_rera)
    out[f"fwd_realized_q_idx_{horizon_q}q"] = out["quarter_idx"] + horizon_q

    comp_cols = [f"fwd_d_ndbi_{horizon_q}q", f"fwd_d_viirs_{horizon_q}q", f"fwd_d_rera_{horizon_q}q"]
    valid_mask = out[comp_cols].notna().all(axis=1)

    # Cross-sectional percentile ranks per origin quarter (eliminates macro drift leakage)
    out[f"boom_composite_{horizon_q}q"] = np.nan
    out[f"boom_top25_{horizon_q}q"] = np.nan
    for q, idx in out[valid_mask].groupby("quarter").groups.items():
        r_ndbi = out.loc[idx, f"fwd_d_ndbi_{horizon_q}q"].rank(pct=True)
        r_viirs = out.loc[idx, f"fwd_d_viirs_{horizon_q}q"].rank(pct=True)
        r_rera = out.loc[idx, f"fwd_d_rera_{horizon_q}q"].rank(pct=True)
        # Weight developer capital inflow (40%), Sentinel-2 build-out (35%), VIIRS economic surge (25%)
        comp = 0.35 * r_ndbi + 0.25 * r_viirs + 0.40 * r_rera
        out.loc[idx, f"boom_composite_{horizon_q}q"] = comp
        out.loc[idx, f"boom_top25_{horizon_q}q"] = (comp >= comp.quantile(0.75)).astype(float)

    return out


def fit_predict_regressor(model_type: str, tr_df: pd.DataFrame, te_df: pd.DataFrame, feats: list[str], y_col: str, seed: int = 42) -> np.ndarray:
    y_tr = tr_df[y_col].to_numpy(dtype=float)

    if model_type == "naive_persistence":
        # Trailing velocity rank baseline (zero ML training)
        s1 = te_df["vel_ndbi_4q"].fillna(0.0).rank(pct=True)
        s2 = te_df["vel_viirs_4q"].fillna(0.0).rank(pct=True)
        s3 = te_df["vel_rera_4q"].fillna(0.0).rank(pct=True)
        return (0.35 * s1 + 0.25 * s2 + 0.40 * s3).to_numpy(dtype=float)

    if model_type == "ridge":
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        X_tr = np.clip(scl.fit_transform(imp.fit_transform(tr_df[feats])), -6.0, 6.0)
        X_te = np.clip(scl.transform(imp.transform(te_df[feats])), -6.0, 6.0)
        m = RidgeCV(alphas=np.logspace(-1, 4, 30))
        m.fit(X_tr, y_tr)
        return m.predict(X_te)

    if model_type == "lgbm":
        m = lgb.LGBMRegressor(
            n_estimators=220,
            learning_rate=0.035,
            num_leaves=12,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_lambda=10.0,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
        m.fit(tr_df[feats], y_tr)
        return m.predict(te_df[feats])

    if model_type == "catboost":
        m = CatBoostRegressor(
            loss_function="RMSE",
            iterations=320,
            learning_rate=0.04,
            depth=5,
            l2_leaf_reg=12.0,
            random_seed=seed,
            verbose=False,
            thread_count=-1,
        )
        m.fit(tr_df[feats], y_tr)
        return m.predict(te_df[feats])

    raise ValueError(model_type)


def evaluate_boom_oof(oof_df: pd.DataFrame, horizon_q: int) -> dict:
    """Compute cross-sectional OOS boom accuracy averaged across test quarters."""
    comp_col = f"boom_composite_{horizon_q}q"
    top_col = f"boom_top25_{horizon_q}q"

    rhos, aucs, p20s, p30s, top_spreads = [], [], [], [], []
    for _, grp in oof_df.groupby("quarter"):
        if len(grp) < 30:
            continue
        r = spearmanr(grp["pred_boom"], grp[comp_col]).statistic
        if np.isfinite(r):
            rhos.append(float(r))
        if grp[top_col].nunique() == 2:
            aucs.append(float(roc_auc_score(grp[top_col], grp["pred_boom"])))

        ranked = grp.sort_values("pred_boom", ascending=False)
        p20s.append(float(ranked.head(20)[top_col].mean()))
        p30s.append(float(ranked.head(30)[top_col].mean()))
        q_n = max(len(ranked) // 4, 1)
        top_spreads.append(float(ranked.head(q_n)[comp_col].mean() - ranked.tail(q_n)[comp_col].mean()))

    return {
        "n_obs": int(len(oof_df)),
        "spearman_boom": round(float(np.mean(rhos)), 4),
        "roc_auc_top25": round(float(np.mean(aucs)), 4),
        "precision_at_20": round(float(np.mean(p20s)) * 100.0, 1),
        "lift_at_20": round(float(np.mean(p20s)) / 0.25, 2),
        "precision_at_30": round(float(np.mean(p30s)) * 100.0, 1),
        "top_vs_bot_q_spread": round(float(np.mean(top_spreads)), 4),
    }


def run_stage1_benchmarks(df: pd.DataFrame, base_phys: list[str], boom_feats: list[str], sat_emb_cols: list[str]) -> pd.DataFrame:
    """
    Strictly purged walk-forward Stage 1 benchmarks:
      - 8Q (2-Year) Physical Boom: Folds wf_2023 & wf_2024 (training realized <= test_start_q_idx)
      - 12Q (3-Year) Physical Boom: Fold wf_2023_3y (2019Q1-2020Q1 train -> 2023Q1-2023Q4 test -> 2026Q1-2026Q4 realized)
    """
    print("=== STAGE 1: PHYSICAL BOOM FORECASTING (100% Zero-Price, Strictly Purged Walk-Forward) ===")
    all_rows = []

    for h_q, test_years, req_sat in [(8, [2023, 2024], True), (12, [2023], False)]:
        d_h = attach_physical_boom_targets(df, horizon_q=h_q)
        comp_col = f"boom_composite_{h_q}q"
        real_col = f"fwd_realized_q_idx_{h_q}q"
        valid = d_h[d_h[comp_col].notna()].copy()
        if req_sat:
            valid = valid[valid["has_sat_emb"]].copy()

        # Build strictly purged folds
        folds = []
        for ty in test_years:
            te_q = sorted(valid.loc[valid["year"] == ty, "quarter_idx"].unique().tolist())
            if not te_q:
                continue
            te_start = min(te_q)
            tr_df = valid[valid[real_col] <= te_start].copy()
            te_df = valid[valid["quarter_idx"].isin(te_q)].copy()
            if len(tr_df) >= 200 and len(te_df) >= 200:
                folds.append((f"wf_{ty}_{h_q}q", tr_df, te_df))

        print(f"\n--- Horizon: {h_q}Q ({h_q * 3} Months) Physical Boom ---")
        for fname, tr_df, te_df in folds:
            print(
                f"  Fold {fname}: train [{tr_df['quarter'].min()}..{tr_df['quarter'].max()}] ({len(tr_df)} rows, "
                f"max realized={int(tr_df[real_col].max())}) -> test [{te_df['quarter'].min()}..{te_df['quarter'].max()}] ({len(te_df)} rows)"
            )

        base_only = [c for c in base_phys if c not in {"official_index_lag1", "official_yoy_lag1"}]
        full_feats = list(dict.fromkeys(base_only + boom_feats))

        models = [
            ("B0_naive_persistence", "naive_persistence", full_feats, False),
            ("B1_ridge_full_boom", "ridge", full_feats, req_sat),
            ("B2_lgbm_base_no_spill", "lgbm", base_only, req_sat),
            ("B3_lgbm_full_boom", "lgbm", full_feats, req_sat),
            ("B4_catboost_full_boom", "catboost", full_feats, req_sat),
        ]

        # Also evaluate individual component predictability for the best model (B4_catboost_full_boom)
        comp_oof_parts = []

        for m_name, m_type, f_list, use_pca in models:
            oof_parts = []
            for fname, tr_df, te_df in folds:
                if use_pca:
                    tr_p, te_p, pca_cols = add_infold_sat_pca(tr_df, te_df, sat_emb_cols, n_components=6)
                    use_f = f_list + pca_cols
                else:
                    tr_p, te_p, use_f = tr_df, te_df, f_list

                pred = fit_predict_regressor(m_type, tr_p, te_p, use_f, comp_col)
                out = te_df[["h3_id", "corridor", "quarter", comp_col, f"boom_top25_{h_q}q"]].copy()
                out["pred_boom"] = pred
                oof_parts.append(out)

                if m_name == "B4_catboost_full_boom":
                    c_out = te_df[["h3_id", "quarter", f"fwd_d_ndbi_{h_q}q", f"fwd_d_viirs_{h_q}q", f"fwd_d_rera_{h_q}q"]].copy()
                    for sub_t in [f"fwd_d_ndbi_{h_q}q", f"fwd_d_viirs_{h_q}q", f"fwd_d_rera_{h_q}q"]:
                        c_out[f"pred_{sub_t}"] = fit_predict_regressor("catboost", tr_p, te_p, use_f, sub_t)
                    comp_oof_parts.append(c_out)

            oof_all = pd.concat(oof_parts, ignore_index=True)
            m_res = evaluate_boom_oof(oof_all, h_q)
            m_res["horizon"] = f"{h_q}Q"
            m_res["model"] = m_name
            all_rows.append(m_res)

        h_df = pd.DataFrame([r for r in all_rows if r["horizon"] == f"{h_q}Q"])
        print(
            h_df[["model", "spearman_boom", "roc_auc_top25", "precision_at_20", "lift_at_20", "precision_at_30", "top_vs_bot_q_spread"]]
            .to_string(index=False)
        )

        # Print component-level OOS Spearman for B4_catboost_full_boom
        if comp_oof_parts:
            c_all = pd.concat(comp_oof_parts, ignore_index=True)
            print(f"  Component-level OOS Spearman ({h_q}Q, B4_catboost_full_boom):")
            for label, col in [
                ("Sentinel-2 Urban Build-Out (dNDBI)", f"fwd_d_ndbi_{h_q}q"),
                ("VIIRS Nightlight Surge (dLogVIIRS)", f"fwd_d_viirs_{h_q}q"),
                ("MahaRERA Developer Inflow (New Proj)", f"fwd_d_rera_{h_q}q"),
            ]:
                q_rhos = [
                    spearmanr(g[f"pred_{col}"], g[col]).statistic
                    for _, g in c_all.groupby("quarter")
                    if g[col].nunique() > 3
                ]
                q_rhos = [r for r in q_rhos if np.isfinite(r)]
                print(f"    {label:38s}: Spearman = {float(np.mean(q_rhos)):+.4f}")

    return pd.DataFrame(all_rows)


def fit_avm_ensemble(tr_avm: pd.DataFrame, pure_base: list[str], sat_emb_cols: list[str]):
    """Fit a fast zero-price Fair-Value AVM ensemble (50% CatBoost + 50% LightGBM + in-fold Sat PCA)."""
    imp_s = SimpleImputer(strategy="median")
    scl_s = StandardScaler()
    pca = PCA(n_components=min(6, len(sat_emb_cols)), random_state=42)

    Z_tr = pca.fit_transform(scl_s.fit_transform(imp_s.fit_transform(tr_avm[sat_emb_cols])))
    pca_cols = [f"sat_pca_{i:02d}" for i in range(Z_tr.shape[1])]
    tr = tr_avm.copy()
    for i, c in enumerate(pca_cols):
        tr[c] = Z_tr[:, i]

    feats = pure_base + pca_cols
    y_tr = tr["log_price"].to_numpy(dtype=float)

    cb = CatBoostRegressor(
        loss_function="RMSE", iterations=320, learning_rate=0.04, depth=4, l2_leaf_reg=12.0, random_seed=42, verbose=False
    )
    cb.fit(tr[feats], y_tr)

    lg = lgb.LGBMRegressor(
        n_estimators=220, learning_rate=0.035, num_leaves=10, min_child_samples=10,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=8.0, random_state=42, n_jobs=-1, verbosity=-1,
    )
    lg.fit(tr[feats], y_tr)

    def predict_fn(df_in: pd.DataFrame) -> np.ndarray:
        tmp = df_in.copy()
        Z = pca.transform(scl_s.transform(imp_s.transform(tmp[sat_emb_cols])))
        for i, c in enumerate(pca_cols):
            tmp[c] = Z[:, i]
        return 0.5 * cb.predict(tmp[feats]) + 0.5 * lg.predict(tmp[feats])

    return predict_fn


def simulate_future_physical_state(
    origin_df: pd.DataFrame,
    pred_d_ndbi: np.ndarray,
    pred_d_viirs: np.ndarray,
    pred_d_rera: np.ndarray,
    horizon_scale: float = 1.0,
) -> pd.DataFrame:
    """
    Construct forecasted future physical state X_hat(t+H) strictly from Stage 1 forecasts
    + scheduled pipeline infrastructure commissioning observable at origin t.
    """
    fut = origin_df.copy()

    # 1. Apply Stage 1 forecasted physical build-out, economic activity, and developer capital inflow
    fut["ndbi_mean"] = np.clip(fut["ndbi_mean"].fillna(0.0) + pred_d_ndbi * horizon_scale, -0.5, 0.5)
    new_log_v = np.clip(np.log1p(fut["viirs_rad_mean"].clip(lower=0.0).fillna(0.0)) + pred_d_viirs * horizon_scale, 0.0, 5.5)
    fut["viirs_rad_mean"] = np.expm1(new_log_v)

    add_proj = np.maximum(np.expm1(np.clip(pred_d_rera, 0.0, 4.5)) * horizon_scale, 0.0)
    fut["cum_projects"] = fut["cum_projects"].fillna(0.0) + add_proj
    fut["active_projects"] = fut["active_projects"].fillna(0.0) + 0.60 * add_proj
    fut["launches_4q_rolling"] = 0.5 * fut["launches_4q_rolling"].fillna(0.0) + 0.5 * (add_proj / 2.5)

    # 2. Apply scheduled infrastructure commissioning (strictly observable at origin t!)
    #    Hexes with under-construction infra closer than existing open infra step into operational proximity
    #    and realize their scheduled commute time savings over the 3-year commissioning window.
    uc_dist = fut["dist_nearest_uc_infra_km"].fillna(99.0)
    op_dist = fut["dist_nearest_open_infra_km"].fillna(99.0)
    commissioning = uc_dist < op_dist
    fut["dist_nearest_open_infra_km"] = np.where(commissioning, uc_dist, op_dist)
    fut["infra_operational_score"] = fut["infra_operational_score"].fillna(0.0) + 0.70 * fut["infra_pipeline_score"].fillna(0.0)

    commute_gain = fut["commute_time_saved_min"].fillna(0.0).clip(lower=0.0, upper=25.0)
    # Apply proportional commute savings across hub travel times
    ratio_save = np.clip(1.0 - (commute_gain / np.maximum(fut["avg_hub_commute_min"].fillna(45.0), 15.0)), 0.55, 1.0)
    fut["avg_hub_commute_min"] = fut["avg_hub_commute_min"] * ratio_save
    for tt_col in ["tt_bkc_min", "tt_thane_wagle_min", "tt_airoli_it_min", "tt_belapur_cbd_min", "tt_nmia_ulwe_min"]:
        if tt_col in fut.columns:
            fut[tt_col] = fut[tt_col] * ratio_save

    return fut


def run_stage2_backtest_and_live(
    df: pd.DataFrame,
    avm_df: pd.DataFrame,
    pure_base: list[str],
    boom_feats: list[str],
    sat_emb_cols: list[str],
) -> None:
    """
    Stage 2:
      A) Blind 2022Q3 -> 2026Q3 Backtest (zero post-2022Q3 training info):
         Evaluates whether Predicted Structural Fair-Value Re-Rating + Physical Boom Score
         identifies actual 2022->2026 physical and price outperformers.
      B) Live 2026Q3 -> 2029Q3 Next-Boom Forecast across all 209 MMR hexes.
    """
    base_no_macro = [c for c in pure_base if c not in {"official_index_lag1", "official_yoy_lag1"}]
    s1_feats = list(dict.fromkeys(base_no_macro + boom_feats))
    loc_labels = build_hex_locality_labels()
    snaps = pd.read_parquet("data/processed/market_snapshots.parquet")

    # =========================================================================
    # PART A: BLIND 2022Q3 -> 2026Q3 BACKTEST (Strictly <= 2022Q3 information)
    # =========================================================================
    print("\n=== STAGE 2A: BLIND HISTORICAL BACKTEST (Standing at 2022Q3 -> Realized 2026Q3) ===")
    d8 = attach_physical_boom_targets(df, horizon_q=8)
    q_2022q3 = int(df.loc[df["quarter"] == "2022Q3", "quarter_idx"].iloc[0])
    # Train Stage 1 ONLY on 8Q physical transitions already realized on or before 2022Q3 (2019Q1..2020Q3 -> 2021Q1..2022Q3)
    tr_s1_22 = d8[(d8["fwd_realized_q_idx_8q"] <= q_2022q3) & d8["boom_composite_8q"].notna()].copy()
    orig_22 = df[df["quarter"] == "2022Q3"].sort_values("h3_id").reset_index(drop=True)

    pred_comp_22 = fit_predict_regressor("catboost", tr_s1_22, orig_22, s1_feats, "boom_composite_8q")
    pred_ndbi_22 = fit_predict_regressor("catboost", tr_s1_22, orig_22, s1_feats, "fwd_d_ndbi_8q")
    pred_viirs_22 = fit_predict_regressor("catboost", tr_s1_22, orig_22, s1_feats, "fwd_d_viirs_8q")
    pred_rera_22 = fit_predict_regressor("catboost", tr_s1_22, orig_22, s1_feats, "fwd_d_rera_8q")

    # Fit Fair-Value AVM strictly on <= 2022Q3 observed prices (2021Q2 + 2022Q3)
    tr_avm_22 = avm_df[avm_df["quarter"].isin(["2021Q2", "2022Q3"])].copy()
    avm_fn_22 = fit_avm_ensemble(tr_avm_22, pure_base, sat_emb_cols)

    fut_state_26 = simulate_future_physical_state(orig_22, pred_ndbi_22, pred_viirs_22, pred_rera_22, horizon_scale=1.5)
    v_now_22 = avm_fn_22(orig_22)
    v_fut_26 = avm_fn_22(fut_state_26)
    struct_rerating_22 = (np.exp(v_fut_26 - v_now_22) - 1.0) * 100.0

    bt = orig_22[["h3_id", "corridor"]].copy()
    bt["pred_phys_boom"] = pred_comp_22
    bt["pred_struct_rerating_pct"] = struct_rerating_22
    bt["combined_boom_score"] = (
        0.55 * pd.Series(pred_comp_22).rank(pct=True)
        + 0.45 * pd.Series(struct_rerating_22).rank(pct=True)
    ).to_numpy()

    # Compare against ACTUAL realized 2022Q3 -> 2026Q3 physical boom (all 209 hexes)
    real_26 = df[df["quarter"] == "2026Q3"].set_index("h3_id")
    orig_idx = orig_22.set_index("h3_id")
    real_d_ndbi = (real_26["ndbi_mean"] - orig_idx["ndbi_mean"]).reindex(bt["h3_id"]).to_numpy()
    real_d_viirs = (real_26["log_viirs"] - orig_idx["log_viirs"]).reindex(bt["h3_id"]).to_numpy()
    real_d_rera = np.log1p((real_26["cum_projects"] - orig_idx["cum_projects"]).clip(lower=0.0)).reindex(bt["h3_id"]).to_numpy()

    bt["real_phys_boom_4y"] = (
        0.35 * pd.Series(real_d_ndbi).rank(pct=True)
        + 0.25 * pd.Series(real_d_viirs).rank(pct=True)
        + 0.40 * pd.Series(real_d_rera).rank(pct=True)
    ).to_numpy()
    bt["real_phys_top25"] = (bt["real_phys_boom_4y"] >= bt["real_phys_boom_4y"].quantile(0.75)).astype(int)

    # Compare against ACTUAL observed 2022Q3 -> 2026Q3 price return (only hexes observed in BOTH snapshots)
    s22 = snaps[(snaps["quarter"] == "2022Q3") & (snaps["observed_tier"] != "unobserved")].set_index("h3_id")["price_per_sqft"]
    s26 = snaps[(snaps["quarter"] == "2026Q3") & (snaps["observed_tier"] != "unobserved")].set_index("h3_id")["price_per_sqft"]
    bt["p22"] = bt["h3_id"].map(s22)
    bt["p26"] = bt["h3_id"].map(s26)
    bt["real_price_ret_4y_pct"] = ((bt["p26"] / bt["p22"]) - 1.0) * 100.0

    rho_phys = spearmanr(bt["combined_boom_score"], bt["real_phys_boom_4y"]).statistic
    auc_phys = roc_auc_score(bt["real_phys_top25"], bt["combined_boom_score"])
    bt_sorted = bt.sort_values("combined_boom_score", ascending=False)
    p20_phys = float(bt_sorted.head(20)["real_phys_top25"].mean()) * 100.0
    print(f"  4-Year Realized Physical Boom (all 209 hexes): Spearman={rho_phys:+.4f} | Top-25% ROC-AUC={auc_phys:.4f} | Top-20 Precision={p20_phys:.1f}% ({p20_phys/25.0:.2f}x lift)")

    bt_px = bt.dropna(subset=["real_price_ret_4y_pct"]).copy()
    if len(bt_px) >= 20:
        for col_label, score_col in [
            ("Predicted Physical Boom Only", "pred_phys_boom"),
            ("Predicted Structural Re-Rating Only", "pred_struct_rerating_pct"),
            ("Combined Stage 1+2 Boom Score", "combined_boom_score"),
        ]:
            r_px = spearmanr(bt_px[score_col], bt_px["real_price_ret_4y_pct"]).statistic
            s_px = bt_px.sort_values(score_col, ascending=False)
            qn = max(len(s_px) // 4, 1)
            top_med = float(s_px.head(qn)["real_price_ret_4y_pct"].median())
            bot_med = float(s_px.tail(qn)["real_price_ret_4y_pct"].median())
            print(
                f"  4-Year Observed Price Return (n={len(bt_px):2d}) | {col_label:36s}: "
                f"Spearman={r_px:+.4f} | Top-Q Med={top_med:+.1f}% vs Bot-Q Med={bot_med:+.1f}% (Spread={top_med - bot_med:+.1f}pp)"
            )

    # =========================================================================
    # PART B: LIVE 2026Q3 -> 2029Q3 NEXT-BOOM FORECAST (ALL 209 MMR HEXES)
    # =========================================================================
    print("\n=== STAGE 2B: LIVE 2026Q3 -> 2029Q3 NEXT-BOOM FORECAST (All 209 MMR Hexes) ===")
    d12 = attach_physical_boom_targets(df, horizon_q=12)
    tr_s1_live = d12[d12["boom_composite_12q"].notna()].copy()
    live_26 = df[df["quarter"] == "2026Q3"].sort_values("h3_id").reset_index(drop=True)

    # Fit 3-year physical boom forecasters on all realized 3-year transitions (2019Q1..2023Q4 -> 2022Q1..2026Q4)
    p_comp_29 = fit_predict_regressor("catboost", tr_s1_live, live_26, s1_feats, "boom_composite_12q")
    p_ndbi_29 = fit_predict_regressor("catboost", tr_s1_live, live_26, s1_feats, "fwd_d_ndbi_12q")
    p_viirs_29 = fit_predict_regressor("catboost", tr_s1_live, live_26, s1_feats, "fwd_d_viirs_12q")
    p_rera_29 = fit_predict_regressor("catboost", tr_s1_live, live_26, s1_feats, "fwd_d_rera_12q")

    # Fit Fair-Value AVM on all observed real snapshots (2021Q2, 2022Q3, 2024Q2, 2026Q3)
    avm_fn_live = fit_avm_ensemble(avm_df, pure_base, sat_emb_cols)
    fut_state_29 = simulate_future_physical_state(live_26, p_ndbi_29, p_viirs_29, p_rera_29, horizon_scale=1.0)

    v_now_26 = avm_fn_live(live_26)
    v_fut_29 = avm_fn_live(fut_state_29)
    struct_rerating_29 = (np.exp(v_fut_29 - v_now_26) - 1.0) * 100.0

    # Combine with out-of-hex value gap (if observed), unpriced risk penalties (flood + RERA delay)
    live_out = live_26[[
        "h3_id", "corridor", "lat", "lon",
        "dist_nearest_open_infra_km", "dist_nearest_uc_infra_km",
        "commute_time_saved_min", "flood_risk_index", "extension_rate", "liquidity_risk_score",
        "unpriced_uc_catalyst", "buildable_headroom",
    ]].copy()
    live_out["locality"] = live_out["h3_id"].map(loc_labels).fillna(live_out["corridor"].str.replace("_", " ").str.title())
    live_out["obs_2026_sqft"] = live_out["h3_id"].map(s26).round(0)
    live_out["fair_2026_sqft"] = np.exp(v_now_26).round(0)
    live_out["proj_2029_sqft"] = np.exp(v_fut_29).round(0)
    live_out["pred_phys_boom_pctile"] = (pd.Series(p_comp_29).rank(pct=True) * 100.0).round(1)
    live_out["pred_new_rera_3y"] = np.expm1(np.clip(p_rera_29, 0.0, 5.0)).round(1)
    live_out["pred_d_ndbi_3y"] = np.round(p_ndbi_29, 4)
    live_out["struct_rerating_3y_pct"] = np.round(struct_rerating_29, 2)

    # Unpriced risk penalty (since Phase 5 DML proved retail asking prices ignore flood & RERA delays)
    risk_penalty = 0.15 * live_out["flood_risk_index"].fillna(0.25) + 0.15 * live_out["liquidity_risk_score"].fillna(0.25)
    live_out["next_boom_score"] = (
        0.50 * (live_out["pred_phys_boom_pctile"] / 100.0)
        + 0.35 * pd.Series(struct_rerating_29).rank(pct=True)
        + 0.15 * live_out["unpriced_uc_catalyst"]
        - risk_penalty
    ).round(4)

    pred_dir = ROOT / "artifacts" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out_path = pred_dir / "next_boom_2026_2029.parquet"
    live_out.to_parquet(out_path, index=False)

    print("\nTop 15 Predicted Next-Boom MMR Micro-Markets (2026Q3 -> 2029Q3):")
    show_cols = [
        "corridor", "locality", "obs_2026_sqft", "fair_2026_sqft",
        "pred_phys_boom_pctile", "pred_new_rera_3y", "struct_rerating_3y_pct",
        "unpriced_uc_catalyst", "flood_risk_index", "next_boom_score",
    ]
    print(live_out.sort_values("next_boom_score", ascending=False).head(15)[show_cols].to_string(index=False))
    print(f"\nSaved live 209-hex Next-Boom forecast -> {out_path}")


def main():
    cfg = load_config()
    panel, avm_df = build_avm_dataset(cfg)
    groups = get_physical_feature_groups(panel)
    pure_base = groups["demo_rera"] + groups["infra"] + groups["sat_summary"]
    sat_emb_cols = groups["sat_emb_raw"]

    df_feat, boom_feats = engineer_pre_boom_features(panel)
    print(f"Engineered {len(boom_feats)} strictly causal pre-boom leading features across {len(df_feat):,} hex-quarter rows.\n")

    s1_df = run_stage1_benchmarks(df_feat, pure_base, boom_feats, sat_emb_cols)
    bench_dir = ROOT / "artifacts" / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    s1_df.to_csv(bench_dir / "boom_stage1_oos.csv", index=False)
    print(f"\nSaved Stage 1 OOS boom benchmarks -> {bench_dir / 'boom_stage1_oos.csv'}")

    run_stage2_backtest_and_live(df_feat, avm_df, pure_base, boom_feats, sat_emb_cols)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Urban Alpha Two-Stage Zero-Price Next-Boom Prediction Engine.")
    parser.parse_args()
    main()