import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml
import mlflow
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostRegressor
import lightgbm as lgb

from src.evaluation.metrics import (
    apply_conformal_cqr,
    compute_avm_screening_score,
    enforce_non_crossing,
    evaluate_avm_predictions,
    fit_conformal_cqr,
)


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def get_physical_feature_groups(panel: pd.DataFrame) -> dict[str, list[str]]:
    """
    Compact, orthogonal physical feature groups (50 features incl. 6 Sat-PCA) with zero
    portal/listing prices as inputs; `official_index_lag1` and `official_yoy_lag1` are two
    lagged official macro indices. Replaces straight-line hub times with barrier-aware OSRM
    road times and keeps composite OSM civic/commercial indices to prevent small-sample tree dilution.
    """
    geo_id = ["corridor", "lat", "lon"]
    demo_rera = [
        "pop_density_per_km2", "elev_mean_m", "flood_risk_index",
        "cum_projects", "new_projects_launched", "launches_4q_rolling", "launch_velocity_yoy",
        "active_projects", "extension_rate", "promoter_hhi", "supply_pressure_index",
        "liquidity_risk_score", "official_index_lag1", "official_yoy_lag1",
        # Compact OSM civic & commercial ecosystem
        "dist_nearest_mall_km", "dist_nearest_office_km",
        "osm_civic_index", "osm_commercial_index", "osm_livability_index",
        # k=1 spatial neighborhood context
        "nbr1_ndbi_mean", "nbr1_viirs_rad_mean", "nbr1_osm_livability_index",
    ]
    infra = [
        "dist_nearest_open_infra_km", "dist_nearest_uc_infra_km",
        "infra_operational_score", "infra_pipeline_score",
        "avg_hub_commute_min", "commute_time_saved_min",
        # OSM suburban rail access
        "dist_nearest_rail_km", "osm_rail_access_score",
        # Barrier-aware OSRM road travel times & circuity
        "road_tt_bkc_min", "road_tt_thane_wagle_min", "road_tt_airoli_min",
        "road_tt_belapur_min", "road_tt_nmia_min",
        "road_avg_hub_min", "road_min_job_hub_min", "road_circuity_ratio",
        "nbr1_road_avg_hub_min",
    ]
    sat_summary = [
        "cnn_pred_delta_ndbi", "cnn_pred_ndbi",
        "ndbi_mean", "ndvi_mean",
        "viirs_rad_mean", "viirs_rad_yoy_growth",
    ]
    sat_emb_raw = sorted([c for c in panel.columns if c.startswith("sat_emb_")])

    return {
        "geo_id": [c for c in geo_id if c in panel.columns],
        "demo_rera": [c for c in demo_rera if c in panel.columns],
        "infra": [c for c in infra if c in panel.columns],
        "sat_summary": [c for c in sat_summary if c in panel.columns],
        "sat_emb_raw": sat_emb_raw,
    }


def add_infold_sat_pca(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    sat_emb_cols: list[str],
    n_components: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Fit Imputer + StandardScaler + PCA strictly on training rows to compress 32 CNN dims without variance blowup."""
    tr = tr_df.copy()
    te = te_df.copy()
    if not sat_emb_cols:
        return tr, te, []

    k = min(n_components, len(sat_emb_cols), max(2, len(tr) // 10))
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    pca = PCA(n_components=k, random_state=42)

    Z_tr = pca.fit_transform(scl.fit_transform(imp.fit_transform(tr[sat_emb_cols])))
    Z_te = pca.transform(scl.transform(imp.transform(te[sat_emb_cols])))

    pca_cols = [f"sat_pca_{i:02d}" for i in range(k)]
    for i, c in enumerate(pca_cols):
        tr[c] = Z_tr[:, i]
        te[c] = Z_te[:, i]
    return tr, te, pca_cols


def _detect_cat_cols(df: pd.DataFrame, features: list[str]) -> list[str]:
    return [
        c for c in features
        if pd.api.types.is_string_dtype(df[c])
        or isinstance(df[c].dtype, pd.CategoricalDtype)
        or df[c].dtype == "object"
    ]


def fit_predict_raw(
    model_type: str,
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    features: list[str],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_tr = tr_df["log_price"].to_numpy(dtype=float)

    if model_type == "corridor_median":
        med_by_corr = tr_df.groupby("corridor")["log_price"].median().to_dict()
        global_med = float(np.median(y_tr))
        q50 = te_df["corridor"].map(med_by_corr).fillna(global_med).to_numpy(dtype=float)
        resid_std = max(float(np.std(y_tr - tr_df["corridor"].map(med_by_corr).fillna(global_med).to_numpy())), 0.10)
        return q50 - 1.28 * resid_std, q50, q50 + 1.28 * resid_std

    if model_type == "ridge":
        num_feats = [c for c in features if c not in _detect_cat_cols(tr_df, features)]
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        X_tr = np.clip(scl.fit_transform(imp.fit_transform(tr_df[num_feats])), -6.0, 6.0)
        X_te = np.clip(scl.transform(imp.transform(te_df[num_feats])), -6.0, 6.0)

        model = RidgeCV(alphas=np.logspace(-1, 3, 25))
        model.fit(X_tr, y_tr)
        q50 = model.predict(X_te)
        # Base Gaussian band (recalibrated via CQR afterwards)
        tr_std = max(float(np.std(y_tr - model.predict(X_tr))), 0.08)
        return q50 - 1.28 * tr_std, q50, q50 + 1.28 * tr_std

    if model_type == "catboost":
        X_tr = tr_df[features].copy()
        X_te = te_df[features].copy()
        cat_cols = _detect_cat_cols(X_tr, features)
        for c in cat_cols:
            X_tr[c] = X_tr[c].astype(str).astype(object)
            X_te[c] = X_te[c].astype(str).astype(object)

        reg = CatBoostRegressor(
            loss_function="MultiQuantile:alpha=0.1,0.5,0.9",
            iterations=320,
            learning_rate=0.04,
            depth=4,
            l2_leaf_reg=12.0,
            random_seed=seed,
            verbose=False,
            thread_count=-1,
        )
        reg.fit(X_tr, y_tr, cat_features=cat_cols if cat_cols else None)
        preds = reg.predict(X_te)
        return enforce_non_crossing(preds[:, 0], preds[:, 1], preds[:, 2])

    if model_type == "lgbm":
        X_tr = tr_df[features].copy()
        X_te = te_df[features].copy()
        cat_cols = _detect_cat_cols(X_tr, features)
        for c in cat_cols:
            cats = sorted(set(X_tr[c].astype(str)).union(set(X_te[c].astype(str))))
            X_tr[c] = pd.Categorical(X_tr[c].astype(str), categories=cats)
            X_te[c] = pd.Categorical(X_te[c].astype(str), categories=cats)

        q_preds = {}
        for alpha in (0.1, 0.5, 0.9):
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=220,
                learning_rate=0.035,
                num_leaves=10,
                min_child_samples=10,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=8.0,
                random_seed=seed,
                n_jobs=-1,
                verbosity=-1,
            )
            model.fit(X_tr, y_tr)
            q_preds[alpha] = model.predict(X_te)
        return enforce_non_crossing(q_preds[0.1], q_preds[0.5], q_preds[0.9])

    raise ValueError(f"Unknown model_type: {model_type}")


def fit_predict_with_cqr(
    model_type: str,
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    base_feats: list[str],
    sat_emb_cols: list[str],
    use_sat_pca: bool = True,
    alpha: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Fit model on training fold + calibrate 80% intervals using hex-grouped 5-fold CV+ CQR
    strictly inside tr_df (zero test leakage, zero spatial memorization).
    """
    # 1. Hex-grouped CV inside tr_df to collect unbiased out-of-hex calibration residuals
    gkf = GroupKFold(n_splits=min(5, tr_df["h3_id"].nunique()))
    cal_y, cal_q10, cal_q90 = [], [], []

    for sub_tr_idx, sub_val_idx in gkf.split(tr_df, groups=tr_df["h3_id"]):
        sub_tr = tr_df.iloc[sub_tr_idx]
        sub_val = tr_df.iloc[sub_val_idx]
        if use_sat_pca:
            sub_tr, sub_val, pca_cols = add_infold_sat_pca(sub_tr, sub_val, sat_emb_cols)
            feats = base_feats + pca_cols
        else:
            feats = base_feats

        p10, _, p90 = fit_predict_raw(model_type, sub_tr, sub_val, feats, seed=seed)
        cal_y.append(sub_val["log_price"].to_numpy(dtype=float))
        cal_q10.append(p10)
        cal_q90.append(p90)

    q_hat = fit_conformal_cqr(
        np.concatenate(cal_y),
        np.concatenate(cal_q10),
        np.concatenate(cal_q90),
        alpha=alpha,
    )

    # 2. Fit full training fold and predict test fold with conformal adjustment
    if use_sat_pca:
        tr_full, te_full, pca_cols = add_infold_sat_pca(tr_df, te_df, sat_emb_cols)
        feats = base_feats + pca_cols
    else:
        tr_full, te_full = tr_df, te_df
        feats = base_feats

    raw_q10, raw_q50, raw_q90 = fit_predict_raw(model_type, tr_full, te_full, feats, seed=seed)
    c10, c50, c90 = apply_conformal_cqr(raw_q10, raw_q50, raw_q90, q_hat)
    return c10, c50, c90, q_hat


def build_avm_dataset(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge master panel with pure observed market snapshots (zero synthetic/fallback targets)."""
    panel = pd.read_parquet(cfg["paths"]["master_panel_parquet"])
    snaps = pd.read_parquet("data/processed/market_snapshots.parquet")
    obs = snaps[snaps["observed_tier"] != "unobserved"][
        ["h3_id", "quarter", "price_per_sqft", "observed_tier", "n_listings"]
    ].copy()
    obs = obs.rename(columns={"price_per_sqft": "obs_price_sqft"})
    obs["log_price"] = np.log(obs["obs_price_sqft"])

    avm_df = (
        panel.drop(columns=["observed_tier", "n_listings", "obs_price_sqft", "log_price"], errors="ignore")
        .merge(obs, on=["h3_id", "quarter"], how="inner")
    )
    return panel, avm_df


def run_avm_benchmarks():
    cfg = load_config()
    panel, avm_df = build_avm_dataset(cfg)
    groups = get_physical_feature_groups(panel)

    # Causal temporal walk-forward folds across independent real portals
    folds = [
        ("wf_2024_makaan", ["2021Q2", "2022Q3"], "2024Q2"),
        ("wf_2026_squareyards", ["2021Q2", "2022Q3", "2024Q2"], "2026Q3"),
    ]

    pure_base = groups["demo_rera"] + groups["infra"] + groups["sat_summary"]
    geo_base = groups["geo_id"] + pure_base
    no_infra_base = groups["demo_rera"] + groups["sat_summary"]

    experiments = [
        ("A0_corridor_median", "corridor_median", groups["geo_id"], False),
        ("A1_ridge_pure_phys_pca", "ridge", pure_base, True),
        ("A2_lgbm_pure_phys_pca", "lgbm", pure_base, True),
        ("A3_catboost_geo_phys_pca", "catboost", geo_base, True),
        ("A4_catboost_pure_phys_pca", "catboost", pure_base, True),
        ("A5_ablation_no_infra_pca", "catboost", no_infra_base, True),
    ]

    print("=== URBAN ALPHA Phase 2: ZERO-LISTING-PRICE PHYSICAL AVM (2 LAGGED MACRO INDICES) + HEX-GROUPED CQR ===")
    for fname, tr_qs, te_q in folds:
        n_tr = int(avm_df["quarter"].isin(tr_qs).sum())
        n_te = int((avm_df["quarter"] == te_q).sum())
        print(f"  Fold {fname:20s}: train {tr_qs} ({n_tr} rows) -> OOS test [{te_q}] ({n_te} rows)")

    artifacts_dir = (ROOT / "artifacts").resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(artifacts_dir / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("urban_alpha_phase2_avm_cqr")

    summary_rows = []
    fold_rows = []
    oof_frames = []

    for exp_name, model_type, base_feats, use_pca in experiments:
        exp_preds = []
        for fname, tr_qs, te_q in folds:
            tr_df = avm_df[avm_df["quarter"].isin(tr_qs)].copy()
            te_df = avm_df[avm_df["quarter"] == te_q].copy()

            q10, q50, q90, q_hat = fit_predict_with_cqr(
                model_type, tr_df, te_df, base_feats, groups["sat_emb_raw"], use_sat_pca=use_pca
            )
            out = te_df[["h3_id", "corridor", "quarter", "obs_price_sqft", "observed_tier", "liquidity_risk_score", "flood_risk_index", "infra_pipeline_score", "cnn_pred_delta_ndbi"]].copy()
            out["model"] = exp_name
            out["fold"] = fname
            out["y_true"] = te_df["log_price"].to_numpy(dtype=float)
            out["q10"], out["q50"], out["q90"] = q10, q50, q90
            out["cqr_qhat"] = round(q_hat, 4)
            out["fair_price_sqft"] = np.exp(q50)
            out["value_gap_log"] = q50 - out["y_true"]
            exp_preds.append(out)

            fm = evaluate_avm_predictions(out)
            fm["model"] = exp_name
            fm["fold"] = fname
            fm["cqr_qhat"] = round(q_hat, 4)
            fold_rows.append(fm)

        oof_df = pd.concat(exp_preds, ignore_index=True)
        oof_frames.append(oof_df)
        overall = evaluate_avm_predictions(oof_df)
        overall["model"] = exp_name
        overall["n_features"] = len(base_feats) + (6 if use_pca else 0)
        summary_rows.append(overall)

        with mlflow.start_run(run_name=exp_name):
            mlflow.log_params({"model_type": model_type, "use_sat_pca": use_pca, "n_features": overall["n_features"]})
            mlflow.log_metrics({k: v for k, v in overall.items() if isinstance(v, (int, float)) and np.isfinite(v)})

    summary_df = pd.DataFrame(summary_rows)
    fold_df = pd.DataFrame(fold_rows)

    cols = ["model", "n_features", "spearman_all", "within_corr_rho", "r2_log", "mdape_pct", "hit_15_pct", "log_mae", "pinball_mean", "coverage_80", "width_log"]
    print("\n=== Pooled OOS Results (2024Q2 Makaan + 2026Q3 Square Yards) ===")
    print(summary_df[cols].to_string(index=False))

    print("\n=== Breakdown by OOS Portal Fold (2026Q3 Square Yards Focus) ===")
    f26 = fold_df[fold_df["fold"] == "wf_2026_squareyards"]
    print(f26[["model", "spearman_all", "within_corr_rho", "r2_log", "mdape_pct", "hit_15_pct", "coverage_80", "cqr_qhat"]].to_string(index=False))

    # Leave-One-Corridor-Out: Linear Extrapolation (Ridge) vs Trees (CatBoost Pure Physical)
    print("\n=== Unseen-Corridor Extrapolation Check (LOCO -> 2026Q3 Square Yards) ===")
    tr_loco_base = avm_df[avm_df["quarter"].isin(["2021Q2", "2022Q3", "2024Q2"])].copy()
    te_loco_base = avm_df[avm_df["quarter"] == "2026Q3"].copy()
    loco_rows = []
    for holdout in ["thane", "navi_mumbai", "panvel", "kalyan_dombivli", "vasai_virar"]:
        tr_g = tr_loco_base[tr_loco_base["corridor"] != holdout]
        te_g = te_loco_base[te_loco_base["corridor"] == holdout]
        if len(te_g) < 8:
            continue
        for m_label, m_type in [("Ridge_PurePhys", "ridge"), ("CatBoost_PurePhys", "catboost")]:
            q10, q50, q90, _ = fit_predict_with_cqr(m_type, tr_g, te_g, pure_base, groups["sat_emb_raw"], use_sat_pca=True)
            tmp = te_g[["corridor", "quarter"]].copy()
            tmp["y_true"] = te_g["log_price"].to_numpy(dtype=float)
            tmp["q10"], tmp["q50"], tmp["q90"] = q10, q50, q90
            m = evaluate_avm_predictions(tmp)
            loco_rows.append({"corridor": holdout, "model": m_label, "within_rho": m["within_corr_rho"], "mdape_pct": m["mdape_pct"], "coverage_80": m["coverage_80"]})
    print(pd.DataFrame(loco_rows).to_string(index=False))

    # Score all 209 MMR hexes at 2026Q3 using full real history for downstream screening/API
    live_df = panel[panel["quarter"] == "2026Q3"].copy()
    q10_l, q50_l, q90_l, q_hat_l = fit_predict_with_cqr(
        "catboost", avm_df, live_df, pure_base, groups["sat_emb_raw"], use_sat_pca=True
    )
    snaps_26 = pd.read_parquet("data/processed/market_snapshots.parquet")
    s26 = snaps_26[snaps_26["quarter"] == "2026Q3"].set_index("h3_id")
    live_out = live_df[["h3_id", "corridor", "lat", "lon", "quarter", "liquidity_risk_score", "flood_risk_index", "infra_pipeline_score", "cnn_pred_delta_ndbi"]].copy()
    live_out["obs_price_sqft"] = live_out["h3_id"].map(s26["price_per_sqft"])
    live_out["obs_tier"] = live_out["h3_id"].map(s26["observed_tier"])
    live_out["fair_q10_sqft"] = np.exp(q10_l).round(0)
    live_out["fair_q50_sqft"] = np.exp(q50_l).round(0)
    live_out["fair_q90_sqft"] = np.exp(q90_l).round(0)
    live_out["value_gap_pct"] = ((live_out["fair_q50_sqft"] / live_out["obs_price_sqft"]) - 1.0) * 100.0
    live_out["screening_score"] = compute_avm_screening_score(
        fair_log_p=q50_l,
        obs_log_p=np.log(live_out["obs_price_sqft"].to_numpy(dtype=float)),
        q10_log=q10_l,
        q90_log=q90_l,
        liquidity_risk=live_out["liquidity_risk_score"].to_numpy(dtype=float),
        flood_risk=live_out["flood_risk_index"].to_numpy(dtype=float),
        infra_pipeline=live_out["infra_pipeline_score"].to_numpy(dtype=float),
        delta_ndbi=live_out["cnn_pred_delta_ndbi"].to_numpy(dtype=float),
    )

    bench_dir = ROOT / "artifacts" / "benchmarks"
    pred_dir = ROOT / "artifacts" / "predictions"
    bench_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(bench_dir / "phase2_avm_tabular.csv", index=False)
    fold_df.to_csv(bench_dir / "phase2_avm_tabular_by_fold.csv", index=False)
    pd.concat(oof_frames, ignore_index=True).to_parquet(pred_dir / "avm_tabular_oof.parquet", index=False)
    live_out.to_parquet(pred_dir / "avm_2026q3_live_tabular.parquet", index=False)

    print(f"\nSaved Phase 2 AVM benchmarks -> {bench_dir / 'phase2_avm_tabular.csv'}")
    print(f"Saved Phase 2 OOF & live 209-hex scores -> {pred_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Urban Alpha Phase 2 Zero-Price Physical AVM + CQR Benchmarks.")
    parser.parse_args()
    run_avm_benchmarks()