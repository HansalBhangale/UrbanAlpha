import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from src.models.tabular import build_avm_dataset, get_physical_feature_groups, load_config


def build_confounder_matrix(
    df: pd.DataFrame,
    confounder_cols: list[str],
    sat_emb_cols: list[str],
    include_corridor_fe: bool = True,
    n_pca: int = 6,
) -> np.ndarray:
    """Build numeric confounder matrix W (physical urban form + RERA + quarter FE [+ optional corridor FE])."""
    base_num = df[confounder_cols].copy()
    imp = SimpleImputer(strategy="median")
    X_base = imp.fit_transform(base_num)

    parts = [X_base]

    if sat_emb_cols:
        imp_s = SimpleImputer(strategy="median")
        scl_s = StandardScaler()
        pca = PCA(n_components=min(n_pca, len(sat_emb_cols)), random_state=42)
        Z = pca.fit_transform(scl_s.fit_transform(imp_s.fit_transform(df[sat_emb_cols])))
        parts.append(Z)

    q_dum = pd.get_dummies(df["quarter"].astype(str), prefix="q", drop_first=True, dtype=float).to_numpy()
    if q_dum.shape[1] > 0:
        parts.append(q_dum)

    if include_corridor_fe:
        c_dum = pd.get_dummies(df["corridor"].astype(str), prefix="corr", drop_first=True, dtype=float).to_numpy()
        if c_dum.shape[1] > 0:
            parts.append(c_dum)

    return np.hstack(parts).astype(np.float64)


def cross_fit_dml_residuals(
    W: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    groups: np.ndarray,
    is_binary: bool = False,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Hex-grouped K-fold cross-fitting for orthogonal DML nuisance functions:
      m(W) = E[Y | W]  ->  Y_tilde = Y - m_hat(W)
      e(W) = E[T | W]  ->  T_tilde = T - e_hat(W)
    """
    n = len(Y)
    y_hat = np.zeros(n, dtype=float)
    t_hat = np.zeros(n, dtype=float)

    gkf = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
    for fold_i, (tr_idx, val_idx) in enumerate(gkf.split(W, Y, groups=groups)):
        reg_y = lgb.LGBMRegressor(
            n_estimators=160,
            learning_rate=0.04,
            num_leaves=8,
            min_child_samples=12,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=8.0,
            random_state=seed + fold_i,
            n_jobs=-1,
            verbosity=-1,
        )
        reg_y.fit(W[tr_idx], Y[tr_idx])
        y_hat[val_idx] = reg_y.predict(W[val_idx])

        if is_binary and len(np.unique(T[tr_idx])) == 2:
            clf_t = lgb.LGBMClassifier(
                n_estimators=140,
                learning_rate=0.04,
                num_leaves=8,
                min_child_samples=12,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=8.0,
                random_state=seed + fold_i,
                n_jobs=-1,
                verbosity=-1,
            )
            clf_t.fit(W[tr_idx], T[tr_idx].astype(int))
            t_hat[val_idx] = np.clip(clf_t.predict_proba(W[val_idx])[:, 1], 0.05, 0.95)
        else:
            reg_t = lgb.LGBMRegressor(
                n_estimators=160,
                learning_rate=0.04,
                num_leaves=8,
                min_child_samples=12,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=8.0,
                random_state=seed + fold_i,
                n_jobs=-1,
                verbosity=-1,
            )
            reg_t.fit(W[tr_idx], T[tr_idx])
            t_hat[val_idx] = reg_t.predict(W[val_idx])

    return Y - y_hat, T - t_hat, t_hat


def estimate_clustered_theta(
    y_res: np.ndarray,
    t_res: np.ndarray,
    groups: np.ndarray,
    scale_unit: float = 1.0,
    n_boot: int = 800,
    seed: int = 42,
) -> dict:
    """
    Robinson Partially Linear DML estimator with hex-clustered sandwich SE
    and hex-cluster bootstrap 95% CI (accounting for repeated quarters per hex).
    """
    denom = float(np.sum(t_res ** 2))
    if denom < 1e-10:
        return {"theta": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_val": np.nan}

    theta_raw = float(np.sum(t_res * y_res) / denom)
    psi = t_res * (y_res - theta_raw * t_res)

    # Cluster-robust sandwich variance (clustered by h3_id)
    uniq_g, inv = np.unique(groups, return_inverse=True)
    n_clusters = len(uniq_g)
    cluster_scores = np.bincount(inv, weights=psi)
    dof_adj = n_clusters / max(n_clusters - 1, 1)
    se_raw = float(np.sqrt(dof_adj * np.sum(cluster_scores ** 2)) / denom)

    theta = theta_raw * scale_unit
    se = se_raw * abs(scale_unit)
    z_stat = theta / se if se > 1e-12 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    # Hex-cluster bootstrap 95% CI
    rng = np.random.default_rng(seed)
    c_num = np.bincount(inv, weights=t_res * y_res)
    c_den = np.bincount(inv, weights=t_res ** 2)
    boot_thetas = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_clusters, size=n_clusters)
        b_den = float(np.sum(c_den[draw]))
        if b_den > 1e-10:
            boot_thetas.append(float(np.sum(c_num[draw]) / b_den) * scale_unit)

    ci_lo, ci_hi = np.percentile(boot_thetas, [2.5, 97.5]) if boot_thetas else (np.nan, np.nan)
    pct_effect = (np.exp(theta) - 1.0) * 100.0
    pct_lo = (np.exp(ci_lo) - 1.0) * 100.0
    pct_hi = (np.exp(ci_hi) - 1.0) * 100.0

    return {
        "theta_log": round(theta, 4),
        "se_log": round(se, 4),
        "pct_uplift": round(pct_effect, 2),
        "ci95_low_pct": round(pct_lo, 2),
        "ci95_high_pct": round(pct_hi, 2),
        "p_value": round(p_val, 4),
    }


def run_placebo_refutation(
    y_res: np.ndarray,
    t_res: np.ndarray,
    groups: np.ndarray,
    scale_unit: float = 1.0,
    n_perm: int = 300,
    seed: int = 99,
) -> tuple[float, float]:
    """Permute residualized treatment across hex clusters; genuine causal estimator should yield ~0% placebo."""
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(groups)
    g_indices = [np.where(groups == g)[0] for g in uniq_g]

    # Map each hex cluster to its mean t_res, shuffle across clusters
    placebo_pcts = []
    for _ in range(n_perm):
        perm_order = rng.permutation(len(uniq_g))
        t_perm = np.empty_like(t_res)
        for new_i, old_i in enumerate(perm_order):
            src = t_res[g_indices[old_i]]
            dst_idx = g_indices[new_i]
            t_perm[dst_idx] = rng.choice(src, size=len(dst_idx), replace=True)
        den = float(np.sum(t_perm ** 2))
        if den > 1e-10:
            th = float(np.sum(t_perm * y_res) / den) * scale_unit
            placebo_pcts.append((np.exp(th) - 1.0) * 100.0)

    return round(float(np.mean(placebo_pcts)), 2), round(float(np.std(placebo_pcts)), 2)


def run_causal_analysis():
    cfg = load_config()
    panel, avm_df = build_avm_dataset(cfg)
    groups_dict = get_physical_feature_groups(panel)

    # Core non-infra physical confounders (always exclude infra cols when estimating infra treatments!)
    non_infra_phys = [
        c for c in (groups_dict["demo_rera"] + groups_dict["sat_summary"])
        if c not in {"official_index_lag1", "official_yoy_lag1"}
    ]
    sat_emb_cols = groups_dict["sat_emb_raw"]

    df = avm_df.copy().reset_index(drop=True)
    Y = df["log_price"].to_numpy(dtype=float)
    hex_groups = df["h3_id"].to_numpy()
    med_price_2026 = float(df.loc[df["quarter"] == "2026Q3", "obs_price_sqft"].median())

    # Define economically interpretable real-estate causal treatments
    treatments = [
        {
            "name": "Commute_Reduction_10min",
            "desc": "-10 min avg hub commute time (BKC/Thane/Airoli/Belapur/NMIA)",
            "T": df["avg_hub_commute_min"].to_numpy(dtype=float),
            "scale": -10.0,  # effect of 10-minute commute reduction
            "is_binary": False,
            "confounders": non_infra_phys,
        },
        {
            "name": "Operational_Transit_Within_3km",
            "desc": "Within 3.0 km of operational metro/rail/expressway node",
            "T": (df["dist_nearest_open_infra_km"].to_numpy(dtype=float) <= 3.0).astype(float),
            "scale": 1.0,
            "is_binary": True,
            "confounders": non_infra_phys,
        },
        {
            "name": "UC_Infra_Pipeline_Within_4km",
            "desc": "Within 4.0 km of under-construction metro/NMIA/tunnel node",
            "T": (df["dist_nearest_uc_infra_km"].to_numpy(dtype=float) <= 4.0).astype(float),
            "scale": 1.0,
            "is_binary": True,
            "confounders": non_infra_phys + ["dist_nearest_open_infra_km", "avg_hub_commute_min"],
        },
        {
            "name": "Flood_Risk_Penalty_Plus_025",
            "desc": "+0.25 increase in composite flood risk index (SRTM + JRC water)",
            "T": df["flood_risk_index"].to_numpy(dtype=float),
            "scale": 0.25,
            "is_binary": False,
            "confounders": [
                c for c in (non_infra_phys + groups_dict["infra"])
                if c not in {"flood_risk_index", "low_lying_frac", "water_extent_frac", "elev_mean_m"}
            ],
        },
        {
            "name": "RERA_Extension_Delay_Penalty_Plus_25pp",
            "desc": "+25pp increase in MahaRERA project extension (delay) rate",
            "T": df["extension_rate"].fillna(0.0).to_numpy(dtype=float),
            "scale": 0.25,
            "is_binary": False,
            "confounders": [
                c for c in (non_infra_phys + groups_dict["infra"])
                if c not in {"extension_rate", "liquidity_risk_score"}
            ],
        },
    ]

    print("=== URBAN ALPHA Phase 5: DOUBLE MACHINE LEARNING (DML) CAUSAL UPLIFT ===")
    print(f"Sample: {len(df)} observed hex-quarter valuations across {df['h3_id'].nunique()} unique H3 hexes")
    print(f"Reference 2026Q3 MMR Median Price: INR {med_price_2026:,.0f}/sqft\n")

    results = []
    commute_dml_cache = None

    for spec in ["MMR_Wide_Physical", "Within_Corridor_FE"]:
        use_corr_fe = spec == "Within_Corridor_FE"
        for tr in treatments:
            W = build_confounder_matrix(
                df, tr["confounders"], sat_emb_cols, include_corridor_fe=use_corr_fe, n_pca=6
            )
            y_res, t_res, _ = cross_fit_dml_residuals(
                W, tr["T"], Y, groups=hex_groups, is_binary=tr["is_binary"], n_splits=5, seed=42
            )
            est = estimate_clustered_theta(y_res, t_res, groups=hex_groups, scale_unit=tr["scale"], n_boot=800)
            p_mean, p_std = run_placebo_refutation(y_res, t_res, groups=hex_groups, scale_unit=tr["scale"], n_perm=300)

            inr_impact = round(med_price_2026 * (est["pct_uplift"] / 100.0), 0) if np.isfinite(est["pct_uplift"]) else np.nan
            row = {
                "specification": spec,
                "treatment": tr["name"],
                "pct_uplift": est["pct_uplift"],
                "ci95_low_pct": est["ci95_low_pct"],
                "ci95_high_pct": est["ci95_high_pct"],
                "inr_sqft_at_med": inr_impact,
                "p_value": est["p_value"],
                "placebo_mean_pct": p_mean,
                "placebo_std_pct": p_std,
                "treated_share": round(float(np.mean(tr["T"])), 3) if tr["is_binary"] else np.nan,
            }
            results.append(row)

            if spec == "Within_Corridor_FE" and tr["name"] == "Commute_Reduction_10min":
                commute_dml_cache = (y_res, t_res)

    res_df = pd.DataFrame(results)
    for spec in ["MMR_Wide_Physical", "Within_Corridor_FE"]:
        print(f"--- Specification: {spec} ---")
        sub = res_df[res_df["specification"] == spec][
            ["treatment", "pct_uplift", "ci95_low_pct", "ci95_high_pct", "inr_sqft_at_med", "p_value", "placebo_mean_pct"]
        ]
        print(sub.to_string(index=False))
        print()

    # Heterogeneous CATE by Corridor for Within-Corridor Commute Reduction (-10 min)
    cate_rows = []
    if commute_dml_cache is not None:
        y_res, t_res = commute_dml_cache
        print("--- Heterogeneous Causal Uplift (CATE) by Corridor: -10 min Commute Reduction (Within-Corridor FE) ---")
        for corr, idx in df.groupby("corridor").groups.items():
            if len(idx) < 20:
                continue
            c_est = estimate_clustered_theta(
                y_res[idx], t_res[idx], groups=hex_groups[idx], scale_unit=-10.0, n_boot=500
            )
            c_med = float(df.loc[idx, "obs_price_sqft"].median())
            cate_rows.append({
                "corridor": corr,
                "n_obs": int(len(idx)),
                "n_hexes": int(df.loc[idx, "h3_id"].nunique()),
                "pct_uplift_per_10min": c_est["pct_uplift"],
                "ci95_low_pct": c_est["ci95_low_pct"],
                "ci95_high_pct": c_est["ci95_high_pct"],
                "inr_sqft_lift": round(c_med * (c_est["pct_uplift"] / 100.0), 0),
                "p_value": c_est["p_value"],
            })
        cate_df = pd.DataFrame(cate_rows).sort_values("pct_uplift_per_10min", ascending=False)
        print(cate_df.to_string(index=False))

    # Project causal pipeline commute-savings uplift onto all 209 MMR hexes at 2026Q3
    within_commute = res_df[
        (res_df["specification"] == "Within_Corridor_FE") & (res_df["treatment"] == "Commute_Reduction_10min")
    ].iloc[0]
    theta_per_min = float(np.log(1.0 + within_commute["pct_uplift"] / 100.0)) / 10.0

    live_26 = panel[panel["quarter"] == "2026Q3"][
        ["h3_id", "corridor", "commute_time_saved_min", "dist_nearest_open_infra_km", "dist_nearest_uc_infra_km", "flood_risk_index", "extension_rate"]
    ].copy()
    live_26["causal_commute_uplift_pct"] = ((np.exp(theta_per_min * live_26["commute_time_saved_min"].fillna(0.0)) - 1.0) * 100.0).round(2)

    bench_dir = ROOT / "artifacts" / "benchmarks"
    pred_dir = ROOT / "artifacts" / "predictions"
    bench_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    res_df.to_csv(bench_dir / "phase5_causal_uplift.csv", index=False)
    if cate_rows:
        pd.DataFrame(cate_rows).to_csv(bench_dir / "phase5_causal_cate_by_corridor.csv", index=False)
    live_26.to_parquet(pred_dir / "causal_uplift_2026q3.parquet", index=False)

    print(f"\nSaved Phase 5 causal tables -> {bench_dir / 'phase5_causal_uplift.csv'}")
    print(f"Saved 209-hex causal uplift projections -> {pred_dir / 'causal_uplift_2026q3.parquet'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Urban Alpha Phase 5 Double Machine Learning Causal Uplift.")
    parser.parse_args()
    run_causal_analysis()