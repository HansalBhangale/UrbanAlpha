import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, brier_score_loss


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    err = y_true - y_pred
    return float(np.mean(np.maximum(alpha * err, (alpha - 1.0) * err)))


def compute_investment_score(
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    p_downside: np.ndarray,
    liquidity_risk: np.ndarray,
    lam: float = 0.35,
    gamma: float = 0.50,
    delta: float = 0.25,
) -> np.ndarray:
    """Legacy return-based score retained for backwards compatibility."""
    uncertainty = np.maximum(q90 - q10, 0.0)
    return q50 - (lam * uncertainty) - (gamma * p_downside) - (delta * liquidity_risk)


def enforce_non_crossing(
    q10: np.ndarray, q50: np.ndarray, q90: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stacked = np.sort(np.vstack([q10, q50, q90]), axis=0)
    return stacked[0], stacked[1], stacked[2]


def fit_conformal_cqr(
    y_cal: np.ndarray,
    q10_cal: np.ndarray,
    q90_cal: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """
    Split / CV Conformalized Quantile Regression (Romano et al., 2019).
    Computes finite-sample conformity offset Q_{1-alpha} strictly from out-of-fold
    or calibration residuals so test intervals achieve target (1 - alpha) coverage.
    """
    y_cal = np.asarray(y_cal, dtype=float)
    q10_cal = np.asarray(q10_cal, dtype=float)
    q90_cal = np.asarray(q90_cal, dtype=float)
    n = len(y_cal)
    if n < 5:
        return 0.0

    scores = np.maximum(q10_cal - y_cal, y_cal - q90_cal)
    level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def apply_conformal_cqr(
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    q_hat: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand/contract quantile bands by conformal offset q_hat while preserving non-crossing."""
    c10 = np.asarray(q10, dtype=float) - q_hat
    c50 = np.asarray(q50, dtype=float)
    c90 = np.asarray(q90, dtype=float) + q_hat
    return enforce_non_crossing(c10, c50, c90)


def compute_avm_screening_score(
    fair_log_p: np.ndarray,
    obs_log_p: np.ndarray,
    q10_log: np.ndarray,
    q90_log: np.ndarray,
    liquidity_risk: np.ndarray,
    flood_risk: np.ndarray,
    infra_pipeline: np.ndarray,
    delta_ndbi: np.ndarray,
    lam_unc: float = 0.25,
    delta_liq: float = 0.20,
    eta_flood: float = 0.15,
    beta_catalyst: float = 0.08,
) -> np.ndarray:
    """
    Institutional Relative-Value & Risk Screening Score:
      Score_i = ValueGap_i - lam * Width_i - delta * LiquidityRisk_i - eta * FloodRisk_i + beta * Catalyst_i
    where ValueGap_i = FairLogP_i - ObsLogP_i (positive = trading at a discount to physical fundamentals).
    """
    value_gap = np.where(np.isfinite(obs_log_p), fair_log_p - obs_log_p, 0.0)
    width = np.maximum(q90_log - q10_log, 0.0)
    liq = np.nan_to_num(liquidity_risk, nan=0.25)
    fld = np.nan_to_num(flood_risk, nan=0.20)
    inf = np.nan_to_num(infra_pipeline, nan=0.0)
    ndbi = np.clip(np.nan_to_num(delta_ndbi, nan=0.0), -0.25, 0.25)

    # Standardize catalyst term to [0, 1]-like scale so ValueGap remains primary driver
    catalyst = np.clip(inf, 0.0, 2.0) * 0.5 + np.maximum(ndbi, 0.0) * 2.0
    return value_gap - (lam_unc * width) - (delta_liq * liq) - (eta_flood * fld) + (beta_catalyst * catalyst)


def evaluate_avm_predictions(pred_df: pd.DataFrame) -> dict:
    """
    Evaluate out-of-sample Fundamental Fair-Value AVM predictions in log(INR/sqft) space.
    Required columns: quarter, corridor, y_true, q10, q50, q90
    """
    df = pred_df.dropna(subset=["y_true", "q10", "q50", "q90"]).copy()
    if df.empty:
        return {}

    y_true = df["y_true"].to_numpy(dtype=float)
    q10 = df["q10"].to_numpy(dtype=float)
    q50 = df["q50"].to_numpy(dtype=float)
    q90 = df["q90"].to_numpy(dtype=float)

    log_mae = float(np.mean(np.abs(y_true - q50)))
    log_rmse = float(np.sqrt(np.mean((y_true - q50) ** 2)))
    ss_res = float(np.sum((y_true - q50) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2_log = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

    # Price-space error metrics (INR/sqft)
    p_true = np.exp(y_true)
    p_pred = np.exp(q50)
    ape = np.abs(p_pred - p_true) / np.maximum(p_true, 1.0)
    mdape_pct = float(np.median(ape) * 100.0)
    hit_15_pct = float(np.mean(ape <= 0.15) * 100.0)

    pb10 = pinball_loss(y_true, q10, 0.10)
    pb50 = pinball_loss(y_true, q50, 0.50)
    pb90 = pinball_loss(y_true, q90, 0.90)
    mean_pinball = (pb10 + pb50 + pb90) / 3.0

    coverage_80 = float(np.mean((y_true >= q10) & (y_true <= q90)))
    interval_width = float(np.mean(q90 - q10))

    # Cross-sectional Spearman per quarter + within-corridor micro-market Spearman
    rho_all_list = []
    within_corr_list = []
    for _, q_grp in df.groupby("quarter"):
        if len(q_grp) >= 10:
            r_all = spearmanr(q_grp["q50"], q_grp["y_true"]).statistic
            if np.isfinite(r_all):
                rho_all_list.append(float(r_all))
        for _, c_grp in q_grp.groupby("corridor"):
            if len(c_grp) >= 5:
                r_c = spearmanr(c_grp["q50"], c_grp["y_true"]).statistic
                if np.isfinite(r_c):
                    within_corr_list.append(float(r_c))

    return {
        "n_obs": int(len(df)),
        "log_mae": round(log_mae, 4),
        "log_rmse": round(log_rmse, 4),
        "r2_log": round(r2_log, 4) if np.isfinite(r2_log) else np.nan,
        "mdape_pct": round(mdape_pct, 2),
        "hit_15_pct": round(hit_15_pct, 1),
        "spearman_all": round(float(np.mean(rho_all_list)), 4) if rho_all_list else np.nan,
        "within_corr_rho": round(float(np.mean(within_corr_list)), 4) if within_corr_list else np.nan,
        "pinball_mean": round(mean_pinball, 4),
        "coverage_80": round(coverage_80, 4),
        "width_log": round(interval_width, 4),
    }


def evaluate_predictions(pred_df: pd.DataFrame, top_k_list: tuple[int, ...] = (10, 20)) -> dict:
    """Legacy return-based evaluator retained for backwards compatibility."""
    df = pred_df.dropna(subset=["y_true", "q10", "q50", "q90", "score"]).copy()
    if df.empty:
        return {}

    y_true = df["y_true"].to_numpy(dtype=float)
    q10 = df["q10"].to_numpy(dtype=float)
    q50 = df["q50"].to_numpy(dtype=float)
    q90 = df["q90"].to_numpy(dtype=float)
    p_down = df["p_downside"].to_numpy(dtype=float)
    y_down = df["y_downside"].to_numpy(dtype=float)

    mae = float(np.mean(np.abs(y_true - q50)))
    rmse = float(np.sqrt(np.mean((y_true - q50) ** 2)))
    mean_pinball = (pinball_loss(y_true, q10, 0.10) + pinball_loss(y_true, q50, 0.50) + pinball_loss(y_true, q90, 0.90)) / 3.0
    coverage_80 = float(np.mean((y_true >= q10) & (y_true <= q90)))
    mean_width = float(np.mean(q90 - q10))

    brier = float(brier_score_loss(y_down, np.clip(p_down, 0.0, 1.0)))
    downside_auc = float(roc_auc_score(y_down, p_down)) if len(np.unique(y_down)) == 2 else np.nan

    spearman_q50_list, spearman_score_list = [], []
    top_k_ret = {k: [] for k in top_k_list}
    top_k_excess = {k: [] for k in top_k_list}
    top_k_downside = {k: [] for k in top_k_list}

    for _, grp in df.groupby("quarter"):
        if len(grp) < 15:
            continue
        med_bench = float(grp["y_true"].median())
        r_q50 = spearmanr(grp["q50"], grp["y_true"]).statistic
        r_score = spearmanr(grp["score"], grp["y_true"]).statistic
        if np.isfinite(r_q50):
            spearman_q50_list.append(float(r_q50))
        if np.isfinite(r_score):
            spearman_score_list.append(float(r_score))

        ranked = grp.sort_values("score", ascending=False)
        for k in top_k_list:
            sub = ranked.head(min(k, len(ranked)))
            mean_ret = float(sub["y_true"].mean())
            top_k_ret[k].append(mean_ret)
            top_k_excess[k].append(mean_ret - med_bench)
            top_k_downside[k].append(float(sub["y_downside"].mean()))

    metrics = {
        "n_obs": int(len(df)),
        "n_quarters": int(df["quarter"].nunique()),
        "mae_q50": round(mae, 5),
        "rmse_q50": round(rmse, 5),
        "pinball_mean": round(mean_pinball, 5),
        "coverage_80": round(coverage_80, 4),
        "interval_width": round(mean_width, 5),
        "spearman_q50": round(float(np.mean(spearman_q50_list)), 4) if spearman_q50_list else np.nan,
        "spearman_score": round(float(np.mean(spearman_score_list)), 4) if spearman_score_list else np.nan,
        "downside_auc": round(downside_auc, 4) if np.isfinite(downside_auc) else np.nan,
        "downside_brier": round(brier, 5),
    }
    for k in top_k_list:
        metrics[f"top{k}_net_ret"] = round(float(np.mean(top_k_ret[k])), 4) if top_k_ret[k] else np.nan
        metrics[f"top{k}_excess_ret"] = round(float(np.mean(top_k_excess[k])), 4) if top_k_excess[k] else np.nan
        metrics[f"top{k}_downside_rate"] = round(float(np.mean(top_k_downside[k])), 4) if top_k_downside[k] else np.nan
    return metrics