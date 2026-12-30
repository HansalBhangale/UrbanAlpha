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
import geopandas as gpd
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostRegressor
import lightgbm as lgb

from src.models.tabular import build_avm_dataset, get_physical_feature_groups, load_config
from src.models.st_gnn import (
    build_dynamic_graph_tensors,
    get_seq_window,
    train_single_gat_model,
)
from src.models.boom_engine import (
    attach_physical_boom_targets,
    engineer_pre_boom_features,
    fit_predict_regressor,
)


# Hub-specific impact multipliers per MMR infrastructure project (14 projects total).
# Hand-specified analyst priors, not estimated parameters; documented in README §4–§5.
PROJECT_HUB_WEIGHTS = {
    "NM_METRO_L1":           {"bkc": 0.15, "thane_wagle": 0.15, "airoli": 0.40, "belapur": 1.00, "nmia": 0.80, "lower_parel": 0.10},
    "ATAL_SETU_MTHL":        {"bkc": 0.85, "thane_wagle": 0.05, "airoli": 0.10, "belapur": 0.25, "nmia": 0.60, "lower_parel": 1.00},
    "NMIA_AIRPORT":          {"bkc": 0.20, "thane_wagle": 0.10, "airoli": 0.20, "belapur": 0.60, "nmia": 1.00, "lower_parel": 0.20},
    "METRO_L9_P1":           {"bkc": 0.90, "thane_wagle": 0.20, "airoli": 0.10, "belapur": 0.05, "nmia": 0.05, "lower_parel": 0.85},
    "METRO_L9_P2":           {"bkc": 0.90, "thane_wagle": 0.20, "airoli": 0.10, "belapur": 0.05, "nmia": 0.05, "lower_parel": 0.85},
    "METRO_L4_4A":           {"bkc": 0.95, "thane_wagle": 1.00, "airoli": 0.50, "belapur": 0.20, "nmia": 0.10, "lower_parel": 0.85},
    "METRO_L5_P1":           {"bkc": 0.35, "thane_wagle": 1.00, "airoli": 0.65, "belapur": 0.10, "nmia": 0.05, "lower_parel": 0.25},
    "METRO_L5_P2":           {"bkc": 0.30, "thane_wagle": 0.90, "airoli": 0.55, "belapur": 0.10, "nmia": 0.05, "lower_parel": 0.20},
    "METRO_L12":             {"bkc": 0.25, "thane_wagle": 0.40, "airoli": 0.80, "belapur": 0.95, "nmia": 0.85, "lower_parel": 0.20},
    "METRO_L13":             {"bkc": 0.85, "thane_wagle": 0.20, "airoli": 0.10, "belapur": 0.05, "nmia": 0.05, "lower_parel": 0.80},
    "AIROLI_KATAI_FWY":      {"bkc": 0.45, "thane_wagle": 0.55, "airoli": 1.00, "belapur": 0.45, "nmia": 0.30, "lower_parel": 0.35},
    "THANE_BORIVALI_TUNNEL": {"bkc": 0.85, "thane_wagle": 0.90, "airoli": 0.35, "belapur": 0.10, "nmia": 0.10, "lower_parel": 0.80},
    "KHARGHAR_TURBHE_LINK":  {"bkc": 0.45, "thane_wagle": 0.35, "airoli": 0.70, "belapur": 0.95, "nmia": 0.75, "lower_parel": 0.40},
    "ULWE_COASTAL_ROAD":     {"bkc": 0.60, "thane_wagle": 0.10, "airoli": 0.15, "belapur": 0.65, "nmia": 1.00, "lower_parel": 0.65},
}

HUB_COL_MAP = {
    "bkc":         ("tt_bkc_min", "road_tt_bkc_min"),
    "thane_wagle": ("tt_thane_wagle_min", "road_tt_thane_wagle_min"),
    "airoli":      ("tt_airoli_it_min", "road_tt_airoli_min"),
    "belapur":     ("tt_belapur_cbd_min", "road_tt_belapur_min"),
    "nmia":        ("tt_nmia_ulwe_min", "road_tt_nmia_min"),
    "lower_parel": (None, "road_tt_lower_parel_min"),
}

# Features excluded from counterfactual valuation so opening an UC line never triggers
# a fake "pipeline vanished" penalty or macro-index drift
COUNTERFACTUAL_EXCLUDE = {
    "dist_nearest_uc_infra_km",
    "infra_pipeline_score",
    "official_index_lag1",
    "official_yoy_lag1",
}

# Greater Mumbai promoter-office / cross-boundary strings that should never label outer MMR hexes
MUMBAI_PROMOTER_BLACKLIST = {
    "andheri", "andheri east", "andheri west", "bandra", "bandra east", "bandra west",
    "borivali", "borivali east", "borivali west", "kandivali", "malad", "goregaon",
    "mulund", "mulund west", "mulund east", "bhandup", "kanjurmarg", "vikhroli",
    "powai", "ghatkopar", "kurla", "chembur", "dadar", "worli", "lower parel",
    "colaba", "santacruz", "vile parle", "juhu", "dahisar", "mumbai", "mumbai suburban",
}

# Foreign corridor keywords to reject if they bleed into another corridor's hex label
CORRIDOR_FOREIGN_TOKENS = {
    "thane":           ("vasai", "virar", "panvel", "ulwe", "kharghar", "kalyan", "dombivli"),
    "bhiwandi":        ("vasai", "virar", "panvel", "ulwe", "kharghar", "mira"),
    "navi_mumbai":     ("vasai", "virar", "bhiwandi", "mira", "kalyan"),
    "panvel":          ("vasai", "virar", "bhiwandi", "thane", "mira"),
    "kalyan_dombivli": ("vasai", "virar", "panvel", "ulwe", "mira"),
    "mira_bhayandar":  ("panvel", "ulwe", "kharghar", "kalyan", "dombivli", "bhiwandi"),
    "vasai_virar":     ("panvel", "ulwe", "kharghar", "kalyan", "dombivli", "bhiwandi", "thane"),
}


def q_str_to_int(q_str: str) -> int:
    return int(str(q_str)[:4]) * 4 + (int(str(q_str)[-1]) - 1)


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Rank-based partial correlation of x and y controlling linearly for confounder z."""
    rx = pd.Series(x).rank().to_numpy(dtype=float)
    ry = pd.Series(y).rank().to_numpy(dtype=float)
    rz = pd.Series(z).rank().to_numpy(dtype=float)
    rz = (rz - rz.mean()) / (rz.std() + 1e-12)
    rx_res = rx - np.dot(rx - rx.mean(), rz) / len(rz) * rz
    ry_res = ry - np.dot(ry - ry.mean(), rz) / len(rz) * rz
    return float(spearmanr(rx_res, ry_res).statistic)


def _is_valid_label_for_corridor(label: str, corridor: str) -> bool:
    low = label.strip().lower()
    if len(low) < 3 or low in {"not available", "na", "none", "null", "unknown"}:
        return False
    if low in MUMBAI_PROMOTER_BLACKLIST:
        return False
    for tok in CORRIDOR_FOREIGN_TOKENS.get(corridor, ()):
        if tok in low:
            return False
    return True


def build_clean_hex_labels(cfg: dict, hex_gdf: gpd.GeoDataFrame) -> dict[str, str]:
    """
    Build GPS-verified, corridor-hygienic locality labels per H3 hex:
      1. Primary: Makaan 70k GPS locality mode requiring >= 3 listings in the hex
      2. Secondary: MahaRERA revenue `village_clean` mode (plot village, never promoter office)
      3. Scrubs Greater Mumbai promoter-office strings and cross-corridor mismatches
    """
    res = cfg["spatial"]["h3_resolution"]
    h2corr = hex_gdf.set_index("h3_id")["corridor"].to_dict()
    labels: dict[str, str] = {}

    makaan_csv = Path("data/raw/market/kaggle/mumbai-house-price-data-cleaned.csv")
    if makaan_csv.exists():
        mk = pd.read_csv(makaan_csv, usecols=["latitude", "longitude", "locality"])
        mk = mk.dropna(subset=["latitude", "longitude", "locality"]).copy()
        mk["lat"] = pd.to_numeric(mk["latitude"], errors="coerce")
        mk["lon"] = pd.to_numeric(mk["longitude"], errors="coerce")
        mk = mk[mk["lat"].between(18.85, 19.60) & mk["lon"].between(72.70, 73.30)].copy()
        mk["h3_id"] = [h3.latlng_to_cell(float(la), float(lo), res) for la, lo in zip(mk["lat"], mk["lon"])]
        mk = mk[mk["h3_id"].isin(h2corr)].copy()
        mk["loc"] = mk["locality"].astype(str).str.strip().str.title()
        mk["valid"] = [
            _is_valid_label_for_corridor(loc, h2corr[h_id])
            for h_id, loc in zip(mk["h3_id"], mk["loc"])
        ]
        mk = mk[mk["valid"]]
        top_mk = (
            mk.groupby(["h3_id", "loc"]).size().reset_index(name="n")
            .query("n >= 3")
            .sort_values(["h3_id", "n"], ascending=[True, False])
            .drop_duplicates("h3_id")
        )
        labels.update(top_mk.set_index("h3_id")["loc"].to_dict())

    rera_csv = Path("data/raw/market/maharera_projects.csv")
    if rera_csv.exists():
        rera = pd.read_csv(rera_csv, usecols=["h3_id", "village_clean"])
        rera = rera[rera["h3_id"].isin(h2corr)].copy()
        rera["vil"] = rera["village_clean"].fillna("").astype(str).str.strip().str.title()
        rera["valid"] = [
            _is_valid_label_for_corridor(vil, h2corr[h_id])
            for h_id, vil in zip(rera["h3_id"], rera["vil"])
        ]
        rera = rera[rera["valid"]]
        top_v = (
            rera.groupby(["h3_id", "vil"]).size().reset_index(name="n")
            .sort_values(["h3_id", "n"], ascending=[True, False])
            .drop_duplicates("h3_id")
        )
        for h_id, vil in top_v.set_index("h3_id")["vil"].items():
            labels.setdefault(h_id, vil)

    return labels


def simulate_causal_future_state_and_graph(
    origin_df: pd.DataFrame,
    infra_events: pd.DataFrame,
    hex_gdf: gpd.GeoDataFrame,
    adj_origin: np.ndarray,
    edge_origin: np.ndarray,
    hex_ids: list[str],
    origin_q: str,
    horizon_q: int,
    pred_d_ndbi: np.ndarray,
    pred_d_viirs: np.ndarray,
    pred_d_rera: np.ndarray,
    phys_scale: float = 1.0,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Strictly causal counterfactual state (X_fut, adj_fut, edge_fut):
      - Only projects with announced_q <= origin_q are visible
      - Uses planned_open_q (never future actual_open_q) for opening status
      - Applies hub-specific commute reductions (capped at -30% per hub)
    """
    t0 = q_str_to_int(origin_q)
    t_fut = t0 + horizon_q

    fut = origin_df.sort_values("h3_id").reset_index(drop=True).copy()
    assert fut["h3_id"].tolist() == hex_ids
    h2i = {h: i for i, h in enumerate(hex_ids)}
    hex_xy = hex_gdf.set_index("h3_id").loc[hex_ids, ["utm_x", "utm_y"]].to_numpy(dtype=np.float64)
    N = len(hex_ids)

    # 1. Stage 1 physical urbanization & developer activity shift
    fut["ndbi_mean"] = np.clip(fut["ndbi_mean"].fillna(0.0) + pred_d_ndbi * phys_scale, -0.5, 0.5)
    if "cnn_pred_ndbi" in fut.columns:
        fut["cnn_pred_ndbi"] = np.clip(fut["cnn_pred_ndbi"].fillna(fut["ndbi_mean"]) + pred_d_ndbi * phys_scale, -0.5, 0.5)
    new_log_v = np.clip(np.log1p(fut["viirs_rad_mean"].clip(lower=0.0).fillna(0.0)) + pred_d_viirs * phys_scale, 0.0, 5.5)
    fut["viirs_rad_mean"] = np.expm1(new_log_v)

    add_proj = np.maximum(np.expm1(np.clip(pred_d_rera, 0.0, 4.5)) * phys_scale, 0.0)
    fut["cum_projects"] = fut["cum_projects"].fillna(0.0) + add_proj
    fut["active_projects"] = fut["active_projects"].fillna(0.0) + 0.55 * add_proj
    fut["launches_4q_rolling"] = 0.5 * fut["launches_4q_rolling"].fillna(0.0) + 0.5 * (add_proj / max(horizon_q / 4.0, 1.0))

    # Refresh k=1 neighbor physical averages consistently
    hex_set = set(hex_ids)
    W1 = np.zeros((N, N), dtype=np.float64)
    for i, h in enumerate(hex_ids):
        nbs = [h2i[nb] for nb in (set(h3.grid_disk(h, 1)) - {h}) if nb in hex_set]
        if nbs:
            W1[i, nbs] = 1.0 / len(nbs)
        else:
            W1[i, i] = 1.0
    if "nbr1_ndbi_mean" in fut.columns:
        fut["nbr1_ndbi_mean"] = W1 @ fut["ndbi_mean"].fillna(0.0).to_numpy(dtype=np.float64)
    if "nbr1_viirs_rad_mean" in fut.columns:
        fut["nbr1_viirs_rad_mean"] = W1 @ fut["viirs_rad_mean"].fillna(0.0).to_numpy(dtype=np.float64)

    # 2. Causal infrastructure schedule replay with hub-specific multipliers
    adj_fut = adj_origin.copy()
    edge_fut = edge_origin.copy()

    d_open_fut = np.full(N, 25.0, dtype=np.float64)
    op_score_fut = np.zeros(N, dtype=np.float64)
    hub_mults = {hub: np.ones(N, dtype=np.float64) for hub in HUB_COL_MAP}
    newly_open_catalyst = np.zeros(N, dtype=np.float64)
    opening_projects_log = []

    for pid, grp in infra_events.groupby("project_id"):
        ann_q = q_str_to_int(grp["announced_q"].iloc[0])
        if ann_q > t0:
            continue

        plan_q = q_str_to_int(grp["planned_open_q"].iloc[0])
        act_raw = grp["actual_open_q"].iloc[0]
        already_open_at_t0 = pd.notna(act_raw) and (q_str_to_int(str(act_raw)) <= t0)
        opens_in_window = (not already_open_at_t0) and (plan_q <= t_fut + 1)
        is_open_fut = already_open_at_t0 or opens_in_window

        if not is_open_fut:
            continue

        st_xy = grp[["utm_x", "utm_y"]].to_numpy(dtype=np.float64)
        dists_km = np.min(np.linalg.norm(hex_xy[:, None, :] - st_xy[None, :, :], axis=-1), axis=1) / 1000.0
        catchment = np.exp(-dists_km / 3.5)

        d_open_fut = np.minimum(d_open_fut, dists_km)
        op_score_fut += catchment

        if opens_in_window:
            timing_wt = 1.0 if plan_q <= t_fut else 0.70
            red_pct = float(grp["hub_time_reduction_pct"].iloc[0])
            spatial_decay = np.exp(-dists_km / 4.5)
            h_wts = PROJECT_HUB_WEIGHTS.get(pid, {k: 0.40 for k in HUB_COL_MAP})

            for hub, hw in h_wts.items():
                hub_mults[hub] *= (1.0 - red_pct * hw * timing_wt * spatial_decay)

            newly_open_catalyst += timing_wt * catchment
            opening_projects_log.append((pid, grp["planned_open_q"].iloc[0], timing_wt))

            st_sorted = grp.sort_values("station_order")["h3_id"].tolist()
            st_idx = [h2i[h] for h in st_sorted if h in h2i]
            for a_pos in range(len(st_idx)):
                for b_pos in range(a_pos + 1, min(a_pos + 3, len(st_idx))):
                    u, v = st_idx[a_pos], st_idx[b_pos]
                    if u != v:
                        adj_fut[u, v] = 1.0
                        adj_fut[v, u] = 1.0
                        edge_fut[u, v, 1] = 1.0
                        edge_fut[v, u, 1] = 1.0
                        edge_fut[u, v, 2] = max(edge_fut[u, v, 2], 0.90)
                        edge_fut[v, u, 2] = max(edge_fut[v, u, 2], 0.90)

    # Cap per-hub commute reduction realistically at -30% (multiplier >= 0.70)
    for hub in hub_mults:
        hub_mults[hub] = np.clip(hub_mults[hub], 0.70, 1.0)

    fut["dist_nearest_open_infra_km"] = np.minimum(fut["dist_nearest_open_infra_km"].fillna(25.0), d_open_fut)
    fut["infra_operational_score"] = np.maximum(fut["infra_operational_score"].fillna(0.0), op_score_fut)

    # Apply hub-specific reductions to dynamic `tt_*` and OSRM `road_tt_*`
    dyn_cols_updated = []
    road_cols_updated = []
    old_avg_commute = fut["avg_hub_commute_min"].to_numpy(dtype=float)

    for hub, (dyn_c, road_c) in HUB_COL_MAP.items():
        mult = hub_mults[hub]
        if dyn_c and dyn_c in fut.columns:
            fut[dyn_c] = fut[dyn_c].to_numpy(dtype=float) * mult
            dyn_cols_updated.append(dyn_c)
        if road_c and road_c in fut.columns:
            fut[road_c] = fut[road_c].to_numpy(dtype=float) * mult
            road_cols_updated.append(road_c)

    if dyn_cols_updated:
        fut["avg_hub_commute_min"] = fut[dyn_cols_updated].mean(axis=1)
    else:
        mean_mult = np.mean([hub_mults[k] for k in ("bkc", "thane_wagle", "airoli", "belapur", "nmia")], axis=0)
        fut["avg_hub_commute_min"] = old_avg_commute * mean_mult

    added_savings = np.maximum(old_avg_commute - fut["avg_hub_commute_min"].to_numpy(dtype=float), 0.0)
    fut["commute_time_saved_min"] = fut["commute_time_saved_min"].fillna(0.0) + added_savings

    if road_cols_updated:
        fut["road_avg_hub_min"] = fut[road_cols_updated].mean(axis=1)
        job_r = [
            c for c in ("road_tt_bkc_min", "road_tt_lower_parel_min", "road_tt_thane_wagle_min", "road_tt_airoli_min", "road_tt_belapur_min")
            if c in fut.columns
        ]
        if job_r:
            fut["road_min_job_hub_min"] = fut[job_r].min(axis=1)
        if "nbr1_road_avg_hub_min" in fut.columns:
            fut["nbr1_road_avg_hub_min"] = W1 @ fut["road_avg_hub_min"].to_numpy(dtype=np.float64)

    diag = pd.DataFrame({
        "h3_id": hex_ids,
        "sched_commute_gain_min": np.round(added_savings, 2),
        "sched_opening_catalyst": np.round(newly_open_catalyst, 4),
    })
    print(f"  [Causal Replay {origin_q} +{horizon_q}Q] Opening in window: {opening_projects_log}")
    return fut, adj_fut, edge_fut, diag


class SmoothE3CounterfactualAVM:
    """
    Zero-Price E3 Fair-Value AVM (CatBoost + LightGBM + ST-GATv2).
    Used strictly for current-period Fair Value (`fair_2026_sqft`), NOT for OOD counterfactual deltas.
    """

    def __init__(self, op_feats: list[str], sat_emb_cols: list[str], device: torch.device, gat_seeds: int = 5):
        self.op_feats = [c for c in op_feats if c not in COUNTERFACTUAL_EXCLUDE]
        self.sat_emb_cols = sat_emb_cols
        self.device = device
        self.gat_seeds = gat_seeds
        self.pca_cols: list[str] = []
        self.all_feats: list[str] = []

    def fit(
        self,
        panel: pd.DataFrame,
        tr_avm: pd.DataFrame,
        hex_ids: list[str],
        quarters: list[str],
        adj_mask: np.ndarray,
        edge_feat: np.ndarray,
        train_quarters: list[str],
    ) -> None:
        self.hex_ids = hex_ids
        self.quarters = quarters
        self.h2i = {h: i for i, h in enumerate(hex_ids)}
        self.q2i = {q: i for i, q in enumerate(quarters)}

        tr_panel_mask = panel["quarter"].isin(train_quarters)
        self.imp_s = SimpleImputer(strategy="median").fit(panel.loc[tr_panel_mask, self.sat_emb_cols])
        self.scl_s = StandardScaler().fit(self.imp_s.transform(panel.loc[tr_panel_mask, self.sat_emb_cols]))
        self.pca = PCA(n_components=min(6, len(self.sat_emb_cols)), random_state=42).fit(
            self.scl_s.transform(self.imp_s.transform(panel.loc[tr_panel_mask, self.sat_emb_cols]))
        )
        self.pca_cols = [f"sat_pca_{i:02d}" for i in range(self.pca.n_components_)]
        self.all_feats = self.op_feats + self.pca_cols

        panel_aug = self._append_pca(panel)
        self.imp_f = SimpleImputer(strategy="median").fit(panel_aug.loc[tr_panel_mask, self.all_feats])
        self.scl_f = StandardScaler().fit(self.imp_f.transform(panel_aug.loc[tr_panel_mask, self.all_feats]))

        X_flat = self._transform_standardized(panel_aug)
        X_tensor = np.zeros((len(quarters), len(hex_ids), len(self.all_feats)), dtype=np.float32)
        qi = panel_aug["quarter"].map(self.q2i).to_numpy()
        hi = panel_aug["h3_id"].map(self.h2i).to_numpy()
        X_tensor[qi, hi, :] = X_flat
        self.X_tensor = X_tensor

        tr_aug = self._append_pca(tr_avm)
        y_tr = tr_aug["log_price"].to_numpy(dtype=float)

        self.cb = CatBoostRegressor(
            loss_function="RMSE", iterations=320, learning_rate=0.04, depth=4,
            l2_leaf_reg=12.0, random_seed=42, verbose=False,
        )
        self.cb.fit(tr_aug[self.all_feats], y_tr)

        self.lgb = lgb.LGBMRegressor(
            n_estimators=220, learning_rate=0.035, num_leaves=10, min_child_samples=10,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=8.0, random_state=42, n_jobs=-1, verbosity=-1,
        )
        self.lgb.fit(tr_aug[self.all_feats], y_tr)

        def to_target_dict(sub_df: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
            out = {}
            for q, g in sub_df.groupby("quarter"):
                out[self.q2i[q]] = (
                    g["h3_id"].map(self.h2i).to_numpy(dtype=np.int64),
                    g["log_price"].to_numpy(dtype=float),
                )
            return out

        gkf = GroupKFold(n_splits=5)
        splits = list(gkf.split(tr_avm, groups=tr_avm["h3_id"]))
        self.gat_models = []
        for s_i in range(self.gat_seeds):
            s_tr, s_val = splits[s_i % len(splits)]
            m = train_single_gat_model(
                X_tensor,
                adj_mask,
                edge_feat,
                to_target_dict(tr_avm.iloc[s_tr]),
                to_target_dict(tr_avm.iloc[s_val]),
                device=self.device,
                window=4,
                seed=42 + s_i * 19,
            )
            self.gat_models.append(m)

    def _append_pca(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        Z = self.pca.transform(self.scl_s.transform(self.imp_s.transform(out[self.sat_emb_cols])))
        for i, c in enumerate(self.pca_cols):
            out[c] = Z[:, i]
        return out

    def _transform_standardized(self, df_aug: pd.DataFrame) -> np.ndarray:
        return np.clip(self.scl_f.transform(self.imp_f.transform(df_aug[self.all_feats])), -6.0, 6.0).astype(np.float32)

    def predict_state(
        self,
        df_state: pd.DataFrame,
        origin_q: str,
        adj_state: np.ndarray,
        edge_state: np.ndarray,
        is_future_step: bool = False,
        window: int = 4,
    ) -> dict[str, np.ndarray]:
        state_sorted = df_state.sort_values("h3_id").reset_index(drop=True)
        aug = self._append_pca(state_sorted)
        v_trees = 0.5 * self.cb.predict(aug[self.all_feats]) + 0.5 * self.lgb.predict(aug[self.all_feats])

        q_idx = self.q2i[origin_q]
        seq = get_seq_window(self.X_tensor, q_idx, window=window)
        if is_future_step:
            x_now_std = seq[:, -1, :]
            x_fut_std = self._transform_standardized(aug)
            x_mid_std = 0.5 * (x_now_std + x_fut_std)
            seq = np.stack([x_now_std, x_mid_std, x_fut_std, x_fut_std], axis=1)

        x_t = torch.tensor(seq, dtype=torch.float32, device=self.device)
        a_t = torch.tensor(adj_state, dtype=torch.float32, device=self.device)
        e_t = torch.tensor(edge_state, dtype=torch.float32, device=self.device)

        gat_preds = []
        for m in self.gat_models:
            m.eval()
            with torch.no_grad():
                p, _ = m(x_t, a_t, e_t)
                gat_preds.append(p[:, 1].cpu().numpy())
        v_gat = np.mean(gat_preds, axis=0)

        return {"trees": v_trees, "gatv2": v_gat, "e3": 0.5 * v_trees + 0.5 * v_gat}


def run_ooh_trees_counterfactual(
    tr_avm: pd.DataFrame,
    orig_df: pd.DataFrame,
    fut_df: pd.DataFrame,
    op_feats: list[str],
    sat_emb_cols: list[str],
    hex_ids: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Mitigated Out-of-Hex (5-fold GroupKFold) Trees counterfactual:
      - Drops zero-variance features (std <= 1e-6 in training) to prevent OOD artifacts
      - Safely clamps simulated future shifts to [p01, p99] observed in training without
        artificially pulling hexes that already sit outside [p01, p99]
      - Evaluates every observed hex strictly out-of-hex (eliminates in-sample bounce)
      - Fills unobserved frontier hexes with the 5-fold ensemble average
    """
    h2i = {h: i for i, h in enumerate(hex_ids)}
    N = len(hex_ids)

    valid_feats = [
        c for c in op_feats
        if c not in COUNTERFACTUAL_EXCLUDE
        and c in tr_avm.columns
        and pd.api.types.is_numeric_dtype(tr_avm[c])
        and tr_avm[c].std(skipna=True) > 1e-6
    ]

    orig_s = orig_df.sort_values("h3_id").reset_index(drop=True).copy()
    fut_s = fut_df.sort_values("h3_id").reset_index(drop=True).copy()
    assert orig_s["h3_id"].tolist() == hex_ids and fut_s["h3_id"].tolist() == hex_ids

    # Safe in-distribution clamping on shifted future features
    for col in valid_feats:
        lo, hi = tr_avm[col].quantile(0.01), tr_avm[col].quantile(0.99)
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            orig_vals = orig_s[col].to_numpy(dtype=float)
            low_bound = np.where(np.isfinite(orig_vals), np.minimum(orig_vals, lo), lo)
            high_bound = np.where(np.isfinite(orig_vals), np.maximum(orig_vals, hi), hi)
            fut_s[col] = np.clip(fut_s[col].to_numpy(dtype=float), low_bound, high_bound)

    gkf = GroupKFold(n_splits=5)
    fold_now = np.zeros((5, N), dtype=np.float64)
    fold_fut = np.zeros((5, N), dtype=np.float64)
    ooh_now = np.full(N, np.nan, dtype=np.float64)
    ooh_fut = np.full(N, np.nan, dtype=np.float64)

    for fi, (tr_idx, val_idx) in enumerate(gkf.split(tr_avm, groups=tr_avm["h3_id"])):
        tr_sub = tr_avm.iloc[tr_idx].copy()
        val_hexes = set(tr_avm.iloc[val_idx]["h3_id"])

        imp_s = SimpleImputer(strategy="median").fit(tr_sub[sat_emb_cols])
        scl_s = StandardScaler().fit(imp_s.transform(tr_sub[sat_emb_cols]))
        pca = PCA(n_components=min(6, len(sat_emb_cols)), random_state=42).fit(
            scl_s.transform(imp_s.transform(tr_sub[sat_emb_cols]))
        )
        pca_cols = [f"sat_pca_{i:02d}" for i in range(pca.n_components_)]
        feats = valid_feats + pca_cols

        def add_pca(d: pd.DataFrame) -> pd.DataFrame:
            out = d.copy()
            Z = pca.transform(scl_s.transform(imp_s.transform(out[sat_emb_cols])))
            for i, c in enumerate(pca_cols):
                out[c] = Z[:, i]
            return out

        tr_p, o_p, f_p = add_pca(tr_sub), add_pca(orig_s), add_pca(fut_s)
        y_tr = tr_p["log_price"].to_numpy(dtype=float)

        cb = CatBoostRegressor(
            loss_function="RMSE", iterations=320, learning_rate=0.04, depth=4,
            l2_leaf_reg=12.0, random_seed=42 + fi, verbose=False,
        )
        cb.fit(tr_p[feats], y_tr)

        lg = lgb.LGBMRegressor(
            n_estimators=220, learning_rate=0.035, num_leaves=10, min_child_samples=10,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=8.0, random_state=42 + fi, n_jobs=-1, verbosity=-1,
        )
        lg.fit(tr_p[feats], y_tr)

        pn = 0.5 * cb.predict(o_p[feats]) + 0.5 * lg.predict(o_p[feats])
        pf = 0.5 * cb.predict(f_p[feats]) + 0.5 * lg.predict(f_p[feats])
        fold_now[fi], fold_fut[fi] = pn, pf

        for h in val_hexes:
            idx = h2i[h]
            ooh_now[idx] = pn[idx]
            ooh_fut[idx] = pf[idx]

    unseen = np.isnan(ooh_now)
    ooh_now[unseen] = np.mean(fold_now, axis=0)[unseen]
    ooh_fut[unseen] = np.mean(fold_fut, axis=0)[unseen]
    return ooh_now, ooh_fut


def eval_backtest_signal(df_obs: pd.DataFrame, score_col: str, y_col: str = "ret_4y") -> dict:
    rho_all = float(spearmanr(df_obs[score_col], df_obs[y_col]).statistic)
    s_dm = df_obs[score_col] - df_obs.groupby("corridor")[score_col].transform("mean")
    y_dm = df_obs[y_col] - df_obs.groupby("corridor")[y_col].transform("mean")
    rho_within = float(spearmanr(s_dm, y_dm).statistic)

    s_ord = df_obs.sort_values(score_col, ascending=False)
    qn = max(len(s_ord) // 4, 1)
    top_med = float(s_ord.head(qn)[y_col].median())
    bot_med = float(s_ord.tail(qn)[y_col].median())
    top_hit = float((s_ord.head(qn)[y_col] >= df_obs[y_col].median()).mean() * 100.0)
    out = {
        "spearman_all": round(rho_all, 4),
        "within_corr_rho": round(rho_within, 4),
        "top_q_med_pct": round(top_med, 1),
        "bot_q_med_pct": round(bot_med, 1),
        "spread_pp": round(top_med - bot_med, 1),
        "top_q_beat_med_pct": round(top_hit, 1),
    }
    if "log_p22" in df_obs.columns:
        out["partial_rho_logp22"] = round(
            partial_spearman(df_obs[score_col].to_numpy(), df_obs[y_col].to_numpy(), df_obs["log_p22"].to_numpy()), 4
        )
        out["bounce_corr_neg_logp22"] = round(
            float(spearmanr(df_obs[score_col], -df_obs["log_p22"]).statistic), 4
        )
    return out


def run_boom_v2(args):
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    hex_gdf = gpd.read_parquet(cfg["paths"]["hexes_parquet"])
    infra_events = pd.read_parquet(cfg["paths"]["infra_events_parquet"])
    snaps = pd.read_parquet("data/processed/market_snapshots.parquet")
    panel, avm_df = build_avm_dataset(cfg)

    groups = get_physical_feature_groups(panel)
    sat_emb_cols = groups["sat_emb_raw"]

    # Operational-only features (excludes UC pipeline & macro index)
    dyn_tt_cols = [
        c for c in ["tt_bkc_min", "tt_thane_wagle_min", "tt_airoli_it_min", "tt_belapur_cbd_min", "tt_nmia_ulwe_min"]
        if c in panel.columns
    ]
    full_op_feats = list(dict.fromkeys(
        [c for c in (groups["demo_rera"] + groups["infra"] + groups["sat_summary"] + dyn_tt_cols) if c not in COUNTERFACTUAL_EXCLUDE]
    ))
    strict_2022_feats = [
        c for c in full_op_feats
        if not c.startswith("road_") and not c.startswith("osm_")
        and not c.startswith("nbr1_osm_") and not c.startswith("nbr1_road_")
        and c not in {"dist_nearest_rail_km", "dist_nearest_mall_km", "dist_nearest_office_km"}
    ]

    df_feat, boom_feats = engineer_pre_boom_features(panel)
    s1_feats_strict = list(dict.fromkeys(strict_2022_feats + boom_feats))
    if {"osm_livability_index", "nbr1_osm_livability_index"}.issubset(df_feat.columns):
        df_feat["spill_osm_livability_gap"] = df_feat["nbr1_osm_livability_index"] - df_feat["osm_livability_index"]
        boom_feats = boom_feats + ["spill_osm_livability_gap"]
    s1_feats_full = list(dict.fromkeys(full_op_feats + boom_feats))

    hex_ids = sorted(panel["h3_id"].unique().tolist())
    quarters = sorted(panel["quarter"].unique().tolist())
    q2i = {q: i for i, q in enumerate(quarters)}
    adj_mask, edge_feat = build_dynamic_graph_tensors(cfg, hex_ids, quarters)
    loc_labels = build_clean_hex_labels(cfg, hex_gdf)

    print(f"=== URBAN ALPHA BOOM ENGINE v2.2 (Mitigated OOH Trees Counterfactual + E3 Fair Value | device={device}) ===\n")

    # =========================================================================
    # PART A: MITIGATED ZERO-BOUNCE 4-YEAR BACKTEST (2022Q3 -> 2026Q3)
    # =========================================================================
    d8 = attach_physical_boom_targets(df_feat, horizon_q=8)
    q_22_idx = q_str_to_int("2022Q3")
    tr_s1_22 = d8[(d8["fwd_realized_q_idx_8q"] <= q_22_idx) & d8["boom_composite_8q"].notna()].copy()
    orig_22 = df_feat[df_feat["quarter"] == "2022Q3"].sort_values("h3_id").reset_index(drop=True)
    tr_avm_22 = avm_df[avm_df["quarter"].isin(["2021Q2", "2022Q3"])].copy()

    s22 = snaps[snaps["quarter"] == "2022Q3"].set_index("h3_id")
    s26 = snaps[snaps["quarter"] == "2026Q3"].set_index("h3_id")
    qi_22 = q2i["2022Q3"]

    bt_rows = []
    for mode_name, avm_feats, s1_feats in [
        ("STRICT_ZERO_2026_OSM_OSRM", strict_2022_feats, s1_feats_strict),
        ("FULL_WITH_OSM_OSRM", full_op_feats, s1_feats_full),
    ]:
        print(f"=== 1. BLIND 4-YEAR BACKTEST ({mode_name}) ===")
        p_ndbi_22 = fit_predict_regressor("catboost", tr_s1_22, orig_22, s1_feats, "fwd_d_ndbi_8q")
        p_viirs_22 = fit_predict_regressor("catboost", tr_s1_22, orig_22, s1_feats, "fwd_d_viirs_8q")
        p_rera_22 = fit_predict_regressor("catboost", tr_s1_22, orig_22, s1_feats, "fwd_d_rera_8q")

        fut_26, _, _, diag_22 = simulate_causal_future_state_and_graph(
            orig_22, infra_events, hex_gdf, adj_mask[qi_22], edge_feat[qi_22],
            hex_ids, "2022Q3", 16, p_ndbi_22, p_viirs_22, p_rera_22, phys_scale=1.5,
        )

        v_now_ooh, v_fut_ooh = run_ooh_trees_counterfactual(
            tr_avm_22, orig_22, fut_26, avm_feats, sat_emb_cols, hex_ids
        )

        bt = orig_22[["h3_id", "corridor", "supply_pressure_index"]].copy()
        bt["rerate_ooh_trees_pct"] = (np.exp(v_fut_ooh - v_now_ooh) - 1.0) * 100.0
        bt["sched_commute_gain_min"] = diag_22["sched_commute_gain_min"].to_numpy()
        bt["p22"] = bt["h3_id"].map(s22["price_per_sqft"])
        bt["p26"] = bt["h3_id"].map(s26["price_per_sqft"])
        bt["log_p22"] = np.log(bt["p22"])
        bt["t22"] = bt["h3_id"].map(s22["observed_tier"])
        bt["t26"] = bt["h3_id"].map(s26["observed_tier"])
        bt["ret_4y"] = ((bt["p26"] / bt["p22"]) - 1.0) * 100.0

        obs = bt.dropna(subset=["ret_4y", "rerate_ooh_trees_pct"]).copy()
        exact = obs[(obs["t22"] == "exact_hex") & (obs["t26"] == "exact_hex")].copy()

        print(f"  Variance check: std(v_now)={np.std(v_now_ooh):.3f} -> std(v_fut)={np.std(v_fut_ooh):.3f}")
        for sub_name, sub in [(f"All Observed (n={len(obs)})", obs), (f"Strict exact_both (n={len(exact)})", exact)]:
            m = eval_backtest_signal(sub, "rerate_ooh_trees_pct")
            m["mode"] = mode_name
            m["subset"] = sub_name
            m["signal"] = "OOH Trees Counterfactual (Zero-Bounce)"
            bt_rows.append(m)
            print(
                f"  [{sub_name:24s}] All={m['spearman_all']:+.4f} | Within={m['within_corr_rho']:+.4f} | "
                f"Partial(|logP22)={m['partial_rho_logp22']:+.4f} | Bounce(-logP22)={m['bounce_corr_neg_logp22']:+.4f} | "
                f"Spread={m['spread_pp']:+.1f}pp | BeatMed={m['top_q_beat_med_pct']:.0f}%"
            )
        print()

    # =========================================================================
    # PART B: LIVE 2026Q3 -> 2029Q3 NEXT-BOOM FORECAST (All 209 MMR Hexes)
    # =========================================================================
    print("=== 2. LIVE 2026Q3 -> 2029Q3 NEXT-BOOM FORECAST (Mitigated OOH Trees Re-Rating + E3 Fair Value) ===")
    d12 = attach_physical_boom_targets(df_feat, horizon_q=12)
    tr_s1_live = d12[d12["boom_composite_12q"].notna()].copy()
    live_26 = df_feat[df_feat["quarter"] == "2026Q3"].sort_values("h3_id").reset_index(drop=True)

    p_comp_29 = fit_predict_regressor("catboost", tr_s1_live, live_26, s1_feats_full, "boom_composite_12q")
    p_ndbi_29 = fit_predict_regressor("catboost", tr_s1_live, live_26, s1_feats_full, "fwd_d_ndbi_12q")
    p_viirs_29 = fit_predict_regressor("catboost", tr_s1_live, live_26, s1_feats_full, "fwd_d_viirs_12q")
    p_rera_29 = fit_predict_regressor("catboost", tr_s1_live, live_26, s1_feats_full, "fwd_d_rera_12q")

    qi_26 = q2i["2026Q3"]
    fut_29, _, _, diag_26 = simulate_causal_future_state_and_graph(
        live_26, infra_events, hex_gdf, adj_mask[qi_26], edge_feat[qi_26],
        hex_ids, "2026Q3", 12, p_ndbi_29, p_viirs_29, p_rera_29, phys_scale=1.0,
    )

    # Current Fair Value from proven E3 (ST-GATv2 + Trees)
    all_obs_qs = sorted(avm_df["quarter"].unique().tolist())
    e3_live = SmoothE3CounterfactualAVM(full_op_feats, sat_emb_cols, device=device, gat_seeds=args.seeds)
    e3_live.fit(panel, avm_df, hex_ids, quarters, adj_mask, edge_feat, train_quarters=all_obs_qs)
    v_now_26 = e3_live.predict_state(live_26, "2026Q3", adj_mask[qi_26], edge_feat[qi_26], is_future_step=False)

    # Counterfactual 3-year re-rating strictly from mitigated Out-of-Hex Trees
    v_now_ooh, v_fut_ooh = run_ooh_trees_counterfactual(
        avm_df, live_26, fut_29, full_op_feats, sat_emb_cols, hex_ids
    )
    print(f"  Live OOH Trees variance check: std(v_now)={np.std(v_now_ooh):.3f} -> std(v_fut)={np.std(v_fut_ooh):.3f}")

    live_out = live_26[[
        "h3_id", "corridor", "lat", "lon",
        "dist_nearest_open_infra_km", "dist_nearest_uc_infra_km", "dist_nearest_rail_km",
        "osm_livability_index", "road_avg_hub_min",
        "flood_risk_index", "extension_rate", "liquidity_risk_score", "supply_pressure_index",
    ]].copy()
    live_out["locality"] = live_out["h3_id"].map(loc_labels).fillna(live_out["corridor"].str.replace("_", " ").str.title())
    live_out["obs_2026_sqft"] = live_out["h3_id"].map(s26["price_per_sqft"]).round(0)
    live_out["obs_tier"] = live_out["h3_id"].map(s26["observed_tier"]).fillna("unobserved")
    live_out["fair_2026_sqft"] = np.exp(v_now_26["e3"]).round(0)
    live_out["ooh_rerating_3y_pct"] = np.round((np.exp(v_fut_ooh - v_now_ooh) - 1.0) * 100.0, 2)
    live_out["proj_2029_sqft"] = np.round(
        live_out["fair_2026_sqft"] * (1.0 + live_out["ooh_rerating_3y_pct"] / 100.0), 0
    )
    live_out["sched_commute_gain_min"] = diag_26["sched_commute_gain_min"].to_numpy()
    live_out["sched_opening_catalyst"] = diag_26["sched_opening_catalyst"].to_numpy()
    live_out["pred_phys_boom_pctile"] = (pd.Series(p_comp_29).rank(pct=True) * 100.0).round(1)
    live_out["pred_new_rera_3y"] = np.expm1(np.clip(p_rera_29, 0.0, 5.0)).round(1)

    # Convex unpriced-risk penalties (Phase 5 DML proved retail asking prices ignore flood & RERA delays)
    flood_v = live_out["flood_risk_index"].fillna(0.25).clip(0.0, 1.0)
    liq_v = live_out["liquidity_risk_score"].fillna(0.25).clip(0.0, 1.0)
    live_out["flood_risk_flag"] = np.where(flood_v >= 0.50, "HIGH_FLOOD", np.where(flood_v >= 0.30, "MODERATE", "LOW"))

    demand_pull_29 = (
        0.55 * pd.Series(p_viirs_29).rank(pct=True)
        + 0.45 * pd.Series(p_ndbi_29).rank(pct=True)
    ).to_numpy()
    risk_pen = (
        0.30 * (flood_v ** 1.5)
        + 0.20 * (liq_v ** 1.5)
        + 0.08 * live_out["supply_pressure_index"].fillna(0.0).rank(pct=True)
    )
    # Hand-specified structural ranking prior (fixed weights, not fitted); documented in README scoring formulas.
    live_out["next_boom_v2_score"] = np.round(
        0.55 * pd.Series(live_out["ooh_rerating_3y_pct"]).rank(pct=True)
        + 0.25 * demand_pull_29
        + 0.20 * pd.Series(live_out["sched_opening_catalyst"]).rank(pct=True)
        - risk_pen,
        4,
    )

    bench_dir = ROOT / "artifacts" / "benchmarks"
    pred_dir = ROOT / "artifacts" / "predictions"
    bench_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(bt_rows).to_csv(bench_dir / "boom_v2_backtest.csv", index=False)
    live_out.to_parquet(pred_dir / "next_boom_v2_2026_2029.parquet", index=False)

    show = [
        "corridor", "locality", "obs_2026_sqft", "fair_2026_sqft", "proj_2029_sqft",
        "ooh_rerating_3y_pct", "sched_commute_gain_min", "pred_phys_boom_pctile",
        "flood_risk_index", "flood_risk_flag", "next_boom_v2_score",
    ]
    print("\n--- Top 12 LIQUID / INVESTABLE Next-Boom Micro-Markets (Observed 2026 Market) ---")
    liq_top = live_out[live_out["obs_2026_sqft"].notna()].sort_values("next_boom_v2_score", ascending=False).head(12)
    print(liq_top[show].to_string(index=False))

    print("\n--- Top 8 FRONTIER / LAND-BANKING Next-Boom Micro-Markets (Unobserved Fringe) ---")
    fr_top = live_out[live_out["obs_2026_sqft"].isna()].sort_values("next_boom_v2_score", ascending=False).head(8)
    print(fr_top[show].to_string(index=False))

    print("\nCorridor Summary of Live 2026Q3 -> 2029Q3 Predicted Re-Rating:")
    print(
        live_out.groupby("corridor")[
            ["fair_2026_sqft", "ooh_rerating_3y_pct", "sched_commute_gain_min", "next_boom_v2_score"]
        ]
        .median()
        .round(2)
        .sort_values("ooh_rerating_3y_pct", ascending=False)
        .to_string()
    )
    print(f"\nSaved mitigated backtest -> {bench_dir / 'boom_v2_backtest.csv'}")
    print(f"Saved Boom Engine v2.2 forecast -> {pred_dir / 'next_boom_v2_2026_2029.parquet'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Urban Alpha Boom Engine v2.2: Mitigated OOH Trees Counterfactual + E3 Fair Value.")
    parser.add_argument("--seeds", type=int, default=5, help="ST-GATv2 ensemble seeds for current Fair Value")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    args = parser.parse_args()
    run_boom_v2(args)