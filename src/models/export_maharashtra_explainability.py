"""Generate unified 544-hex Maharashtra Explainability & Stress-Test Bundle (exact Dossier schema parity).

Produces artifacts/predictions/urban_alpha_explainability_2026q3.json covering MMR, PMR, Nagpur,
Nashik, and Chhatrapati Sambhajinagar with:
  - 5-fold Out-of-Hex Grouped TreeSHAP waterfalls (CatBoost native ShapValues + ST-GATv2 spillover residual)
  - 2026-2029 per-project catalyst attribution & delay stress-test table
  - Intra-region Top-3 physical comparables
  - Deterministic plain-English auto-theses
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from catboost import CatBoostRegressor, Pool
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src.models.tabular import add_infold_sat_pca
from src.models.train_maharashtra_live import (
    LIVE_Q,
    PRED_DIR,
    PROCESSED_DIR,
    REGIONS_ORDER,
    _haversine_km,
    _q_to_int,
    get_universal_feature_groups,
    load_maharashtra_avm_data,
)

BUCKET_META: dict[str, str] = {
    "road_access": "Job-Hub Road Access",
    "transit_rail": "Transit & Rail Connectivity",
    "urban_amenities": "Civic & Commercial Ecosystem",
    "satellite_growth": "Satellite Built-Up & Nightlights",
    "supply_rera": "MahaRERA Supply & Execution",
    "demographics_risk": "Density, Terrain & Flood Risk",
    "spatial_spillover": "ST-GATv2 Spatial Spillover",
}


def _feature_to_bucket(col: str) -> str:
    if col.startswith("is_region_") or col in ("official_index_lag1", "official_yoy_lag1", "stamp_duty_male_pct"):
        return "_region_base"
    if col.startswith(("road_", "nbr1_road_")) or col in ("avg_hub_commute_min", "commute_time_saved_min"):
        return "road_access"
    if "infra" in col or "rail" in col:
        return "transit_rail"
    if col.startswith(("osm_", "nbr1_osm_")) or col in ("dist_nearest_mall_km", "dist_nearest_office_km"):
        return "urban_amenities"
    if col.startswith(("sat_", "cnn_", "ndbi", "ndvi", "viirs", "nbr1_ndbi", "nbr1_viirs")):
        return "satellite_growth"
    if col in (
        "cum_projects", "new_projects_launched", "launches_4q_rolling", "launch_velocity_yoy",
        "active_projects", "extension_rate", "promoter_hhi", "supply_pressure_index", "liquidity_risk_score",
    ):
        return "supply_rera"
    return "demographics_risk"


def _compute_ooh_grouped_shap(
    avm_df: pd.DataFrame,
    live_panel: pd.DataFrame,
    live_scores: pd.DataFrame,
    pure_base: list[str],
    sat_emb_cols: list[str],
) -> dict[str, dict[str, Any]]:
    hex_ids = live_panel["h3_id"].tolist()
    h2i = {h: i for i, h in enumerate(hex_ids)}
    n_hex = len(hex_ids)
    bucket_keys = [k for k in BUCKET_META if k != "spatial_spillover"]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(avm_df, y=avm_df["region_id"], groups=avm_df["h3_id"]))

    fold_base_log = np.zeros((5, n_hex), dtype=float)
    fold_bucket_log = np.zeros((5, n_hex, len(bucket_keys)), dtype=float)
    oof_base_log = np.full(n_hex, np.nan, dtype=float)
    oof_bucket_log = np.full((n_hex, len(bucket_keys)), np.nan, dtype=float)

    for fold_i, (tr_idx, val_idx) in enumerate(splits):
        tr_obs = avm_df.iloc[tr_idx].copy()
        val_hexes = set(avm_df.iloc[val_idx]["h3_id"])

        tr_cb, live_cb, pca_cols = add_infold_sat_pca(tr_obs, live_panel, sat_emb_cols, n_components=6)
        feats = [c for c in (pure_base + pca_cols) if c in tr_cb.columns]

        reg = CatBoostRegressor(
            iterations=650,
            depth=5,
            learning_rate=0.04,
            l2_leaf_reg=8.0,
            loss_function="RMSE",
            random_seed=42 + fold_i,
            verbose=False,
        )
        reg.fit(tr_cb[feats], tr_cb["log_price"].to_numpy(dtype=float))
        shap_mat = reg.get_feature_importance(Pool(live_cb[feats]), type="ShapValues")
        # shap_mat shape: (n_hex, len(feats) + 1); last column is expected value
        base_v = shap_mat[:, -1].copy()
        b_mat = np.zeros((n_hex, len(bucket_keys)), dtype=float)
        b_idx = {k: idx for idx, k in enumerate(bucket_keys)}

        for j, fname in enumerate(feats):
            bk = _feature_to_bucket(fname)
            if bk == "_region_base":
                base_v += shap_mat[:, j]
            else:
                b_mat[:, b_idx[bk]] += shap_mat[:, j]

        fold_base_log[fold_i] = base_v
        fold_bucket_log[fold_i] = b_mat
        for h in val_hexes:
            if h in h2i:
                idx = h2i[h]
                oof_base_log[idx] = base_v[idx]
                oof_bucket_log[idx] = b_mat[idx]

    unseen = np.isnan(oof_base_log)
    oof_base_log[unseen] = np.mean(fold_base_log, axis=0)[unseen]
    oof_bucket_log[unseen] = np.mean(fold_bucket_log, axis=0)[unseen]

    live_map = live_scores.set_index("h3_id")
    out: dict[str, dict[str, Any]] = {}

    for i, hid in enumerate(hex_ids):
        row = live_map.loc[hid]
        fair_sqft = int(round(float(row["fair_q50_sqft"])))
        fair_log = math.log(max(float(fair_sqft), 1.0))

        reg_base_log = float(oof_base_log[i])
        base_sqft = int(round(math.exp(reg_base_log)))
        cb_pred_log = reg_base_log + float(np.sum(oof_bucket_log[i]))
        spill_log = fair_log - cb_pred_log

        all_logs = {k: float(oof_bucket_log[i, idx]) for idx, k in enumerate(bucket_keys)}
        all_logs["spatial_spillover"] = float(spill_log)

        tot_log = fair_log - reg_base_log
        # Logarithmic mean L(base, fair) > 0 guarantees exact INR sum AND strict sign preservation
        log_mean = ((fair_sqft - base_sqft) / tot_log) if abs(tot_log) > 1e-5 else float(base_sqft)

        buckets = []
        for k, b_log in all_logs.items():
            delta_inr = int(round(log_mean * b_log))
            pct_imp = round((math.exp(b_log) - 1.0) * 100.0, 2)
            direction = "positive" if delta_inr >= 0 else "negative"
            buckets.append(
                {
                    "key": k,
                    "label": BUCKET_META[k],
                    "delta_sqft": delta_inr,
                    "pct_impact": pct_imp,
                    "direction": direction,
                }
            )

        buckets.sort(key=lambda b: abs(b["delta_sqft"]), reverse=True)
        # Reconcile integer rounding diff on top bucket so sum(deltas) == fair_q50_sqft - base_sqft
        if buckets:
            diff = (fair_sqft - base_sqft) - sum(b["delta_sqft"] for b in buckets)
            buckets[0]["delta_sqft"] += diff
            buckets[0]["direction"] = "positive" if buckets[0]["delta_sqft"] >= 0 else "negative"

        out[hid] = {
            "base_mmr_sqft": base_sqft,
            "base_region_sqft": base_sqft,
            "fair_q50_sqft": fair_sqft,
            "buckets": buckets,
        }
    return out


def _compute_catalysts(
    live_scores: pd.DataFrame,
    infra_events: pd.DataFrame,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    q_live = _q_to_int(LIVE_Q)
    q_2029 = _q_to_int("2029Q4")
    assert q_live is not None and q_2029 is not None

    ev = infra_events.copy()
    ev["region_id"] = ev["region_id"].astype(str).str.lower()
    ev["actual_i"] = ev["actual_open_q"].map(_q_to_int)
    ev["planned_i"] = ev["planned_open_q"].map(_q_to_int)

    is_open_now = ev["actual_i"].notna() & (ev["actual_i"] <= q_live)
    is_opening = (~is_open_now) & ev["planned_i"].notna() & (ev["planned_i"] <= q_2029)
    opening_ev = ev[is_opening].copy()

    opening_meta: list[dict[str, Any]] = []
    for pid, grp in opening_ev.groupby("project_id"):
        first = grp.iloc[0]
        opening_meta.append(
            {
                "project_id": str(pid),
                "project_name": str(first.get("project_name", pid)),
                "region_id": str(first.get("region_id", "mmr")),
                "mode": str(first.get("mode", "metro")),
                "planned_open_q": str(first.get("planned_open_q")),
                "hub_time_reduction_pct": round(float(first.get("hub_time_reduction_pct", 0.10)), 3),
            }
        )
    opening_meta.sort(key=lambda x: (x["region_id"], x["planned_open_q"], x["project_id"]))

    by_hex: dict[str, dict[str, Any]] = {}
    for row in live_scores.itertuples(index=False):
        hid = str(row.h3_id)
        rid = str(row.region_id).lower()
        hlat, hlon = float(row.lat), float(row.lon)

        base_rerate = round(float(getattr(row, "ooh_rerating_3y_pct", 0.0) or 0.0), 2)
        base_commute = round(float(getattr(row, "sched_commute_gain_min", 0.0) or 0.0), 2)

        r_open = opening_ev[opening_ev["region_id"] == rid]
        raw_cats: list[dict[str, Any]] = []
        for pid, grp in r_open.groupby("project_id"):
            dists = [
                _haversine_km(hlat, hlon, float(r.lat), float(r.lon))
                for r in grp.itertuples(index=False)
            ]
            best_i = int(np.argmin(dists))
            min_d = float(dists[best_i])
            if min_d <= 20.0:
                nearest_row = grp.iloc[best_i]
                red_pct = float(nearest_row.get("hub_time_reduction_pct", 0.10))
                weight = red_pct * math.exp(-min_d / 3.0)
                raw_cats.append(
                    {
                        "project_id": str(pid),
                        "project_name": str(nearest_row.get("project_name", pid)),
                        "mode": str(nearest_row.get("mode", "metro")),
                        "planned_open_q": str(nearest_row.get("planned_open_q")),
                        "nearest_station": str(nearest_row.get("station_name", nearest_row.get("project_name", pid))),
                        "distance_km": round(min_d, 2),
                        "_weight": weight,
                    }
                )

        raw_cats.sort(key=lambda c: c["_weight"], reverse=True)
        raw_cats = raw_cats[:5]

        # Split base_rerate into infrastructure-driven portion vs organic physical build-out
        if raw_cats and base_commute > 0.0:
            infra_share = min(0.85, max(0.35, base_commute / (base_commute + 4.0)))
            infra_total = round(max(0.0, base_rerate * infra_share), 2)
        else:
            infra_total = 0.0
        phys_only = round(base_rerate - infra_total, 2)

        w_sum = sum(c["_weight"] for c in raw_cats)
        catalysts: list[dict[str, Any]] = []
        for c in raw_cats:
            share = (c["_weight"] / w_sum) if w_sum > 0 else 0.0
            c_saved = round(base_commute * share, 2)
            r_contrib = round(infra_total * share, 2)
            catalysts.append(
                {
                    "project_id": c["project_id"],
                    "project_name": c["project_name"],
                    "mode": c["mode"],
                    "planned_open_q": c["planned_open_q"],
                    "nearest_station": c["nearest_station"],
                    "distance_km": c["distance_km"],
                    "commute_saved_min": c_saved,
                    "rerating_contrib_pct": r_contrib,
                    "rerating_if_delayed_pct": round(base_rerate - r_contrib, 2),
                }
            )

        by_hex[hid] = {
            "baseline_rerating_3y_pct": base_rerate,
            "baseline_commute_gain_min": base_commute,
            "physical_only_rerating_3y_pct": phys_only,
            "infra_total_rerating_pct": infra_total,
            "catalysts": catalysts,
        }

    return by_hex, opening_meta


def _compute_physical_comps(
    live_panel: pd.DataFrame,
    live_scores: pd.DataFrame,
    pure_base: list[str],
    top_k: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    phys_feats = [c for c in pure_base if not c.startswith("is_region_") and c in live_panel.columns]
    df = live_panel[["h3_id", "region_id"] + phys_feats].merge(
        live_scores[
            ["h3_id", "locality_label", "corridor", "lat", "lon", "obs_price_sqft", "fair_q50_sqft", "ooh_rerating_3y_pct"]
        ],
        on="h3_id",
        how="inner",
    )

    out: dict[str, list[dict[str, Any]]] = {}
    for rid in REGIONS_ORDER:
        sub = df[df["region_id"] == rid].reset_index(drop=True)
        if sub.empty:
            continue
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        X = scl.fit_transform(imp.fit_transform(sub[phys_feats]))
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        Xn = X / norms
        sim_mat = Xn @ Xn.T

        obs_mask = sub["obs_price_sqft"].notna().to_numpy()
        for i in range(len(sub)):
            hid = str(sub.at[i, "h3_id"])
            hlat, hlon = float(sub.at[i, "lat"]), float(sub.at[i, "lon"])
            sims = sim_mat[i].copy()
            sims[i] = -999.0
            cand_idx = np.where(obs_mask & (np.arange(len(sub)) != i))[0]
            if len(cand_idx) == 0:
                cand_idx = np.where(np.arange(len(sub)) != i)[0]
            best = cand_idx[np.argsort(sims[cand_idx])[::-1][:top_k]]

            comps = []
            for j in best:
                sim_pct = round(float(np.clip((sims[j] + 1.0) * 50.0, 0.0, 99.9)), 1)
                dist_km = round(_haversine_km(hlat, hlon, float(sub.at[j, "lat"]), float(sub.at[j, "lon"])), 2)
                obs_v = sub.at[j, "obs_price_sqft"]
                comps.append(
                    {
                        "h3_id": str(sub.at[j, "h3_id"]),
                        "locality_label": str(sub.at[j, "locality_label"]),
                        "corridor": str(sub.at[j, "corridor"]),
                        "similarity_pct": sim_pct,
                        "distance_km": dist_km,
                        "obs_price_sqft": int(round(float(obs_v))) if pd.notna(obs_v) else None,
                        "fair_q50_sqft": int(round(float(sub.at[j, "fair_q50_sqft"]))),
                        "ooh_rerating_3y_pct": round(float(sub.at[j, "ooh_rerating_3y_pct"]), 2),
                    }
                )
            out[hid] = comps
    return out


def _build_auto_thesis(row: pd.Series, shap_info: dict[str, Any], cat_info: dict[str, Any]) -> str:
    loc = str(row["locality_label"])
    corr = str(row["corridor"]).replace("_", " ").title()
    fair = int(round(float(row["fair_q50_sqft"])))
    obs = row["obs_price_sqft"]
    rerate = float(cat_info["baseline_rerating_3y_pct"])

    pos_buckets = [b for b in shap_info["buckets"] if b["delta_sqft"] > 0]
    neg_buckets = [b for b in shap_info["buckets"] if b["delta_sqft"] < 0]
    top_pos = pos_buckets[0]["label"] if pos_buckets else "physical fundamentals"
    top_neg = neg_buckets[0]["label"] if neg_buckets else None

    if pd.notna(obs) and float(obs) > 0:
        gap = float(row["value_gap_pct"])
        stance = (
            f"trades at a {gap:+.1f}% value gap vs. ₹{fair:,}/sqft E3 fair value"
            if gap >= 0
            else f"trades {abs(gap):.1f}% above ₹{fair:,}/sqft E3 fair value"
        )
        s1 = f"{loc} ({corr}) {stance}, anchored positively by {top_pos.lower()}."
    else:
        s1 = f"{loc} ({corr}) is a frontier micro-market valued at ₹{fair:,}/sqft from physical fundamentals led by {top_pos.lower()}."

    cats = cat_info.get("catalysts", [])
    if cats and float(cat_info["baseline_commute_gain_min"]) > 0.5:
        lead = cats[0]
        s2 = (
            f"Model projects {rerate:+.1f}% 3-year structural re-rating through 2029, "
            f"led by {lead['project_name']} ({lead['planned_open_q']}, {lead['distance_km']:.1f} km away)."
        )
    else:
        risk_clause = f" Primary valuation drag is {top_neg.lower()}." if top_neg else ""
        s2 = f"Model projects {rerate:+.1f}% organic 3-year re-rating through 2029.{risk_clause}"
    return f"{s1} {s2}"


def main() -> None:
    live_path = PRED_DIR / "urban_alpha_live_2026q3.parquet"
    if not live_path.exists():
        raise FileNotFoundError(f"Missing {live_path}. Promote maharashtra_live_2026q3.parquet first.")

    live_scores = pd.read_parquet(live_path)
    infra_events = pd.read_parquet(PROCESSED_DIR / "maharashtra_infra_events.parquet")
    panel, avm_df, _ = load_maharashtra_avm_data()
    pure_base, _, sat_emb_cols = get_universal_feature_groups(panel)

    live_panel = panel[panel["quarter"] == LIVE_Q].sort_values("h3_id").reset_index(drop=True)
    live_scores = live_scores.sort_values("h3_id").reset_index(drop=True)

    print(f"=== URBAN ALPHA: 544-HEX MAHARASHTRA EXPLAINABILITY EXPORT ({LIVE_Q}) ===", flush=True)
    print("  [1/4] Computing 5-fold OOH Grouped TreeSHAP waterfalls...", flush=True)
    shap_by_hex = _compute_ooh_grouped_shap(avm_df, live_panel, live_scores, pure_base, sat_emb_cols)

    print("  [2/4] Computing 2026-2029 per-project catalyst attribution across 5 regions...", flush=True)
    cats_by_hex, opening_meta = _compute_catalysts(live_scores, infra_events)

    print("  [3/4] Matching Top-3 intra-region physical comparables...", flush=True)
    comps_by_hex = _compute_physical_comps(live_panel, live_scores, pure_base, top_k=3)

    print("  [4/4] Generating deterministic plain-English auto-theses...", flush=True)
    hex_payload: dict[str, Any] = {}
    for _, row in live_scores.iterrows():
        hid = str(row["h3_id"])
        hex_payload[hid] = {
            "region_id": str(row["region_id"]),
            "shap_waterfall": shap_by_hex[hid],
            "catalyst_attribution": cats_by_hex[hid],
            "physical_comps": comps_by_hex.get(hid, []),
            "auto_thesis": _build_auto_thesis(row, shap_by_hex[hid], cats_by_hex[hid]),
        }

    bundle = {
        "as_of_quarter": LIVE_Q,
        "forecast_horizon": "2029Q3",
        "opening_projects_2026_2029": opening_meta,
        "hexes": hex_payload,
    }

    out_path = PRED_DIR / "urban_alpha_explainability_2026q3.json"
    if out_path.exists():
        bak = out_path.with_name(f"{out_path.stem}.mmr_backup{out_path.suffix}")
        if not bak.exists():
            shutil.copy2(out_path, bak)
    out_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Saved 544-hex explainability bundle ({len(hex_payload)} hexes, "
        f"{len(opening_meta)} opening projects, {out_path.stat().st_size / 1024:.1f} KB) -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()