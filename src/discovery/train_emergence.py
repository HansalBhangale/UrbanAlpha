"""Phase 3 (v2.1): Statewide Maharashtra Cluster Emergence Model.

Final calibrated & disambiguated version:
  1. Local-peak watershed clustering (2-ring NMS, ~15-18 km radius) to prevent mega-blob chaining
  2. Monotonic constraints on corridor/MIDC distances + explicit Samruddhi (2021->2025) /
     Pipeline (2026->2030) corridor distance-reduction shock -> strictly non-negative catalyst uplift
  3. Fold-calibrated CatBoost early stopping (eval_metric="Logloss") to align probability scales
     across Leave-District-Out folds
  4. Two explicit 2026-2030 radar tiers:
       - greenfield_frontier (dw_built_2026 < 0.22): early dormant takeoffs
       - active_expansion    (0.22 <= dw_built_2026 <= 0.55): immediate metro/industrial spillover
  5. Corrected archetype priority + compass-bearing disambiguation for colliding anchor names

Outputs:
  artifacts/discovery/statewide_emergence_2026_2030.parquet
  artifacts/discovery/discovered_clusters_2026_2030.json
  artifacts/discovery/emergence_backtest_metrics.json
"""

from __future__ import annotations

from collections import Counter
import json
import math
from typing import Any

from catboost import CatBoostClassifier
import h3
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.config.regions import REPO_ROOT
from src.discovery.statewide_grid import (
    INDUSTRIAL_MIDC_NODES,
    OPERATIONAL_CORRIDOR_NODES,
    PIPELINE_CATALYST_NODES,
    URBAN_CORE_NODES,
    _min_haversine_km,
)
from src.discovery.statewide_telemetry import TELEMETRY_OUT

ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "discovery"
PREDICTIONS_OUT = ARTIFACTS_DIR / "statewide_emergence_2026_2030.parquet"
CLUSTERS_OUT = ARTIFACTS_DIR / "discovered_clusters_2026_2030.json"
METRICS_OUT = ARTIFACTS_DIR / "emergence_backtest_metrics.json"

HEX_AREA_KM2 = 36.129
MIN_DEVELOPABLE_FRAC = 0.25
MAX_BASE_BUILT_FRAC = 0.55
GREENFIELD_BUILT_MAX = 0.22
TAKEOFF_TOP_QUANTILE = 0.95  # Top 5% statewide physical emergence (2021 -> 2025)
N_FOLDS = 6
SEED = 42

ANCHOR_COORDS: dict[str, tuple[float, float]] = {
    name: (lat, lon)
    for name, lat, lon in (
        *OPERATIONAL_CORRIDOR_NODES,
        *PIPELINE_CATALYST_NODES,
        *INDUSTRIAL_MIDC_NODES,
        *URBAN_CORE_NODES,
    )
}

FEATURE_COLS: list[str] = [
    # Static terrain & land developability
    "elev_mean",
    "slope_mean",
    "flat_frac",
    "wc_water_frac",
    "wc_tree_frac",
    "wc_crop_frac",
    "developable_frac",
    # Universal gravity, corridor shock & spillover structure
    "dist_active_corridor_km",
    "corridor_dist_reduction_km",
    "dist_midc_sez_km",
    "dist_urban_core_km",
    "in_spillover_ring",
    "corridor_x_core_inv",
    # Time-aligned physical state & annualized momentum at cutoff t
    "dw_built_t",
    "dw_bare_t",
    "viirs_log_t",
    "dw_built_vel_t",
    "viirs_vel_t",
    "nbr1_dw_built_t",
    "nbr1_viirs_log_t",
    "nbr1_dw_built_vel_t",
    "nbr1_max_dw_built_t",
    "spillover_grad_t",
    "headroom_x_spillover",
]

# Monotonic constraints: guarantees closer expressways/MIDCs and larger new-corridor
# distance reductions can never decrease predicted emergence probability.
MONOTONE_MAP: dict[str, int] = {
    "dist_active_corridor_km": -1,
    "corridor_dist_reduction_km": 1,
    "dist_midc_sez_km": -1,
    "corridor_x_core_inv": 1,
}
MONOTONE_VEC: list[int] = [MONOTONE_MAP.get(col, 0) for col in FEATURE_COLS]

# Display normalization for 2025 GAUL district names
DISTRICT_DISPLAY_MAP: dict[str, str] = {
    "Ahamadnagar": "Ahilyanagar",
    "Ahmadnagar": "Ahilyanagar",
    "Aurangabad": "Chhatrapati Sambhajinagar",
    "Osmanabad": "Dharashiv",
    "Raygad": "Raigad",
    "Bid": "Beed",
    "Buldana": "Buldhana",
    "Gondiya": "Gondia",
    "Mumbai Suburban": "Mumbai",
}

# Known Maharashtra breakout pockets for blind Leave-District-Out recovery check
BENCHMARK_LANDMARKS: list[tuple[str, float, float]] = [
    ("Bhiwandi Logistics", 19.305, 73.065),
    ("Ulwe / NMIA", 18.965, 73.035),
    ("Hadapsar / Wagholi", 18.555, 73.965),
    ("Chakan MIDC", 18.760, 73.860),
    ("Hinjewadi West", 18.591, 73.715),
    ("MIHAN / Butibori", 21.020, 79.035),
    ("Shendra AURIC", 19.865, 75.495),
    ("Sinnar / Samruddhi", 19.845, 74.015),
    ("Kagal / Kolhapur", 16.655, 74.315),
    ("Boisar / Tarapur", 19.805, 72.735),
]


def _display_district(raw: str) -> str:
    clean = str(raw).strip()
    return DISTRICT_DISPLAY_MAP.get(clean, clean)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2.0) ** 2
    )
    return 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def _compass_from_anchor(
    anchor_lat: float,
    anchor_lon: float,
    peak_lat: float,
    peak_lon: float,
) -> tuple[str, float]:
    """Return 8-point compass direction (or 'Core' within 3 km) and distance in km."""
    dist_km = _haversine_km(anchor_lat, anchor_lon, peak_lat, peak_lon)
    if dist_km < 3.0:
        return "Core", dist_km

    dy = peak_lat - anchor_lat
    dx = (peak_lon - anchor_lon) * math.cos(math.radians(anchor_lat))
    bearing = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
    directions = (
        "North",
        "Northeast",
        "East",
        "Southeast",
        "South",
        "Southwest",
        "West",
        "Northwest",
    )
    idx = int(((bearing + 22.5) % 360.0) // 45.0)
    return directions[idx], dist_km


def _compute_pre2021_corridor_dist(df: pd.DataFrame) -> np.ndarray:
    """Distance to highways operational BEFORE Samruddhi Mahamarg opened (2022-2025)."""
    pre2021_nodes = [n for n in OPERATIONAL_CORRIDOR_NODES if not n[0].startswith("SAMRUDDHI_")]
    lats = df["lat"].to_numpy(dtype=np.float64)
    lons = df["lon"].to_numpy(dtype=np.float64)
    dist_km, _ = _min_haversine_km(lats, lons, pre2021_nodes)
    return dist_km


def _build_feature_matrix(
    df: pd.DataFrame,
    cutoff: str,
    dist_pre2021_km: np.ndarray,
    include_horizon_catalysts: bool = True,
) -> pd.DataFrame:
    """Build strictly time-aligned feature matrix for '2021' (backtest) or '2026' (live).

    Horizon-catalyst alignment:
      - 2021 -> 2025: existing = pre-2021 highways; horizon catalyst = Samruddhi Mahamarg
      - 2026 -> 2030: existing = 2026 operational (incl. Samruddhi); horizon catalyst = 2026-2030 pipeline
    """
    if cutoff == "2021":
        dw_built = df["dw_built_2021"]
        dw_bare = df["dw_bare_2021"]
        viirs_log = df["viirs_log_2021"]
        dw_vel = df["dw_built_delta_19_21"] / 2.0
        viirs_vel = df["viirs_delta_19_21"] / 2.0
        nbr_built = df["nbr1_dw_built_2021"]
        nbr_viirs_log = np.log1p(np.clip(df["nbr1_viirs_2021"].fillna(0.0), 0.0, None))
        nbr_vel = df["nbr1_dw_built_delta_19_21"] / 2.0
        nbr_max = df["nbr1_max_dw_built_2021"]
        spill_grad = df["spillover_grad_2021"]

        dist_existing = dist_pre2021_km
        dist_with_cat = np.minimum(
            dist_pre2021_km,
            df["dist_operational_corridor_km"].to_numpy(dtype=np.float64),
        )
    elif cutoff == "2026":
        dw_built = df["dw_built_2026"]
        dw_bare = df["dw_bare_2026"]
        viirs_log = df["viirs_log_2026"]
        dw_vel = df["dw_built_delta_23_26"] / 3.0
        viirs_vel = df["viirs_delta_23_26"] / 3.0
        nbr_built = df["nbr1_dw_built_2026"]
        nbr_viirs_log = np.log1p(np.clip(df["nbr1_viirs_2026"].fillna(0.0), 0.0, None))
        nbr_vel = df["nbr1_dw_built_delta_23_26"] / 3.0
        nbr_max = df["nbr1_max_dw_built_2026"]
        spill_grad = df["spillover_grad_2026"]

        dist_existing = df["dist_operational_corridor_km"].to_numpy(dtype=np.float64)
        dist_with_cat = np.minimum(
            dist_existing,
            df["dist_pipeline_catalyst_km"].to_numpy(dtype=np.float64),
        )
    else:
        raise ValueError(f"Unsupported cutoff: {cutoff}")

    dist_active = dist_with_cat if include_horizon_catalysts else dist_existing
    corridor_reduction = np.clip(dist_existing - dist_active, 0.0, 150.0)

    dist_core = df["dist_urban_core_km"].to_numpy(dtype=np.float64)
    corridor_x_core = (1.0 / (1.0 + dist_active / 10.0)) * (1.0 / (1.0 + dist_core / 25.0))
    headroom_x_spill = (
        df["developable_frac"].fillna(0.0).to_numpy(dtype=np.float64)
        * np.clip(spill_grad.fillna(0.0).to_numpy(dtype=np.float64), 0.0, None)
    )

    x = pd.DataFrame(
        {
            "elev_mean": df["elev_mean"],
            "slope_mean": df["slope_mean"],
            "flat_frac": df["flat_frac"],
            "wc_water_frac": df["wc_water_frac"],
            "wc_tree_frac": df["wc_tree_frac"],
            "wc_crop_frac": df["wc_crop_frac"],
            "developable_frac": df["developable_frac"],
            "dist_active_corridor_km": dist_active,
            "corridor_dist_reduction_km": corridor_reduction,
            "dist_midc_sez_km": df["dist_midc_sez_km"],
            "dist_urban_core_km": dist_core,
            "in_spillover_ring": df["in_spillover_ring"].astype(np.float32),
            "corridor_x_core_inv": corridor_x_core,
            "dw_built_t": dw_built,
            "dw_bare_t": dw_bare,
            "viirs_log_t": viirs_log,
            "dw_built_vel_t": dw_vel,
            "viirs_vel_t": viirs_vel,
            "nbr1_dw_built_t": nbr_built,
            "nbr1_viirs_log_t": nbr_viirs_log,
            "nbr1_dw_built_vel_t": nbr_vel,
            "nbr1_max_dw_built_t": nbr_max,
            "spillover_grad_t": spill_grad,
            "headroom_x_spillover": headroom_x_spill,
        },
        index=df.index,
    )
    return x[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).astype(np.float32)


def _compute_takeoff_labels(df: pd.DataFrame, valid_mask: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Define ground-truth 2021->2025 physical emergence from built-up + VIIRS jumps."""
    sub = df.loc[valid_mask]
    pos_built = sub["dw_built_delta_21_25"].clip(lower=0.0).fillna(0.0)
    pos_viirs = sub["viirs_log_delta_21_25"].clip(lower=0.0).fillna(0.0)

    r_built = pos_built.rank(pct=True)
    r_viirs = pos_viirs.rank(pct=True)
    composite_sub = 0.65 * r_built + 0.35 * r_viirs

    thresh = float(composite_sub.quantile(TAKEOFF_TOP_QUANTILE))
    y_sub = (
        (composite_sub >= thresh)
        & (sub["dw_built_delta_21_25"].fillna(0.0) > 0.003)
        & (sub["viirs_log_delta_21_25"].fillna(0.0) > 0.0)
    ).astype(int)

    composite_all = pd.Series(np.nan, index=df.index, dtype=np.float32)
    y_all = pd.Series(0, index=df.index, dtype=np.int32)
    composite_all.loc[valid_mask] = composite_sub.astype(np.float32)
    y_all.loc[valid_mask] = y_sub.astype(np.int32)
    return composite_all, y_all


def _eval_ranking_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    base_rate = float(np.mean(y_true))
    order = np.argsort(-probs)
    y_sorted = y_true[order]

    def _prec_at(k: int) -> float:
        k_eff = min(k, len(y_sorted))
        return float(np.mean(y_sorted[:k_eff])) if k_eff > 0 else 0.0

    def _rec_at(k: int) -> float:
        tot_pos = int(np.sum(y_true))
        if tot_pos == 0:
            return 0.0
        return float(np.sum(y_sorted[: min(k, len(y_sorted))]) / tot_pos)

    pr_auc = float(average_precision_score(y_true, probs))
    roc_auc = float(roc_auc_score(y_true, probs))
    brier = float(brier_score_loss(y_true, probs))
    p50, p100 = _prec_at(50), _prec_at(100)

    return {
        "n_cells": int(len(y_true)),
        "n_positives": int(np.sum(y_true)),
        "base_rate": round(base_rate, 4),
        "pr_auc": round(pr_auc, 4),
        "pr_auc_vs_random": round(pr_auc / max(base_rate, 1e-6), 2),
        "roc_auc": round(roc_auc, 4),
        "brier_score": round(brier, 4),
        "precision_at_50": round(p50, 4),
        "lift_at_50": round(p50 / max(base_rate, 1e-6), 2),
        "precision_at_100": round(p100, 4),
        "lift_at_100": round(p100 / max(base_rate, 1e-6), 2),
        "recall_at_200": round(_rec_at(200), 4),
        "recall_at_400": round(_rec_at(400), 4),
    }


def _classify_archetype(row: pd.Series) -> str:
    """Assign cluster archetype with Catalyst & Industrial evaluated BEFORE Metro Spillover."""
    if (
        row["catalyst_uplift_pp"] >= 1.5 and row["dist_pipeline_catalyst_km"] <= 25.0
    ) or (
        row["catalyst_uplift_pp"] >= 0.75 and row["dist_pipeline_catalyst_km"] <= 15.0
    ):
        return "Catalyst / Port-Expressway"
    if row["dist_midc_sez_km"] <= 18.0 or (
        row["dist_operational_corridor_km"] <= 15.0 and row["dist_urban_core_km"] > 25.0
    ):
        return "Logistics & Industrial"
    if row["dist_urban_core_km"] <= 35.0 and (
        row["spillover_grad_2026"] >= 0.03 or row["in_spillover_ring"] == 1
    ):
        return "Metro Spillover"
    return "Tier-2 Urban Expansion"


def _format_anchor_label(row: pd.Series) -> tuple[str, str]:
    """Return (display_label, raw_anchor_node_key) for the closest anchor to a peak."""
    candidates = [
        (float(row["dist_midc_sez_km"]), str(row["nearest_midc_node"])),
        (float(row["dist_pipeline_catalyst_km"]), str(row["nearest_pipeline_node"])),
        (float(row["dist_operational_corridor_km"]), str(row["nearest_operational_node"])),
        (float(row["dist_urban_core_km"]), str(row["nearest_urban_core"])),
    ]
    _, raw_node = min(candidates, key=lambda pair: pair[0])
    clean = (
        raw_node.replace("CORE_", "")
        .replace("MIDC_", "MIDC ")
        .replace("DRYPORT_", "Dry Port ")
        .replace("SAMRUDDHI_", "Samruddhi ")
        .replace("VAMC_", "VAMC ")
        .replace("PRR_", "Pune Ring Rd ")
        .replace("MPEW_", "MPEW ")
        .replace("SHAKTI_", "Shaktipeeth ")
        .replace("JNE_", "Jalna-Nanded ")
        .replace("PNE_NASHIK_", "Pune-Nashik ")
        .replace("NH48_", "NH-48 ")
        .replace("NH53_", "NH-53 ")
        .replace("NH65_", "NH-65 ")
        .replace("NH66_", "NH-66 ")
        .replace("_", " ")
        .title()
        .replace("Midc ", "MIDC ")
        .replace("Sez", "SEZ")
        .replace("Auric", "AURIC")
        .replace("Mihan", "MIHAN")
        .replace("Vamc ", "VAMC ")
        .replace("Mpew ", "MPEW ")
        .replace("Nh-", "NH-")
    )
    dname = _display_district(str(row["district"]))
    if dname.lower() == clean.lower():
        return f"{dname} Growth Ring", raw_node
    return f"{dname} — {clean}", raw_node


def _disambiguate_cluster_names(records: list[dict[str, Any]]) -> None:
    """Append anchor-relative compass bearings (and km tie-breaker) whenever names collide."""
    base_counts = Counter(r["_base_name"] for r in records)

    for rec in records:
        base = rec["_base_name"]
        if base_counts[base] <= 1:
            rec["name"] = base
            rec["_compass_dist_km"] = None
            continue

        anchor_coords = ANCHOR_COORDS.get(rec["_anchor_node"])
        if anchor_coords is not None:
            compass, dist_km = _compass_from_anchor(
                anchor_coords[0],
                anchor_coords[1],
                rec["_peak_lat"],
                rec["_peak_lon"],
            )
            rec["name"] = f"{base} ({compass})"
            rec["_compass_dist_km"] = dist_km
        else:
            rec["name"] = base
            rec["_compass_dist_km"] = None

    # Secondary tie-breaker if two colliding peaks share the exact same compass sector
    compass_counts = Counter(r["name"] for r in records)
    seen_final: Counter[str] = Counter()
    for rec in records:
        cur = rec["name"]
        if compass_counts[cur] > 1:
            dist_km = rec["_compass_dist_km"]
            if dist_km is not None:
                if cur.endswith(")"):
                    candidate = f"{cur[:-1]}, {dist_km:.0f} km)"
                else:
                    candidate = f"{cur} ({dist_km:.0f} km)"
            else:
                candidate = cur
            seen_final[candidate] += 1
            if seen_final[candidate] > 1:
                candidate = f"{candidate} #{seen_final[candidate]}"
            rec["name"] = candidate

    for rec in records:
        for tmp_key in ("_base_name", "_anchor_node", "_peak_lat", "_peak_lon", "_compass_dist_km"):
            rec.pop(tmp_key, None)


def _hex_ring_distance(
    c1: str,
    c2: str,
    coord_lookup: dict[str, tuple[float, float]],
) -> int:
    """Safe H3 grid distance with haversine fallback."""
    if c1 == c2:
        return 0
    try:
        return int(h3.grid_distance(c1, c2))
    except Exception:
        lat1, lon1 = coord_lookup[c1]
        lat2, lon2 = coord_lookup[c2]
        km = _haversine_km(lat1, lon1, lat2, lon2)
        return max(1, int(round(km / 6.4)))


def _watershed_cluster_tier(
    df: pd.DataFrame,
    tier_mask: pd.Series,
    tier_name: str,
    id_prefix: str,
    top_n_hexes: int,
    radius_rings: int = 2,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Local-peak watershed clustering (2-ring NMS, max ~15-18 km radius per cluster)."""
    eligible = df[df["eligible_live_2026"] & tier_mask].sort_values(
        "prob_2026_2030", ascending=False
    )
    hot = eligible.head(top_n_hexes).copy()
    if hot.empty:
        return {}, []

    hot_lookup = hot.set_index("h3_res6")
    coord_lookup = {
        str(r.h3_res6): (float(r.lat), float(r.lon))
        for r in hot.itertuples(index=False)
    }

    # 1. Greedy Non-Maximum Suppression to find distinct local probability peaks
    seeds: list[str] = []
    for cid in hot["h3_res6"].astype(str):
        if all(_hex_ring_distance(cid, s, coord_lookup) > radius_rings for s in seeds):
            seeds.append(cid)

    # 2. Assign every hot hex to its nearest local peak (tie-break by higher peak prob)
    seed_members: dict[str, list[str]] = {s: [] for s in seeds}
    seed_probs = {s: float(hot_lookup.loc[s, "prob_2026_2030"]) for s in seeds}

    for cid in hot["h3_res6"].astype(str):
        best_seed = min(
            seeds,
            key=lambda s: (_hex_ring_distance(cid, s, coord_lookup), -seed_probs[s]),
        )
        seed_members[best_seed].append(cid)

    # 3. Rank clusters by prominence (mean prob weighted modestly by footprint size)
    ranked_seeds = sorted(
        seeds,
        key=lambda s: float(hot_lookup.loc[seed_members[s], "prob_2026_2030"].mean())
        * (1.0 + 0.12 * np.log1p(len(seed_members[s]))),
        reverse=True,
    )

    cell_to_cluster: dict[str, str] = {}
    records: list[dict[str, Any]] = []

    for rank_idx, seed_id in enumerate(ranked_seeds, start=1):
        comp = seed_members[seed_id]
        sub = hot_lookup.loc[comp]
        peak_row = hot_lookup.loc[seed_id]
        cluster_id = f"{id_prefix}-{rank_idx:03d}"
        for cid in comp:
            cell_to_cluster[cid] = cluster_id

        mapped_frac = float(sub["in_known_5_regions"].mean())
        peak_is_mapped = bool(peak_row["in_known_5_regions"])
        is_net_new = bool((mapped_frac < 0.35) and (not peak_is_mapped))

        primary_district = _display_district(str(sub["district"].mode().iloc[0]))
        districts_spanned = sorted(
            {_display_district(d) for d in sub["district"].astype(str).unique()}
        )
        primary_archetype = str(peak_row["archetype_2026"])
        base_label, anchor_node = _format_anchor_label(peak_row)

        records.append(
            {
                "cluster_id": cluster_id,
                "tier": tier_name,
                "tier_rank": rank_idx,
                "name": base_label,
                "_base_name": base_label,
                "_anchor_node": anchor_node,
                "_peak_lat": float(peak_row["lat"]),
                "_peak_lon": float(peak_row["lon"]),
                "district": primary_district,
                "districts_spanned": districts_spanned,
                "archetype": primary_archetype,
                "peak_h3_res6": seed_id,
                "n_hexes": int(len(comp)),
                "area_km2": round(len(comp) * HEX_AREA_KM2, 1),
                "mean_prob_2026_2030": round(float(sub["prob_2026_2030"].mean()), 4),
                "max_prob_2026_2030": round(float(sub["prob_2026_2030"].max()), 4),
                "mean_prob_base": round(float(sub["prob_2026_2030_base"].mean()), 4),
                "mean_catalyst_uplift_pp": round(float(sub["catalyst_uplift_pp"].mean()), 2),
                "max_catalyst_uplift_pp": round(float(sub["catalyst_uplift_pp"].max()), 2),
                "mean_dw_built_2026": round(float(sub["dw_built_2026"].mean()), 4),
                "centroid_lat": round(float(sub["lat"].mean()), 5),
                "centroid_lon": round(float(sub["lon"].mean()), 5),
                "nearest_pipeline_node": str(peak_row["nearest_pipeline_node"]),
                "dist_pipeline_km": round(float(peak_row["dist_pipeline_catalyst_km"]), 1),
                "nearest_midc_node": str(peak_row["nearest_midc_node"]),
                "dist_midc_km": round(float(peak_row["dist_midc_sez_km"]), 1),
                "already_mapped_frac": round(mapped_frac, 3),
                "peak_in_known_5_regions": peak_is_mapped,
                "is_net_new_cluster": is_net_new,
                "h3_res6_cells": comp,
            }
        )

    _disambiguate_cluster_names(records)
    return cell_to_cluster, records


def train_and_discover() -> None:
    if not TELEMETRY_OUT.exists():
        raise FileNotFoundError(
            f"Missing {TELEMETRY_OUT}. Run src.discovery.statewide_telemetry first."
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(TELEMETRY_OUT).reset_index(drop=True)
    dist_pre2021_km = _compute_pre2021_corridor_dist(df)

    # Universe: developable non-saturated cells at each cutoff
    valid_hist = (
        (df["developable_frac"].fillna(0.0) >= MIN_DEVELOPABLE_FRAC)
        & (df["dw_built_2021"].fillna(1.0) <= MAX_BASE_BUILT_FRAC)
        & df["dw_built_2021"].notna()
        & df["dw_built_2025"].notna()
    )
    valid_live = (
        (df["developable_frac"].fillna(0.0) >= MIN_DEVELOPABLE_FRAC)
        & (df["dw_built_2026"].fillna(1.0) <= MAX_BASE_BUILT_FRAC)
        & df["dw_built_2026"].notna()
    )
    df["eligible_hist_2021"] = valid_hist
    df["eligible_live_2026"] = valid_live

    composite_21_25, y_takeoff = _compute_takeoff_labels(df, valid_hist)
    df["takeoff_composite_21_25"] = composite_21_25
    df["y_takeoff_21_25"] = y_takeoff

    # Time-aligned feature matrices (horizon catalysts included in training & live catalyst run)
    x_hist_all = _build_feature_matrix(
        df, cutoff="2021", dist_pre2021_km=dist_pre2021_km, include_horizon_catalysts=True
    )
    x_live_base = _build_feature_matrix(
        df, cutoff="2026", dist_pre2021_km=dist_pre2021_km, include_horizon_catalysts=False
    )
    x_live_cat = _build_feature_matrix(
        df, cutoff="2026", dist_pre2021_km=dist_pre2021_km, include_horizon_catalysts=True
    )

    train_idx = df.index[valid_hist].to_numpy()
    x_train = x_hist_all.loc[train_idx]
    y_train = y_takeoff.loc[train_idx].to_numpy(dtype=np.int32)
    groups = df.loc[train_idx, "district"].astype(str).to_numpy()

    pos_deltas = df.loc[valid_hist & (y_takeoff == 1), "dw_built_delta_21_25"]
    pos_viirs = df.loc[valid_hist & (y_takeoff == 1), "viirs_delta_21_25"]
    print(
        f"=== STATEWIDE EMERGENCE BACKTEST v2.1 (2019-2021 -> 2021-2025 | Logloss-Calibrated Monotonic) ===\n"
        f"  Eligible developable cells: {len(train_idx):,} / {len(df):,} across {len(np.unique(groups))} districts\n"
        f"  Ground-truth takeoffs (y=1): {int(y_train.sum()):,} ({y_train.mean()*100:.2f}% base rate)\n"
        f"  Takeoff median jumps: dw_built +{pos_deltas.median():.4f}, VIIRS +{pos_viirs.median():.3f}",
        flush=True,
    )

    # 6-Fold Leave-District-Out Spatial CV with monotonic corridor/MIDC constraints
    # Early stopping on Logloss keeps all 6 folds on the same calibrated probability scale.
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS)
    oof_cb = np.zeros(len(train_idx), dtype=np.float64)
    oof_hgb = np.zeros(len(train_idx), dtype=np.float64)
    live_base_preds = np.zeros(len(df), dtype=np.float64)
    live_cat_preds = np.zeros(len(df), dtype=np.float64)
    fold_reports: list[dict[str, Any]] = []
    cb_importances = np.zeros(len(FEATURE_COLS), dtype=np.float64)

    for fold, (tr, va) in enumerate(sgkf.split(x_train, y_train, groups), start=1):
        x_tr, y_tr = x_train.iloc[tr], y_train[tr]
        x_va, y_va = x_train.iloc[va], y_train[va]
        held_districts = sorted(np.unique(groups[va]).tolist())

        cb = CatBoostClassifier(
            iterations=700,
            learning_rate=0.035,
            depth=5,
            l2_leaf_reg=8.0,
            monotone_constraints=MONOTONE_VEC,
            random_seed=SEED + fold,
            loss_function="Logloss",
            eval_metric="Logloss",
            verbose=False,
        )
        cb.fit(x_tr, y_tr, eval_set=(x_va, y_va), early_stopping_rounds=80, verbose=False)

        hgb = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.035,
            max_depth=5,
            min_samples_leaf=30,
            l2_regularization=4.0,
            monotonic_cst=MONOTONE_VEC,
            random_state=SEED + fold,
        )
        hgb.fit(x_tr, y_tr)

        p_va_cb = cb.predict_proba(x_va)[:, 1]
        p_va_hgb = hgb.predict_proba(x_va)[:, 1]
        oof_cb[va] = p_va_cb
        oof_hgb[va] = p_va_hgb
        p_va_ens = 0.65 * p_va_cb + 0.35 * p_va_hgb

        cb_importances += cb.get_feature_importance() / N_FOLDS

        p_live_base = 0.65 * cb.predict_proba(x_live_base)[:, 1] + 0.35 * hgb.predict_proba(x_live_base)[:, 1]
        p_live_cat = 0.65 * cb.predict_proba(x_live_cat)[:, 1] + 0.35 * hgb.predict_proba(x_live_cat)[:, 1]
        live_base_preds += p_live_base / N_FOLDS
        live_cat_preds += p_live_cat / N_FOLDS

        fm = _eval_ranking_metrics(y_va, p_va_ens)
        fm["fold"] = fold
        fm["cb_best_iteration"] = int(cb.get_best_iteration())
        fm["held_out_districts"] = [_display_district(d) for d in held_districts]
        fold_reports.append(fm)
        print(
            f"  Fold {fold}/{N_FOLDS} ({len(held_districts)} held-out districts, n={len(va):,}, pos={int(y_va.sum())}, "
            f"cb_iter={fm['cb_best_iteration']}): "
            f"PR-AUC={fm['pr_auc']:.4f} ({fm['pr_auc_vs_random']:.1f}x), ROC-AUC={fm['roc_auc']:.4f}, "
            f"Brier={fm['brier_score']:.4f}, Lift@50={fm['lift_at_50']:.1f}x",
            flush=True,
        )

    oof_ens = 0.65 * oof_cb + 0.35 * oof_hgb
    df["oof_prob_21_25"] = np.nan
    df.loc[train_idx, "oof_prob_21_25"] = oof_ens.astype(np.float32)
    df["oof_pct_rank_21_25"] = df["oof_prob_21_25"].rank(pct=True) * 100.0

    # Global, Mean-Fold, Unmapped, and Greenfield-Only OOF metrics
    statewide_metrics = _eval_ranking_metrics(y_train, oof_ens)
    mean_fold_pr_auc = round(float(np.mean([f["pr_auc"] for f in fold_reports])), 4)
    mean_fold_roc_auc = round(float(np.mean([f["roc_auc"] for f in fold_reports])), 4)
    outside_mask = ~df.loc[train_idx, "in_known_5_regions"].to_numpy(dtype=bool)
    outside_metrics = _eval_ranking_metrics(y_train[outside_mask], oof_ens[outside_mask])
    inside_metrics = _eval_ranking_metrics(y_train[~outside_mask], oof_ens[~outside_mask])
    gf_hist_mask = df.loc[train_idx, "dw_built_2021"].to_numpy(dtype=np.float64) < GREENFIELD_BUILT_MAX
    greenfield_metrics = _eval_ranking_metrics(y_train[gf_hist_mask], oof_ens[gf_hist_mask])

    print("\n=== LEAVE-DISTRICT-OUT STATEWIDE ACCURACY SUMMARY (v2.1) ===")
    print(
        f"  STATEWIDE POOLED ({statewide_metrics['n_cells']:,} cells): "
        f"PR-AUC={statewide_metrics['pr_auc']:.4f} ({statewide_metrics['pr_auc_vs_random']:.1f}x random) | "
        f"ROC-AUC={statewide_metrics['roc_auc']:.4f} | Brier={statewide_metrics['brier_score']:.4f} | "
        f"Prec@50={statewide_metrics['precision_at_50']*100:.1f}% (Lift {statewide_metrics['lift_at_50']:.1f}x) | "
        f"Prec@100={statewide_metrics['precision_at_100']*100:.1f}% (Lift {statewide_metrics['lift_at_100']:.1f}x) | "
        f"Rec@400={statewide_metrics['recall_at_400']*100:.1f}%"
    )
    print(
        f"  MEAN 6-FOLD CV: PR-AUC={mean_fold_pr_auc:.4f} | ROC-AUC={mean_fold_roc_auc:.4f}"
    )
    print(
        f"  UNMAPPED DISTRICTS ONLY ({outside_metrics['n_cells']:,} cells outside 5 metros): "
        f"PR-AUC={outside_metrics['pr_auc']:.4f} ({outside_metrics['pr_auc_vs_random']:.1f}x random) | "
        f"ROC-AUC={outside_metrics['roc_auc']:.4f} | "
        f"Lift@50={outside_metrics['lift_at_50']:.1f}x | Lift@100={outside_metrics['lift_at_100']:.1f}x"
    )
    print(
        f"  GREENFIELD FRONTIER ONLY (dw_built<0.22, {greenfield_metrics['n_cells']:,} cells): "
        f"PR-AUC={greenfield_metrics['pr_auc']:.4f} ({greenfield_metrics['pr_auc_vs_random']:.1f}x random) | "
        f"ROC-AUC={greenfield_metrics['roc_auc']:.4f} | "
        f"Lift@50={greenfield_metrics['lift_at_50']:.1f}x | Lift@100={greenfield_metrics['lift_at_100']:.1f}x"
    )

    # Blind Historical Landmark Recovery
    cell_lookup = df.set_index("h3_res6")
    landmark_results: list[dict[str, Any]] = []
    print("\n=== BLIND HISTORICAL LANDMARK RECOVERY (District Held Out, 2021 -> 2025) ===")
    for name, lat, lon in BENCHMARK_LANDMARKS:
        cid = h3.latlng_to_cell(lat, lon, 6)
        if cid not in cell_lookup.index:
            continue
        r = cell_lookup.loc[cid]
        ring_ids = [nb for nb in h3.grid_disk(cid, 1) if nb in cell_lookup.index]
        ring_sub = cell_lookup.loc[ring_ids]
        peak_prob = float(ring_sub["oof_prob_21_25"].max()) if ring_sub["oof_prob_21_25"].notna().any() else float("nan")
        peak_pct = float(ring_sub["oof_pct_rank_21_25"].max()) if ring_sub["oof_pct_rank_21_25"].notna().any() else float("nan")
        actual_takeoff = bool((ring_sub["y_takeoff_21_25"] == 1).any())
        rec = {
            "landmark": name,
            "district": _display_district(str(r["district"])),
            "h3_res6": cid,
            "focal_oof_prob": round(float(r["oof_prob_21_25"]), 4) if pd.notna(r["oof_prob_21_25"]) else None,
            "ring1_peak_oof_prob": round(peak_prob, 4) if pd.notna(peak_prob) else None,
            "ring1_peak_statewide_pct": round(peak_pct, 1) if pd.notna(peak_pct) else None,
            "actual_21_25_takeoff_in_ring": actual_takeoff,
        }
        landmark_results.append(rec)
        print(
            f"  {name:<22s} ({rec['district']:<25s}) | "
            f"OOF Prob={peak_prob:.3f} (Top {100.0 - peak_pct:4.1f}% statewide) | "
            f"Actual 21-25 Takeoff={actual_takeoff}"
        )

    # Top Feature Importances
    feat_imp = sorted(
        [(FEATURE_COLS[i], round(float(cb_importances[i]), 2)) for i in range(len(FEATURE_COLS))],
        key=lambda x: x[1],
        reverse=True,
    )
    print("\n=== TOP 10 STATEWIDE EMERGENCE DRIVERS (CatBoost Importance) ===")
    for fname, imp in feat_imp[:10]:
        print(f"  {fname:<28s}: {imp:5.2f}%")

    # Forward 2026 -> 2030 Scoring & Monotonicity Verification
    raw_uplift_pp = (live_cat_preds - live_base_preds) * 100.0
    min_raw_uplift = float(np.nanmin(raw_uplift_pp[valid_live]))
    max_raw_uplift = float(np.nanmax(raw_uplift_pp[valid_live]))
    print(
        f"\n=== CATALYST MONOTONICITY CHECK ===\n"
        f"  Raw uplift across {int(valid_live.sum()):,} live cells: "
        f"min={min_raw_uplift:+.4f}pp | max={max_raw_uplift:+.2f}pp",
        flush=True,
    )

    df["prob_2026_2030_base"] = np.where(valid_live, live_base_preds, np.nan).astype(np.float32)
    df["prob_2026_2030"] = np.where(valid_live, live_cat_preds, np.nan).astype(np.float32)
    df["catalyst_uplift_pp"] = np.where(
        valid_live, np.maximum(0.0, raw_uplift_pp), np.nan
    ).astype(np.float32)
    df["radar_tier_2026"] = np.where(
        ~valid_live,
        "ineligible",
        np.where(
            df["dw_built_2026"] < GREENFIELD_BUILT_MAX,
            "greenfield_frontier",
            "active_expansion",
        ),
    )
    df["archetype_2026"] = df.apply(_classify_archetype, axis=1)

    # Two-tier local-peak watershed clustering (zero hex overlap between tiers)
    gf_mask = df["dw_built_2026"] < GREENFIELD_BUILT_MAX
    ex_mask = (df["dw_built_2026"] >= GREENFIELD_BUILT_MAX) & (df["dw_built_2026"] <= MAX_BASE_BUILT_FRAC)

    gf_map, gf_clusters = _watershed_cluster_tier(
        df,
        tier_mask=gf_mask,
        tier_name="greenfield_frontier",
        id_prefix="MH-GF",
        top_n_hexes=160,
        radius_rings=2,
    )
    ex_map, ex_clusters = _watershed_cluster_tier(
        df,
        tier_mask=ex_mask,
        tier_name="active_expansion",
        id_prefix="MH-EX",
        top_n_hexes=140,
        radius_rings=2,
    )

    combined_map = {**gf_map, **ex_map}
    df["discovered_cluster_id"] = df["h3_res6"].astype(str).map(combined_map).fillna("")

    all_clusters = gf_clusters + ex_clusters
    gf_net_new = [c for c in gf_clusters if c["is_net_new_cluster"]]
    ex_net_new = [c for c in ex_clusters if c["is_net_new_cluster"]]

    # Verify strict name uniqueness within each tier
    assert len({c["name"] for c in gf_clusters}) == len(gf_clusters), "Duplicate Tier A cluster name!"
    assert len({c["name"] for c in ex_clusters}) == len(ex_clusters), "Duplicate Tier B cluster name!"

    print(
        f"\n=== TIER A: GREENFIELD / EARLY FRONTIER CLUSTERS (dw_built < {GREENFIELD_BUILT_MAX:.2f}) — "
        f"{len(gf_clusters)} total ({len(gf_net_new)} net-new) ==="
    )
    for c in gf_clusters[:12]:
        tag = "NEW" if c["is_net_new_cluster"] else "EXPAND"
        print(
            f"  #{c['tier_rank']:02d} [{tag:<6s}] {c['name']:<48s} | {c['archetype']:<26s} | "
            f"{c['n_hexes']:2d} hex ({c['area_km2']:4.0f} km2) | "
            f"Prob={c['mean_prob_2026_2030']*100:4.1f}% (max {c['max_prob_2026_2030']*100:4.1f}%, "
            f"cat +{c['mean_catalyst_uplift_pp']:4.1f}pp)"
        )

    print(
        f"\n=== TIER B: ACTIVE METRO EXPANSION CLUSTERS ({GREENFIELD_BUILT_MAX:.2f} <= dw_built <= {MAX_BASE_BUILT_FRAC:.2f}) — "
        f"{len(ex_clusters)} total ({len(ex_net_new)} net-new) ==="
    )
    for c in ex_clusters[:12]:
        tag = "NEW" if c["is_net_new_cluster"] else "EXPAND"
        print(
            f"  #{c['tier_rank']:02d} [{tag:<6s}] {c['name']:<48s} | {c['archetype']:<26s} | "
            f"{c['n_hexes']:2d} hex ({c['area_km2']:4.0f} km2) | "
            f"Prob={c['mean_prob_2026_2030']*100:4.1f}% (max {c['max_prob_2026_2030']*100:4.1f}%, "
            f"cat +{c['mean_catalyst_uplift_pp']:4.1f}pp)"
        )

    # Save artifacts
    df.to_parquet(PREDICTIONS_OUT, index=False)

    metrics_payload = {
        "version": "2.1-calibrated-watershed",
        "backtest_window": "2019-2021 -> 2021-2025",
        "forecast_window": "2026 -> 2030",
        "validation_scheme": f"{N_FOLDS}-fold StratifiedGroupKFold (Leave-District-Out)",
        "ensemble": "0.65 CatBoostClassifier(Logloss) + 0.35 HistGradientBoostingClassifier (Monotonic)",
        "monotone_constraints": MONOTONE_MAP,
        "catalyst_monotonicity_check": {
            "min_raw_uplift_pp": round(min_raw_uplift, 4),
            "max_raw_uplift_pp": round(max_raw_uplift, 2),
        },
        "mean_fold_pr_auc": mean_fold_pr_auc,
        "mean_fold_roc_auc": mean_fold_roc_auc,
        "statewide_all": statewide_metrics,
        "unmapped_districts_only": outside_metrics,
        "greenfield_frontier_only": greenfield_metrics,
        "inside_known_5_regions": inside_metrics,
        "fold_reports": fold_reports,
        "blind_landmark_recovery": landmark_results,
        "feature_importance": [{"feature": f, "importance_pct": v} for f, v in feat_imp],
    }
    METRICS_OUT.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    clusters_payload = {
        "version": "2.1-calibrated-watershed",
        "as_of": "2026",
        "forecast_horizon": "2026-2030",
        "clustering_method": "2-ring local-peak watershed NMS (~15-18 km radius)",
        "greenfield_built_threshold": GREENFIELD_BUILT_MAX,
        "n_clusters_total": len(all_clusters),
        "n_clusters_greenfield": len(gf_clusters),
        "n_clusters_greenfield_net_new": len(gf_net_new),
        "n_clusters_expansion": len(ex_clusters),
        "n_clusters_expansion_net_new": len(ex_net_new),
        "statewide_pr_auc": statewide_metrics["pr_auc"],
        "statewide_roc_auc": statewide_metrics["roc_auc"],
        "mean_fold_pr_auc": mean_fold_pr_auc,
        "mean_fold_roc_auc": mean_fold_roc_auc,
        "statewide_lift_at_50": statewide_metrics["lift_at_50"],
        "greenfield_pr_auc": greenfield_metrics["pr_auc"],
        "greenfield_roc_auc": greenfield_metrics["roc_auc"],
        "clusters": all_clusters,
    }
    CLUSTERS_OUT.write_text(json.dumps(clusters_payload, indent=2), encoding="utf-8")

    print(f"\nSaved v2.1 artifacts -> {ARTIFACTS_DIR}", flush=True)


if __name__ == "__main__":
    train_and_discover()