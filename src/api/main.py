import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
import json
import numpy as np
import pandas as pd
import geopandas as gpd
import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware


ROOT = Path(__file__).resolve().parents[2]
LIVE_PATH = ROOT / "artifacts" / "predictions" / "urban_alpha_live_2026q3.parquet"
ATTN_PATH = ROOT / "artifacts" / "predictions" / "gatv2_attention_2026q3.parquet"
PANEL_PATH = ROOT / "data" / "processed" / "mmr_panel.parquet"
HEXES_PATH = ROOT / "data" / "processed" / "mmr_hexes.parquet"
INFRA_PATH = ROOT / "data" / "processed" / "infra_events.parquet"
BENCH_P2_PATH = ROOT / "artifacts" / "benchmarks" / "phase2_avm_tabular.csv"
BENCH_P4_PATH = ROOT / "artifacts" / "benchmarks" / "phase4_gatv2_comparison.csv"
CAUSAL_PATH = ROOT / "artifacts" / "benchmarks" / "phase5_causal_uplift.csv"
CATE_PATH = ROOT / "artifacts" / "benchmarks" / "phase5_causal_cate_by_corridor.csv"
BOOM_S1_PATH = ROOT / "artifacts" / "benchmarks" / "boom_stage1_oos.csv"
BOOM_V2_PATH = ROOT / "artifacts" / "benchmarks" / "boom_v2_backtest.csv"
EXPLAIN_PATH = ROOT / "artifacts" / "predictions" / "urban_alpha_explainability_2026q3.json"


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if pd.isna(obj):
        return None
    return obj


class ArtifactStore:
    def __init__(self) -> None:
        self.live_df: pd.DataFrame | None = None
        self.attn_df: pd.DataFrame | None = None
        self.panel_df: pd.DataFrame | None = None
        self.hex_gdf: gpd.GeoDataFrame | None = None
        self.infra_df: pd.DataFrame | None = None
        self.explain_bundle: dict[str, Any] | None = None

    def load(self) -> None:
        if LIVE_PATH.exists():
            self.live_df = pd.read_parquet(LIVE_PATH)
        if ATTN_PATH.exists():
            self.attn_df = pd.read_parquet(ATTN_PATH)
        if EXPLAIN_PATH.exists():
            self.explain_bundle = json.loads(EXPLAIN_PATH.read_text(encoding="utf-8"))
        if PANEL_PATH.exists():
            keep_cols = [
                "h3_id", "quarter", "price_per_sqft", "rent_per_sqft",
                "cum_projects", "active_projects", "extension_rate", "liquidity_risk_score",
                "infra_operational_score", "infra_pipeline_score", "avg_hub_commute_min",
                "ndbi_mean", "ndvi_mean", "cnn_pred_delta_ndbi", "viirs_rad_mean",
            ]
            schema_cols = set(pq.read_schema(PANEL_PATH).names)
            avail = [c for c in keep_cols if c in schema_cols]
            self.panel_df = pd.read_parquet(PANEL_PATH, columns=avail)
        if HEXES_PATH.exists():
            self.hex_gdf = gpd.read_parquet(HEXES_PATH)
        if INFRA_PATH.exists():
            self.infra_df = pd.read_parquet(INFRA_PATH)

    def require_live(self) -> pd.DataFrame:
        if self.live_df is None:
            self.load()
        if self.live_df is None:
            raise HTTPException(
                status_code=503,
                detail="Live serving artifact missing. Run `uv run python src/models/export_live_scores.py` first.",
            )
        return self.live_df

    def get_hex_explainability(self, h3_id: str) -> dict[str, Any] | None:
        if self.explain_bundle is None:
            return None
        return self.explain_bundle.get("hexes", {}).get(h3_id)


store = ArtifactStore()


@asynccontextmanager
async def lifespan(app: FastAPI):
    store.load()
    yield


app = FastAPI(
    title="UrbanAlpha MMR Real Estate Intelligence API",
    description=(
        "Zero-price physical Fair-Value AVM (ST-GATv2 + CatBoost + Hex-Grouped CQR), "
        "Mitigated Out-of-Hex Trees 2026-2029 Next-Boom Engine, and Double Machine Learning "
        "Causal Infrastructure & Risk Uplift for the Mumbai Metropolitan Region."
    ),
    version="2.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": "2.2.0",
        "artifacts": {
            "live_e3_and_boom": LIVE_PATH.exists(),
            "gatv2_attention": ATTN_PATH.exists(),
            "master_panel": PANEL_PATH.exists(),
            "infra_milestones": INFRA_PATH.exists(),
            "phase4_benchmarks": BENCH_P4_PATH.exists(),
            "phase5_causal": CAUSAL_PATH.exists(),
            "boom_v2_backtest": BOOM_V2_PATH.exists(),
            "explainability": EXPLAIN_PATH.exists(),
        },
        "hex_count": int(len(store.live_df)) if store.live_df is not None else 0,
    }


@app.get("/api/v1/benchmarks")
def get_benchmarks() -> dict:
    """Return audited OOS benchmarks across AVM (Phase 2/4), DML Causal (Phase 5), and Boom Engine v2.2."""
    def read_csv_safe(p: Path) -> list[dict]:
        return _clean_json(pd.read_csv(p).to_dict(orient="records")) if p.exists() else []

    return {
        "phase2_tabular_avm": read_csv_safe(BENCH_P2_PATH),
        "phase4_gatv2_head_to_head": read_csv_safe(BENCH_P4_PATH),
        "phase5_causal_uplift": read_csv_safe(CAUSAL_PATH),
        "phase5_causal_cate_by_corridor": read_csv_safe(CATE_PATH),
        "boom_stage1_physical_oos": read_csv_safe(BOOM_S1_PATH),
        "boom_v2_mitigated_4y_backtest": read_csv_safe(BOOM_V2_PATH),
    }


@app.get("/api/v1/infrastructure")
def get_infrastructure() -> dict:
    """Return all 61 MMR transit & road mega-project milestones with coordinates and timelines."""
    if store.infra_df is None:
        raise HTTPException(status_code=503, detail="infra_events.parquet not loaded.")
    cols = [
        "project_id", "project_name", "mode", "station_order", "station_name",
        "lat", "lon", "h3_id", "announced_q", "construction_start_q",
        "planned_open_q", "actual_open_q", "hub_time_reduction_pct",
    ]
    avail = [c for c in cols if c in store.infra_df.columns]
    return {
        "project_count": int(store.infra_df["project_id"].nunique()),
        "milestone_count": int(len(store.infra_df)),
        "milestones": _clean_json(store.infra_df[avail].to_dict(orient="records")),
    }


@app.get("/api/v1/corridors/summary")
def get_corridors_summary() -> dict:
    df = store.require_live()
    agg = (
        df.groupby("corridor", as_index=False)
        .agg(
            n_hexes=("h3_id", "count"),
            n_observed=("obs_price_sqft", lambda s: int(s.notna().sum())),
            median_obs_sqft=("obs_price_sqft", "median"),
            median_fair_sqft=("fair_q50_sqft", "median"),
            median_proj_2029_sqft=("proj_2029_sqft", "median"),
            median_value_gap_pct=("value_gap_pct", "median"),
            median_ooh_rerating_3y_pct=("ooh_rerating_3y_pct", "median"),
            median_boom_score=("next_boom_v2_score", "median"),
            median_yield_pct=("gross_rental_yield", lambda s: float(s.median() * 100.0)),
            avg_road_commute_min=("road_avg_hub_min", "mean"),
            avg_sched_commute_gain_min=("sched_commute_gain_min", "mean"),
            avg_flood_risk=("flood_risk_index", "mean"),
            avg_rera_extension_rate=("extension_rate", "mean"),
        )
        .sort_values("median_ooh_rerating_3y_pct", ascending=False)
    )
    if CATE_PATH.exists():
        cate = pd.read_csv(CATE_PATH)[["corridor", "pct_uplift_per_10min", "inr_sqft_lift", "p_value"]]
        agg = agg.merge(cate, on="corridor", how="left")
    return {"corridors": _clean_json(agg.round(3).to_dict(orient="records"))}


@app.get("/api/v1/hexes")
def list_hexes(
    corridor: str | None = Query(None, description="Filter by corridor (e.g., thane, navi_mumbai, panvel)"),
    segment: str | None = Query(None, description="LIQUID or FRONTIER"),
    tier: str | None = Query(None, description="Filter by investment_tier"),
    exclude_high_flood: bool = Query(False, description="Exclude hexes flagged HIGH_FLOOD (>= 0.50)"),
    unpriced_catalyst_only: bool = Query(False),
    max_price_sqft: float | None = Query(None),
    max_flood_risk: float | None = Query(None, ge=0.0, le=1.0),
    sort_by: str = Query("next_boom_v2_score", description="Sort column"),
    descending: bool = Query(True),
    limit: int = Query(50, ge=1, le=250),
) -> dict:
    df = store.require_live().copy()
    if corridor:
        df = df[df["corridor"].str.lower() == corridor.lower()]
    if segment:
        df = df[df["market_segment"].str.upper() == segment.upper()]
    if tier:
        df = df[df["investment_tier"].str.lower() == tier.lower()]
    if exclude_high_flood and "flood_risk_flag" in df.columns:
        df = df[df["flood_risk_flag"] != "HIGH_FLOOD"]
    if unpriced_catalyst_only:
        df = df[df["unpriced_infra_catalyst"] == 1]
    if max_price_sqft is not None:
        ref_px = df["obs_price_sqft"].fillna(df["fair_q50_sqft"])
        df = df[ref_px <= max_price_sqft]
    if max_flood_risk is not None:
        df = df[df["flood_risk_index"] <= max_flood_risk]

    if sort_by not in df.columns:
        raise HTTPException(status_code=400, detail=f"Invalid sort_by column: {sort_by}")

    df = df.sort_values(sort_by, ascending=not descending, na_position="last").head(limit)
    return {"count": int(len(df)), "items": _clean_json(df.to_dict(orient="records"))}


@app.get("/api/v1/screener/boom")
def boom_screener(
    segment: str = Query("LIQUID", description="LIQUID, FRONTIER, or ALL"),
    corridor: str | None = Query(None),
    rank_by: str = Query(
        "investable_alpha",
        description="investable_alpha (price-aware upside) or structural_boom (price-blind re-rating)",
    ),
    exclude_high_flood: bool = Query(True, description="Exclude HIGH_FLOOD hexes by default"),
    exclude_overpriced: bool = Query(
        True,
        description="Exclude hexes with negative net 3Y upside (proj_2029 < obs_price)",
    ),
    limit: int = Query(15, ge=1, le=50),
) -> dict:
    """Ranked 2026Q3 -> 2029Q3 Next-Boom micro-markets powered by mitigated Out-of-Hex Trees + E3 Fair Value."""
    df = store.require_live().copy()
    if segment.upper() in ("LIQUID", "FRONTIER"):
        df = df[df["market_segment"] == segment.upper()]
    if corridor:
        df = df[df["corridor"].str.lower() == corridor.lower()]
    if exclude_high_flood and "flood_risk_flag" in df.columns:
        df = df[df["flood_risk_flag"] != "HIGH_FLOOD"]
    if exclude_overpriced and segment.upper() != "FRONTIER" and "total_implied_upside_3y_pct" in df.columns:
        df = df[(df["market_segment"] == "FRONTIER") | (df["total_implied_upside_3y_pct"] > 0.0)]

    if rank_by == "investable_alpha" and "total_implied_upside_3y_pct" in df.columns:
        flood_pen = 1.0 - 0.35 * df["flood_risk_index"].fillna(0.25).clip(0.0, 1.0)
        liq_pen = 1.0 - 0.25 * df["liquidity_risk_score"].fillna(0.25).clip(0.0, 1.0)
        df["investable_alpha_score"] = (
            df["total_implied_upside_3y_pct"].clip(-40.0, 80.0) * flood_pen * liq_pen
        ).round(2)
        sort_col = "investable_alpha_score"
    else:
        sort_col = "next_boom_v2_score"

    top = df.sort_values(sort_col, ascending=False).head(limit)
    cols = [
        "h3_id", "corridor", "locality_label", "market_segment", "lat", "lon",
        "obs_price_sqft", "fair_q10_sqft", "fair_q50_sqft", "fair_q90_sqft",
        "proj_2029_sqft", "value_gap_pct", "ooh_rerating_3y_pct", "total_implied_upside_3y_pct",
        "sched_commute_gain_min", "pred_phys_boom_pctile", "pred_new_rera_3y",
        "flood_risk_index", "flood_risk_flag", "extension_rate",
        "next_boom_v2_score", "investment_tier",
    ]
    if "investable_alpha_score" in top.columns:
        cols.append("investable_alpha_score")
    avail = [c for c in cols if c in top.columns]
    return {
        "as_of_quarter": "2026Q3",
        "forecast_horizon": "2029Q3 (36M)",
        "segment": segment.upper(),
        "rank_by": rank_by,
        "exclude_high_flood": exclude_high_flood,
        "exclude_overpriced": exclude_overpriced,
        "count": int(len(top)),
        "opportunities": _clean_json(top[avail].to_dict(orient="records")),
    }


@app.get("/api/v1/screener/top")
def top_value_opportunities(
    limit: int = Query(15, ge=1, le=50),
    corridor: str | None = Query(None),
    exclude_high_flood: bool = Query(True),
    include_frontier: bool = Query(False),
) -> dict:
    """Ranked current Value-Gap opportunities powered by E3 (ST-GATv2 + CatBoost + CQR)."""
    df = store.require_live().copy()
    if corridor:
        df = df[df["corridor"].str.lower() == corridor.lower()]
    if not include_frontier:
        df = df[df["market_segment"] == "LIQUID"]
    if exclude_high_flood and "flood_risk_flag" in df.columns:
        df = df[df["flood_risk_flag"] != "HIGH_FLOOD"]

    top = df.sort_values("screening_score", ascending=False).head(limit)
    cols = [
        "h3_id", "corridor", "locality_label", "lat", "lon",
        "obs_price_sqft", "fair_q10_sqft", "fair_q50_sqft", "fair_q90_sqft",
        "proj_2029_sqft", "value_gap_pct", "ooh_rerating_3y_pct", "uncertainty_width_pct",
        "causal_commute_uplift_pct", "flood_risk_index", "flood_risk_flag",
        "extension_rate", "screening_score", "next_boom_v2_score", "investment_tier",
    ]
    avail = [c for c in cols if c in top.columns]
    return {
        "as_of_quarter": "2026Q3",
        "count": int(len(top)),
        "opportunities": _clean_json(top[avail].to_dict(orient="records")),
    }


@app.get("/api/v1/hexes/geojson")
def get_hexes_geojson(corridor: str | None = Query(None)) -> dict:
    """Return GeoJSON FeatureCollection of all 209 MMR H3 hexes for deck.gl / Mapbox / Leaflet."""
    live = store.require_live()
    if store.hex_gdf is None:
        raise HTTPException(status_code=503, detail="Hex geometry file mmr_hexes.parquet not loaded.")

    merged = store.hex_gdf[["h3_id", "geometry"]].merge(live, on="h3_id", how="inner")
    if corridor:
        merged = merged[merged["corridor"].str.lower() == corridor.lower()]

    features = []
    for row in merged.itertuples(index=False):
        props = {k: getattr(row, k) for k in live.columns}
        features.append({
            "type": "Feature",
            "geometry": row.geometry.__geo_interface__,
            "properties": _clean_json(props),
        })
    return {"type": "FeatureCollection", "features": features}


@app.get("/api/v1/hex/{h3_id}")
def get_hex_detail(h3_id: str) -> dict:
    """Full micro-market dossier: E3 Fair Value + CQR, 2029 Boom projection, GATv2 spillovers, and 2019-2026 history."""
    live = store.require_live()
    row_df = live[live["h3_id"] == h3_id]
    if row_df.empty:
        raise HTTPException(status_code=404, detail=f"H3 hex '{h3_id}' not found in MMR grid.")

    summary = _clean_json(row_df.iloc[0].to_dict())

    spillovers = []
    if store.attn_df is not None:
        nb = store.attn_df[store.attn_df["h3_id"] == h3_id].sort_values("neighbor_rank")
        spillovers = _clean_json(nb.to_dict(orient="records"))

    history = []
    if store.panel_df is not None:
        hist = store.panel_df[store.panel_df["h3_id"] == h3_id].sort_values("quarter")
        history = _clean_json(hist.to_dict(orient="records"))

    return {
        "h3_id": h3_id,
        "summary": summary,
        "gatv2_spatial_spillovers": spillovers,
        "quarterly_history": history,
        "explainability": _clean_json(store.get_hex_explainability(h3_id)),
    }

@app.get("/api/v1/hex/{h3_id}/stress-test")
def stress_test_hex_delays(
    h3_id: str,
    delay_projects: str | None = Query(
        None,
        description="Comma-separated project_ids to delay past 2029 (e.g., METRO_L5_P1,THANE_BORIVALI_TUNNEL)",
    ),
) -> dict:
    """Instant 'What if Project X is delayed past 2029?' counterfactual stress-test for a single hex."""
    live = store.require_live()
    row_df = live[live["h3_id"] == h3_id]
    if row_df.empty:
        raise HTTPException(status_code=404, detail=f"H3 hex '{h3_id}' not found in MMR grid.")

    if store.explain_bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Explainability artifact missing. Run `uv run python src/models/export_explainability.py` first.",
        )

    valid_pids = {p["project_id"] for p in store.explain_bundle.get("opening_projects_2026_2029", [])}
    delayed = []
    if delay_projects:
        delayed = list(dict.fromkeys(p.strip().upper() for p in delay_projects.split(",") if p.strip()))
        invalid = [p for p in delayed if p not in valid_pids]
        if invalid:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown or non-2026-2029 project_id(s): {invalid}. Valid: {sorted(valid_pids)}",
            )

    row = row_df.iloc[0]
    exp = store.get_hex_explainability(h3_id) or {}
    cat_info = exp.get("catalyst_attribution", {})
    base_rerate = float(cat_info.get("baseline_rerating_3y_pct", row["ooh_rerating_3y_pct"]))
    base_commute = float(cat_info.get("baseline_commute_gain_min", row["sched_commute_gain_min"]))
    phys_only_rerate = float(cat_info.get("physical_only_rerating_3y_pct", base_rerate))

    cat_map = {c["project_id"]: c for c in cat_info.get("catalysts", [])}
    if not delayed:
        stressed_rerate = base_rerate
        commute_loss = 0.0
    elif len(delayed) == 1 and delayed[0] in cat_map:
        stressed_rerate = float(cat_map[delayed[0]]["rerating_if_delayed_pct"])
        commute_loss = float(cat_map[delayed[0]]["commute_saved_min"])
    elif set(delayed) >= valid_pids:
        stressed_rerate = phys_only_rerate
        commute_loss = base_commute
    else:
        rerate_drop = sum(float(cat_map[p]["rerating_contrib_pct"]) for p in delayed if p in cat_map)
        commute_loss = min(base_commute, sum(float(cat_map[p]["commute_saved_min"]) for p in delayed if p in cat_map))
        raw_stressed = base_rerate - rerate_drop
        # Keep multi-project delay bounded between physical-only floor and baseline ceiling
        lo_b = min(base_rerate, phys_only_rerate)
        hi_b = max(base_rerate, phys_only_rerate)
        stressed_rerate = float(np.clip(raw_stressed, lo_b, hi_b))

    fair_sqft = float(row["fair_q50_sqft"])
    base_proj = float(row["proj_2029_sqft"])
    stressed_proj = round(fair_sqft * (1.0 + stressed_rerate / 100.0), 0)
    obs_px = row["obs_price_sqft"]
    has_obs = pd.notna(obs_px) and float(obs_px) > 0
    base_upside = round((base_proj / float(obs_px) - 1.0) * 100.0, 2) if has_obs else round(base_rerate, 2)
    stressed_upside = round((stressed_proj / float(obs_px) - 1.0) * 100.0, 2) if has_obs else round(stressed_rerate, 2)

    return _clean_json({
        "h3_id": h3_id,
        "locality_label": row["locality_label"],
        "corridor": row["corridor"],
        "delayed_projects": delayed,
        "available_opening_projects": store.explain_bundle.get("opening_projects_2026_2029", []),
        "baseline": {
            "fair_q50_sqft": fair_sqft,
            "rerating_3y_pct": round(base_rerate, 2),
            "proj_2029_sqft": base_proj,
            "total_implied_upside_3y_pct": base_upside,
            "sched_commute_gain_min": round(base_commute, 2),
        },
        "stressed": {
            "fair_q50_sqft": fair_sqft,
            "rerating_3y_pct": round(stressed_rerate, 2),
            "proj_2029_sqft": stressed_proj,
            "total_implied_upside_3y_pct": stressed_upside,
            "sched_commute_gain_min": round(max(0.0, base_commute - commute_loss), 2),
        },
        "impact": {
            "rerating_delta_pp": round(stressed_rerate - base_rerate, 2),
            "proj_2029_delta_sqft": round(stressed_proj - base_proj, 0),
            "commute_loss_min": round(commute_loss, 2),
        },
    })


@app.get("/api/v1/search")
def search_hexes(
    q: str = Query(..., min_length=2, description="Search by locality name, corridor, or H3 hex ID"),
    limit: int = Query(10, ge=1, le=25),
) -> dict:
    """Instant locality, corridor, and H3 ID search for map fly-to and autocomplete."""
    df = store.require_live().copy()
    term = q.strip().lower()
    term_space = term.replace("_", " ")

    loc_low = df["locality_label"].fillna("").astype(str).str.lower()
    corr_low = df["corridor"].fillna("").astype(str).str.lower()
    corr_space = corr_low.str.replace("_", " ", regex=False)
    h3_low = df["h3_id"].astype(str).str.lower()

    rank = np.full(len(df), 99, dtype=int)
    rank = np.where((rank == 99) & (loc_low == term), 0, rank)
    rank = np.where((rank == 99) & loc_low.str.startswith(term), 1, rank)
    rank = np.where((rank == 99) & loc_low.str.contains(term, regex=False), 2, rank)
    rank = np.where((rank == 99) & (corr_low.str.contains(term, regex=False) | corr_space.str.contains(term_space, regex=False)), 3, rank)
    rank = np.where((rank == 99) & h3_low.str.contains(term, regex=False), 4, rank)

    df["_match_rank"] = rank
    df["_is_liquid"] = (df["market_segment"] == "LIQUID").astype(int)
    matched = (
        df[df["_match_rank"] < 99]
        .sort_values(["_match_rank", "_is_liquid", "next_boom_v2_score"], ascending=[True, False, False])
        .head(limit)
    )

    cols = [
        "h3_id", "locality_label", "corridor", "market_segment", "lat", "lon",
        "obs_price_sqft", "fair_q50_sqft", "proj_2029_sqft",
        "value_gap_pct", "ooh_rerating_3y_pct", "flood_risk_flag", "investment_tier",
    ]
    avail = [c for c in cols if c in matched.columns]
    return {
        "query": q,
        "count": int(len(matched)),
        "results": _clean_json(matched[avail].to_dict(orient="records")),
    }


@app.get("/api/v1/compare")
def compare_hexes(
    h3_ids: str = Query(..., description="Comma-separated list of 2 to 5 H3 hex IDs to compare side-by-side"),
) -> dict:
    """Side-by-side comparison of 2-5 micro-markets including Fair Value, 2029 projection, SHAP drivers, catalysts, and risk."""
    live = store.require_live()
    ids = list(dict.fromkeys(x.strip() for x in h3_ids.split(",") if x.strip()))
    if len(ids) < 2 or len(ids) > 5:
        raise HTTPException(status_code=400, detail="Provide between 2 and 5 unique comma-separated h3_ids.")

    indexed = live.set_index("h3_id")
    missing = [h for h in ids if h not in indexed.index]
    if missing:
        raise HTTPException(status_code=404, detail=f"H3 hex ID(s) not found: {missing}")

    items = []
    for h in ids:
        summary = _clean_json(indexed.loc[h].to_dict())
        exp = _clean_json(store.get_hex_explainability(h))
        spillovers = []
        if store.attn_df is not None:
            nb = store.attn_df[store.attn_df["h3_id"] == h].sort_values("neighbor_rank")
            spillovers = _clean_json(nb.to_dict(orient="records"))
        items.append({
            "h3_id": h,
            "summary": summary,
            "explainability": exp,
            "gatv2_spatial_spillovers": spillovers,
        })

    sub = indexed.loc[ids]

    def _best_id(col: str, highest: bool = True) -> str | None:
        if col not in sub.columns or sub[col].dropna().empty:
            return None
        return str(sub[col].idxmax() if highest else sub[col].idxmin())

    winners = {
        "lowest_ask_sqft": _best_id("obs_price_sqft", highest=False),
        "highest_value_gap_pct": _best_id("value_gap_pct", highest=True),
        "highest_rerating_3y_pct": _best_id("ooh_rerating_3y_pct", highest=True),
        "highest_implied_upside_3y_pct": _best_id("total_implied_upside_3y_pct", highest=True),
        "lowest_flood_risk": _best_id("flood_risk_index", highest=False),
        "fastest_road_commute": _best_id("road_avg_hub_min", highest=False),
    }

    return {
        "count": len(items),
        "h3_ids": ids,
        "winner_by_metric": winners,
        "hexes": items,
    }