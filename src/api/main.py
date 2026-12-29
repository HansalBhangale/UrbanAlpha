import math
from pathlib import Path
from typing import Any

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

app = FastAPI(
    title="UrbanAlpha MMR Real Estate Intelligence API",
    description=(
        "Zero-price physical Fair-Value AVM (ST-GATv2 + CatBoost + Hex-Grouped CQR), "
        "Mitigated Out-of-Hex Trees 2026-2029 Next-Boom Engine, and Double Machine Learning "
        "Causal Infrastructure & Risk Uplift for the Mumbai Metropolitan Region."
    ),
    version="2.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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

    def load(self) -> None:
        if LIVE_PATH.exists():
            self.live_df = pd.read_parquet(LIVE_PATH)
        if ATTN_PATH.exists():
            self.attn_df = pd.read_parquet(ATTN_PATH)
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


store = ArtifactStore()


@app.on_event("startup")
def on_startup() -> None:
    store.load()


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
    exclude_high_flood: bool = Query(True, description="Exclude HIGH_FLOOD hexes by default for core screening"),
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

    top = df.sort_values("next_boom_v2_score", ascending=False).head(limit)
    cols = [
        "h3_id", "corridor", "locality_label", "market_segment", "lat", "lon",
        "obs_price_sqft", "fair_q10_sqft", "fair_q50_sqft", "fair_q90_sqft",
        "proj_2029_sqft", "value_gap_pct", "ooh_rerating_3y_pct", "total_implied_upside_3y_pct",
        "sched_commute_gain_min", "pred_phys_boom_pctile", "pred_new_rera_3y",
        "flood_risk_index", "flood_risk_flag", "extension_rate",
        "next_boom_v2_score", "investment_tier",
    ]
    avail = [c for c in cols if c in top.columns]
    return {
        "as_of_quarter": "2026Q3",
        "forecast_horizon": "2029Q3 (36M)",
        "segment": segment.upper(),
        "exclude_high_flood": exclude_high_flood,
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
    }

@app.get("/api/v1/screener/boom")
def boom_screener(
    segment: str = Query("LIQUID", description="LIQUID, FRONTIER, or ALL"),
    corridor: str | None = Query(None),
    rank_by: str = Query("investable_alpha", description="investable_alpha (price-aware upside) or structural_boom (price-blind re-rating)"),
    exclude_high_flood: bool = Query(True, description="Exclude HIGH_FLOOD hexes by default"),
    exclude_overpriced: bool = Query(True, description="Exclude hexes with negative net 3Y upside (proj_2029 < obs_price)"),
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
        df["investable_alpha_score"] = (df["total_implied_upside_3y_pct"].clip(-40.0, 80.0) * flood_pen * liq_pen).round(2)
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