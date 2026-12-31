import hmac
import json
import math
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from fastapi import FastAPI, Header, HTTPException, Path as ApiPath, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.api.regions_router import (
    compute_hex_stamp_duty,
    create_regions_router,
    filter_df_by_region,
    resolve_work_hub,
)
from src.api.discovery_router import create_discovery_router

ROOT = Path(__file__).resolve().parents[2]
LIVE_PATH = ROOT / "artifacts" / "predictions" / "urban_alpha_live_2026q3.parquet"
ATTN_PATH = ROOT / "artifacts" / "predictions" / "gatv2_attention_2026q3.parquet"
EXPLAIN_PATH = ROOT / "artifacts" / "predictions" / "urban_alpha_explainability_2026q3.json"

_MH_PANEL = ROOT / "data" / "processed" / "maharashtra_panel.parquet"
_MH_HEXES = ROOT / "data" / "processed" / "maharashtra_hexes.parquet"
_MH_INFRA = ROOT / "data" / "processed" / "maharashtra_infra_events.parquet"

PANEL_PATH = _MH_PANEL if _MH_PANEL.exists() else (ROOT / "data" / "processed" / "mmr_panel.parquet")
HEXES_PATH = _MH_HEXES if _MH_HEXES.exists() else (ROOT / "data" / "processed" / "mmr_hexes.parquet")
INFRA_PATH = _MH_INFRA if _MH_INFRA.exists() else (ROOT / "data" / "processed" / "infra_events.parquet")
ROAD_PATH = ROOT / "data" / "processed" / "hex_road_commute.parquet"

BENCH_P2_PATH = ROOT / "artifacts" / "benchmarks" / "phase2_avm_tabular.csv"
BENCH_P4_PATH = ROOT / "artifacts" / "benchmarks" / "phase4_gatv2_comparison.csv"
CAUSAL_PATH = ROOT / "artifacts" / "benchmarks" / "phase5_causal_uplift.csv"
CATE_PATH = ROOT / "artifacts" / "benchmarks" / "phase5_causal_cate_by_corridor.csv"
BOOM_S1_PATH = ROOT / "artifacts" / "benchmarks" / "boom_stage1_oos.csv"
BOOM_V2_PATH = ROOT / "artifacts" / "benchmarks" / "boom_v2_backtest.csv"
RELEASE_PATH = ROOT / "artifacts" / "active_release.json"
DRIFT_LOG_PATH = ROOT / "artifacts" / "monitoring" / "drift_log.csv"

HUB_ROAD_COL = {
    "bkc": "road_tt_bkc_min",
    "lower_parel": "road_tt_lower_parel_min",
    "thane_wagle": "road_tt_thane_wagle_min",
    "airoli": "road_tt_airoli_min",
    "belapur": "road_tt_belapur_min",
    "nmia": "road_tt_nmia_min",
}

AFFORDABLE_CARPET_SQFT_MAX = 645.83  # 60 sq.m metro carpet-area cap
AFFORDABLE_PRICE_MAX_INR = 4_500_000.0  # ₹45 lakh pre-tax cap


class DealCalculatorRequest(BaseModel):
    carpet_area_sqft: float = Field(750.0, ge=200.0, le=10000.0, description="Flat carpet area in sq.ft.")
    quoted_price_sqft: float | None = Field(
        None, ge=1500.0, le=150000.0, description="Seller quoted ₹/sqft (defaults to hex observed or fair price)"
    )
    buyer_type: Literal["male", "female_sole", "joint_mf", "joint_ff"] = Field(
        "male", description="Buyer registration category (drives stamp duty rate and female rebate)"
    )
    property_status: Literal["ready", "under_construction"] = Field(
        "ready", description="'ready' (no GST) or 'under_construction' (1% affordable / 5% GST)"
    )
    down_payment_pct: float = Field(
        20.0, ge=10.0, le=100.0, description="Down payment as a percentage of agreement value"
    )
    loan_interest_rate_pct: float = Field(8.75, ge=5.0, le=16.0, description="Annual floating loan rate (%)")
    loan_tenure_years: int = Field(20, ge=1, le=30, description="Loan tenure in years")
    delay_projects: list[str] = Field(
        default_factory=list,
        description="Optional 2026-2029 project_ids to delay past 2029 (empty = all upcoming infra delayed)",
    )


class RecommendRequest(BaseModel):
    region: str | None = Field(
        None, description="Optional Maharashtra region_id (mmr, pmr, nagpur, nashik, sambhajinagar)"
    )
    max_budget_lakhs: float = Field(..., ge=15.0, le=2000.0, description="Max budget in ₹ Lakhs")
    include_closing_costs_in_budget: bool = Field(
        False, description="If true, reserves regional stamp duty/registration inside max_budget_lakhs"
    )
    min_carpet_sqft: float = Field(650.0, ge=250.0, le=5000.0, description="Minimum acceptable carpet area in sq.ft.")
    work_hub: str = Field("any", description="Region hub ID (e.g., bkc, hinjewadi, mihan_sez) or 'any'")
    max_commute_min: float = Field(55.0, ge=10.0, le=150.0, description="Maximum commute time in minutes to work_hub")
    corridors: list[str] | None = Field(None, description="Optional corridor whitelist")
    include_frontier: bool = Field(False, description="Include FRONTIER (unpriced) hexes in the candidate pool")
    exclude_high_flood: bool = Field(True, description="Exclude HIGH_FLOOD hexes from matches")
    max_rera_delay_pct: float = Field(
        45.0, ge=0.0, le=100.0, description="Maximum acceptable MahaRERA project extension rate (%)"
    )
    priority: Literal["balanced", "growth", "value", "livability", "low_risk"] = Field(
        "balanced", description="Ranking priority: balanced, growth, value, livability, or low_risk"
    )
    limit: int = Field(5, ge=1, le=20, description="Maximum number of recommendations to return")


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if pd.isna(obj):
        return None
    return obj


def _q_int(q_str: Any) -> int | None:
    if q_str is None or pd.isna(q_str):
        return None
    s = str(q_str).strip()
    if len(s) < 6 or "Q" not in s:
        return None
    return int(s[:4]) * 4 + (int(s[-1]) - 1)


def _solve_annual_irr(monthly_cashflows: list[float]) -> float | None:
    """Solve annualized IRR (%) from monthly cashflows via bisection; returns None if undefined."""
    cf = np.asarray(monthly_cashflows, dtype=np.float64)
    if cf.size < 2 or not (np.any(cf < 0) and np.any(cf > 0)):
        return None

    t = np.arange(cf.size, dtype=np.float64)

    def npv(r_m: float) -> float:
        return float(np.sum(cf / ((1.0 + r_m) ** t)))

    lo, hi = -0.30, 0.30
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return None

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f_mid = npv(mid)
        if abs(f_mid) < 1e-6:
            lo = hi = mid
            break
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid

    r_m = 0.5 * (lo + hi)
    annual = ((1.0 + r_m) ** 12 - 1.0) * 100.0
    return round(float(annual), 2) if np.isfinite(annual) else None


def _compute_emi_and_balance(
    principal: float, annual_rate_pct: float, tenure_years: int, after_months: int = 36
) -> tuple[float, float]:
    if principal <= 0.0:
        return 0.0, 0.0
    r = (annual_rate_pct / 100.0) / 12.0
    n = tenure_years * 12
    k = min(after_months, n)
    if r <= 0.0:
        emi = principal / n
        rem = principal * (1.0 - k / n)
        return emi, max(0.0, rem)
    pow_n = (1.0 + r) ** n
    pow_k = (1.0 + r) ** k
    emi = principal * r * pow_n / (pow_n - 1.0)
    rem = principal * (pow_n - pow_k) / (pow_n - 1.0)
    return float(emi), max(0.0, float(rem))


class ArtifactStore:
    def __init__(self) -> None:
        self.live_df: pd.DataFrame | None = None
        self.attn_df: pd.DataFrame | None = None
        self.explain_bundle: dict[str, Any] | None = None
        self.panel_df: pd.DataFrame | None = None
        self.hex_gdf: gpd.GeoDataFrame | None = None
        self.infra_df: pd.DataFrame | None = None
        self.road_df: pd.DataFrame | None = None
        self.last_reloaded_utc: str = datetime.now(timezone.utc).isoformat()

    def load(self) -> None:
        if LIVE_PATH.exists():
            self.live_df = pd.read_parquet(LIVE_PATH)
        if ATTN_PATH.exists():
            self.attn_df = pd.read_parquet(ATTN_PATH)
        if EXPLAIN_PATH.exists():
            self.explain_bundle = json.loads(EXPLAIN_PATH.read_text(encoding="utf-8"))
        if PANEL_PATH.exists():
            keep_cols = [
                "h3_id", "region_id", "quarter", "price_per_sqft", "rent_per_sqft",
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
        if ROAD_PATH.exists():
            self.road_df = pd.read_parquet(ROAD_PATH)
        self.last_reloaded_utc = datetime.now(timezone.utc).isoformat()

    def require_live(self) -> pd.DataFrame:
        if self.live_df is None:
            self.load()
        if self.live_df is None:
            raise HTTPException(
                status_code=503,
                detail="Live serving artifact missing. Run `uv run python src/models/train_maharashtra_live.py --promote` first.",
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
    title="UrbanAlpha Maharashtra Real Estate Intelligence API",
    description=(
        "Multi-region Maharashtra (MMR, PMR, Nagpur, Nashik, Chhatrapati Sambhajinagar) "
        "Zero-price physical Fair-Value AVM (ST-GATv2 + CatBoost + Hex-Grouped CQR), "
        "Mitigated Out-of-Hex Trees 2026-2029 Next-Boom Engine, Grouped TreeSHAP & LOPO Explainability, "
        "Maharashtra Deal/IRR Calculator, Buyer Matchmaker, and Double Machine Learning Causal Attribution."
    ),
    version="2.3.0",
    openapi_tags=[
        {"name": "platform", "description": "Region registry, infrastructure layers, map GeoJSON, search, and benchmarks."},
        {"name": "screener", "description": "Ranked micro-market screening, corridor summaries, and hex filtering."},
        {"name": "dossier", "description": "Single-hex fair value, explainability, stress-test, and deal calculator."},
        {"name": "matchmaker", "description": "Constraint-based micro-market recommendations."},
        {"name": "compare", "description": "Side-by-side comparison of 2-5 hexes."},
        {"name": "discovery", "description": "Statewide price-blind emergence clusters and validation."},
        {"name": "regions", "description": "Maharashtra region registry."},
        {"name": "ops", "description": "Health, monitoring, release, and reload operations."},
    ],
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_live_df_for_regions() -> pd.DataFrame | None:
    if store.live_df is None:
        store.load()
    return store.live_df


app.include_router(create_regions_router(_get_live_df_for_regions))
app.include_router(create_discovery_router())


@app.get("/health", tags=["ops"])
def health() -> dict:
    """Liveness and readiness probe with API version and loaded artifact flags."""
    return {
        "status": "ok",
        "version": app.version,
        "artifacts": {
            "live_e3_and_boom": LIVE_PATH.exists(),
            "gatv2_attention": ATTN_PATH.exists(),
            "explainability": EXPLAIN_PATH.exists(),
            "master_panel": PANEL_PATH.exists(),
            "infra_milestones": INFRA_PATH.exists(),
            "phase4_benchmarks": BENCH_P4_PATH.exists(),
            "phase5_causal": CAUSAL_PATH.exists(),
            "boom_v2_backtest": BOOM_V2_PATH.exists(),
        },
        "hex_count": int(len(store.live_df)) if store.live_df is not None else 0,
    }


@app.get("/api/v1/benchmarks", tags=["platform"])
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


@app.get("/api/v1/infrastructure", tags=["platform"])
def get_infrastructure(
    region: str | None = Query(None, description="Optional Maharashtra region_id filter"),
) -> dict:
    """Return Maharashtra transit & road mega-project milestones with coordinates and timelines."""
    if store.infra_df is None:
        store.load()
    if store.infra_df is None:
        raise HTTPException(status_code=503, detail="Infrastructure milestones not loaded.")

    idf = filter_df_by_region(store.infra_df, region)
    cols = [
        "project_id", "project_name", "mode", "station_order", "station_name",
        "lat", "lon", "h3_id", "announced_q", "construction_start_q",
        "planned_open_q", "actual_open_q", "hub_time_reduction_pct", "region_id",
    ]
    avail = [c for c in cols if c in idf.columns]
    return {
        "project_count": int(idf["project_id"].nunique()) if len(idf) else 0,
        "milestone_count": int(len(idf)),
        "milestones": _clean_json(idf[avail].to_dict(orient="records")),
    }


@app.get("/api/v1/infrastructure/geojson", tags=["platform"])
def get_infrastructure_geojson(
    status: str | None = Query(None, description="OPEN, CATALYST_2026_2029, or PIPELINE_POST_2029"),
    mode: str | None = Query(None, description="metro, expressway, sea_link, airport, etc."),
    region: str | None = Query(None, description="Optional Maharashtra region_id filter"),
) -> dict:
    """GeoJSON FeatureCollection of Maharashtra project LineStrings + station Points color-ready by status."""
    if store.infra_df is None:
        store.load()
    if store.infra_df is None:
        raise HTTPException(status_code=503, detail="Infrastructure milestones not loaded.")

    idf = filter_df_by_region(store.infra_df, region)
    t_now = _q_int("2026Q3")
    t_horizon = _q_int("2029Q4")
    features: list[dict] = []
    matched_projects: set[str] = set()

    for pid, grp in idf.groupby("project_id"):
        g = grp.sort_values("station_order") if "station_order" in grp.columns else grp
        first = g.iloc[0]
        act_q = first.get("actual_open_q")
        plan_q = first.get("planned_open_q")
        act_i = _q_int(act_q)
        plan_i = _q_int(plan_q)

        if act_i is not None and act_i <= t_now:
            proj_status = "OPEN"
        elif plan_i is not None and plan_i <= t_horizon:
            proj_status = "CATALYST_2026_2029"
        else:
            proj_status = "PIPELINE_POST_2029"

        proj_mode = str(first.get("mode", "metro"))
        if status and proj_status.upper() != status.upper():
            continue
        if mode and proj_mode.lower() != mode.lower():
            continue

        matched_projects.add(str(pid))
        coords = [[float(r.lon), float(r.lat)] for r in g.itertuples(index=False)]
        shared_props = _clean_json({
            "project_id": pid,
            "project_name": first.get("project_name", pid),
            "region_id": first.get("region_id"),
            "mode": proj_mode,
            "status": proj_status,
            "announced_q": first.get("announced_q"),
            "construction_start_q": first.get("construction_start_q"),
            "planned_open_q": plan_q,
            "actual_open_q": act_q,
            "hub_time_reduction_pct": first.get("hub_time_reduction_pct"),
        })

        if len(coords) >= 2:
            features.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {**shared_props, "feature_type": "corridor", "station_count": len(coords)},
            })

        for r in g.itertuples(index=False):
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [float(r.lon), float(r.lat)]},
                "properties": _clean_json({
                    **shared_props,
                    "feature_type": "milestone",
                    "station_order": getattr(r, "station_order", None),
                    "station_name": getattr(r, "station_name", None),
                    "h3_id": getattr(r, "h3_id", None),
                }),
            })

    corridor_count = sum(1 for f in features if f["properties"]["feature_type"] == "corridor")
    milestone_count = sum(1 for f in features if f["properties"]["feature_type"] == "milestone")
    return {
        "type": "FeatureCollection",
        "project_count": len(matched_projects),
        "corridor_count": corridor_count,
        "milestone_count": milestone_count,
        "features": features,
    }


@app.get("/api/v1/corridors/summary", tags=["screener"])
def get_corridors_summary(
    region: str | None = Query(None, description="Optional Maharashtra region_id filter"),
) -> dict:
    """Aggregate live corridor medians, rents, commute gains, flood/RERA risk, and causal CATE uplift."""
    df = filter_df_by_region(store.require_live(), region)
    if df.empty:
        return {"corridors": []}

    agg_kwargs: dict[str, Any] = {
        "n_hexes": ("h3_id", "count"),
        "n_observed": ("obs_price_sqft", lambda s: int(s.notna().sum())),
        "median_obs_sqft": ("obs_price_sqft", "median"),
        "median_fair_sqft": ("fair_q50_sqft", "median"),
        "median_proj_2029_sqft": ("proj_2029_sqft", "median"),
        "median_value_gap_pct": ("value_gap_pct", "median"),
        "median_ooh_rerating_3y_pct": ("ooh_rerating_3y_pct", "median"),
        "median_boom_score": ("next_boom_v2_score", "median"),
        "median_yield_pct": ("gross_rental_yield", lambda s: float(s.median() * 100.0)),
        "avg_road_commute_min": ("road_avg_hub_min", "mean"),
        "avg_sched_commute_gain_min": ("sched_commute_gain_min", "mean"),
        "avg_flood_risk": ("flood_risk_index", "mean"),
        "avg_rera_extension_rate": ("extension_rate", "mean"),
    }
    if "region_id" in df.columns:
        agg_kwargs["region_id"] = ("region_id", "first")

    agg = (
        df.groupby("corridor", as_index=False)
        .agg(**agg_kwargs)
        .sort_values("median_ooh_rerating_3y_pct", ascending=False)
    )
    if CATE_PATH.exists():
        cate = pd.read_csv(CATE_PATH)[["corridor", "pct_uplift_per_10min", "inr_sqft_lift", "p_value"]]
        agg = agg.merge(cate, on="corridor", how="left")
    return {"corridors": _clean_json(agg.round(3).to_dict(orient="records"))}


@app.get("/api/v1/hexes", tags=["screener"])
def list_hexes(
    region: str | None = Query(None, description="Filter by Maharashtra region_id (mmr, pmr, nagpur, nashik, sambhajinagar)"),
    corridor: str | None = Query(None, description="Filter by corridor (e.g., thane, hinjewadi_wakad, wardha_road_mihan)"),
    segment: str | None = Query(None, description="LIQUID or FRONTIER"),
    tier: str | None = Query(None, description="Filter by investment_tier"),
    exclude_high_flood: bool = Query(False, description="Exclude hexes flagged HIGH_FLOOD (>= 0.50)"),
    unpriced_catalyst_only: bool = Query(False, description="Only return hexes flagged as unpriced infrastructure catalysts"),
    max_price_sqft: float | None = Query(None, description="Maximum asking rate in ₹/sqft (observed price, or fair value if unpriced)"),
    max_flood_risk: float | None = Query(None, ge=0.0, le=1.0, description="Maximum flood_risk_index (0-1)"),
    sort_by: str = Query("next_boom_v2_score", description="Sort column"),
    descending: bool = Query(True, description="Sort descending when true, ascending when false"),
    limit: int = Query(50, ge=1, le=600, description="Maximum number of hex rows to return"),
) -> dict:
    """Filter, sort, and page the live hex grid by region, corridor, segment, tier, flood risk, and price."""
    df = filter_df_by_region(store.require_live(), region).copy()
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


@app.get("/api/v1/screener/boom", tags=["screener"])
def boom_screener(
    region: str | None = Query(None, description="Optional Maharashtra region_id filter"),
    segment: str = Query("LIQUID", description="LIQUID, FRONTIER, or ALL"),
    corridor: str | None = Query(None, description="Filter by corridor key (e.g., thane, panvel)"),
    rank_by: str = Query(
        "investable_alpha",
        description="investable_alpha (price-aware upside) or structural_boom (price-blind re-rating)",
    ),
    exclude_high_flood: bool = Query(True, description="Exclude HIGH_FLOOD hexes by default"),
    exclude_overpriced: bool = Query(
        True,
        description="Exclude hexes with negative net 3Y upside (proj_2029 < obs_price)",
    ),
    limit: int = Query(15, ge=1, le=50, description="Maximum number of ranked opportunities to return"),
) -> dict:
    """Ranked 2026Q3 -> 2029Q3 Next-Boom micro-markets powered by mitigated Out-of-Hex Trees + E3 Fair Value."""
    df = filter_df_by_region(store.require_live(), region).copy()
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
        "h3_id", "region_id", "corridor", "locality_label", "market_segment", "lat", "lon",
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


@app.get("/api/v1/screener/top", tags=["screener"])
def top_value_opportunities(
    region: str | None = Query(None, description="Optional Maharashtra region_id filter"),
    limit: int = Query(15, ge=1, le=50, description="Maximum number of value-gap opportunities to return"),
    corridor: str | None = Query(None, description="Filter by corridor key (e.g., thane, panvel)"),
    exclude_high_flood: bool = Query(True, description="Exclude HIGH_FLOOD hexes by default"),
    include_frontier: bool = Query(False, description="Include FRONTIER hexes in addition to LIQUID hexes"),
) -> dict:
    """Ranked current Value-Gap opportunities powered by E3 (ST-GATv2 + CatBoost + CQR)."""
    df = filter_df_by_region(store.require_live(), region).copy()
    if corridor:
        df = df[df["corridor"].str.lower() == corridor.lower()]
    if not include_frontier:
        df = df[df["market_segment"] == "LIQUID"]
    if exclude_high_flood and "flood_risk_flag" in df.columns:
        df = df[df["flood_risk_flag"] != "HIGH_FLOOD"]

    top = df.sort_values("screening_score", ascending=False).head(limit)
    cols = [
        "h3_id", "region_id", "corridor", "locality_label", "lat", "lon",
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


@app.get("/api/v1/hexes/geojson", tags=["platform"])
def get_hexes_geojson(
    corridor: str | None = Query(None, description="Filter by corridor key (e.g., thane, panvel)"),
    region: str | None = Query(None, description="Optional Maharashtra region_id filter"),
) -> dict:
    """Return GeoJSON FeatureCollection of Maharashtra H3 hexes for deck.gl / MapLibre."""
    live = filter_df_by_region(store.require_live(), region)
    if store.hex_gdf is None:
        raise HTTPException(status_code=503, detail="Hex geometry file not loaded.")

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


@app.get("/api/v1/hex/{h3_id}", tags=["dossier"])
def get_hex_detail(h3_id: str = ApiPath(..., description="H3 hex ID present in the live hex grid")) -> dict:
    """Full micro-market dossier: E3 Fair Value + CQR, 2029 forecast, SHAP explainability, GATv2 spillovers, 32Q history."""
    live = store.require_live()
    row_df = live[live["h3_id"] == h3_id]
    if row_df.empty:
        raise HTTPException(status_code=404, detail=f"H3 hex '{h3_id}' not found in Maharashtra grid.")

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
        "explainability": _clean_json(store.get_hex_explainability(h3_id)),
        "gatv2_spatial_spillovers": spillovers,
        "quarterly_history": history,
    }


@app.get("/api/v1/hex/{h3_id}/stress-test", tags=["dossier"])
def stress_test_hex_delays(
    h3_id: str = ApiPath(..., description="H3 hex ID present in the live hex grid"),
    delay_projects: str | None = Query(
        None,
        description="Comma-separated project_ids to delay past 2029 (e.g., METRO_L5_P1,PMR_RING_ROAD_WEST)",
    ),
) -> dict:
    """Instant 'What if Project X is delayed past 2029?' counterfactual stress-test for a single hex."""
    live = store.require_live()
    row_df = live[live["h3_id"] == h3_id]
    if row_df.empty:
        raise HTTPException(status_code=404, detail=f"H3 hex '{h3_id}' not found in Maharashtra grid.")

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
        "region_id": row.get("region_id"),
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


@app.post("/api/v1/hex/{h3_id}/deal-calculator", tags=["dossier"])
def deal_calculator(
    h3_id: str = ApiPath(..., description="H3 hex ID present in the live hex grid"),
    req: DealCalculatorRequest = ...,
) -> dict:
    """Compute FY 2026-27 Maharashtra statutory closing costs, EMI vs rent, fair-value verdict, and 3Y IRR."""
    live = store.require_live()
    row_df = live[live["h3_id"] == h3_id]
    if row_df.empty:
        raise HTTPException(status_code=404, detail=f"H3 hex '{h3_id}' not found in Maharashtra grid.")

    row = row_df.iloc[0]
    fair_q10 = float(row["fair_q10_sqft"])
    fair_q50 = float(row["fair_q50_sqft"])
    fair_q90 = float(row["fair_q90_sqft"])
    obs_sqft = float(row["obs_price_sqft"]) if pd.notna(row["obs_price_sqft"]) else None
    quoted_sqft = float(req.quoted_price_sqft) if req.quoted_price_sqft is not None else (obs_sqft or fair_q50)

    agreement_val = quoted_sqft * req.carpet_area_sqft

    # Dynamic FY 2026-27 Maharashtra jurisdiction stamp duty (MMR / PMR / Nagpur / Nashik / Sambhajinagar)
    sd = compute_hex_stamp_duty(row, req.buyer_type)
    stamp_duty_pct = float(sd.stamp_duty_pct)
    stamp_duty_inr = agreement_val * (stamp_duty_pct / 100.0)
    reg_pct = float(getattr(sd, "registration_pct", 1.0))
    reg_cap = float(getattr(sd, "registration_cap_inr", 30_000.0))
    registration_inr = min(agreement_val * (reg_pct / 100.0), reg_cap)

    if req.property_status == "ready":
        gst_pct = 0.0
    elif req.carpet_area_sqft <= AFFORDABLE_CARPET_SQFT_MAX and agreement_val <= AFFORDABLE_PRICE_MAX_INR:
        gst_pct = 1.0
    else:
        gst_pct = 5.0
    gst_inr = agreement_val * (gst_pct / 100.0)

    closing_costs_inr = stamp_duty_inr + registration_inr + gst_inr
    all_in_cost_inr = agreement_val + closing_costs_inr

    down_payment_inr = agreement_val * (req.down_payment_pct / 100.0)
    loan_principal_inr = max(0.0, agreement_val - down_payment_inr)
    upfront_cash_inr = down_payment_inr + closing_costs_inr

    monthly_emi, rem_loan_36 = _compute_emi_and_balance(
        loan_principal_inr, req.loan_interest_rate_pct, req.loan_tenure_years, after_months=36
    )

    rent_sqft = float(row["rent_per_sqft"]) if pd.notna(row.get("rent_per_sqft")) else (fair_q50 * 0.0024)
    gross_monthly_rent = rent_sqft * req.carpet_area_sqft
    net_monthly_rent = gross_monthly_rent * 0.85  # 15% maintenance & vacancy haircut
    gross_yield_pct = (gross_monthly_rent * 12.0 / agreement_val) * 100.0

    fair_val_inr = fair_q50 * req.carpet_area_sqft
    vs_fair_inr = agreement_val - fair_val_inr
    vs_fair_pct = (quoted_sqft / fair_q50 - 1.0) * 100.0
    if quoted_sqft <= fair_q50 * 0.95:
        verdict = "STRONG_DEAL"
    elif quoted_sqft <= fair_q50 * 1.05:
        verdict = "FAIR_PRICE"
    elif quoted_sqft <= fair_q90:
        verdict = "RICH_NEGOTIATE"
    else:
        verdict = "OVERPRICED_ABOVE_CQR90"

    rerate_base = float(row.get("ooh_rerating_3y_pct", 0.0) or 0.0)
    exp = store.get_hex_explainability(h3_id) or {}
    cat_info = exp.get("catalyst_attribution", {})
    phys_only_rerate = float(cat_info.get("physical_only_rerating_3y_pct", rerate_base))

    if req.delay_projects:
        cat_map = {c["project_id"]: c for c in cat_info.get("catalysts", [])}
        valid_pids = {
            p["project_id"] for p in (store.explain_bundle or {}).get("opening_projects_2026_2029", [])
        }
        req_pids = [p.strip().upper() for p in req.delay_projects if p.strip()]
        bad = [p for p in req_pids if valid_pids and p not in valid_pids]
        if bad:
            raise HTTPException(status_code=400, detail=f"Invalid delay_projects: {bad}")
        drop = sum(float(cat_map[p]["rerating_contrib_pct"]) for p in req_pids if p in cat_map)
        lo_b, hi_b = min(rerate_base, phys_only_rerate), max(rerate_base, phys_only_rerate)
        delayed_rerate = float(np.clip(rerate_base - drop, lo_b, hi_b))
        delay_label = f"Delayed: {', '.join(req_pids)}"
    else:
        delayed_rerate = phys_only_rerate
        delay_label = "All 2026-2029 Infra Delayed (Organic Build-Out Only)"

    def eval_scenario(name: str, exit_sqft: float, desc: str) -> dict:
        exit_val = exit_sqft * req.carpet_area_sqft
        unlev_cf = [-all_in_cost_inr] + [net_monthly_rent] * 35 + [net_monthly_rent + exit_val]
        lev_cf = (
            [-upfront_cash_inr]
            + [net_monthly_rent - monthly_emi] * 35
            + [net_monthly_rent - monthly_emi + (exit_val - rem_loan_36)]
        )
        net_equity_exit = exit_val - rem_loan_36
        total_lev_profit = sum(lev_cf)
        return {
            "scenario": name,
            "description": desc,
            "exit_2029_sqft": round(exit_sqft, 0),
            "exit_property_value_inr": round(exit_val, 0),
            "remaining_loan_month36_inr": round(rem_loan_36, 0),
            "net_equity_at_exit_inr": round(net_equity_exit, 0),
            "total_net_profit_levered_inr": round(total_lev_profit, 0),
            "unlevered_irr_3y_pct": _solve_annual_irr(unlev_cf),
            "levered_irr_3y_pct": _solve_annual_irr(lev_cf),
        }

    scenarios = [
        eval_scenario("base_2029", fair_q50 * (1.0 + rerate_base / 100.0), f"E3 Fair Value + {rerate_base:+.1f}% OOH 3Y Re-Rating"),
        eval_scenario("infra_delayed", fair_q50 * (1.0 + delayed_rerate / 100.0), f"{delay_label} ({delayed_rerate:+.1f}%)"),
        eval_scenario("downside_cqr10", fair_q10 * (1.0 + min(delayed_rerate, rerate_base) / 100.0), "CQR 10th-percentile downside band"),
        eval_scenario("upside_cqr90", fair_q90 * (1.0 + max(rerate_base, 0.0) / 100.0), "CQR 90th-percentile upside band"),
    ]

    rule_label = str(
        getattr(
            sd,
            "rule_label",
            f"FY 2026-27 Maharashtra ({stamp_duty_pct:.1f}% stamp duty; Reg {reg_pct:.0f}% capped at ₹{int(reg_cap):,})",
        )
    )

    return _clean_json({
        "h3_id": h3_id,
        "region_id": row.get("region_id"),
        "locality_label": row["locality_label"],
        "corridor": row["corridor"],
        "inputs": req.model_dump(),
        "pricing_verdict": {
            "quoted_sqft": round(quoted_sqft, 0),
            "obs_market_sqft": obs_sqft,
            "fair_q10_sqft": round(fair_q10, 0),
            "fair_q50_sqft": round(fair_q50, 0),
            "fair_q90_sqft": round(fair_q90, 0),
            "overpay_or_discount_inr": round(vs_fair_inr, 0),
            "overpay_or_discount_pct": round(vs_fair_pct, 2),
            "verdict": verdict,
            "flood_risk_flag": row.get("flood_risk_flag"),
            "rera_extension_rate_pct": round(float(row.get("extension_rate", 0.0) or 0.0) * 100.0, 1),
        },
        "cost_breakdown_inr": {
            "agreement_value": round(agreement_val, 0),
            "stamp_duty_pct": stamp_duty_pct,
            "stamp_duty": round(stamp_duty_inr, 0),
            "registration_fee": round(registration_inr, 0),
            "gst_pct": gst_pct,
            "gst": round(gst_inr, 0),
            "total_closing_costs": round(closing_costs_inr, 0),
            "all_in_acquisition_cost": round(all_in_cost_inr, 0),
        },
        "financing_and_cashflow": {
            "down_payment_inr": round(down_payment_inr, 0),
            "upfront_cash_needed_inr": round(upfront_cash_inr, 0),
            "loan_principal_inr": round(loan_principal_inr, 0),
            "monthly_emi_inr": round(monthly_emi, 0),
            "est_gross_monthly_rent_inr": round(gross_monthly_rent, 0),
            "est_net_monthly_rent_inr": round(net_monthly_rent, 0),
            "net_monthly_outflow_inr": round(monthly_emi - net_monthly_rent, 0),
            "gross_rental_yield_pct": round(gross_yield_pct, 2),
        },
        "scenarios_3y": scenarios,
        "assumptions": {
            "jurisdiction_tax_rule": rule_label,
            "net_rent_haircut_pct": 15.0,
            "exit_brokerage_pct": 0.0,
        },
    })


@app.post("/api/v1/recommend", tags=["matchmaker"])
def recommend_micro_markets(req: RecommendRequest) -> dict:
    """Rank top matching Maharashtra micro-markets against budget, hub commute, flood, and RERA constraints."""
    df = filter_df_by_region(store.require_live(), req.region).copy()
    if store.road_df is not None:
        hub_cols = [c for c in HUB_ROAD_COL.values() if c in store.road_df.columns and c not in df.columns]
        if hub_cols:
            df = df.merge(store.road_df[["h3_id"] + hub_cols], on="h3_id", how="left")

    budget_inr = req.max_budget_lakhs * 100_000.0
    closing_mult = 1.075
    if not df.empty:
        sample_sd = compute_hex_stamp_duty(df.iloc[0], "male")
        closing_mult = 1.0 + (float(sample_sd.stamp_duty_pct) + 0.5) / 100.0
    eff_agreement_budget = budget_inr / closing_mult if req.include_closing_costs_in_budget else budget_inr
    max_afford_sqft = eff_agreement_budget / req.min_carpet_sqft

    work_hub_clean = (req.work_hub or "any").strip().lower()
    if work_hub_clean != "any":
        hub_cfg = resolve_work_hub(req.region, work_hub_clean)
        hub_label = hub_cfg.name
        commute_col = (
            hub_cfg.commute_col
            if hub_cfg.commute_col in df.columns
            else ("road_min_job_hub_min" if "road_min_job_hub_min" in df.columns else "road_avg_hub_min")
        )
    else:
        hub_label = "nearest job hub"
        commute_col = "road_min_job_hub_min" if "road_min_job_hub_min" in df.columns else "road_avg_hub_min"

    df["calc_ref_sqft"] = df["obs_price_sqft"].fillna(df["fair_q50_sqft"])
    df["calc_hub_commute_min"] = df[commute_col].fillna(df["road_avg_hub_min"])
    df["calc_rera_delay_pct"] = df["extension_rate"].fillna(0.0) * 100.0

    pool = df.copy()
    if not req.include_frontier:
        pool = pool[pool["market_segment"] == "LIQUID"]
    if req.corridors:
        allowed = {c.strip().lower() for c in req.corridors}
        pool = pool[pool["corridor"].str.lower().isin(allowed)]

    after_scope = len(pool)
    m_budget = pool["calc_ref_sqft"] <= max_afford_sqft
    m_commute = pool["calc_hub_commute_min"] <= req.max_commute_min
    m_flood = (pool["flood_risk_flag"] != "HIGH_FLOOD") if req.exclude_high_flood else pd.Series(True, index=pool.index)
    m_rera = pool["calc_rera_delay_pct"] <= req.max_rera_delay_pct

    matched = pool[m_budget & m_commute & m_flood & m_rera].copy()
    relaxed = False
    relax_note = None

    if matched.empty and not pool.empty:
        relaxed = True
        relax_note = "Zero strict matches; showing closest alternatives within +15% budget and +15 min commute."
        m_b2 = pool["calc_ref_sqft"] <= max_afford_sqft * 1.15
        m_c2 = pool["calc_hub_commute_min"] <= req.max_commute_min + 15.0
        matched = pool[m_b2 & m_c2 & m_flood].copy()

    if matched.empty:
        return _clean_json({
            "filters": req.model_dump(),
            "implied_max_price_sqft": round(max_afford_sqft, 0),
            "commute_metric_used": commute_col,
            "pool_checked": after_scope,
            "strict_matches": 0,
            "relaxed_fallback": relaxed,
            "note": "No micro-markets matched even after relaxing budget/commute by 15%. Try increasing budget or commute cap.",
            "recommendations": [],
        })

    weights_map = {
        "balanced":   (0.30, 0.25, 0.20, 0.15, 0.10),
        "growth":     (0.50, 0.15, 0.10, 0.10, 0.15),
        "value":      (0.20, 0.45, 0.15, 0.10, 0.10),
        "livability": (0.15, 0.15, 0.40, 0.15, 0.15),
        "low_risk":   (0.15, 0.15, 0.15, 0.40, 0.15),
    }
    w_growth, w_val, w_liv, w_safe, w_comm = weights_map[req.priority]

    def pct_rank(s: pd.Series, asc: bool = True) -> pd.Series:
        if len(s) <= 1:
            return pd.Series(1.0, index=s.index)
        return s.rank(pct=True, ascending=asc).fillna(0.5)

    s_growth = pct_rank(matched["total_implied_upside_3y_pct"].fillna(matched["ooh_rerating_3y_pct"]))
    s_val = pct_rank(matched["value_gap_pct"].fillna(0.0))
    s_liv = pct_rank(matched["osm_livability_index"].fillna(0.0))
    s_safe = pct_rank(
        matched["flood_risk_index"].fillna(0.25) + 0.5 * matched["liquidity_risk_score"].fillna(0.25),
        asc=False,
    )
    s_comm = pct_rank(matched["calc_hub_commute_min"], asc=False)

    matched["match_score"] = (
        (w_growth * s_growth + w_val * s_val + w_liv * s_liv + w_safe * s_safe + w_comm * s_comm) * 100.0
    ).round(1)
    matched = matched.sort_values("match_score", ascending=False).head(req.limit)

    recs = []
    for r in matched.itertuples(index=False):
        est_ticket_lakhs = round((float(r.calc_ref_sqft) * req.min_carpet_sqft) / 100_000.0, 2)
        reasons = [
            f"Est. ₹{est_ticket_lakhs:.1f}L for {int(req.min_carpet_sqft)} sq.ft. (₹{int(round(r.calc_ref_sqft)):,}/sqft)",
            f"{float(r.calc_hub_commute_min):.1f} min drive to {hub_label}",
            f"{float(r.ooh_rerating_3y_pct):+.1f}% 3Y re-rating | {r.flood_risk_flag} flood | {float(r.calc_rera_delay_pct):.0f}% RERA delay",
        ]
        recs.append({
            "h3_id": r.h3_id,
            "region_id": getattr(r, "region_id", None),
            "locality_label": r.locality_label,
            "corridor": r.corridor,
            "market_segment": r.market_segment,
            "lat": r.lat,
            "lon": r.lon,
            "match_score": r.match_score,
            "est_ticket_lakhs": est_ticket_lakhs,
            "obs_price_sqft": r.obs_price_sqft,
            "fair_q50_sqft": r.fair_q50_sqft,
            "proj_2029_sqft": r.proj_2029_sqft,
            "value_gap_pct": r.value_gap_pct,
            "ooh_rerating_3y_pct": r.ooh_rerating_3y_pct,
            "total_implied_upside_3y_pct": r.total_implied_upside_3y_pct,
            "hub_commute_min": round(float(r.calc_hub_commute_min), 1),
            "flood_risk_index": r.flood_risk_index,
            "flood_risk_flag": r.flood_risk_flag,
            "rera_delay_pct": round(float(r.calc_rera_delay_pct), 1),
            "investment_tier": r.investment_tier,
            "match_reasons": reasons,
        })

    return _clean_json({
        "filters": req.model_dump(),
        "implied_max_price_sqft": round(max_afford_sqft, 0),
        "commute_metric_used": commute_col,
        "pool_checked": after_scope,
        "strict_matches": int((m_budget & m_commute & m_flood & m_rera).sum()),
        "relaxed_fallback": relaxed,
        "note": relax_note,
        "recommendations": recs,
    })


@app.get("/api/v1/search", tags=["platform"])
def search_hexes(
    q: str = Query(..., min_length=2, description="Search by locality name, corridor, or H3 hex ID"),
    region: str | None = Query(None, description="Optional Maharashtra region_id filter"),
    limit: int = Query(10, ge=1, le=25, description="Maximum number of matching hexes to return"),
) -> dict:
    """Instant locality, corridor, and H3 ID search for map fly-to and autocomplete."""
    df = filter_df_by_region(store.require_live(), region).copy()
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
        "h3_id", "region_id", "locality_label", "corridor", "market_segment", "lat", "lon",
        "obs_price_sqft", "fair_q50_sqft", "proj_2029_sqft",
        "value_gap_pct", "ooh_rerating_3y_pct", "flood_risk_flag", "investment_tier",
    ]
    avail = [c for c in cols if c in matched.columns]
    return {
        "query": q,
        "count": int(len(matched)),
        "results": _clean_json(matched[avail].to_dict(orient="records")),
    }


@app.get("/api/v1/compare", tags=["compare"])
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


@app.get("/api/v1/monitoring/status", tags=["ops"])
def get_monitoring_status() -> dict:
    """Return active model release metadata, live artifact freshness, and drift audit log."""
    active_release = None
    if RELEASE_PATH.exists():
        active_release = json.loads(RELEASE_PATH.read_text(encoding="utf-8"))

    drift_history = []
    if DRIFT_LOG_PATH.exists():
        drift_history = pd.read_csv(DRIFT_LOG_PATH).tail(12).to_dict(orient="records")

    live = store.require_live()
    obs = live.dropna(subset=["obs_price_sqft", "fair_q50_sqft"])
    live_mdape = (
        float(np.median(np.abs(obs["fair_q50_sqft"] - obs["obs_price_sqft"]) / obs["obs_price_sqft"]) * 100.0)
        if not obs.empty
        else None
    )
    live_cov80 = (
        float(((obs["obs_price_sqft"] >= obs["fair_q10_sqft"]) & (obs["obs_price_sqft"] <= obs["fair_q90_sqft"])).mean())
        if not obs.empty
        else None
    )

    return _clean_json({
        "service_version": app.version,
        "last_reloaded_utc": store.last_reloaded_utc,
        "active_release": active_release or {"release_id": "local_unversioned", "as_of_quarter": "2026Q3"},
        "live_snapshot_health": {
            "total_hexes": int(len(live)),
            "observed_liquid_hexes": int(len(obs)),
            "live_ooh_mdape_pct": round(live_mdape, 2) if live_mdape is not None else None,
            "live_cqr_cov80": round(live_cov80, 4) if live_cov80 is not None else None,
            "explainability_loaded": store.explain_bundle is not None,
        },
        "drift_log_recent": drift_history,
    })


@app.post("/api/v1/admin/reload", tags=["ops"])
def admin_reload_artifacts(
    x_admin_token: str | None = Header(
        default=None,
        description="Admin token; must match the URBANALPHA_ADMIN_TOKEN environment variable",
    ),
) -> dict:
    """Zero-downtime in-memory artifact reload triggered after gated continuous retraining."""
    expected = os.getenv("URBANALPHA_ADMIN_TOKEN", "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Admin reload disabled: URBANALPHA_ADMIN_TOKEN is not configured.",
        )
    if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Token header.")

    store.load()
    active_id = "local_unversioned"
    if RELEASE_PATH.exists():
        active_id = json.loads(RELEASE_PATH.read_text(encoding="utf-8")).get("release_id", active_id)

    return _clean_json({
        "status": "reloaded",
        "reloaded_at_utc": store.last_reloaded_utc,
        "active_release_id": active_id,
        "hex_count": int(len(store.live_df)) if store.live_df is not None else 0,
        "explainability_loaded": store.explain_bundle is not None,
    })