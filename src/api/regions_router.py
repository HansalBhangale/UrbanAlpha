"""Multi-region FastAPI router and shared region/hub/stamp-duty helpers for UrbanAlpha."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, HTTPException
import pandas as pd

from src.config.regions import (
    DEFAULT_REGION_ID,
    REPO_ROOT,
    BuyerType,
    HubConfig,
    StampDutyResult,
    get_region,
    get_stamp_duty_rates,
    load_regions,
    resolve_region_for_corridor,
)

DEFAULT_LIVE_PARQUET = REPO_ROOT / "artifacts" / "predictions" / "urban_alpha_live_2026q3.parquet"


def _finite_float(val: Any, ndigits: int = 2) -> float | None:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def normalize_region_param(region: str | None) -> str | None:
    """Validate optional ?region= query parameter.

    Returns:
      - None when omitted or 'all' (caller returns all active regions)
      - Valid normalized region_id (e.g. 'mmr', 'pmr')
    Raises:
      - HTTPException(400) when an unknown region ID is passed.
    """
    if region is None:
        return None
    cleaned = region.strip().lower()
    if cleaned in ("", "all"):
        return None
    regions = load_regions()
    if cleaned not in regions:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown region '{region}'. Valid options: ['all', {', '.join(sorted(regions.keys()))}]",
        )
    return cleaned


def filter_df_by_region(df: pd.DataFrame, region: str | None) -> pd.DataFrame:
    """Filter any DataFrame containing region_id (or corridor) by the validated ?region= query param."""
    rid = normalize_region_param(region)
    if rid is None or df.empty:
        return df

    if "region_id" in df.columns:
        mask = df["region_id"].astype(str).str.lower() == rid
        return df.loc[mask]

    if "corridor" in df.columns:
        inferred = df["corridor"].map(lambda c: resolve_region_for_corridor(c, fallback=DEFAULT_REGION_ID))
        return df.loc[inferred == rid]

    # Legacy table without region_id or corridor belongs to DEFAULT_REGION_ID (mmr)
    return df if rid == DEFAULT_REGION_ID else df.iloc[0:0]


def resolve_work_hub(region_id: str | None, work_hub: str) -> HubConfig:
    """Resolve and validate a Matchmaker work_hub against the selected region's configured hubs."""
    rid = normalize_region_param(region_id) or DEFAULT_REGION_ID
    reg = get_region(rid)
    hub = reg.hub_by_id(work_hub)
    if hub is None:
        valid_ids = [h.id for h in reg.hubs]
        raise HTTPException(
            status_code=400,
            detail=f"Unknown work_hub '{work_hub}' for region '{rid}'. Valid hubs: {valid_ids}",
        )
    return hub


def compute_hex_stamp_duty(
    row: pd.Series | dict[str, Any],
    buyer_type: BuyerType = "male",
) -> StampDutyResult:
    """Resolve exact FY 2026-27 Maharashtra stamp duty rules for a hex row."""
    corridor = row.get("corridor")
    raw_rid = row.get("region_id")
    if raw_rid is not None and not pd.isna(raw_rid) and str(raw_rid).strip():
        region_id = str(raw_rid).strip().lower()
    else:
        region_id = resolve_region_for_corridor(str(corridor) if corridor is not None else None)
    return get_stamp_duty_rates(region_id=region_id, corridor=str(corridor) if corridor else None, buyer_type=buyer_type)


def _default_live_loader() -> pd.DataFrame | None:
    if DEFAULT_LIVE_PARQUET.exists():
        return pd.read_parquet(DEFAULT_LIVE_PARQUET)
    return None


def build_regions_payload(live_df: pd.DataFrame | None) -> dict[str, Any]:
    """Assemble the GET /api/v1/regions response from configs/regions.yaml + live artifact stats."""
    regions = load_regions()
    items: list[dict[str, Any]] = []

    if live_df is not None and not live_df.empty:
        work_df = live_df.copy()
        if "region_id" not in work_df.columns:
            if "corridor" in work_df.columns:
                work_df["region_id"] = work_df["corridor"].map(
                    lambda c: resolve_region_for_corridor(c, fallback=DEFAULT_REGION_ID)
                )
            else:
                work_df["region_id"] = DEFAULT_REGION_ID
        work_df["region_id"] = work_df["region_id"].astype(str).str.lower()
    else:
        work_df = pd.DataFrame(columns=["region_id"])

    for rid, reg in regions.items():
        entry = reg.to_public_dict()
        sub = work_df.loc[work_df["region_id"] == rid] if not work_df.empty else work_df

        hex_count = int(len(sub))
        obs_count = (
            int(sub["obs_price_sqft"].notna().sum())
            if ("obs_price_sqft" in sub.columns and hex_count > 0)
            else 0
        )
        med_fair = (
            _finite_float(sub["fair_q50_sqft"].median(), 1)
            if ("fair_q50_sqft" in sub.columns and hex_count > 0)
            else None
        )
        med_rerating = (
            _finite_float(sub["rerating_3y_pct"].median(), 2)
            if ("rerating_3y_pct" in sub.columns and hex_count > 0)
            else None
        )

        entry["stats"] = {
            "hex_count": hex_count,
            "observed_count": obs_count,
            "median_fair_sqft": med_fair,
            "median_rerating_3y_pct": med_rerating,
        }
        items.append(entry)

    active_ids = [r["region_id"] for r in items if r["status"] == "active"]
    return {
        "default_region": DEFAULT_REGION_ID,
        "active_regions": active_ids,
        "total_configured": len(items),
        "regions": items,
    }


def create_regions_router(
    get_live_df: Callable[[], pd.DataFrame | None] | None = None,
) -> APIRouter:
    """Create a FastAPI APIRouter exposing GET /api/v1/regions."""
    router = APIRouter(tags=["regions"])
    loader = get_live_df or _default_live_loader

    @router.get("/api/v1/regions")
    def list_regions() -> dict[str, Any]:
        """Return active Maharashtra regions with map camera presets, hubs, corridors, stamp-duty rules, and live hex stats."""
        return build_regions_payload(loader())

    return router