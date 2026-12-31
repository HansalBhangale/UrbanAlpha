"""FastAPI router for UrbanAlpha Statewide Maharashtra Cluster Discovery (Phase 4).

Serves precomputed Phase 3 artifacts from artifacts/discovery/ with mtime-based caching
and zero ML-library imports at API startup:
  - GET /api/v1/discovery/summary
  - GET /api/v1/discovery/clusters
  - GET /api/v1/discovery/clusters/{cluster_id}
  - GET /api/v1/discovery/geojson
  - GET /api/v1/discovery/districts
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Path as ApiPath, Query
import h3
import pandas as pd

from src.config.regions import REPO_ROOT

DEFAULT_DISCOVERY_ARTIFACTS = REPO_ROOT / "artifacts" / "discovery"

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


def _display_district(raw: Any) -> str:
    clean = str(raw).strip()
    return DISTRICT_DISPLAY_MAP.get(clean, clean)


def _clean_float(val: Any, digits: int = 4) -> float | None:
    if val is None or pd.isna(val):
        return None
    return round(float(val), digits)


def _h3_to_geojson_polygon(h3_id: str) -> dict[str, Any]:
    """Return RFC 7946 closed GeoJSON Polygon for an H3 cell."""
    boundary = h3.cell_to_boundary(h3_id)
    ring = [[round(float(lon), 6), round(float(lat), 6)] for lat, lon in boundary]
    if ring and ring[0] != ring[-1]:
        ring.append(ring[0])
    return {"type": "Polygon", "coordinates": [ring]}


class _DiscoveryStore:
    """Lazy mtime-cached loader for discovery JSON and Parquet artifacts."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self._clusters_path = artifacts_dir / "discovered_clusters_2026_2030.json"
        self._metrics_path = artifacts_dir / "emergence_backtest_metrics.json"
        self._parquet_path = artifacts_dir / "statewide_emergence_2026_2030.parquet"
        self._cache: dict[str, tuple[float, Any]] = {}

    def _load_json(self, key: str, path: Path) -> dict[str, Any]:
        if not path.exists():
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Discovery artifact missing: {path.name}. "
                    "Run `uv run python -m src.discovery.train_emergence` first."
                ),
            )
        mtime = path.stat().st_mtime
        cached = self._cache.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        data = json.loads(path.read_text(encoding="utf-8"))
        self._cache[key] = (mtime, data)
        return data

    def _load_df(self) -> pd.DataFrame:
        if not self._parquet_path.exists():
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Discovery artifact missing: {self._parquet_path.name}. "
                    "Run `uv run python -m src.discovery.train_emergence` first."
                ),
            )
        mtime = self._parquet_path.stat().st_mtime
        cached = self._cache.get("df")
        if cached is not None and cached[0] == mtime:
            return cached[1]
        df = pd.read_parquet(self._parquet_path)
        df["district_display"] = df["district"].map(_display_district)
        self._cache["df"] = (mtime, df)
        return df

    @property
    def clusters_payload(self) -> dict[str, Any]:
        return self._load_json("clusters", self._clusters_path)

    @property
    def metrics_payload(self) -> dict[str, Any]:
        return self._load_json("metrics", self._metrics_path)

    @property
    def hex_df(self) -> pd.DataFrame:
        return self._load_df()


def create_discovery_router(
    artifacts_dir: Path | None = None,
) -> APIRouter:
    store = _DiscoveryStore(artifacts_dir or DEFAULT_DISCOVERY_ARTIFACTS)
    router = APIRouter(prefix="/api/v1/discovery", tags=["discovery"])

    @router.get("/summary")
    def get_discovery_summary() -> dict[str, Any]:
        """Statewide emergence backtest metrics, landmark recovery, and cluster overview."""
        clusters_doc = store.clusters_payload
        metrics_doc = store.metrics_payload
        clusters = clusters_doc.get("clusters", [])

        districts = sorted({str(c["district"]) for c in clusters})
        archetypes = sorted({str(c["archetype"]) for c in clusters})

        return {
            "version": clusters_doc.get("version"),
            "as_of": clusters_doc.get("as_of"),
            "forecast_horizon": clusters_doc.get("forecast_horizon"),
            "clustering_method": clusters_doc.get("clustering_method"),
            "greenfield_built_threshold": clusters_doc.get("greenfield_built_threshold"),
            "counts": {
                "clusters_total": clusters_doc.get("n_clusters_total", len(clusters)),
                "greenfield_total": clusters_doc.get("n_clusters_greenfield", 0),
                "greenfield_net_new": clusters_doc.get("n_clusters_greenfield_net_new", 0),
                "expansion_total": clusters_doc.get("n_clusters_expansion", 0),
                "expansion_net_new": clusters_doc.get("n_clusters_expansion_net_new", 0),
            },
            "filters": {
                "tiers": ["greenfield_frontier", "active_expansion"],
                "archetypes": archetypes,
                "districts": districts,
            },
            "backtest": {
                "window": metrics_doc.get("backtest_window"),
                "validation_scheme": metrics_doc.get("validation_scheme"),
                "ensemble": metrics_doc.get("ensemble"),
                "mean_fold_pr_auc": metrics_doc.get("mean_fold_pr_auc"),
                "mean_fold_roc_auc": metrics_doc.get("mean_fold_roc_auc"),
                "catalyst_monotonicity_check": metrics_doc.get("catalyst_monotonicity_check"),
                "statewide_all": metrics_doc.get("statewide_all"),
                "unmapped_districts_only": metrics_doc.get("unmapped_districts_only"),
                "greenfield_frontier_only": metrics_doc.get("greenfield_frontier_only"),
                "blind_landmark_recovery": metrics_doc.get("blind_landmark_recovery", []),
                "feature_importance": metrics_doc.get("feature_importance", [])[:12],
            },
        }

    @router.get("/clusters")
    def list_discovered_clusters(
        tier: Literal["all", "greenfield_frontier", "active_expansion"] = Query(
            "all", description="Filter by radar tier: all, greenfield_frontier, or active_expansion"
        ),
        net_new_only: bool = Query(False, description="Only return clusters outside the five pre-mapped metros"),
        archetype: str | None = Query(None, description="Case-insensitive substring filter on cluster archetype"),
        district: str | None = Query(None, description="Comma-separated district names (e.g., Thane,Raigad)"),
        min_prob: float = Query(0.0, ge=0.0, le=1.0, description="Minimum mean 2026-2030 takeoff probability (0-1)"),
        min_catalyst_uplift_pp: float = Query(
            0.0, ge=0.0, description="Minimum mean catalyst uplift in percentage points"
        ),
        sort_by: Literal["rank", "prob", "catalyst", "area"] = Query(
            "rank", description="Sort order: rank (tier then tier_rank), prob, catalyst, or area"
        ),
        limit: int = Query(50, ge=1, le=200, description="Maximum number of clusters to return"),
    ) -> dict[str, Any]:
        """Filter and rank auto-discovered 2026-2030 Maharashtra emerging clusters."""
        clusters_doc = store.clusters_payload
        items: list[dict[str, Any]] = list(clusters_doc.get("clusters", []))

        if tier != "all":
            items = [c for c in items if c.get("tier") == tier]
        if net_new_only:
            items = [c for c in items if c.get("is_net_new_cluster")]
        if archetype:
            needle = archetype.strip().lower()
            items = [c for c in items if needle in str(c.get("archetype", "")).lower()]
        if district:
            needles = {
                _display_district(part).lower()
                for part in district.split(",")
                if part.strip()
            }
            items = [
                c
                for c in items
                if str(c.get("district", "")).lower() in needles
                or any(str(d).lower() in needles for d in c.get("districts_spanned", []))
            ]
        if min_prob > 0.0:
            items = [c for c in items if float(c.get("mean_prob_2026_2030", 0.0)) >= min_prob]
        if min_catalyst_uplift_pp > 0.0:
            items = [
                c
                for c in items
                if float(c.get("mean_catalyst_uplift_pp", 0.0)) >= min_catalyst_uplift_pp
            ]

        if sort_by == "prob":
            items.sort(key=lambda c: (-float(c["mean_prob_2026_2030"]), -float(c["max_prob_2026_2030"])))
        elif sort_by == "catalyst":
            items.sort(key=lambda c: (-float(c["mean_catalyst_uplift_pp"]), -float(c["mean_prob_2026_2030"])))
        elif sort_by == "area":
            items.sort(key=lambda c: (-int(c["n_hexes"]), -float(c["mean_prob_2026_2030"])))
        else:
            tier_order = {"greenfield_frontier": 0, "active_expansion": 1}
            items.sort(key=lambda c: (tier_order.get(c["tier"], 9), int(c["tier_rank"])))

        total_matched = len(items)
        return {
            "as_of": clusters_doc.get("as_of"),
            "forecast_horizon": clusters_doc.get("forecast_horizon"),
            "total_matched": total_matched,
            "returned": min(total_matched, limit),
            "clusters": items[:limit],
        }

    @router.get("/clusters/{cluster_id}")
    def get_cluster_detail(
        cluster_id: str = ApiPath(..., description="Discovery cluster ID (e.g., MH-GF-009)")
    ) -> dict[str, Any]:
        """Detailed cluster dossier with per-hex 2021->2026 telemetry and GeoJSON cells."""
        clusters = store.clusters_payload.get("clusters", [])
        target = next(
            (c for c in clusters if str(c["cluster_id"]).upper() == cluster_id.strip().upper()),
            None,
        )
        if target is None:
            raise HTTPException(status_code=404, detail=f"Cluster '{cluster_id}' not found.")

        df = store.hex_df
        cell_ids = [str(cid) for cid in target.get("h3_res6_cells", [])]
        sub = df[df["h3_res6"].astype(str).isin(cell_ids)].sort_values(
            "prob_2026_2030", ascending=False
        )

        cells: list[dict[str, Any]] = []
        features: list[dict[str, Any]] = []
        for row in sub.itertuples(index=False):
            cid = str(row.h3_res6)
            cell_props = {
                "h3_res6": cid,
                "district": str(row.district_display),
                "is_peak": cid == target["peak_h3_res6"],
                "in_known_5_regions": bool(row.in_known_5_regions),
                "lat": _clean_float(row.lat, 5),
                "lon": _clean_float(row.lon, 5),
                "prob_2026_2030": _clean_float(row.prob_2026_2030, 4),
                "prob_2026_2030_base": _clean_float(row.prob_2026_2030_base, 4),
                "catalyst_uplift_pp": _clean_float(row.catalyst_uplift_pp, 2),
                "archetype": str(row.archetype_2026),
                "developable_frac": _clean_float(row.developable_frac, 3),
                "slope_mean": _clean_float(row.slope_mean, 2),
                "dw_built_2021": _clean_float(row.dw_built_2021, 4),
                "dw_built_2026": _clean_float(row.dw_built_2026, 4),
                "dw_built_delta_23_26": _clean_float(row.dw_built_delta_23_26, 4),
                "viirs_2021": _clean_float(row.viirs_2021, 3),
                "viirs_2026": _clean_float(row.viirs_2026, 3),
                "dist_operational_corridor_km": _clean_float(row.dist_operational_corridor_km, 1),
                "nearest_operational_node": str(row.nearest_operational_node),
                "dist_pipeline_catalyst_km": _clean_float(row.dist_pipeline_catalyst_km, 1),
                "nearest_pipeline_node": str(row.nearest_pipeline_node),
                "dist_midc_sez_km": _clean_float(row.dist_midc_sez_km, 1),
                "nearest_midc_node": str(row.nearest_midc_node),
                "dist_urban_core_km": _clean_float(row.dist_urban_core_km, 1),
                "nearest_urban_core": str(row.nearest_urban_core),
            }
            cells.append(cell_props)
            features.append(
                {
                    "type": "Feature",
                    "id": cid,
                    "geometry": _h3_to_geojson_polygon(cid),
                    "properties": cell_props,
                }
            )

        return {
            "cluster": target,
            "cells": cells,
            "geojson": {"type": "FeatureCollection", "features": features},
        }

    @router.get("/geojson")
    def get_discovery_geojson(
        tier: Literal["all", "greenfield_frontier", "active_expansion"] = Query(
            "all", description="Filter by radar tier: all, greenfield_frontier, or active_expansion"
        ),
        clustered_only: bool = Query(True, description="Only return hexes assigned to a discovered cluster"),
        net_new_only: bool = Query(
            False, description="Only return net-new clusters or hexes outside the five pre-mapped metros"
        ),
        district: str | None = Query(None, description="Comma-separated district names (e.g., Thane,Raigad)"),
        min_prob: float = Query(0.0, ge=0.0, le=1.0, description="Minimum 2026-2030 takeoff probability (0-1)"),
        limit: int = Query(400, ge=1, le=2000, description="Maximum number of hex features to return"),
    ) -> dict[str, Any]:
        """GeoJSON FeatureCollection of Res-6 emerging hexagons for the Discovery Radar map."""
        df = store.hex_df
        clusters_by_id = {
            str(c["cluster_id"]): c for c in store.clusters_payload.get("clusters", [])
        }

        sub = df[df["eligible_live_2026"].astype(bool)].copy()
        if tier != "all":
            sub = sub[sub["radar_tier_2026"] == tier]
        if clustered_only:
            sub = sub[sub["discovered_cluster_id"].astype(str) != ""]
        if net_new_only:
            if clustered_only:
                net_new_ids = {
                    cid for cid, c in clusters_by_id.items() if c.get("is_net_new_cluster")
                }
                sub = sub[sub["discovered_cluster_id"].astype(str).isin(net_new_ids)]
            else:
                sub = sub[~sub["in_known_5_regions"].astype(bool)]
        if district:
            needles = {
                _display_district(part).lower()
                for part in district.split(",")
                if part.strip()
            }
            sub = sub[sub["district_display"].str.lower().isin(needles)]
        if min_prob > 0.0:
            sub = sub[sub["prob_2026_2030"] >= min_prob]

        sub = sub.sort_values("prob_2026_2030", ascending=False).head(limit)

        features: list[dict[str, Any]] = []
        for row in sub.itertuples(index=False):
            cid = str(row.h3_res6)
            clu_id = str(row.discovered_cluster_id)
            clu_meta = clusters_by_id.get(clu_id)
            features.append(
                {
                    "type": "Feature",
                    "id": cid,
                    "geometry": _h3_to_geojson_polygon(cid),
                    "properties": {
                        "h3_res6": cid,
                        "district": str(row.district_display),
                        "radar_tier": str(row.radar_tier_2026),
                        "archetype": str(row.archetype_2026),
                        "prob_2026_2030": _clean_float(row.prob_2026_2030, 4),
                        "prob_2026_2030_base": _clean_float(row.prob_2026_2030_base, 4),
                        "catalyst_uplift_pp": _clean_float(row.catalyst_uplift_pp, 2),
                        "dw_built_2026": _clean_float(row.dw_built_2026, 4),
                        "viirs_2026": _clean_float(row.viirs_2026, 3),
                        "developable_frac": _clean_float(row.developable_frac, 3),
                        "in_known_5_regions": bool(row.in_known_5_regions),
                        "cluster_id": clu_id or None,
                        "cluster_name": clu_meta["name"] if clu_meta else None,
                        "is_net_new_cluster": (
                            bool(clu_meta["is_net_new_cluster"])
                            if clu_meta
                            else (not bool(row.in_known_5_regions))
                        ),
                    },
                }
            )

        return {
            "type": "FeatureCollection",
            "metadata": {
                "returned_hexes": len(features),
                "tier": tier,
                "clustered_only": clustered_only,
                "net_new_only": net_new_only,
            },
            "features": features,
        }

    @router.get("/districts")
    def get_district_leaderboard() -> dict[str, Any]:
        """36-district statewide rollup of emergence probability and discovered clusters."""
        df = store.hex_df
        clusters = store.clusters_payload.get("clusters", [])
        eligible = df[df["eligible_live_2026"].astype(bool)]

        clu_by_dist: dict[str, list[dict[str, Any]]] = {}
        for c in clusters:
            d = str(c["district"])
            clu_by_dist.setdefault(d, []).append(c)

        rows: list[dict[str, Any]] = []
        for dist_name, grp in eligible.groupby("district_display"):
            top5 = grp["prob_2026_2030"].nlargest(5)
            d_clus = clu_by_dist.get(str(dist_name), [])
            gf_clus = [c for c in d_clus if c["tier"] == "greenfield_frontier"]
            ex_clus = [c for c in d_clus if c["tier"] == "active_expansion"]
            net_new = [c for c in d_clus if c["is_net_new_cluster"]]

            rows.append(
                {
                    "district": str(dist_name),
                    "eligible_hexes": int(len(grp)),
                    "mapped_hexes": int(grp["in_known_5_regions"].sum()),
                    "top5_mean_prob": _clean_float(top5.mean(), 4),
                    "max_prob": _clean_float(grp["prob_2026_2030"].max(), 4),
                    "max_catalyst_uplift_pp": _clean_float(grp["catalyst_uplift_pp"].max(), 2),
                    "n_clusters": len(d_clus),
                    "n_greenfield_clusters": len(gf_clus),
                    "n_expansion_clusters": len(ex_clus),
                    "n_net_new_clusters": len(net_new),
                    "top_cluster_name": d_clus[0]["name"] if d_clus else None,
                    "centroid_lat": _clean_float(grp["lat"].mean(), 4),
                    "centroid_lon": _clean_float(grp["lon"].mean(), 4),
                }
            )

        rows.sort(
            key=lambda r: (
                -(r["n_clusters"]),
                -(r["top5_mean_prob"] or 0.0),
            )
        )
        return {
            "n_districts": len(rows),
            "districts": rows,
        }

    return router