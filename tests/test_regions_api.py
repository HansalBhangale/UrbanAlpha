"""Contract tests for src/api/regions_router.py (GET /api/v1/regions + multi-region helpers)."""

from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
import pandas as pd
import pytest

from src.api.regions_router import (
    compute_hex_stamp_duty,
    create_regions_router,
    filter_df_by_region,
    normalize_region_param,
    resolve_work_hub,
)


def _sample_live_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "h3_id": "hex_mmr_1",
                "region_id": "mmr",
                "corridor": "thane",
                "obs_price_sqft": 16500.0,
                "fair_q50_sqft": 17000.0,
                "rerating_3y_pct": 12.5,
            },
            {
                "h3_id": "hex_mmr_2",
                "region_id": "mmr",
                "corridor": "panvel",
                "obs_price_sqft": float("nan"),
                "fair_q50_sqft": 9500.0,
                "rerating_3y_pct": 18.2,
            },
        ]
    )


def test_get_regions_endpoint_strict_json_and_stats():
    app = FastAPI()
    app.include_router(create_regions_router(get_live_df=_sample_live_df))
    client = TestClient(app)

    resp = client.get("/api/v1/regions")
    assert resp.status_code == 200
    payload = resp.json()

    # Must serialize strictly with zero NaN / Inf
    json.dumps(payload, allow_nan=False)

    assert payload["default_region"] == "mmr"
    assert set(payload["active_regions"]) == {"mmr", "pmr", "nagpur", "nashik", "sambhajinagar"}
    assert payload["total_configured"] == 5

    by_id = {r["region_id"]: r for r in payload["regions"]}
    assert set(by_id.keys()) == {"mmr", "pmr", "nagpur", "nashik", "sambhajinagar"}

    mmr = by_id["mmr"]
    assert mmr["status"] == "active"
    assert mmr["stats"]["hex_count"] == 2
    assert mmr["stats"]["observed_count"] == 1
    assert mmr["stats"]["median_fair_sqft"] == pytest.approx(13250.0)
    assert len(mmr["hubs"]) == 6

    pmr = by_id["pmr"]
    assert pmr["status"] == "active"
    assert pmr["stats"]["hex_count"] == 0
    assert pmr["stats"]["median_fair_sqft"] is None


def test_region_filter_and_validation():
    df = _sample_live_df()
    assert len(filter_df_by_region(df, None)) == 2
    assert len(filter_df_by_region(df, "all")) == 2
    assert len(filter_df_by_region(df, "mmr")) == 2
    assert len(filter_df_by_region(df, "pmr")) == 0

    with pytest.raises(HTTPException) as exc:
        normalize_region_param("atlantis")
    assert exc.value.status_code == 400


def test_resolve_work_hub_regional_validation():
    assert resolve_work_hub("mmr", "airoli").commute_col == "road_tt_airoli_min"
    assert resolve_work_hub("pmr", "hinjewadi").commute_col == "road_tt_hinjewadi_min"

    with pytest.raises(HTTPException) as exc:
        resolve_work_hub("mmr", "hinjewadi")
    assert exc.value.status_code == 400


def test_compute_hex_stamp_duty_across_maharashtra():
    mmr_row = {"region_id": "mmr", "corridor": "thane"}
    nashik_row = {"region_id": "nashik", "corridor": "gangapur_road"}
    purandar_row = {"region_id": "pmr", "corridor": "purandar_saswad"}

    assert compute_hex_stamp_duty(mmr_row, "male").stamp_duty_pct == pytest.approx(7.0)
    assert compute_hex_stamp_duty(mmr_row, "female_sole").stamp_duty_pct == pytest.approx(6.0)
    assert compute_hex_stamp_duty(nashik_row, "male").stamp_duty_pct == pytest.approx(5.0)
    assert compute_hex_stamp_duty(purandar_row, "female_sole").stamp_duty_pct == pytest.approx(3.0)

def test_live_app_regions_endpoint():
    from src.api.main import app

    with TestClient(app) as client:
        resp = client.get("/api/v1/regions")
        assert resp.status_code == 200
        data = resp.json()
        json.dumps(data, allow_nan=False)

        assert data["default_region"] == "mmr"
        assert set(data["active_regions"]) == {"mmr", "pmr", "nagpur", "nashik", "sambhajinagar"}

        by_id = {r["region_id"]: r for r in data["regions"]}
        assert by_id["mmr"]["stats"]["hex_count"] == 209
        assert by_id["pmr"]["stats"]["hex_count"] == 188
        assert by_id["nagpur"]["stats"]["hex_count"] == 54
        assert by_id["nashik"]["stats"]["hex_count"] == 46
        assert by_id["sambhajinagar"]["stats"]["hex_count"] == 47


def test_live_app_multi_region_endpoints():
    from src.api.main import app

    with TestClient(app) as client:
        # 1. Per-region hex counts & GeoJSON
        expected = {"mmr": 209, "pmr": 188, "nagpur": 54, "nashik": 46, "sambhajinagar": 47}
        for rid, count in expected.items():
            r_geo = client.get("/api/v1/hexes/geojson", params={"region": rid})
            assert r_geo.status_code == 200
            assert len(r_geo.json()["features"]) == count

            r_boom = client.get("/api/v1/screener/boom", params={"region": rid})
            assert r_boom.status_code == 200
            assert len(r_boom.json()["opportunities"]) > 0

        # 2. Pune Matchmaker with Hinjewadi IT hub
        r_rec = client.post(
            "/api/v1/recommend",
            json={"region": "pmr", "max_budget_lakhs": 150.0, "min_carpet_sqft": 700.0, "work_hub": "hinjewadi", "max_commute_min": 45.0},
        )
        assert r_rec.status_code == 200
        rec_data = r_rec.json()
        assert rec_data["commute_metric_used"] == "road_tt_hinjewadi_min"
        assert len(rec_data["recommendations"]) > 0

        # 3. Dynamic Maharashtra stamp duty: Nashik male = 5% vs MMR Thane male = 7%
        nsk_hex = client.get("/api/v1/hexes", params={"region": "nashik", "limit": 1}).json()["items"][0]["h3_id"]
        dc_nsk = client.post(f"/api/v1/hex/{nsk_hex}/deal-calculator", json={"buyer_type": "male"}).json()
        assert dc_nsk["cost_breakdown_inr"]["stamp_duty_pct"] == pytest.approx(5.0)

        # 4. Region-scoped search & 400 on unknown region
        r_srch = client.get("/api/v1/search", params={"q": "hinjewadi", "region": "pmr"})
        assert r_srch.status_code == 200
        assert len(r_srch.json()["results"]) > 0
        assert client.get("/api/v1/hexes", params={"region": "atlantis"}).status_code == 400