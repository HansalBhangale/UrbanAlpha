import json
import math
import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def parse_strict_json(response):
    """Fail immediately if any NaN, Infinity, or -Infinity leaks into JSON."""
    def _reject_non_finite(val):
        raise ValueError(f"Non-finite JSON constant detected: {val}")

    return json.loads(response.text, parse_constant=_reject_non_finite)


def test_health_all_artifacts_loaded(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = parse_strict_json(r)
    assert data["status"] == "ok"
    assert data["version"] == "2.3.0"
    assert data["hex_count"] == 544
    assert all(data["artifacts"].values()), f"Missing artifacts: {data['artifacts']}"


def test_boom_screener_default_investable_alpha(client):
    r = client.get("/api/v1/screener/boom?segment=LIQUID&limit=15")
    assert r.status_code == 200
    data = parse_strict_json(r)

    assert data["segment"] == "LIQUID"
    assert data["rank_by"] == "investable_alpha"
    assert data["exclude_high_flood"] is True
    assert data["exclude_overpriced"] is True
    opps = data["opportunities"]
    assert len(opps) > 0

    scores = []
    for row in opps:
        assert row["market_segment"] == "LIQUID"
        assert row["obs_price_sqft"] is not None
        assert row["flood_risk_flag"] != "HIGH_FLOOD"
        assert row["total_implied_upside_3y_pct"] > 0.0, (
            f"Overpriced hex leaked into default screener: {row['locality_label']} "
            f"({row['total_implied_upside_3y_pct']}%)"
        )
        assert "investable_alpha_score" in row and row["investable_alpha_score"] is not None
        # Verify internal price-band ordering (q10 <= q50 <= q90)
        assert row["fair_q10_sqft"] <= row["fair_q50_sqft"] <= row["fair_q90_sqft"]
        scores.append(row["investable_alpha_score"])

    assert scores == sorted(scores, reverse=True), "Results are not sorted descending by investable_alpha_score"


def test_boom_screener_frontier_and_structural_mode(client):
    r_fr = client.get("/api/v1/screener/boom?segment=FRONTIER&rank_by=structural_boom&limit=10")
    assert r_fr.status_code == 200
    data = parse_strict_json(r_fr)
    opps = data["opportunities"]
    assert len(opps) == 10
    for row in opps:
        assert row["market_segment"] == "FRONTIER"
        assert row["obs_price_sqft"] is None
        assert row["flood_risk_flag"] != "HIGH_FLOOD"

    scores = [row["next_boom_v2_score"] for row in opps]
    assert scores == sorted(scores, reverse=True)


def test_top_value_screener(client):
    r = client.get("/api/v1/screener/top?limit=10")
    assert r.status_code == 200
    data = parse_strict_json(r)
    assert len(data["opportunities"]) == 10
    for row in data["opportunities"]:
        assert row["obs_price_sqft"] is not None
        assert row["flood_risk_flag"] != "HIGH_FLOOD"


def test_hexes_filtering_and_bad_sort(client):
    r_ok = client.get("/api/v1/hexes?corridor=thane&max_flood_risk=0.25&limit=50")
    assert r_ok.status_code == 200
    data = parse_strict_json(r_ok)
    assert data["count"] > 0
    for item in data["items"]:
        assert item["corridor"] == "thane"
        assert item["flood_risk_index"] <= 0.25

    r_bad = client.get("/api/v1/hexes?sort_by=nonexistent_column")
    assert r_bad.status_code == 400


def test_corridors_summary_all_seven(client):
    expected_mmr = {
        "thane", "navi_mumbai", "panvel", "kalyan_dombivli",
        "mira_bhayandar", "vasai_virar", "bhiwandi",
    }

    r_mmr = client.get("/api/v1/corridors/summary", params={"region": "mmr"})
    assert r_mmr.status_code == 200
    mmr_corridors = {c["corridor"] for c in parse_strict_json(r_mmr)["corridors"]}
    assert mmr_corridors == expected_mmr

    r_all = client.get("/api/v1/corridors/summary")
    assert r_all.status_code == 200
    all_corridors = {c["corridor"] for c in parse_strict_json(r_all)["corridors"]}
    assert expected_mmr.issubset(all_corridors)
    assert len(all_corridors) >= 25


def test_infrastructure_milestones(client):
    r_all = client.get("/api/v1/infrastructure")
    assert r_all.status_code == 200
    data_all = parse_strict_json(r_all)
    assert data_all["project_count"] == 38
    assert data_all["milestone_count"] == 154

    r_mmr = client.get("/api/v1/infrastructure", params={"region": "mmr"})
    assert r_mmr.status_code == 200
    data_mmr = parse_strict_json(r_mmr)
    assert data_mmr["project_count"] == 14
    assert data_mmr["milestone_count"] == 61
    pids = {m["project_id"] for m in data_mmr["milestones"]}
    for new_proj in ("AIROLI_KATAI_FWY", "THANE_BORIVALI_TUNNEL", "KHARGHAR_TURBHE_LINK", "ULWE_COASTAL_ROAD"):
        assert new_proj in pids


def test_geojson_209_valid_polygons(client):
    r = client.get("/api/v1/hexes/geojson")
    assert r.status_code == 200
    fc = parse_strict_json(r)
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 544

    r_mmr = client.get("/api/v1/hexes/geojson", params={"region": "mmr"})
    assert r_mmr.status_code == 200
    assert len(parse_strict_json(r_mmr)["features"]) == 209

    sample = fc["features"][0]
    assert sample["geometry"]["type"] in ("Polygon", "MultiPolygon")
    assert "h3_id" in sample["properties"]
    assert "fair_q50_sqft" in sample["properties"]
    assert "ooh_rerating_3y_pct" in sample["properties"]


def test_hex_dossier_200_and_404(client):
    top_hex = client.get("/api/v1/screener/boom?limit=1").json()["opportunities"][0]["h3_id"]

    r = client.get(f"/api/v1/hex/{top_hex}")
    assert r.status_code == 200
    data = parse_strict_json(r)
    assert data["h3_id"] == top_hex
    assert data["summary"]["fair_q50_sqft"] > 0
    assert len(data["gatv2_spatial_spillovers"]) == 3
    assert all(nb["attention_weight"] > 0 for nb in data["gatv2_spatial_spillovers"])
    assert len(data["quarterly_history"]) == 32

    r_404 = client.get("/api/v1/hex/not_a_real_h3_cell")
    assert r_404.status_code == 404


def test_benchmarks_and_zero_bounce_guardrail(client):
    r = client.get("/api/v1/benchmarks")
    assert r.status_code == 200
    data = parse_strict_json(r)
    for key in (
        "phase2_tabular_avm",
        "phase4_gatv2_head_to_head",
        "phase5_causal_uplift",
        "phase5_causal_cate_by_corridor",
        "boom_stage1_physical_oos",
        "boom_v2_mitigated_4y_backtest",
    ):
        assert len(data[key]) > 0, f"Empty benchmark table: {key}"

    # Verify strict zero-bounce guardrail is preserved in saved Boom v2.2 backtest
    strict_exact = [
        row for row in data["boom_v2_mitigated_4y_backtest"]
        if row["mode"] == "STRICT_ZERO_2026_OSM_OSRM" and "exact_both" in row["subset"]
    ]
    assert len(strict_exact) == 1
    assert abs(strict_exact[0]["bounce_corr_neg_logp22"]) < 0.15
    assert strict_exact[0]["partial_rho_logp22"] > 0.25


def test_hex_dossier_contains_reconciled_explainability(client):
    top_hex = client.get("/api/v1/screener/boom?limit=1").json()["opportunities"][0]["h3_id"]
    r = client.get(f"/api/v1/hex/{top_hex}")
    assert r.status_code == 200
    data = parse_strict_json(r)

    exp = data["explainability"]
    assert exp is not None
    wf = exp["shap_waterfall"]
    recon = wf["base_mmr_sqft"] + sum(b["delta_sqft"] for b in wf["buckets"])
    assert recon == wf["fair_q50_sqft"], f"SHAP waterfall {recon} != fair_q50 {wf['fair_q50_sqft']}"
    assert len(wf["buckets"]) == 7

    assert len(exp["physical_comps"]) == 3
    for comp in exp["physical_comps"]:
        assert comp["h3_id"] != top_hex
        assert comp["obs_price_sqft"] > 0
        assert 0.0 <= comp["similarity_pct"] <= 100.0

    assert isinstance(exp["auto_thesis"], str) and len(exp["auto_thesis"]) > 40


def test_stress_test_single_and_invalid_project(client):
    top_hex = client.get("/api/v1/screener/boom?region=mmr&limit=1").json()["opportunities"][0]["h3_id"]
    r = client.get(f"/api/v1/hex/{top_hex}/stress-test?delay_projects=METRO_L5_P1,THANE_BORIVALI_TUNNEL")
    assert r.status_code == 200
    data = parse_strict_json(r)
    assert data["delayed_projects"] == ["METRO_L5_P1", "THANE_BORIVALI_TUNNEL"]
    assert data["stressed"]["sched_commute_gain_min"] <= data["baseline"]["sched_commute_gain_min"]
    assert data["stressed"]["proj_2029_sqft"] > 0

    r_bad = client.get(f"/api/v1/hex/{top_hex}/stress-test?delay_projects=FAKE_PROJECT_99")
    assert r_bad.status_code == 400

    # Empty delay list must equal baseline exactly
    r_base = client.get(f"/api/v1/hex/{top_hex}/stress-test")
    assert r_base.status_code == 200
    base_data = parse_strict_json(r_base)
    assert base_data["delayed_projects"] == []
    assert base_data["stressed"] == base_data["baseline"]

    # Delaying every 2026-2029 opening project must collapse to physical-only re-rating
    pids = [p["project_id"] for p in base_data["available_opening_projects"]]
    assert len(pids) >= 7
    r_all = client.get(f"/api/v1/hex/{top_hex}/stress-test?delay_projects={','.join(pids)}")
    assert r_all.status_code == 200
    all_data = parse_strict_json(r_all)
    dossier = parse_strict_json(client.get(f"/api/v1/hex/{top_hex}"))
    phys_only = dossier["explainability"]["catalyst_attribution"]["physical_only_rerating_3y_pct"]
    assert all_data["stressed"]["rerating_3y_pct"] == pytest.approx(round(phys_only, 2), abs=0.01)


def test_search_locality_and_corridor(client):
    r = client.get("/api/v1/search?q=kharghar&limit=5")
    assert r.status_code == 200
    data = parse_strict_json(r)
    assert data["count"] > 0
    assert data["results"][0]["locality_label"].lower() == "kharghar"

    r_corr = client.get("/api/v1/search?q=kalyan&limit=10")
    assert r_corr.status_code == 200
    assert parse_strict_json(r_corr)["count"] > 0


def test_compare_side_by_side_and_validation(client):
    opps = client.get("/api/v1/screener/boom?segment=LIQUID&limit=3").json()["opportunities"]
    ids = ",".join(o["h3_id"] for o in opps)

    r = client.get(f"/api/v1/compare?h3_ids={ids}")
    assert r.status_code == 200
    data = parse_strict_json(r)
    assert data["count"] == 3
    assert len(data["hexes"]) == 3
    assert data["hexes"][0]["explainability"] is not None
    assert data["winner_by_metric"]["highest_rerating_3y_pct"] in data["h3_ids"]

    # Reject single hex (<2) and unknown hex IDs
    assert client.get(f"/api/v1/compare?h3_ids={opps[0]['h3_id']}").status_code == 400
    assert client.get(f"/api/v1/compare?h3_ids={opps[0]['h3_id']},invalid_hex_id").status_code == 404


def test_health_includes_explainability_flag(client):
    data = parse_strict_json(client.get("/health"))
    assert data["artifacts"]["explainability"] is True


def test_infrastructure_geojson_corridors_and_milestones(client):
    r_all = client.get("/api/v1/infrastructure/geojson")
    assert r_all.status_code == 200
    fc_all = parse_strict_json(r_all)
    assert fc_all["type"] == "FeatureCollection"
    assert fc_all["project_count"] == 38
    assert fc_all["milestone_count"] == 154
    geom_types = {f["geometry"]["type"] for f in fc_all["features"]}
    assert geom_types == {"LineString", "Point"}

    r_mmr = client.get("/api/v1/infrastructure/geojson", params={"region": "mmr"})
    assert r_mmr.status_code == 200
    fc_mmr = parse_strict_json(r_mmr)
    assert fc_mmr["project_count"] == 14
    assert fc_mmr["corridor_count"] >= 12
    assert fc_mmr["milestone_count"] == 61

    r_cat = client.get("/api/v1/infrastructure/geojson", params={"region": "mmr", "status": "CATALYST_2026_2029"})
    assert r_cat.status_code == 200
    assert parse_strict_json(r_cat)["project_count"] == 7


def test_deal_calculator_maharashtra_tax_rules_and_irr(client):
    top_hex = client.get("/api/v1/screener/boom?region=mmr&limit=1").json()["opportunities"][0]["h3_id"]

    # Male ready flat (7% outer-MMR stamp duty, ₹30k reg cap, 0% GST)
    r_male = client.post(
        f"/api/v1/hex/{top_hex}/deal-calculator",
        json={"carpet_area_sqft": 750, "quoted_price_sqft": 12000, "buyer_type": "male", "property_status": "ready"},
    )
    assert r_male.status_code == 200
    d_m = parse_strict_json(r_male)
    assert d_m["cost_breakdown_inr"]["stamp_duty_pct"] == 7.0
    assert d_m["cost_breakdown_inr"]["registration_fee"] == 30000.0
    assert d_m["cost_breakdown_inr"]["gst_pct"] == 0.0
    assert len(d_m["scenarios_3y"]) == 4

    # Female sole affordable under-construction flat (6% stamp duty, 1% GST <= ₹45L & <= 645.8 sqft)
    r_fem = client.post(
        f"/api/v1/hex/{top_hex}/deal-calculator",
        json={"carpet_area_sqft": 550, "quoted_price_sqft": 7500, "buyer_type": "female_sole", "property_status": "under_construction"},
    )
    assert r_fem.status_code == 200
    d_f = parse_strict_json(r_fem)
    assert d_f["cost_breakdown_inr"]["stamp_duty_pct"] == 6.0
    assert d_f["cost_breakdown_inr"]["gst_pct"] == 1.0

    # Non-affordable under-construction (> ₹45L) -> 5% GST
    r_uc = client.post(
        f"/api/v1/hex/{top_hex}/deal-calculator",
        json={"carpet_area_sqft": 800, "quoted_price_sqft": 12000, "buyer_type": "male", "property_status": "under_construction"},
    )
    assert parse_strict_json(r_uc)["cost_breakdown_inr"]["gst_pct"] == 5.0


def test_recommend_matchmaker_constraints(client):
    r = client.post(
        "/api/v1/recommend",
        json={
            "region": "mmr",
            "max_budget_lakhs": 110.0,
            "min_carpet_sqft": 700.0,
            "work_hub": "airoli",
            "max_commute_min": 45.0,
            "exclude_high_flood": True,
            "priority": "balanced",
            "limit": 5,
        },
    )
    assert r.status_code == 200
    data = parse_strict_json(r)
    assert len(data["recommendations"]) > 0
    scores = [rec["match_score"] for rec in data["recommendations"]]
    assert scores == sorted(scores, reverse=True)
    for rec in data["recommendations"]:
        assert rec["flood_risk_flag"] != "HIGH_FLOOD"
        assert len(rec["match_reasons"]) >= 3


def test_monitoring_status_and_admin_reload_auth(client, monkeypatch):
    r_mon = client.get("/api/v1/monitoring/status")
    assert r_mon.status_code == 200
    mon = parse_strict_json(r_mon)
    assert mon["live_snapshot_health"]["total_hexes"] == 544
    assert mon["live_snapshot_health"]["explainability_loaded"] is True

    # Fail closed when admin token is not configured
    monkeypatch.delenv("URBANALPHA_ADMIN_TOKEN", raising=False)
    r_unset = client.post("/api/v1/admin/reload", headers={"X-Admin-Token": "anything"})
    assert r_unset.status_code == 503

    monkeypatch.setenv("URBANALPHA_ADMIN_TOKEN", "test-secret-token")
    assert client.post("/api/v1/admin/reload").status_code == 401
    assert client.post("/api/v1/admin/reload", headers={"X-Admin-Token": "wrong"}).status_code == 401

    r_ok = client.post("/api/v1/admin/reload", headers={"X-Admin-Token": "test-secret-token"})
    assert r_ok.status_code == 200
    assert parse_strict_json(r_ok)["status"] == "reloaded"