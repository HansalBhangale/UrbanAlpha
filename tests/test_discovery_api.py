"""Tests for UrbanAlpha Phase 4 Statewide Cluster Discovery API (/api/v1/discovery/*)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_discovery_summary_metrics_and_landmarks() -> None:
    res = client.get("/api/v1/discovery/summary")
    assert res.status_code == 200
    body = res.json()

    assert body["version"] == "2.1-calibrated-watershed"
    assert body["forecast_horizon"] == "2026-2030"
    assert body["counts"]["clusters_total"] > 0
    assert body["counts"]["greenfield_net_new"] > 0
    assert body["counts"]["expansion_net_new"] > 0

    bt = body["backtest"]
    assert bt["statewide_all"]["roc_auc"] >= 0.90
    assert bt["statewide_all"]["pr_auc"] >= 0.45
    assert bt["catalyst_monotonicity_check"]["min_raw_uplift_pp"] >= 0.0
    assert len(bt["blind_landmark_recovery"]) >= 9


def test_discovery_clusters_filtering_and_sorting() -> None:
    res_all = client.get("/api/v1/discovery/clusters?limit=200")
    assert res_all.status_code == 200
    all_clusters = res_all.json()["clusters"]
    assert len(all_clusters) > 50

    # Strict tier + net-new filter
    res_gf = client.get(
        "/api/v1/discovery/clusters?tier=greenfield_frontier&net_new_only=true&sort_by=prob&limit=20"
    )
    assert res_gf.status_code == 200
    gf_items = res_gf.json()["clusters"]
    assert len(gf_items) > 0
    assert all(c["tier"] == "greenfield_frontier" for c in gf_items)
    assert all(c["is_net_new_cluster"] is True for c in gf_items)
    probs = [c["mean_prob_2026_2030"] for c in gf_items]
    assert probs == sorted(probs, reverse=True)

    # Catalyst sort returns strictly non-negative descending uplifts
    res_cat = client.get("/api/v1/discovery/clusters?sort_by=catalyst&limit=15")
    assert res_cat.status_code == 200
    uplifts = [c["mean_catalyst_uplift_pp"] for c in res_cat.json()["clusters"]]
    assert uplifts == sorted(uplifts, reverse=True)
    assert min(uplifts) >= 0.0


def test_discovery_cluster_detail_and_404() -> None:
    top_id = client.get("/api/v1/discovery/clusters?limit=1").json()["clusters"][0]["cluster_id"]

    res = client.get(f"/api/v1/discovery/clusters/{top_id}")
    assert res.status_code == 200
    body = res.json()
    assert body["cluster"]["cluster_id"] == top_id
    assert len(body["cells"]) == body["cluster"]["n_hexes"]
    assert any(cell["is_peak"] for cell in body["cells"])
    assert body["geojson"]["type"] == "FeatureCollection"
    assert len(body["geojson"]["features"]) == len(body["cells"])

    ring = body["geojson"]["features"][0]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1]

    missing = client.get("/api/v1/discovery/clusters/MH-DOES-NOT-EXIST")
    assert missing.status_code == 404


def test_discovery_geojson_and_districts() -> None:
    gj = client.get(
        "/api/v1/discovery/geojson?tier=greenfield_frontier&clustered_only=true&net_new_only=true&limit=100"
    )
    assert gj.status_code == 200
    payload = gj.json()
    assert payload["type"] == "FeatureCollection"
    assert len(payload["features"]) > 0
    for feat in payload["features"][:10]:
        props = feat["properties"]
        assert props["radar_tier"] == "greenfield_frontier"
        assert props["is_net_new_cluster"] is True
        assert props["cluster_id"] is not None

    dist = client.get("/api/v1/discovery/districts")
    assert dist.status_code == 200
    d_body = dist.json()
    assert d_body["n_districts"] == 36
    assert all(d["eligible_hexes"] > 0 for d in d_body["districts"])