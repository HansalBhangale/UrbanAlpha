"""Guard that every UrbanAlpha API operation is present and documented in Swagger/OpenAPI."""

import warnings

from src.api.main import app

EXPECTED_OPERATIONS = {
    ("get", "/health"),
    ("get", "/api/v1/regions"),
    ("get", "/api/v1/discovery/summary"),
    ("get", "/api/v1/discovery/clusters"),
    ("get", "/api/v1/discovery/clusters/{cluster_id}"),
    ("get", "/api/v1/discovery/geojson"),
    ("get", "/api/v1/discovery/districts"),
    ("get", "/api/v1/benchmarks"),
    ("get", "/api/v1/infrastructure"),
    ("get", "/api/v1/infrastructure/geojson"),
    ("get", "/api/v1/corridors/summary"),
    ("get", "/api/v1/hexes"),
    ("get", "/api/v1/screener/boom"),
    ("get", "/api/v1/screener/top"),
    ("get", "/api/v1/hexes/geojson"),
    ("get", "/api/v1/hex/{h3_id}"),
    ("get", "/api/v1/hex/{h3_id}/stress-test"),
    ("post", "/api/v1/hex/{h3_id}/deal-calculator"),
    ("post", "/api/v1/recommend"),
    ("get", "/api/v1/search"),
    ("get", "/api/v1/compare"),
    ("get", "/api/v1/monitoring/status"),
    ("post", "/api/v1/admin/reload"),
}


def _body_properties(spec: dict, op: dict) -> dict:
    schema = (
        op.get("requestBody", {})
        .get("content", {})
        .get("application/json", {})
        .get("schema", {})
    )
    ref = schema.get("$ref")
    if ref:
        schema = spec["components"]["schemas"][ref.rsplit("/", 1)[-1]]
    return schema.get("properties", {})


def test_openapi_documents_every_api():
    app.openapi_schema = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spec = app.openapi()

    duplicates = [str(w.message) for w in caught if "Duplicate Operation ID" in str(w.message)]
    assert not duplicates, duplicates

    ops = {
        (method, path): op
        for path, methods in spec["paths"].items()
        for method, op in methods.items()
    }
    assert set(ops) == EXPECTED_OPERATIONS

    for (method, path), op in ops.items():
        label = f"{method.upper()} {path}"
        assert op.get("summary"), f"{label} has no summary"
        assert op.get("description"), f"{label} has no description"
        assert op.get("tags"), f"{label} has no tag"
        for param in op.get("parameters", []):
            assert param.get("description"), f"{label} parameter '{param['name']}' has no description"
        for field_name, field_schema in _body_properties(spec, op).items():
            assert field_schema.get("description"), f"{label} body field '{field_name}' has no description"
