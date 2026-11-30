import importlib


def _paths(app) -> set[str]:
    """Route paths from the OpenAPI schema - version-agnostic across FastAPI releases."""
    return set(app.openapi().get("paths", {}).keys())


def test_app_imports_and_routes_exist():
    mod = importlib.import_module("app.main")
    paths = _paths(mod.app)
    for expected in (
        "/health",
        "/metrics",
        "/api/v1/auth/login",
        "/api/v1/auth/register",
        "/api/v1/advisor/ask",
        "/api/v1/disease/predict",
        "/api/v1/schemes/match",
        "/api/v1/yield/forecast",
        "/api/v1/admin/models",
        "/api/v1/farmers/fields",
    ):
        assert expected in paths, f"missing route: {expected} (have: {sorted(paths)})"


def test_openapi_schema_is_generated():
    mod = importlib.import_module("app.main")
    schema = mod.app.openapi()
    assert schema["info"]["title"]
    assert schema["paths"], "openapi schema has no paths"
    assert schema["components"]["schemas"], "no pydantic schemas exposed"


def test_health_endpoint_is_async():
    import inspect

    mod = importlib.import_module("app.main")
    assert inspect.iscoroutinefunction(mod.health)
