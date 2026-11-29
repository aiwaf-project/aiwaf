"""Generate Django's policy and exercise it in the real request/middleware chain."""
import importlib
import json
from unittest.mock import MagicMock, patch

import django
import pytest
django.setup()
from django.test import Client, override_settings
from django.urls import clear_url_caches

from aiwaf.core.route_risks import clear_cache
from aiwaf.django.path_manifest import generate_django_manifest

try:
    import aiwaf_rust
    from aiwaf.core.native_settings import DEFAULT_FEATURES
    NATIVE_SCHEMA_FEATURES = tuple(DEFAULT_FEATURES) + ("route_schema", "strict_inputs")
    FULL_ENGINE = all(aiwaf_rust.NativeCSVPipeline.supports(f) for f in NATIVE_SCHEMA_FEATURES) \
        if hasattr(getattr(aiwaf_rust, "NativeCSVPipeline", None), "supports") else False
except ImportError:
    FULL_ENGINE = False

SOURCE = '''import json
from django.http import JsonResponse
from django.urls import path
from django.views.decorators.http import require_http_methods

@require_http_methods(["GET", "POST", "PATCH"])
def items(request):
    if request.method == "GET":
        return JsonResponse({"page": int(request.GET.get("page", "1")), "q": request.GET.get("q")})
    if request.method == "POST":
        data = json.loads(request.body)
        return JsonResponse({"title": data["title"]})
    data = json.loads(request.body)
    return JsonResponse({"note": data["note"]})

@require_http_methods(["POST"])
def report(request):
    data = json.loads(request.body)
    return JsonResponse({"rows": int(request.GET["limit"]), "label": data["limit"]})

@require_http_methods(["POST"])
def orders(request):
    data = json.loads(request.body)
    return JsonResponse({"skus": [line["sku"] for line in data["lines"]]})

urlpatterns = [path("items", items), path("report", report), path("orders", orders)]
'''


def test_django_contract_and_live_enforcement(tmp_path, monkeypatch):
    name = "matrix_django_urls"
    (tmp_path / f"{name}.py").write_text(SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.import_module(name)
    manifest = tmp_path / "paths.json"
    store = MagicMock()
    store.get_top_keywords.return_value = []
    clear_cache()
    clear_url_caches()
    try:
        with override_settings(ROOT_URLCONF=name, ALLOWED_HOSTS=["testserver"],
                MIDDLEWARE=["aiwaf.django.middleware.IPAndKeywordBlockMiddleware"],
                AIWAF_PATH_MANIFEST=str(manifest), AIWAF_ROUTE_SCHEMA_MODE="enforce", AIWAF_STRICT_INPUTS=True,
                AIWAF_NATIVE_PIPELINE=False), \
                patch("aiwaf.django.middleware.get_keyword_store", return_value=store), \
                patch("aiwaf.django.middleware.is_middleware_disabled", return_value=False), \
                patch("aiwaf.django.middleware.is_exempt", return_value=False), \
                patch("aiwaf.django.middleware.is_ip_exempted", return_value=False), \
                patch("aiwaf.django.middleware.BlocklistManager.is_blocked", return_value=False):
            routes = generate_django_manifest(str(manifest), audit_source=str(tmp_path))["routes"]
            expected = {
                "/items": {"methods": ["GET", "PATCH", "POST"], "inputs_complete": True,
                    "inputs_by_method": {"GET": ["page", "q"], "POST": ["title"], "PATCH": ["note"]}},
                "/report": {"methods": ["POST"], "inputs_complete": True,
                    "inputs_types_by_location": {"POST": {"query": {"limit": "int"}}}},
                "/orders": {"methods": ["POST"], "inputs_complete": True, "inputs_nested": {"lines[]": ["sku"]}},
            }
            for path, aspects in expected.items():
                for aspect, value in aspects.items():
                    assert (path, aspect, routes[path].get(aspect)) == (path, aspect, value)
            client = Client(REMOTE_ADDR="198.51.100.80")
            for method, url, body, status in [
                ("get", "/items?page=2&q=a", None, 200),
                ("post", "/items", {"title": "t"}, 200),
                ("patch", "/items", {"note": "n"}, 200),
                ("post", "/report?limit=15", {"limit": "weekly"}, 200),
                ("post", "/orders", {"lines": [{"sku": "a"}]}, 200),
                ("get", "/items?title=t", None, 403),
                ("post", "/report?limit=many", {"limit": "weekly"}, 403),
                ("post", "/orders", {"lines": [{"sku": "a", "admin": True}]}, 403),
            ]:
                response = getattr(client, method)(url, data=json.dumps(body), content_type="application/json") if body is not None else getattr(client, method)(url)
                assert (method, url, response.status_code) == (method, url, status)
    finally:
        clear_cache()
        clear_url_caches()


def _loaded_middleware_names(client):
    client.get("/items?page=1", REMOTE_ADDR="198.51.100.1")
    handler, names = client.handler._middleware_chain, []
    while handler is not None:
        while hasattr(handler, "__wrapped__"):
            handler = handler.__wrapped__
        names.append(type(handler).__name__)
        handler = getattr(handler, "get_response", None)
    return names


@pytest.mark.skipif(not FULL_ENGINE, reason="aiwaf-rust with native route_schema and strict_inputs required")
def test_django_contract_and_native_enforcement(tmp_path, monkeypatch):
    name = "matrix_django_native_urls"
    (tmp_path / f"{name}.py").write_text(SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv("AIWAF_NATIVE_PIPELINE", raising=False)
    importlib.import_module(name)
    manifest = tmp_path / "paths.json"
    clear_cache()
    clear_url_caches()
    try:
        with override_settings(
            ROOT_URLCONF=name,
            ALLOWED_HOSTS=["testserver"],
            MIDDLEWARE=["aiwaf.django.middleware.IPAndKeywordBlockMiddleware"],
            AIWAF_PATH_MANIFEST=str(manifest),
            AIWAF_ROUTE_SCHEMA_MODE="enforce",
            AIWAF_STRICT_INPUTS=True,
            AIWAF_STORAGE_MODE="csv",
            AIWAF_CSV_DATA_DIR=str(tmp_path / "django_native_data"),
            AIWAF_ENABLE_KEYWORD_LEARNING=False,
            AIWAF_RATE_MAX=1000,
            AIWAF_RATE_FLOOD=2000,
        ):
            routes = generate_django_manifest(str(manifest), audit_source=str(tmp_path))["routes"]
            expected = {
                "/items": {"methods": ["GET", "PATCH", "POST"], "inputs_complete": True,
                    "inputs_by_method": {"GET": ["page", "q"], "POST": ["title"], "PATCH": ["note"]}},
                "/report": {"methods": ["POST"], "inputs_complete": True,
                    "inputs_types_by_location": {"POST": {"query": {"limit": "int"}}}},
                "/orders": {"methods": ["POST"], "inputs_complete": True, "inputs_nested": {"lines[]": ["sku"]}},
            }
            for path, aspects in expected.items():
                for aspect, value in aspects.items():
                    assert (path, aspect, routes[path].get(aspect)) == (path, aspect, value)
            client = Client(REMOTE_ADDR="198.51.100.2")
            assert "NativeAIWAFMiddleware" in _loaded_middleware_names(client)
            for idx, (method, url, body, status) in enumerate([
                ("get", "/items?page=2&q=a", None, 200),
                ("post", "/items", {"title": "t"}, 200),
                ("patch", "/items", {"note": "n"}, 200),
                ("post", "/report?limit=15", {"limit": "weekly"}, 200),
                ("post", "/orders", {"lines": [{"sku": "a"}]}, 200),
                ("get", "/items?title=t", None, 403),
                ("post", "/report?limit=many", {"limit": "weekly"}, 403),
                ("post", "/orders", {"lines": [{"sku": "a", "admin": True}]}, 403),
            ]):
                per_req_client = Client(REMOTE_ADDR=f"198.51.100.{20 + idx}")
                response = (
                    getattr(per_req_client, method)(url, data=json.dumps(body), content_type="application/json")
                    if body is not None
                    else getattr(per_req_client, method)(url)
                )
                assert (method, url, response.status_code) == (method, url, status)
    finally:
        clear_cache()
        clear_url_caches()
