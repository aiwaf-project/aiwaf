"""The init matrix for Flask and FastAPI (Django's is in tests/django/test_init_matrix.py): init's
contract checked one aspect at a time (methods, per-method names, per-method types, per-location
types, nested keys, completeness), then normal requests sent through AIWAF's own middleware with the
generated manifest, route schemas enforced and strict inputs on. They have to pass, and requests
the contract doesn't allow have to be blocked, so the policy is known to be in force."""
import importlib
import json
import sys
from unittest.mock import MagicMock, patch

import pytest

ASPECTS = {
    "methods": "methods", "complete": "inputs_complete", "by_method": "inputs_by_method",
    "types_by_method": "inputs_types_by_method", "types_by_location": "inputs_types_by_location", "nested": "inputs_nested",
}

FLASK_APP = '''from flask import Flask, request
app = Flask(__name__)


@app.get("/items")
def list_items():
    return {"q": request.args.get("q"), "page": int(request.args.get("page", "1"))}


@app.post("/items")
def create_item():
    return {"title": request.json["title"], "page": request.json.get("page")}


@app.route("/items", methods=["PATCH"])
def update_item():
    return {"note": request.json["note"]}


@app.post("/search")
def search():
    return {"limit": int(request.args["limit"]), "label": request.json.get("limit"), "flag": request.args.get("flag", type=bool)}


@app.post("/orders")
def orders():
    return {"skus": [line["sku"] for line in request.json["lines"]]}


@app.route("/plain", methods=["GET", "POST"])
def plain():
    if request.method == "POST":
        return {"title": request.json["title"]}
    return {"page": int(request.args.get("page", "1"))}


@app.post("/raw")
def raw():
    return {"size": len(request.get_data())}
'''

FLASK_CONTRACT = {
    "/items": {"methods": ["GET", "PATCH", "POST"], "complete": True,
               "by_method": {"GET": ["page", "q"], "PATCH": ["note"], "POST": ["page", "title"]}, "types_by_method": {"GET": {"page": "int"}}},
    "/search": {"methods": ["POST"], "complete": True, "types_by_location": {"POST": {"query": {"limit": "int"}}},
                "inputs": {"limit": "text", "flag": "text"}},
    "/orders": {"methods": ["POST"], "complete": True, "nested": {"lines[]": ["sku"]}},
    "/plain": {"methods": ["GET", "POST"], "complete": True, "by_method": {"GET": ["page"], "POST": ["title"]}},
    "/raw": {"methods": ["POST"], "complete": False},
}
FLASK_ALLOWED = [("get", "/items?q=a&page=2", None), ("post", "/items", {"title": "t", "page": "first"}), ("patch", "/items", {"note": "n"}),
                 ("post", "/search?limit=5&flag=maybe", {"limit": "weekly"}), ("post", "/orders", {"lines": [{"sku": "a"}]}),
                 ("get", "/plain?page=3", None), ("post", "/plain", {"title": "t"}), ("post", "/raw", {"anything": 1})]
FLASK_BLOCKED = [("get", "/items?page=abc", None), ("get", "/items?title=t", None), ("post", "/search?limit=many", {"limit": "w"}),
                 ("get", "/plain?title=t", None)]

FASTAPI_APP = '''from typing import List
from fastapi import Body, FastAPI, Query
from pydantic import BaseModel, ConfigDict

app = FastAPI()


class Line(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku: str
    qty: int


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lines: List[Line]
    note: str = ""


@app.get("/items")
def list_items(q: str = "", page: int = 1):
    return {"q": q, "page": page}


@app.post("/items")
def create_item(order: Order):
    return {"lines": len(order.lines)}


@app.post("/report")
def report(rows: int = Query(alias="limit"), period: str = Body(embed=True, alias="limit")):
    return {"rows": rows, "period": period}
'''

FASTAPI_CONTRACT = {
    "/items": {"methods": ["GET", "POST"], "complete": True,
               "by_method": {"GET": ["page", "q"], "POST": ["lines", "note"]}, "nested": {"lines[]": ["qty", "sku"]},
               "inputs": {"q": "text", "page": "int", "lines": "text", "note": "text"}},
    "/report": {"methods": ["POST"], "complete": True, "types_by_location": {"POST": {"query": {"limit": "int"}}}},
}
FASTAPI_ALLOWED = [("get", "/items?q=a&page=2", None), ("post", "/items", {"lines": [{"sku": "a", "qty": 1}]}),
                   ("post", "/report?limit=15", {"limit": "weekly"})]
FASTAPI_BLOCKED = [("get", "/items?page=x", None), ("get", "/items?note=n", None), ("post", "/report?limit=weekly", {"limit": "weekly"})]


def _load(tmp_path, monkeypatch, name, source):
    (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module(name).app


def _check(routes, contract):
    for path, expected in contract.items():
        assert path in routes, path
        for aspect, key in ASPECTS.items():
            if aspect in expected:
                assert (path, aspect, routes[path].get(key)) == (path, aspect, expected[aspect])
            elif aspect not in {"methods", "complete"}:
                assert (path, aspect, routes[path].get(key)) == (path, aspect, None)
        if "inputs" in expected:
            assert (path, "inputs", routes[path]["inputs"]) == (path, "inputs", expected["inputs"])


@pytest.fixture(autouse=True)
def _fresh_caches():
    from aiwaf.core.route_risks import clear_cache

    clear_cache()
    yield
    clear_cache()


def test_flask_contract_and_live_enforcement(tmp_path, monkeypatch):
    from aiwaf.flask.ip_and_keyword_block_middleware import IPAndKeywordBlockMiddleware
    from aiwaf.flask.path_manifest import generate_flask_manifest

    app = _load(tmp_path, monkeypatch, "matrix_flask_app", FLASK_APP)
    manifest = tmp_path / "paths.json"
    routes = generate_flask_manifest(app, manifest, audit_source=str(tmp_path))["routes"]
    _check(routes, FLASK_CONTRACT)
    app.config.update(TESTING=True, AIWAF_ENABLE_KEYWORD_LEARNING=False, AIWAF_PATH_MANIFEST=str(manifest),
                      AIWAF_ROUTE_SCHEMA_MODE="enforce", AIWAF_STRICT_INPUTS=True)
    module = "aiwaf.flask.ip_and_keyword_block_middleware."
    store = MagicMock()
    store.get_top_keywords.return_value = []
    with patch(module + "is_exempt", return_value=False), patch(module + "should_apply_middleware", return_value=True), \
            patch(module + "BlocklistManager.is_blocked", return_value=False), patch(module + "get_keyword_store", return_value=store):
        IPAndKeywordBlockMiddleware(app)
        client = app.test_client()
        for method, url, body in FLASK_ALLOWED:
            response = getattr(client, method)(url, json=body) if body is not None else getattr(client, method)(url)
            assert (method, url, response.status_code) == (method, url, 200)
        for method, url, body in FLASK_BLOCKED:
            response = getattr(client, method)(url, json=body) if body is not None else getattr(client, method)(url)
            assert (method, url, response.status_code) == (method, url, 403)


def test_fastapi_contract_and_live_enforcement(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from aiwaf.fast.middleware.ip_and_keyword_block_middleware import IPAndKeywordBlockMiddleware
    from aiwaf.fast.path_manifest import generate_fastapi_manifest

    app = _load(tmp_path, monkeypatch, "matrix_fastapi_app", FASTAPI_APP)
    manifest = tmp_path / "paths.json"
    routes = generate_fastapi_manifest(app, manifest, audit_source=str(tmp_path))["routes"]
    _check(routes, FASTAPI_CONTRACT)
    app.state.aiwaf_config = {"path_manifest": str(manifest), "AIWAF_ROUTE_SCHEMA_MODE": "enforce", "AIWAF_STRICT_INPUTS": True}
    app.add_middleware(IPAndKeywordBlockMiddleware)
    module = "aiwaf.fast.middleware.ip_and_keyword_block_middleware."
    store = MagicMock()
    store.get_top_keywords.return_value = []
    with patch(module + "is_exempt", return_value=False), patch(module + "should_apply_middleware", return_value=True), \
            patch(module + "BlocklistManager.is_blocked", return_value=False), patch(module + "get_keyword_store", return_value=store):
        with TestClient(app) as client:
            for method, url, body in FASTAPI_ALLOWED:
                response = client.request(method.upper(), url, content=json.dumps(body) if body is not None else None,
                                          headers={"content-type": "application/json"} if body is not None else {})
                assert (method, url, response.status_code) == (method, url, 200)
            for method, url, body in FASTAPI_BLOCKED:
                response = client.request(method.upper(), url, content=json.dumps(body) if body is not None else None,
                                          headers={"content-type": "application/json"} if body is not None else {})
                assert (method, url, response.status_code) == (method, url, 403)
