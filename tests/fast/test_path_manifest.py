from fastapi import FastAPI
from fastapi import Depends
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel
from types import SimpleNamespace

from aiwaf.fast.path_manifest import _auth_required, _methods, extract_fastapi_routes, generate_fastapi_manifest


def test_fastapi_manifest_extracts_routes(tmp_path):
    app = FastAPI()

    @app.post("/api/users/", tags=["users"])
    def create_user():
        return {"ok": True}

    routes = extract_fastapi_routes(app)

    assert "/api/users/" in routes
    assert routes["/api/users/"]["category"] == "api"
    assert routes["/api/users/"]["response_type"] == "json"
    assert routes["/api/users/"]["payload_type"] == "json"
    assert routes["/api/users/"]["methods"] == ["POST"]
    assert routes["/api/users/"]["tags"] == ["users"]

    manifest_path = tmp_path / "paths.json"
    manifest = generate_fastapi_manifest(app, manifest_path)
    assert manifest_path.exists()
    assert manifest["framework"] == "fastapi"
    assert manifest["context_hash"]


def test_fastapi_manifest_excludes_internal_aiwaf_routes():
    def aiwaf_status():
        return {"ok": True}

    def health():
        return {"ok": True}

    app = SimpleNamespace(routes=[
        SimpleNamespace(path="/aiwaf/status", endpoint=aiwaf_status, name="aiwaf_status", methods={"GET"}, tags=[]),
        SimpleNamespace(path="/health", endpoint=health, name="health", methods={"GET"}, tags=[]),
    ])

    routes = extract_fastapi_routes(app)

    assert "/aiwaf/status/" not in routes
    assert "/aiwaf/status" not in routes
    assert "/health/" in routes or "/health" in routes


def test_fastapi_manifest_filters_head_options_methods():
    route = SimpleNamespace(methods={"GET", "HEAD", "OPTIONS", "DELETE"})

    assert _methods(route) == ["DELETE", "GET"]


def test_fastapi_manifest_uses_endpoint_method_metadata_when_route_missing_methods():
    endpoint = SimpleNamespace(methods=["POST", "PATCH"])
    route = SimpleNamespace(methods=None)

    assert _methods(route, endpoint) == ["PATCH", "POST"]


def test_fastapi_manifest_uses_endpoint_class_when_route_missing_methods():
    class UserEndpoint:
        methods = ["GET", "POST", "DELETE"]

        def get(self):
            return {"ok": True}

        def post(self):
            return {"ok": True}

    def endpoint():
        return {"ok": True}

    endpoint.view_class = UserEndpoint
    route = SimpleNamespace(methods=None)

    assert _methods(route, endpoint) == ["GET", "POST"]


def test_fastapi_manifest_uses_route_hints_when_metadata_missing():
    route = SimpleNamespace(methods=None, path="/token/", name="token")

    assert _methods(route) == ["GET", "POST"]


def test_fastapi_manifest_defaults_unknown_method_route_to_get():
    route = SimpleNamespace(methods=None)

    assert _methods(route) == ["GET"]


def test_fastapi_manifest_reads_source_when_route_metadata_missing():
    def endpoint(request):
        if request.method == "POST":
            return {"posted": True}
        return {"ok": True}

    route = SimpleNamespace(methods=None)

    assert _methods(route, endpoint) == ["GET", "POST"]


def test_fastapi_manifest_reads_request_json_source_when_route_metadata_missing():
    def endpoint(request):
        data = request.json
        return data

    route = SimpleNamespace(methods=None)

    assert _methods(route, endpoint) == ["GET", "POST"]


def test_fastapi_manifest_marks_dependency_routes_authenticated():
    def current_user():
        return {"user": "aayush"}

    route = SimpleNamespace(
        dependant=SimpleNamespace(dependencies=[SimpleNamespace(call=current_user)]),
        dependencies=[],
    )

    assert _auth_required(route) is True


def create_access_token(data):
    return {"token": data}


def fastapi_token_endpoint(form_data: OAuth2PasswordRequestForm = Depends()):
    return create_access_token({"sub": form_data.username})


class UserPayload(BaseModel):
    name: str


def fastapi_body_endpoint(payload: UserPayload) -> dict:
    return {"name": payload.name}


def test_fastapi_manifest_detects_auth_endpoint_from_token_signals(tmp_path):
    app = SimpleNamespace(routes=[
        SimpleNamespace(path="/token/", endpoint=fastapi_token_endpoint, name="token", methods={"POST"}, tags=[]),
    ])

    routes = extract_fastapi_routes(app)
    route = routes["/token/"]

    assert route["category"] == "auth"
    assert route["auth_action"] == "token_login"
    assert route["auth_confidence"] >= 0.8
    assert "fastapi.security.OAuth2PasswordRequestForm" in route["auth_signals"]
    assert "create_access_token" in route["auth_signals"]


def test_fastapi_manifest_detects_api_endpoint_from_response_model_and_body_model():
    app = SimpleNamespace(routes=[
        SimpleNamespace(
            path="/users/",
            endpoint=fastapi_body_endpoint,
            name="users",
            methods={"POST"},
            tags=[],
            response_model=dict,
        ),
    ])

    routes = extract_fastapi_routes(app)
    route = routes["/users/"]

    assert route["category"] == "api"
    assert route["response_type"] == "json"
    assert route["payload_type"] == "json"
    assert route["api_confidence"] >= 0.5
    assert route["request_body"] is True
    assert "response_model" in route["api_signals"]


def test_fastapi_manifest_lists_every_route_the_app_serves():
    """Compared with what FastAPI itself reports: each app's OpenAPI paths under its mount."""
    from fastapi import APIRouter

    app = FastAPI()
    items = APIRouter(prefix="/items")
    nested = APIRouter(prefix="/notes")

    @nested.get("/{note_id}")
    def read_note(note_id: int):
        return {"id": note_id}

    @items.get("/{item_id}")
    def read_item(item_id: int, verbose: bool = False):
        return {"id": item_id}

    items.include_router(nested)
    app.include_router(items, prefix="/v1")
    admin = FastAPI()

    @admin.post("/stats")
    def stats(days: int = 7):
        return {"days": days}

    inner = FastAPI()

    @inner.get("/deep")
    def deep(q: str = ""):
        return {"q": q}

    admin.mount("/inner", inner)
    app.mount("/admin", admin)

    from starlette.staticfiles import StaticFiles

    app.mount("/static", StaticFiles(directory=".", check_dir=False), name="static")

    @app.get("/health")
    def health():
        return {"ok": True}

    served = set(app.openapi()["paths"])
    served |= {"/admin" + path for path in admin.openapi()["paths"]}
    served |= {"/admin/inner" + path for path in inner.openapi()["paths"]}
    routes = extract_fastapi_routes(app)
    assert set(routes) == served == {"/health", "/v1/items/{item_id}", "/v1/items/notes/{note_id}", "/admin/stats", "/admin/inner/deep"}
    assert routes["/admin/stats"]["methods"] == ["POST"]
    assert routes["/v1/items/{item_id}"]["declared_inputs"]["inputs"] == {"verbose": "bool"}



def test_fastapi_manifest_marks_methods_it_only_infers():
    from starlette.routing import WebSocketRoute

    app = FastAPI()

    @app.post("/declared")
    def declared():
        return {"ok": True}

    async def socket(websocket):
        await websocket.accept()

    app.router.routes.append(WebSocketRoute("/socket", socket))
    routes = extract_fastapi_routes(app)
    assert "methods_inferred" not in routes["/declared"]
    # A WebSocket route has no methods of its own: the ones AIWAF lists are a guess.
    assert routes["/socket"]["methods_inferred"] is True
