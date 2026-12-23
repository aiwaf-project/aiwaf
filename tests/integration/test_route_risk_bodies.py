"""The route checks read a body as the application does, whatever the general check's mode is."""
import json

import pytest

flask = pytest.importorskip("flask")
pytest.importorskip("fastapi")
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from flask import Flask
from starlette.middleware.base import BaseHTTPMiddleware

from aiwaf.core.csv_pipeline import CSVPipeline, environ_headers
from aiwaf.core.route_risks import observer_for
from aiwaf.core.sql_injection import SQLInjectionPolicy, inspect_asgi_request, inspect_wsgi_request

JSON, FORM = "application/json", "application/x-www-form-urlencoded"
ATTACK = '{"id":"../../etc/passwd"}'
BODIES = [
    (JSON, ATTACK.encode()), (JSON, ATTACK.encode("utf-16")), (JSON, ATTACK.encode("utf-16-le")), (JSON, b"\xef\xbb\xbf" + ATTACK.encode()),
    (FORM, b"id=../../etc/passwd"), (FORM, b"{=1&id=../../etc/passwd"), (FORM, b"[=1&id=../../etc/passwd"),
    (FORM, b'{"q":"&id=../../etc/passwd&"}'),
]


@pytest.fixture
def manifest(tmp_path):
    file = tmp_path / "paths.json"
    file.write_text(json.dumps({"routes": {"/c": {"view": "c", "injection_risks": [{"sink": "path", "input": "id", "confidence": "high"}]}}}))
    return str(file)


@pytest.mark.parametrize("mode", ["block", "off"])
@pytest.mark.parametrize("content_type,body", BODIES)
def test_wsgi(manifest, mode, content_type, body):
    with Flask(__name__).test_request_context("/c", method="POST", data=body, content_type=content_type) as context:
        observer = observer_for("block", manifest, "/c", "POST")
        assert inspect_wsgi_request(context.request, SQLInjectionPolicy(mode), observer=observer).rule == "path_traversal"
        assert context.request.get_data() == body


@pytest.mark.parametrize("mode", ["block", "off"])
@pytest.mark.parametrize("content_type,body", BODIES)
def test_asgi(manifest, mode, content_type, body):
    app, found = FastAPI(), []

    async def check(request, call_next):
        found.append(await inspect_asgi_request(request, SQLInjectionPolicy(mode), observer=observer_for("block", manifest, "/c", "POST")))
        return await call_next(request)

    app.add_middleware(BaseHTTPMiddleware, dispatch=check)

    @app.post("/c")
    async def view(request: Request):
        return len(await request.body())

    assert TestClient(app).post("/c", content=body, headers={"content-type": content_type}).json() == len(body)
    assert found[0].rule == "path_traversal"


def test_off_checks_nothing_else(manifest):
    observer = observer_for("block", manifest, "/c", "POST")
    for content_type, body in [(JSON, b'{"q":"1\' OR 1=1--"}'), (JSON, b"[" * 70_000), (f"{FORM}; charset=utf-7", b"q=1"),
                               ("multipart/form-data; boundary=b", b"--b\r\nbroken"), (FORM, b"q=" + b"a" * 70_000)]:
        with Flask(__name__).test_request_context("/c", method="POST", data=body, content_type=content_type) as context:
            assert inspect_wsgi_request(context.request, SQLInjectionPolicy("off"), observer=observer) is None
            assert context.request.stream.read() == body


@pytest.mark.parametrize("content_type,body", BODIES)
def test_native_mode_with_the_general_check_off(manifest, tmp_path, content_type, body):
    pipeline = CSVPipeline({"data_dir": str(tmp_path), "sql_mode": "off", "manifest_path": manifest})
    with Flask(__name__).test_request_context("/c", method="POST", data=body, content_type=content_type) as context:
        query, read, exhausted = pipeline.capture_wsgi(context.request)
        assert not exhausted
        assert pipeline._route("/c", "POST", None, query, read, content_type)[2] == "path_traversal"
        if content_type == FORM and body.startswith(b'{"'):
            assert pipeline._route("/c", "POST", None, query, read, JSON)[2] is None


ODD = [
    (FORM, b"<=1&q=1&role=admin"), (FORM, b"-=1&q=1&role=admin"), (FORM, b"q=\xff&role=admin"), (FORM, b"--b\r\n\r\n&role=admin"),
    (JSON, b'{"role": "admin", "q": NaN}'), (JSON, b'{"role": 1e999}'), (JSON, b'{"role": "a", "q": "\\ud800"}'),
    ("application/x-ndjson", b'{"q": "a"}\n{"role": "b"}'), (FORM, b"q=1&role=admin"),
    (FORM, b'{"q": "&role=admin&"}'), (FORM, b'{"role": "a&b"}'), (FORM, b'["&role=admin&"]'),
]


@pytest.fixture
def strict(tmp_path):
    file = tmp_path / "strict.json"
    file.write_text(json.dumps({"routes": {"/s": {"view": "s", "inputs": {"q": "text", "page": "int"}, "inputs_complete": True}}}))
    return str(file)


@pytest.mark.parametrize("mode", ["block", "off"])
@pytest.mark.parametrize("content_type,body", ODD)
def test_strict_inputs_read_odd_bodies(strict, mode, content_type, body):
    def observer():
        return observer_for("block", strict, "/s", "POST", schema_mode="enforce", strict="1")

    with Flask(__name__).test_request_context("/s", method="POST", data=body, content_type=content_type) as context:
        assert inspect_wsgi_request(context.request, SQLInjectionPolicy(mode), observer=observer()).rule == "schema_unexpected_input"
        assert context.request.get_data() == body
    app, found = FastAPI(), []

    async def check(request, call_next):
        found.append(await inspect_asgi_request(request, SQLInjectionPolicy(mode), observer=observer()))
        return await call_next(request)

    app.add_middleware(BaseHTTPMiddleware, dispatch=check)
    TestClient(app).post("/s", content=body, headers={"content-type": content_type})
    assert found[0].rule == "schema_unexpected_input"


@pytest.mark.parametrize("mode", ["block", "off"])
def test_strict_inputs_leave_ordinary_bodies(strict, mode):
    observer = observer_for("block", strict, "/s", "POST", schema_mode="enforce", strict="1")
    for content_type, body in [(FORM, b"q=1&page=2"), (FORM, b'{"q": "a"}'), (FORM, b'{"q": "R&D & more"}'), (JSON, b'{"q": "&role=admin"}'), (JSON, b'{"q": NaN}'), ("text/xml", b'<a b="1">x</a>')]:
        with Flask(__name__).test_request_context("/s", method="POST", data=body, content_type=content_type) as context:
            assert inspect_wsgi_request(context.request, SQLInjectionPolicy(mode), observer=observer) is None, body


@pytest.mark.parametrize("mode", ["block", "off"])
@pytest.mark.parametrize("content_type,body", ODD)
def test_native_mode_reviews_odd_bodies(strict, tmp_path, mode, content_type, body):
    pipeline = CSVPipeline({"data_dir": str(tmp_path), "sql_mode": mode, "manifest_path": strict, "enabled": ["ip_keyword_block"],
                            "learning": False, "route_schema_mode": "enforce", "strict_inputs": True})
    with Flask(__name__).test_request_context("/s", method="POST", data=body, content_type=content_type) as context:
        query, read, exhausted = pipeline.capture_wsgi(context.request)
    _, status, payload = pipeline.begin(ip="203.0.113.9", path="/s", method="POST", headers=environ_headers({"Content-Type": content_type}), query=query,
                                        body=read, exhausted=exhausted, exists=True, methods={"POST"})
    assert (status, json.loads(payload)) == (403, {"error": "schema_unexpected_input"})


def test_every_json_record_is_checked(manifest):
    body = ATTACK.encode() + b'\n{"id":"b"}'
    for sent in (body, b'{"id":"b"}\n' + ATTACK.encode()):
        with Flask(__name__).test_request_context("/c", method="POST", data=sent, content_type="application/x-ndjson") as context:
            observer = observer_for("block", manifest, "/c", "POST")
            assert inspect_wsgi_request(context.request, SQLInjectionPolicy("block"), observer=observer).rule == "path_traversal"


@pytest.mark.parametrize("prefix,mounted", [("/app", False), ("", True), ("/app", True)])
@pytest.mark.parametrize("listed", ["/c", "/api/c"])
@pytest.mark.parametrize("use_native", [False, True])
def test_a_fastapi_app_under_a_prefix(tmp_path, prefix, mounted, listed, use_native):
    from aiwaf.fast.csv_pipeline import NativeAIWAFMiddleware
    from aiwaf.fast.middleware.ip_and_keyword_block_middleware import IPAndKeywordBlockMiddleware

    if listed == "/api/c" and not mounted:
        pytest.skip("no mount")
    file = tmp_path / "paths.json"
    file.write_text(json.dumps({"routes": {listed: {"view": "c", "inputs": {"id": "text"}, "inputs_complete": True, "injection_risks": [
        {"sink": "path", "input": "id", "confidence": "high"}]}}}))
    app = FastAPI()
    if use_native:
        app.add_middleware(NativeAIWAFMiddleware, config={
            "data_dir": str(tmp_path / "data"), "manifest_path": str(file), "enabled": ["ip_keyword_block"], "learning": False,
            "route_schema_mode": "enforce", "strict_inputs": True})
    else:
        app.add_middleware(IPAndKeywordBlockMiddleware)
        app.state.aiwaf_config = {"AIWAF_PATH_MANIFEST": str(file), "AIWAF_ROUTE_SCHEMA_MODE": "enforce", "AIWAF_STRICT_INPUTS": True}

    @app.get("/c")
    def view():
        return "ok"

    served = app
    if mounted:
        served = FastAPI()
        served.mount("/api", app)
    client = TestClient(served, client=("203.0.113.7", 5), root_path=prefix)
    url = prefix + ("/api/c" if mounted else "/c")
    assert client.get(url + "?id=../../etc/passwd").json() == {"error": "path_traversal"}
    assert client.get(url + "?role=admin").json() == {"error": "schema_unexpected_input"}
    assert client.get(url + "?id=a").json() == "ok"


def test_the_general_checks_monitor_mode_leaves_strict_inputs_on(strict, tmp_path):
    observer = observer_for("block", strict, "/s", "POST", schema_mode="enforce", strict="1")
    pipeline = CSVPipeline({"data_dir": str(tmp_path), "sql_mode": "monitor", "manifest_path": strict, "enabled": ["ip_keyword_block"],
                            "learning": False, "route_schema_mode": "enforce", "strict_inputs": True})
    attack = {"Cookie": "a=1' UNION SELECT password FROM users--"}
    multipart = "multipart/form-data; boundary=b"
    for content_type, body, headers, rule in [
        (FORM, b"q=1&role=admin", {}, "schema_unexpected_input"), (FORM, b"page=x", {}, "schema_type_mismatch"),
        (FORM, b"q=1&role=admin", attack, "schema_unexpected_input"), (FORM, b"q=1", attack, None),
        (multipart, b'--b\r\nContent-Disposition: form-data; name="role"\r\n\r\na\r\n--b--\r\n', {}, "schema_unexpected_input"),
        (FORM, b"page=1&q=1' UNION SELECT password FROM users--", {}, None),
    ]:
        with Flask(__name__).test_request_context("/s", method="POST", data=body, content_type=content_type, headers=headers) as context:
            found = inspect_wsgi_request(context.request, SQLInjectionPolicy("monitor"), observer=observer)
            assert (found and found.rule) == rule, body
        with Flask(__name__).test_request_context("/s", method="POST", data=body, content_type=content_type, headers=headers) as context:
            query, read, exhausted = pipeline.capture_wsgi(context.request)
        _, status, payload = pipeline.begin(ip="203.0.113.9", path="/s", method="POST", headers=environ_headers({"Content-Type": content_type, **headers}),
                                            query=query, body=read, exhausted=exhausted, exists=True, methods={"POST"})
        assert (status, status and json.loads(payload)["error"]) == ((403, rule) if rule else (0, 0)), body


def test_typed_json_may_hold_a_url(tmp_path):
    file = tmp_path / "paths.json"
    file.write_text(json.dumps({"routes": {"/c": {"view": "c", "injection_risks": [{"sink": "ssrf", "input": "url", "confidence": "high"}]}}}))
    body = b'{"text":"https://a.com/?x=1&url=http://localhost:3000/"}'
    for mode in ("block", "off"):
        for content_type, rule in ((JSON, None), (FORM, "ssrf_internal_host")):
            with Flask(__name__).test_request_context("/c", method="POST", data=body, content_type=content_type) as context:
                found = inspect_wsgi_request(context.request, SQLInjectionPolicy(mode), observer=observer_for("block", str(file), "/c", "POST"))
                assert (found and found.rule) == rule
