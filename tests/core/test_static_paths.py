from types import SimpleNamespace

import pytest

from aiwaf.core.static_paths import (_prefix, django_static_prefixes, flask_static_prefixes, starlette_static_prefixes,
                                     under_static)


@pytest.mark.parametrize("raw,expected", [
    ("/static/", "/static/"), ("static/", "/static/"), ("/Static", "/Static/"),
    ("/static/<path:filename>", "/static/"), ("/files/{path:path}", "/files/"),
    ("/", ""), ("", ""), (None, ""), ("https://cdn.example.com/static/", ""), ("//cdn.example.com/s/", ""),
])
def test_a_folder_is_read_as_a_whole_segment_prefix(raw, expected):
    assert _prefix(raw) == expected


def test_a_folder_matches_by_exact_case():
    assert under_static("/assets/app.js", ["/assets/"])
    assert not under_static("/ASSETS/app.js", ["/assets/"])
    assert not under_static("/assets", ["/assets/"])
    assert not under_static("/assetsx/a", ["/assets/"])


def test_fastapi_mount_in_another_case_reaches_other_routes_and_is_checked(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from starlette.requests import Request
    from starlette.staticfiles import StaticFiles
    from aiwaf.core.runtime_utils import is_exempt

    app = FastAPI()
    app.mount("/assets", StaticFiles(directory=str(tmp_path)))
    app.get("/{page:path}")(lambda page: page)

    def exempt(path):
        return is_exempt(Request({"type": "http", "path": path, "app": app, "headers": [], "query_string": b""}), set())
    assert exempt("/assets/app.js")
    assert not exempt("/ASSETS/app.js")


def test_fastapi_mount_after_a_route_that_answers_under_it_is_not_exempt(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from starlette.staticfiles import StaticFiles

    app = FastAPI()
    app.get("/{page:path}")(lambda page: page)
    app.mount("/assets", StaticFiles(directory=str(tmp_path)))
    assert starlette_static_prefixes(app) == []
    deep = FastAPI()
    deep.get("/{section}/{item}/edit")(lambda section, item: item)
    deep.mount("/assets", StaticFiles(directory=str(tmp_path)))
    assert starlette_static_prefixes(deep) == []
    unrelated = FastAPI()
    unrelated.get("/users/{item}")(lambda item: item)
    unrelated.mount("/assets", StaticFiles(directory=str(tmp_path)))
    assert starlette_static_prefixes(unrelated) == ["/assets/"]
    later = FastAPI()
    later.mount("/assets", StaticFiles(directory=str(tmp_path)))
    later.get("/{page:path}")(lambda page: page)
    assert starlette_static_prefixes(later) == ["/assets/"]


def test_a_registered_convertor_that_matches_slashes_spans_segments(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from starlette.convertors import Convertor, register_url_convertor
    from starlette.staticfiles import StaticFiles

    class Anything(Convertor):
        regex = ".+"

        def convert(self, value):
            return value

        def to_string(self, value):
            return value
    from starlette.convertors import CONVERTOR_TYPES
    register_url_convertor("aiwaf_test_anything", Anything())
    try:
        app = FastAPI()
        app.get("/{page:aiwaf_test_anything}")(lambda page: page)
        app.mount("/assets", StaticFiles(directory=str(tmp_path)))
        assert starlette_static_prefixes(app) == []
    finally:
        CONVERTOR_TYPES.pop("aiwaf_test_anything", None)  # registered convertors are global


def test_fastapi_header_check_skips_only_the_apps_static_mounts(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from starlette.requests import Request
    from starlette.staticfiles import StaticFiles
    from aiwaf.fast.middleware.header_validation import HeaderValidationMiddleware

    app = FastAPI()
    app.mount("/assets", StaticFiles(directory=str(tmp_path)))
    middleware = HeaderValidationMiddleware(app)

    def static(path):
        return middleware._is_static_request(Request({"type": "http", "path": path, "app": app, "headers": [],
                                                      "query_string": b""}))
    assert static("/assets/app.css")
    # A file extension, a fixed folder or another case may be any route of the app.
    assert not static("/api/export/report.js")
    assert not static("/static/app.css")
    assert not static("/ASSETS/app.css")


def test_flask_view_merely_named_static_is_not_a_folder():
    flask = pytest.importorskip("flask")
    app = flask.Flask(__name__, static_folder=None)
    bp = flask.Blueprint("files", __name__)

    @bp.route("/files/<path:name>")
    def static(name):
        return name
    app.register_blueprint(bp)
    assert flask_static_prefixes(app) == []


def test_django_uses_static_and_media_urls_on_this_site():
    settings = SimpleNamespace(STATIC_URL="static/", MEDIA_URL="https://cdn.example.com/media/")
    assert django_static_prefixes(settings) == ["/static/"]
    assert django_static_prefixes(SimpleNamespace(STATIC_URL="/s/", MEDIA_URL="/media/")) == ["/media/", "/s/"]
    assert django_static_prefixes(SimpleNamespace(STATIC_URL="/s/", AIWAF_EXEMPT_STATIC=False)) == []


def test_flask_uses_the_app_and_blueprint_static_folders():
    flask = pytest.importorskip("flask")
    app = flask.Flask(__name__)
    bp = flask.Blueprint("docs", __name__, static_folder="static", static_url_path="/assets")
    app.register_blueprint(bp, url_prefix="/docs")
    app.add_url_rule("/users/<name>", "user", lambda name: name)
    assert flask_static_prefixes(app) == ["/docs/assets/", "/static/"]


def test_flask_leaves_out_a_folder_another_route_sits_under():
    flask = pytest.importorskip("flask")
    app = flask.Flask(__name__)
    app.add_url_rule("/static/admin/<name>", "admin", lambda name: name)
    assert flask_static_prefixes(app) == []
    other = flask.Flask(__name__)
    other.config["AIWAF_EXEMPT_STATIC"] = False
    assert flask_static_prefixes(other) == []


def test_fastapi_uses_static_files_mounts(tmp_path):
    fastapi = pytest.importorskip("fastapi")
    from starlette.staticfiles import StaticFiles

    app = fastapi.FastAPI()
    app.mount("/assets", StaticFiles(directory=str(tmp_path)))
    app.mount("/", StaticFiles(directory=str(tmp_path)))
    app.get("/users/{name}")(lambda name: name)
    assert starlette_static_prefixes(app) == ["/assets/"]
    # A route added later is seen: the folder it sits under stops being exempt.
    app.get("/assets/admin")(lambda: "")
    assert starlette_static_prefixes(app) == []


def test_fastapi_requests_under_a_static_mount_are_exempt_and_others_are_not(tmp_path):
    fastapi = pytest.importorskip("fastapi")
    from starlette.requests import Request
    from starlette.staticfiles import StaticFiles
    from aiwaf.core.runtime_utils import is_exempt

    app = fastapi.FastAPI()
    app.mount("/assets", StaticFiles(directory=str(tmp_path)))
    request = lambda path: Request({"type": "http", "path": path, "app": app, "headers": [], "query_string": b""})
    assert is_exempt(request("/assets/app.js"), set())
    assert not is_exempt(request("/users/a.js"), set())
    app.state.aiwaf_exempt_static = False
    assert not is_exempt(request("/assets/app.js"), set())


BROWSER = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/130 Safari/537.36", "Accept": "text/css",
           "Accept-Language": "en", "Accept-Encoding": "gzip", "Connection": "keep-alive"}
LIMITS = {"rate_max": 5, "rate_flood": 10, "rate_window": 60}


def test_native_fastapi_lets_its_static_mounts_through(tmp_path):
    pytest.importorskip("aiwaf_rust")
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from fastapi.staticfiles import StaticFiles
    from starlette.testclient import TestClient
    from aiwaf.fast.csv_pipeline import NativeAIWAFMiddleware

    (tmp_path / "static").mkdir()
    (tmp_path / "static" / "a.css").write_text("x")
    app = FastAPI()
    app.mount("/static", StaticFiles(directory=str(tmp_path / "static")))
    app.add_middleware(NativeAIWAFMiddleware, config={"data_dir": str(tmp_path), **LIMITS})
    client = TestClient(app)
    # A page's assets don't count against the visitor: no 429, no block.
    assert {client.get("/static/a.css", headers=BROWSER).status_code for _ in range(15)} == {200}
    # Another case isn't the mount.
    assert {client.get("/STATIC/a.css", headers=BROWSER).status_code for _ in range(15)} >= {429}


def test_native_flask_lets_its_static_folder_through(tmp_path):
    pytest.importorskip("aiwaf_rust")
    flask = pytest.importorskip("flask")
    from aiwaf.flask.csv_pipeline import NativeAIWAF

    (tmp_path / "static").mkdir()
    (tmp_path / "static" / "a.css").write_text("x")
    app = flask.Flask(__name__, static_folder=str(tmp_path / "static"))
    NativeAIWAF(app, config={"data_dir": str(tmp_path), **LIMITS})
    client = app.test_client()
    assert {client.get("/static/a.css", headers=BROWSER).status_code for _ in range(15)} == {200}
    assert {client.get("/STATIC/a.css", headers=BROWSER).status_code for _ in range(15)} >= {429}
