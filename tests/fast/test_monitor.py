"""AIWAF_PROFILE=monitor for FastAPI lets through what it would block, and logs it."""
import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from aiwaf.core import profiles
from aiwaf.core.runtime_config import AIWAFConfig


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    monkeypatch.delenv("AIWAF_NATIVE_PIPELINE", raising=False)
    monkeypatch.delenv("AIWAF_PROFILE", raising=False)
    yield
    profiles.activate("balanced")


def statuses(tmp_path, profile, ip, **settings):
    from aiwaf.fast import AIWAF

    config = AIWAFConfig(load_from_env=False)
    config.set("exemptions.private_ips_exempted", False)
    config.set("logging_middleware.log_dir", str(tmp_path))
    config.set("path_manifest", str(tmp_path / "missing.json"))
    for key, value in settings.items():
        config.set(key, value)
    app = FastAPI()
    app.get("/ok")(lambda: {"ok": True})
    AIWAF(app, config=config, native_pipeline=False, profile=profile)
    with TestClient(app, client=(ip, 5000)) as client:
        client.headers.clear()
        return config, [client.get("/.env").status_code for _ in range(2)]


def test_monitor_lets_a_probe_through_and_logs_it(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, "aiwaf.monitor"):
        _config, codes = statuses(tmp_path, "monitor", "203.0.113.31")
    assert codes == [404, 404]
    assert "would block GET /.env from 203.0.113.31 with 403 (IPAndKeywordBlockMiddleware" in caplog.text
    assert "would add 203.0.113.31 to the blocklist" in caplog.text


def test_strict_halves_the_rate_limits_it_hasnt_been_given(tmp_path):
    config, codes = statuses(tmp_path, "strict", "203.0.113.32")
    assert codes == [403, 403]
    assert (config.get("rate_limiting.max_requests"), config.get("rate_limiting.flood_threshold")) == (10, 20)
    assert config.get("AIWAF_UUID_SCORE_ENABLED") is True
    config, _codes = statuses(tmp_path, "strict", "203.0.113.33", **{"rate_limiting.max_requests": 7})
    assert config.get("rate_limiting.max_requests") == 7


def test_responses_replaced_after_the_handler_are_undone_and_native_is_refused(tmp_path, caplog):
    import asyncio

    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request
    from starlette.responses import JSONResponse, PlainTextResponse

    from aiwaf.fast.csv_pipeline import NativeAIWAFMiddleware
    from aiwaf.fast.monitor import monitored

    class Replacing(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            await call_next(request)
            return JSONResponse({"error": "uuid"}, status_code=403)

    assert monitored(object) is object
    middleware = monitored(Replacing)(app=None)
    request = Request({"type": "http", "method": "GET", "path": "/u", "headers": [], "query_string": b"",
                       "client": ("203.0.113.34", 1)})
    original = PlainTextResponse("ok")

    async def call_next(_request):
        return original

    with caplog.at_level(logging.WARNING, "aiwaf.monitor"):
        assert asyncio.run(middleware.dispatch(request, call_next)) is original
    assert 'would block GET /u from 203.0.113.34 with 403 (Replacing: {"error":"uuid"})' in caplog.text
    profiles.activate("monitor")
    app = FastAPI()
    cfg = AIWAFConfig(load_from_env=False)
    cfg.set("AIWAF_PROFILE", "monitor")
    cfg.set("storage.data_dir", str(tmp_path / "explicit"))
    native = NativeAIWAFMiddleware(app, config={"data_dir": str(tmp_path / "explicit"), "enabled": ["rate_limit"], "exempt_paths": []}, aiwaf_config=cfg)
    assert native.diagnostics()["native"] is True
    assert native.diagnostics()["engine"] == "rust"
    assert native.diagnostics()["monitor"] is True


def test_native_monitor_replay_parity_and_shadow_isolation_in_fastapi(tmp_path, caplog):
    from aiwaf.fast import AIWAF

    def build_app(subdir, profile):
        data_dir = tmp_path / subdir
        config = AIWAFConfig(load_from_env=False)
        config.set("exemptions.private_ips_exempted", False)
        config.set("storage.backend", "csv")
        config.set("storage.data_dir", str(data_dir))
        config.set("logging_middleware.log_dir", str(data_dir / "logs"))
        config.set("path_manifest", str(tmp_path / "missing.json"))
        config.set("rate_limiting.max_requests", 2)
        config.set("rate_limiting.flood_threshold", 3)
        config.set("rate_limiting.window_seconds", 60)
        app = FastAPI()
        app.get("/ok")(lambda: {"ok": True})
        ext = AIWAF(app, config=config, profile=profile)
        return app, ext, data_dir

    with caplog.at_level(logging.INFO):
        mon_app, mon_ext, mon_dir = build_app("monitor", "monitor")
    assert mon_ext.diagnostics()["native"] is True
    assert mon_ext.diagnostics()["engine"] == "rust"
    assert mon_ext.diagnostics()["monitor"] is True
    assert "running the native pipeline for FastAPI in monitor mode" in caplog.text

    enf_app, enf_ext, _ = build_app("enforce", "balanced")
    assert enf_ext.diagnostics()["native"] is True
    assert enf_ext.diagnostics()["monitor"] is False

    requests_seq = [
        ("/ok", "203.0.113.40"),
        ("/ok?q=UNION%20SELECT%20*%20FROM%20users", "203.0.113.41"),
        ("/.env", "203.0.113.42"),
        ("/ok", "203.0.113.42"),
        ("/ok", "203.0.113.43"),
        ("/ok", "203.0.113.43"),
        ("/ok", "203.0.113.43"),
    ]

    def replay(app, capture_logs=False):
        out = []
        headers = {"user-agent": "Mozilla/5.0 Chrome/130", "accept": "*/*"}
        for path, ip in requests_seq:
            with TestClient(app, client=(ip, 5000)) as client:
                if capture_logs:
                    with caplog.at_level(logging.WARNING, "aiwaf.monitor"):
                        out.append(client.get(path, headers=headers).status_code)
                else:
                    out.append(client.get(path, headers=headers).status_code)
        return out

    caplog.clear()
    mon_codes = replay(mon_app, capture_logs=True)
    enf_codes = replay(enf_app)
    assert enf_codes == [200, 403, 403, 403, 200, 200, 429]
    assert mon_codes == [200, 200, 404, 200, 200, 200, 200]
    for path, ip, enf_code in [(p, addr, code) for (p, addr), code in zip(requests_seq, enf_codes) if code != 200]:
        route = path.split("?")[0]
        assert f"would block GET {route} from {ip} with {enf_code}" in caplog.text
    assert "would add 203.0.113.42 to the blocklist" in caplog.text
    for name in ("blocklist.csv", "blacklist.csv"):
        csv_file = mon_dir / name
        if csv_file.exists():
            assert len(csv_file.read_text(encoding="utf-8").strip().splitlines()) <= 1


def test_monitor_fallback_is_reported_in_fastapi(tmp_path, monkeypatch, caplog):
    import aiwaf_rust
    from aiwaf.fast import AIWAF

    orig_supports = aiwaf_rust.NativeCSVPipeline.supports
    monkeypatch.setattr(aiwaf_rust.NativeCSVPipeline, "supports", staticmethod(lambda f: False if f == "monitor" else orig_supports(f)))
    config = AIWAFConfig(load_from_env=False)
    config.set("exemptions.private_ips_exempted", False)
    config.set("logging_middleware.log_dir", str(tmp_path))
    config.set("path_manifest", str(tmp_path / "missing.json"))
    app = FastAPI()
    app.get("/ok")(lambda: {"ok": True})
    with caplog.at_level(logging.INFO):
        ext = AIWAF(app, config=config, profile="monitor")
    assert ext.diagnostics() == {"native": False, "engine": "python", "monitor": True}
    assert "running the regular Python middleware" in caplog.text
