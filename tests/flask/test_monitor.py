"""AIWAF_PROFILE=monitor for Flask lets through what it would block, and logs it."""
import logging

import pytest
from flask import Flask
from flask.testing import FlaskClient

from aiwaf.core import profiles


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    monkeypatch.delenv("AIWAF_NATIVE_PIPELINE", raising=False)
    monkeypatch.delenv("AIWAF_PROFILE", raising=False)
    yield
    profiles.activate("balanced")


def app_for(tmp_path, profile, **config):
    from aiwaf.flask import AIWAF

    app = Flask(__name__)
    app.config.update(AIWAF_PROFILE=profile, AIWAF_DATA_DIR=str(tmp_path), AIWAF_EXEMPT_IPS=[],
                      AIWAF_LOG_DIR=str(tmp_path), **config)

    @app.route("/ok")
    def ok():
        return "ok"

    AIWAF(app, native_pipeline=False)
    return app


def get(app, path, ip):
    return FlaskClient.open(app.test_client(), path, environ_base={"REMOTE_ADDR": ip}).status_code


def test_monitor_lets_a_probe_through_and_logs_it(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, "aiwaf.monitor"):
        app = app_for(tmp_path, "monitor")
        assert [get(app, "/.env", "203.0.113.21") for _ in range(2)] == [404, 404]
    assert "would block GET /.env from 203.0.113.21 with 403 (IPAndKeywordBlockMiddleware" in caplog.text
    assert "would add 203.0.113.21 to the blocklist" in caplog.text


def test_strict_halves_flasks_rate_limits_and_still_blocks(tmp_path):
    app = app_for(tmp_path, "strict")
    assert (app.config["AIWAF_RATE_MAX"], app.config["AIWAF_RATE_FLOOD"]) == (10, 20)
    assert get(app, "/.env", "203.0.113.22") == 403
    assert app_for(tmp_path, "strict", AIWAF_RATE_MAX=7).config["AIWAF_RATE_MAX"] == 7


def test_after_request_blocks_are_undone_and_explicit_native_monitor_runs(tmp_path, caplog):
    from aiwaf.flask.csv_pipeline import NativeAIWAF
    from aiwaf.flask.monitor import _monitor_after, _monitor_before

    app = Flask(__name__)
    with app.test_request_context("/x"):
        original = app.response_class("fine", 200)
        blocked = app.response_class("no", 403)
        with caplog.at_level(logging.WARNING, "aiwaf.monitor"):
            assert _monitor_after(lambda response: blocked, "UUID")(original) is original
            assert _monitor_after(lambda response: response, "UUID")(original) is original
            assert _monitor_before(lambda: ("blocked", 429), "Rate")() is None
            assert _monitor_before(lambda: None, "Rate")() is None
        assert "with 403 (UUID: no)" in caplog.text and "with 429 (Rate: blocked)" in caplog.text

        def redirect():
            from werkzeug.exceptions import HTTPException
            error = HTTPException()
            error.code = 302
            raise error
        with pytest.raises(Exception):
            _monitor_before(redirect, "Rate")()
    app.config["AIWAF_PROFILE"] = "monitor"
    app.config["AIWAF_DATA_DIR"] = str(tmp_path / "explicit")
    native = NativeAIWAF(app, {"data_dir": str(tmp_path / "explicit"), "enabled": ["rate_limit"], "exempt_paths": []})
    assert native.diagnostics()["native"] is True
    assert native.diagnostics()["engine"] == "rust"
    assert native.diagnostics()["monitor"] is True


def test_native_monitor_replay_parity_and_shadow_isolation_in_flask(tmp_path, caplog):
    from aiwaf.flask import AIWAF

    def build_app(subdir, profile):
        data_dir = tmp_path / subdir
        app = Flask(__name__)
        app.config.update(
            AIWAF_PROFILE=profile,
            AIWAF_DATA_DIR=str(data_dir),
            AIWAF_LOG_DIR=str(data_dir / "logs"),
            AIWAF_EXEMPT_IPS=[],
            AIWAF_RATE_MAX=2,
            AIWAF_RATE_FLOOD=3,
            AIWAF_RATE_WINDOW=60,
        )

        @app.route("/ok")
        def ok():
            return "ok"

        with app.app_context():
            ext = AIWAF(app)
        return app, ext, data_dir

    with caplog.at_level(logging.INFO):
        mon_app, mon_ext, mon_dir = build_app("monitor", "monitor")
    assert mon_ext.diagnostics()["native"] is True
    assert mon_ext.diagnostics()["engine"] == "rust"
    assert mon_ext.diagnostics()["monitor"] is True
    assert "running the native pipeline for Flask in monitor mode" in caplog.text

    enf_app, enf_ext, _ = build_app("enforce", "balanced")
    assert enf_ext.diagnostics()["native"] is True
    assert enf_ext.diagnostics()["monitor"] is False

    requests_seq = [
        ("/ok", "198.51.100.10"),
        ("/ok?q=UNION%20SELECT%20*%20FROM%20users", "198.51.100.11"),
        ("/.env", "198.51.100.12"),
        ("/ok", "198.51.100.12"),  # shadow blocklist in monitor vs live blocklist in enforce
        ("/ok", "198.51.100.13"),
        ("/ok", "198.51.100.13"),
        ("/ok", "198.51.100.13"),  # 3rd request hits rate_max=2
    ]
    caplog.clear()
    with caplog.at_level(logging.WARNING, "aiwaf.monitor"):
        mon_codes = [get(mon_app, path, ip) for path, ip in requests_seq]
    enf_codes = [get(enf_app, path, ip) for path, ip in requests_seq]

    assert enf_codes == [200, 403, 403, 403, 200, 200, 429]
    assert mon_codes == [200, 200, 404, 200, 200, 200, 200]
    for path, ip, enf_code in [(p, addr, code) for (p, addr), code in zip(requests_seq, enf_codes) if code != 200]:
        route = path.split("?")[0]
        assert f"would block GET {route} from {ip} with {enf_code}" in caplog.text
    assert "would add 198.51.100.12 to the blocklist" in caplog.text
    # Live blocklist CSV must stay empty in monitor mode.
    for name in ("blocklist.csv", "blacklist.csv"):
        csv_file = mon_dir / name
        if csv_file.exists():
            assert len(csv_file.read_text(encoding="utf-8").strip().splitlines()) <= 1


def test_monitor_fallback_is_reported_in_flask(tmp_path, monkeypatch, caplog):
    import aiwaf_rust
    from aiwaf.flask import AIWAF

    orig_supports = aiwaf_rust.NativeCSVPipeline.supports
    monkeypatch.setattr(aiwaf_rust.NativeCSVPipeline, "supports", staticmethod(lambda f: False if f == "monitor" else orig_supports(f)))
    app = Flask(__name__)
    app.config.update(AIWAF_PROFILE="monitor", AIWAF_DATA_DIR=str(tmp_path), AIWAF_LOG_DIR=str(tmp_path), AIWAF_EXEMPT_IPS=[])

    @app.route("/ok")
    def ok():
        return "ok"

    with caplog.at_level(logging.INFO), app.app_context():
        ext = AIWAF(app)
    assert ext.diagnostics() == {"native": False, "engine": "python", "monitor": True}
    assert "running the regular Python middleware" in caplog.text
