"""Flask header validation: search crawlers confirmed by DNS; a User-Agent alone never blocklists."""

from flask import Flask

from aiwaf.core import crawler_verification as cv
from aiwaf.flask import blocklist_manager as bm
from aiwaf.flask.header_validation_middleware import HeaderValidationMiddleware

GOOGLEBOT = "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)"


def _app(monkeypatch, verified_ips):
    cv.clear_cache()
    monkeypatch.setattr(cv, "_confirm_by_dns", lambda ip, domains: ip in verified_ips)
    blocked = []
    monkeypatch.setattr(bm, "add_ip_blocklist", lambda ip, reason=None, extended_request_info=None: blocked.append(ip))
    app = Flask(__name__)
    app.config["TESTING"] = True
    HeaderValidationMiddleware(app)

    @app.route("/page")
    def page():
        return "ok"

    return app, blocked


def test_a_confirmed_crawler_passes_and_a_fake_one_is_refused_not_blocklisted(monkeypatch):
    app, blocked = _app(monkeypatch, {"66.249.66.1"})
    with app.test_client() as client:
        # A real crawler sends few headers; once confirmed it skips the header checks.
        ok = client.get("/page", headers={"User-Agent": GOOGLEBOT}, environ_base={"REMOTE_ADDR": "66.249.66.1"})
        assert ok.status_code == 200
        fake = client.get("/page", headers={"User-Agent": GOOGLEBOT, "Accept": "text/html"},
                          environ_base={"REMOTE_ADDR": "203.0.113.9"})
        assert fake.status_code == 403
        script = client.get("/page", headers={"User-Agent": "curl/8.4.0", "Accept": "*/*"},
                            environ_base={"REMOTE_ADDR": "203.0.113.10"})
        assert script.status_code == 403
    assert blocked == [], "a User-Agent alone doesn't blocklist"
    cv.clear_cache()


def test_verification_can_be_turned_off(monkeypatch):
    app, _ = _app(monkeypatch, set())
    app.config["AIWAF_VERIFY_CRAWLERS"] = False
    with app.test_client() as client:
        resp = client.get("/page", headers={"User-Agent": GOOGLEBOT, "Accept": "text/html", "Accept-Language": "en",
                                            "Accept-Encoding": "gzip"},
                          environ_base={"REMOTE_ADDR": "203.0.113.9"})
        assert resp.status_code == 200
    cv.clear_cache()
