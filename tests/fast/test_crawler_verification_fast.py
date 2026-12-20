"""FastAPI header validation: search crawlers confirmed by DNS; a User-Agent alone never blocklists."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from aiwaf.core import crawler_verification as cv
from aiwaf.fast.middleware.header_validation import HeaderValidationMiddleware

GOOGLEBOT = "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)"


def _client(monkeypatch, verified_ips, ip, **options):
    cv.clear_cache()
    monkeypatch.setattr(cv, "_confirm_by_dns", lambda addr, domains: addr in verified_ips)
    monkeypatch.setattr("aiwaf.fast.middleware.header_validation.get_ip", lambda request: ip)
    blocked = []
    monkeypatch.setattr("aiwaf.fast.middleware.header_validation.BlocklistManager.block",
                        lambda addr, reason, extended_request_info=None: blocked.append(addr))
    app = FastAPI()

    @app.get("/page")
    async def page():
        return {"ok": True}

    app.add_middleware(HeaderValidationMiddleware, block_suspicious=True, **options)
    return TestClient(app), blocked


def test_a_confirmed_crawler_passes(monkeypatch):
    client, blocked = _client(monkeypatch, {"66.249.66.1"}, "66.249.66.1")
    assert client.get("/page", headers={"user-agent": GOOGLEBOT}).status_code == 200
    cv.clear_cache()


def test_a_fake_crawler_and_a_script_are_refused_not_blocklisted(monkeypatch):
    client, blocked = _client(monkeypatch, {"66.249.66.1"}, "203.0.113.9")
    assert client.get("/page", headers={"user-agent": GOOGLEBOT, "accept": "text/html"}).status_code == 403
    assert client.get("/page", headers={"user-agent": "curl/8.4.0", "accept": "*/*"}).status_code == 403
    assert blocked == []
    cv.clear_cache()


def test_trusting_listed_bots_skips_the_dns_check(monkeypatch):
    client, _ = _client(monkeypatch, set(), "203.0.113.9", trust_legitimate_bots=True)
    headers = {"user-agent": GOOGLEBOT, "accept": "text/html", "accept-language": "en", "accept-encoding": "gzip"}
    assert client.get("/page", headers=headers).status_code == 200
    cv.clear_cache()
