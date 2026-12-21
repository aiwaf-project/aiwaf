"""FastAPI header validation: search crawlers confirmed by DNS; a User-Agent alone never blocklists."""

import threading

import pytest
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


def test_a_listed_ai_bot_passes_when_allowed(monkeypatch):
    def status(name, bot, **options):
        ip = next(b for b in cv._registry()["bots"] if b["id"] == bot)["ranges"][0].split("/")[0]
        client, _ = _client(monkeypatch, set(), ip, **options)
        return client.get("/page", headers={"User-Agent": f"Mozilla/5.0 (compatible; {name}/1.0)"}).status_code

    assert status("OAI-SearchBot", "oai-searchbot") == 200
    assert status("OAI-SearchBot", "oai-searchbot", custom_suspicious_patterns=["searchbot"]) == 403
    assert status("GPTBot", "gptbot") == 403
    assert status("GPTBot", "gptbot", allowed_bots=["gptbot"]) == 200


def test_the_lists_are_refreshed_only_when_turned_on(tmp_path, monkeypatch):
    from aiwaf.core.runtime_fastapi import AIWAF

    checked = []
    monkeypatch.setattr(cv, "_check_lists", lambda path, *args: checked.append(path))
    for refresh in (False, True):
        app = FastAPI()
        AIWAF(app, middlewares=["header_validation"], native_pipeline=False, storage={"data_dir": str(tmp_path)},
              header_validation={"enabled": True, "bot_list_refresh": refresh})
        with TestClient(app, client=("203.0.113.9", 1)) as client:
            client.get("/page", headers={"User-Agent": "Mozilla/5.0 (compatible; OAI-SearchBot/1.0)"})
        assert checked == ([str(tmp_path / "bot_lists.json")] if refresh else [])


@pytest.mark.parametrize("native", [False, True], ids=["regular", "native"])
def test_a_slow_dns_lookup_does_not_hold_up_the_event_loop(tmp_path, monkeypatch, native):
    from aiwaf.core.runtime_fastapi import AIWAF

    threads = []
    monkeypatch.setattr(cv, "_confirm_by_dns", lambda ip, domains: threads.append(threading.current_thread()) or False)
    cv.clear_cache()
    loop = []
    app = FastAPI()

    @app.get("/page")
    async def page():
        loop.append(threading.current_thread())
        return {"ok": True}

    AIWAF(app, middlewares=["header_validation"], native_pipeline=native, storage={"data_dir": str(tmp_path)},
          header_validation={"enabled": True})
    browser = {"user-agent": "Mozilla/5.0 Chrome/131.0", "accept": "text/html", "accept-language": "en", "accept-encoding": "gzip"}
    try:
        with TestClient(app, client=("8.8.4.4", 1)) as client:
            assert client.get("/page", headers=browser).status_code == 200
            assert client.get("/page", headers={**browser, "user-agent": GOOGLEBOT}).status_code == 403
    finally:
        cv.clear_cache()
    assert len(threads) == 1 and threads[0] is not loop[0]


def test_a_pattern_added_at_run_time_refuses_an_allowed_bot():
    from aiwaf.fast.middleware.header_validation import HeaderValidationMiddleware

    app = FastAPI()

    @app.get("/page")
    async def page():
        return {"ok": True}

    ip = next(bot for bot in cv._registry()["bots"] if bot["id"] == "oai-searchbot")["ranges"][0].split("/")[0]
    middleware = HeaderValidationMiddleware(app)
    with TestClient(middleware, client=(ip, 1)) as client:
        def status():
            return client.get("/page", headers={"user-agent": "Mozilla/5.0 (compatible; OAI-SearchBot/1.0)"}).status_code

        assert status() == 200
        middleware.add_suspicious_pattern("searchbot")
        assert status() == 403
        middleware.remove_suspicious_pattern("searchbot")
        assert status() == 200
    middleware.add_suspicious_pattern("searchbot")
    assert "searchbot" not in HeaderValidationMiddleware(app).suspicious_patterns, "other apps keep their own"


@pytest.mark.parametrize("native", [True, False], ids=["native", "regular"])
def test_slow_dns_lookups_leave_threads_for_the_apps_endpoints(tmp_path, monkeypatch, native):
    import anyio
    import httpx

    from aiwaf.core.runtime_fastapi import AIWAF
    from aiwaf.fast.dns_threads import MAX_LOOKUPS, MAX_THREADS

    release, lookups = threading.Event(), []

    def slow(ip, domains):
        lookups.append(ip)
        release.wait(20)
        return False

    monkeypatch.setattr(cv, "_confirm_by_dns", slow)
    cv.clear_cache()
    app = FastAPI()

    @app.get("/page")
    def page():
        return {"ok": True}

    @app.get("/health")
    def health():
        return {"ok": True}

    AIWAF(app, middlewares=["header_validation"], native_pipeline=native, storage={"data_dir": str(tmp_path)},
          header_validation={"enabled": True, "exempt_paths": ["/health"]})
    browser = {"user-agent": "Mozilla/5.0 Chrome/131.0", "accept": "text/html", "accept-language": "en", "accept-encoding": "gzip"}
    statuses, shared = [], []

    async def get(ip, agent, path="/page"):
        transport = httpx.ASGITransport(app=app, client=(ip, 1))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return (await client.get(path, headers={**browser, "user-agent": agent})).status_code

    async def crawl(ip, found):
        found.append(await get(ip, GOOGLEBOT))

    async def main():
        async with anyio.create_task_group() as group:
            for _ in range(50):  # one address takes one thread
                group.start_soon(crawl, "8.8.4.1", shared)
            try:
                with anyio.fail_after(10):
                    while not lookups:
                        await anyio.sleep(0.01)
                    await anyio.sleep(0.1)
                    assert lookups == ["8.8.4.1"]
                    for number in range(50):  # more than the shared pool's 40 threads
                        group.start_soon(crawl, f"8.{number + 100}.4.1", statuses)
                    # Past the limit they are answered while the others still wait.
                    while len(statuses) < 50 - (MAX_LOOKUPS - 1):
                        await anyio.sleep(0.01)
                    assert set(statuses) == {503}
                    assert await get("8.8.8.8", GOOGLEBOT, "/health") == 200, "exempt"
                    while len(lookups) < MAX_THREADS:
                        await anyio.sleep(0.01)
                    assert await get("8.8.8.8", browser["user-agent"]) == 200
                assert len(lookups) == MAX_THREADS
            finally:
                release.set()

    try:
        anyio.run(main)
    finally:
        cv.clear_cache()
    assert shared == [403] * 50
    assert sorted(statuses) == [403] * (MAX_LOOKUPS - 1) + [503] * (50 - (MAX_LOOKUPS - 1))


@pytest.mark.parametrize("native", [True, False], ids=["native", "regular"])
def test_a_path_without_header_validation_waits_for_no_dns(tmp_path, monkeypatch, native):
    from aiwaf.core.runtime_fastapi import AIWAF

    lookups = []
    monkeypatch.setattr(cv, "_confirm_by_dns", lambda ip, domains: lookups.append(ip) or False)
    cv.clear_cache()
    app = FastAPI()

    @app.get("/open/page")
    @app.get("/page")
    def page():
        return {"ok": True}

    AIWAF(app, middlewares=["header_validation"], native_pipeline=native, storage={"data_dir": str(tmp_path)},
          header_validation={"enabled": True},
          path_rules=[{"PREFIX": "/open/", "DISABLE": ["header_validation"]}])
    try:
        with TestClient(app, client=("8.8.4.4", 1)) as client:
            assert client.get("/open/page", headers={"User-Agent": GOOGLEBOT}).status_code == 200
            assert lookups == []
            assert client.get("/page", headers={"User-Agent": GOOGLEBOT}).status_code == 403
            assert lookups == ["8.8.4.4"]
    finally:
        cv.clear_cache()


@pytest.mark.parametrize("native", [True, False], ids=["native", "regular"])
def test_ai_assistants_from_other_addresses(tmp_path, native):
    """What the README says of AI assistants their provider's list doesn't confirm."""
    from aiwaf.core.runtime_fastapi import AIWAF

    agent = "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; {})"
    agents = [agent.format(name) for name in (
        "ChatGPT-User/1.0; +https://openai.com/bot", "Claude-User/1.0; +Claude-User@anthropic.com",
        "Perplexity-User/1.0; +https://perplexity.ai/perplexity-user")]
    for patterns, expected in (([], [403, 200, 200]), (["perplexity-user", "claude-user"], [403, 403, 403])):
        app = FastAPI()

        @app.get("/page")
        def page():
            return {"ok": True}

        AIWAF(app, middlewares=["header_validation"], native_pipeline=native, storage={"data_dir": str(tmp_path)},
              header_validation={"enabled": True, "custom_suspicious_patterns": patterns})
        with TestClient(app, client=("8.8.4.4", 1)) as client:
            headers = {"accept": "text/html", "accept-language": "en", "accept-encoding": "gzip"}
            assert [client.get("/page", headers={**headers, "user-agent": a}).status_code for a in agents] == expected


@pytest.mark.parametrize("native", [True, False], ids=["native", "regular"])
def test_confirmed_ai_assistants_are_let_in_by_default(tmp_path, native):
    from aiwaf.core.runtime_fastapi import AIWAF

    listed = next(b for b in cv._registry()["bots"] if b["id"] == "chatgpt-user")["ranges"][0].split("/")[0]
    agent = {"User-Agent": "Mozilla/5.0 (compatible; ChatGPT-User/1.0; +https://openai.com/bot)"}
    for settings, expected in (({}, 200), ({"allowed_bots": ["ai_search"]}, 403)):
        app = FastAPI()

        @app.get("/page")
        def page():
            return {"ok": True}

        AIWAF(app, middlewares=["header_validation"], native_pipeline=native, storage={"data_dir": str(tmp_path)},
              header_validation={"enabled": True, **settings})
        with TestClient(app, client=(listed, 1)) as client:
            assert client.get("/page", headers=agent).status_code == expected
