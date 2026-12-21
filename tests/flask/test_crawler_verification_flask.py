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


def test_a_listed_ai_bot_passes_when_allowed(monkeypatch):
    app, blocked = _app(monkeypatch, set())
    agents = {"OAI-SearchBot": _listed("oai-searchbot"), "ChatGPT-User": _listed("chatgpt-user"), "GPTBot": _listed("gptbot")}

    def statuses():
        with app.test_client() as client:
            return [client.get("/page", headers={"User-Agent": f"Mozilla/5.0 (compatible; {name}/1.0; +https://openai.com/bot)"},
                               environ_base={"REMOTE_ADDR": ip}).status_code for name, ip in agents.items()]

    assert statuses() == [200, 200, 403], "AI search and assistants are let in by default, AI training is not"
    app.config["AIWAF_ALLOWED_BOTS"] = ["ai_training"]
    assert statuses() == [403, 403, 200]


def _listed(bot):
    return next(b for b in cv._registry()["bots"] if b["id"] == bot)["ranges"][0].split("/")[0]


def test_the_lists_are_refreshed_only_when_turned_on(tmp_path, monkeypatch):
    app, _ = _app(monkeypatch, set())
    checked = []
    monkeypatch.setattr(cv, "_check_lists", lambda path, *args: checked.append(path))
    app.config["AIWAF_DATA_DIR"] = str(tmp_path)
    headers = {"User-Agent": "Mozilla/5.0 (compatible; OAI-SearchBot/1.0)"}
    with app.test_client() as client:
        client.get("/page", headers=headers, environ_base={"REMOTE_ADDR": "203.0.113.9"})
        assert checked == []
        app.config["AIWAF_BOT_LIST_REFRESH"] = True
        client.get("/page", headers=headers, environ_base={"REMOTE_ADDR": "203.0.113.9"})
    assert checked == [str(tmp_path / "bot_lists.json")]


def test_the_default_native_mode_follows_the_bot_settings(tmp_path):
    from aiwaf.flask import AIWAF

    def status(name, agent, ip, **settings):
        app = Flask(__name__)
        app.config.update(AIWAF_DATA_DIR=str(tmp_path / name), AIWAF_USE_CSV=True, AIWAF_NATIVE_PIPELINE=True, **settings)
        app.route("/page")(lambda: "ok")
        AIWAF(app)
        assert "aiwaf_csv_pipeline" in app.extensions
        headers = {"User-Agent": agent, "Accept": "text/html", "Accept-Language": "en", "Accept-Encoding": "gzip"}
        return app.test_client().get("/page", headers=headers, environ_base={"REMOTE_ADDR": ip}).status_code

    assert status("a", "GPTBot/1.0", _listed("gptbot")) == 403
    assert status("b", "GPTBot/1.0", _listed("gptbot"), AIWAF_ALLOWED_BOTS=["gptbot"]) == 200
    # A private address needs no DNS to be refused.
    assert status("c", GOOGLEBOT, "10.0.0.9") == 403
    assert status("d", GOOGLEBOT, "10.0.0.9", AIWAF_VERIFY_CRAWLERS=False) == 200
