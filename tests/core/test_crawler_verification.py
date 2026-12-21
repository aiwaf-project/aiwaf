"""Known bots are trusted only when their published IP ranges or DNS confirm the address."""

import json
import re
import threading
from pathlib import Path

import pytest

from aiwaf.core import crawler_verification as cv
from aiwaf.core import rust_backend

# The DNS tests use 8.8.4.4: it isn't in any crawler's published ranges, so DNS is asked.
GOOGLEBOT = "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)"


@pytest.fixture(autouse=True)
def _fresh_cache():
    cv.clear_cache()
    yield
    cv.clear_cache()


def test_only_search_crawlers_need_confirming():
    assert cv.claimed_crawler_domains(GOOGLEBOT) == (".googlebot.com", ".google.com")
    assert cv.claimed_crawler_domains("Mozilla/5.0 (compatible; bingbot/2.0)") == (".search.msn.com",)
    # Link previews and monitors publish no DNS check and stay trusted on their User-Agent.
    assert cv.claimed_crawler_domains("facebookexternalhit/1.1") is None
    assert cv.claimed_crawler_domains("Mozilla/5.0 (compatible; UptimeRobot/2.0)") is None
    assert cv.claimed_crawler_domains("") is None


def test_a_claim_is_confirmed_by_dns_and_cached():
    calls = []

    def resolver(ip, domains):
        calls.append(ip)
        return ip == "8.8.4.4"

    assert cv.crawler_issue(GOOGLEBOT, "8.8.4.4", resolver=resolver) is None
    assert cv.crawler_issue(GOOGLEBOT, "8.8.4.4", resolver=resolver) is None
    assert calls == ["8.8.4.4"], "the answer is cached"
    assert cv.crawler_issue(GOOGLEBOT, "203.0.113.9", resolver=resolver) == cv.UNVERIFIED_CRAWLER_REASON
    # Private and reserved addresses are never looked up.
    assert cv.crawler_issue(GOOGLEBOT, "10.0.0.8", resolver=resolver) == cv.UNVERIFIED_CRAWLER_REASON
    assert "10.0.0.8" not in calls
    # Verification off: the User-Agent is trusted, as before.
    assert cv.crawler_issue(GOOGLEBOT, "203.0.113.9", verify=False, resolver=resolver) is None
    assert cv.crawler_issue("curl/8.0", "203.0.113.9", resolver=resolver) is None


def test_the_dns_check_needs_both_directions(monkeypatch):
    monkeypatch.setattr(cv.socket, "gethostbyaddr", lambda ip: ("crawl-8-8-4-4.googlebot.com", [], [ip]))
    monkeypatch.setattr(cv.socket, "getaddrinfo", lambda host, port, family: [(family, 1, 6, "", ("8.8.4.4", 0))])
    assert cv.is_verified_crawler(GOOGLEBOT, "8.8.4.4")
    cv.clear_cache()
    # The name is Google's, but it doesn't resolve back to this address.
    monkeypatch.setattr(cv.socket, "getaddrinfo", lambda host, port, family: [(family, 1, 6, "", ("8.8.4.5", 0))])
    assert not cv.is_verified_crawler(GOOGLEBOT, "8.8.4.4")
    cv.clear_cache()
    # A name outside Google's domains, even one ending in a lookalike.
    monkeypatch.setattr(cv.socket, "gethostbyaddr", lambda ip: ("crawl.notgooglebot.com", [], [ip]))
    monkeypatch.setattr(cv.socket, "getaddrinfo", lambda host, port, family: [(family, 1, 6, "", ("8.8.4.4", 0))])
    assert not cv.is_verified_crawler(GOOGLEBOT, "8.8.4.4")


def test_a_google_cloud_server_is_not_googlebot(monkeypatch):
    # Google Cloud names every customer's server like this, and the name resolves back to it.
    monkeypatch.setattr(cv.socket, "gethostbyaddr", lambda ip: ("20.10.68.34.bc.googleusercontent.com", [], [ip]))
    monkeypatch.setattr(cv.socket, "getaddrinfo", lambda host, port, family: [(family, 1, 6, "", ("34.68.10.20", 0))])
    assert not cv.is_verified_crawler(GOOGLEBOT, "34.68.10.20")


@pytest.mark.parametrize("failing", ["gethostbyaddr", "getaddrinfo"])
def test_a_failed_lookup_is_tried_again_after_five_minutes(monkeypatch, failing):
    clock = [1000.0]
    monkeypatch.setattr(cv.time, "monotonic", lambda: clock[0])
    answers = {
        "gethostbyaddr": lambda ip: ("crawl-8-8-4-4.googlebot.com", [], [ip]),
        "getaddrinfo": lambda host, port, family: [(family, 1, 6, "", ("8.8.4.4", 0))],
    }

    def down(*args):
        raise cv.socket.gaierror("temporary failure in name resolution")

    for name, answer in answers.items():
        monkeypatch.setattr(cv.socket, name, down if name == failing else answer)
    assert not cv.is_verified_crawler(GOOGLEBOT, "8.8.4.4")

    monkeypatch.setattr(cv.socket, failing, answers[failing])
    clock[0] += 299
    assert not cv.is_verified_crawler(GOOGLEBOT, "8.8.4.4"), "not looked up again on every request"
    clock[0] += 2
    assert cv.is_verified_crawler(GOOGLEBOT, "8.8.4.4")


def test_a_refused_claim_stays_cached_for_a_day(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(cv.time, "monotonic", lambda: clock[0])
    calls = []

    def resolver(ip, domains):
        calls.append(ip)
        return False

    for step in (0, 3600, 86400):
        clock[0] += step
        assert not cv.is_verified_crawler(GOOGLEBOT, "8.8.8.8", resolver=resolver)
    assert len(calls) == 2


def test_user_agent_refusals_are_recognised():
    assert cv.is_user_agent_only("Suspicious user agent: Pattern: curl")
    assert cv.is_user_agent_only(cv.UNVERIFIED_CRAWLER_REASON)
    assert not cv.is_user_agent_only("Missing required headers: accept")
    assert not cv.is_user_agent_only(None)


SHARED = json.loads((Path(__file__).parents[1] / "fixtures" / "bot_registry_cases.json").read_text())["cases"]
SEARCHBOT = "Mozilla/5.0 (compatible; OAI-SearchBot/1.0; +https://openai.com/searchbot)"
GPTBOT = "Mozilla/5.0 (compatible; GPTBot/1.2; +https://openai.com/gptbot)"


def _shared(user_agent):
    """A listed address for the bot, and one that isn't its own."""
    return next(case["ip"] for case in SHARED if case["bot"] == user_agent and case["status"] == "verified")


@pytest.mark.parametrize("identify", [cv._identify_python, cv.identify_bot], ids=["python", "default"])
def test_every_runtime_gives_the_shared_answers(identify):
    for case in SHARED:
        found = identify(case["user_agent"], case["ip"], tuple(case["allowed"]))
        assert (found and tuple(found[:3])) == (case["bot"] and (case["bot"], case["category"], case["status"])), case


def test_rust_is_used_only_with_ranges_as_new_as_these(monkeypatch):
    calls = []

    class Module:
        version = "2000-01-01"

        def bot_registry_version(self):
            return self.version

        def set_bot_ranges(self, *args):
            pass

        def identify_bot(self, *args):
            calls.append(args)
            return ("googlebot", "search_engine", "verified", [])

    module = Module()
    monkeypatch.setattr(rust_backend, "aiwaf_rust", module)
    assert cv.identify_bot(GOOGLEBOT, "8.8.4.4")[2] == "dns" and calls == []
    module.version = cv._registry()["version"]
    assert cv.identify_bot(GOOGLEBOT, "8.8.4.4")[2] == "verified"
    assert calls == [(GOOGLEBOT, "8.8.4.4", ["ai_search", "ai_assistant"])]
    # An aiwaf-rust from before the registry, or none at all.
    for missing in (object(), None):
        monkeypatch.setattr(rust_backend, "aiwaf_rust", missing)
        assert cv.identify_bot(GOOGLEBOT, "8.8.4.4")[2] == "dns"


def test_a_listed_address_needs_no_dns():
    def resolver(ip, domains):
        raise AssertionError("looked up")

    assert cv.bot_verdict(GOOGLEBOT, _shared("googlebot"), resolver=resolver) == "verified"
    assert cv.bot_verdict(SEARCHBOT, _shared("oai-searchbot"), resolver=resolver) == "verified"
    # Without DNS names nothing proves a fake: the ordinary checks decide.
    assert cv.bot_verdict(SEARCHBOT, "8.8.4.4", resolver=resolver) is None


def test_training_bots_are_let_in_only_when_allowed():
    ip = _shared("gptbot")
    assert cv.bot_verdict(GPTBOT, ip) is None
    assert cv.bot_verdict(GPTBOT, ip, cv.allowed_bots("gptbot")) == "verified"
    assert cv.bot_verdict(GPTBOT, ip, cv.allowed_bots(["AI_Training"])) == "verified"
    assert cv.bot_verdict(SEARCHBOT, _shared("oai-searchbot"), cv.allowed_bots("")) is None


@pytest.mark.parametrize("bot", ["chatgpt-user", "claude-user", "perplexity-user"])
def test_ai_assistants_are_let_in_by_default(bot):
    agent = f"Mozilla/5.0 (compatible; {bot}/1.0; +https://openai.com/bot)"
    assert cv.bot_verdict(agent, _shared(bot)) == "verified"
    assert cv.bot_verdict(agent, "8.8.4.4") is None
    assert cv.bot_verdict(agent, _shared(bot), cv.allowed_bots("ai_search")) is None


def test_the_sites_own_patterns_win_except_over_search_engines():
    ip = _shared("oai-searchbot")
    assert cv.bot_verdict(SEARCHBOT, ip, blocked=[r"oai-\w+"]) is None
    assert cv.bot_verdict(SEARCHBOT, ip, blocked=["perplexity"]) == "verified"
    assert cv.bot_verdict(GOOGLEBOT, _shared("googlebot"), blocked=["bot"]) == "verified"


def test_allowed_bots_reports_unknown_names(caplog):
    cv._known_bots.cache_clear()
    assert cv.allowed_bots(None) == ("ai_search", "ai_assistant")
    with caplog.at_level("WARNING", logger="aiwaf"):
        assert cv.allowed_bots("gptbot, gptbto") == ("gptbot",)
    assert re.search(r"ignored gptbto\.", caplog.text)


def test_requests_from_one_address_share_a_dns_lookup():
    import threading
    import time

    from aiwaf.core import crawler_verification as cv

    cv.clear_cache()
    release, lookups, verdicts = threading.Event(), [], []

    def slow(ip, domains):
        lookups.append(ip)
        assert release.wait(10)
        return False

    def ask():
        verdicts.append(cv.bot_verdict("Googlebot/2.1", "8.8.4.4", resolver=slow))

    try:
        assert cv.needs_dns("Googlebot/2.1", "8.8.4.4") and not cv.needs_dns("Googlebot/2.1", "10.0.0.1")
        threads = [threading.Thread(target=ask) for _ in range(20)]
        for thread in threads:
            thread.start()
        time.sleep(0.2)
        release.set()
        for thread in threads:
            thread.join(10)
        assert lookups == ["8.8.4.4"] and verdicts == ["unverified"] * 20
        assert cv._pending == {}
        assert not cv.needs_dns("Googlebot/2.1", "8.8.4.4"), "the answer is cached"

        def broken(ip, domains):
            raise RuntimeError("resolver")

        with pytest.raises(RuntimeError):
            cv.bot_verdict("Googlebot/2.1", "8.8.8.8", resolver=broken)
        assert cv._pending == {}
    finally:
        release.set()
        cv.clear_cache()


def test_a_forked_process_starts_with_free_locks_and_no_waiting_lookups(monkeypatch):
    held = threading.Lock()
    held.acquire()
    for name, value in (("_lists_lock", held), ("_cache_lock", held), ("_store", object()),
                        ("_lists", {"file": object()}), ("_pending", {"8.8.8.8": object()})):
        monkeypatch.setattr(cv, name, value)
    cv._after_fork()
    assert not cv._lists_lock.locked() and not cv._cache_lock.locked()
    assert cv._lists == {} and cv._pending == {}
    assert cv._store.lists == {}
