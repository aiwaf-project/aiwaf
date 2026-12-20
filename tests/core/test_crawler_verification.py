"""Search crawlers are trusted only when DNS confirms their address."""

import pytest

from aiwaf.core import crawler_verification as cv

GOOGLEBOT = "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)"


@pytest.fixture(autouse=True)
def _fresh_cache():
    cv.clear_cache()
    yield
    cv.clear_cache()


def test_only_search_crawlers_need_confirming():
    assert cv.claimed_crawler_domains(GOOGLEBOT) == (".googlebot.com", ".google.com", ".googleusercontent.com")
    assert cv.claimed_crawler_domains("Mozilla/5.0 (compatible; bingbot/2.0)") == (".search.msn.com",)
    # Link previews and monitors publish no DNS check and stay trusted on their User-Agent.
    assert cv.claimed_crawler_domains("facebookexternalhit/1.1") is None
    assert cv.claimed_crawler_domains("Mozilla/5.0 (compatible; UptimeRobot/2.0)") is None
    assert cv.claimed_crawler_domains("") is None


def test_a_claim_is_confirmed_by_dns_and_cached():
    calls = []

    def resolver(ip, domains):
        calls.append(ip)
        return ip == "66.249.66.1"

    assert cv.crawler_issue(GOOGLEBOT, "66.249.66.1", resolver=resolver) is None
    assert cv.crawler_issue(GOOGLEBOT, "66.249.66.1", resolver=resolver) is None
    assert calls == ["66.249.66.1"], "the answer is cached"
    assert cv.crawler_issue(GOOGLEBOT, "203.0.113.9", resolver=resolver) == cv.UNVERIFIED_CRAWLER_REASON
    # Private and reserved addresses are never looked up.
    assert cv.crawler_issue(GOOGLEBOT, "10.0.0.8", resolver=resolver) == cv.UNVERIFIED_CRAWLER_REASON
    assert "10.0.0.8" not in calls
    # Verification off: the User-Agent is trusted, as before.
    assert cv.crawler_issue(GOOGLEBOT, "203.0.113.9", verify=False, resolver=resolver) is None
    assert cv.crawler_issue("curl/8.0", "203.0.113.9", resolver=resolver) is None


def test_the_dns_check_needs_both_directions(monkeypatch):
    monkeypatch.setattr(cv.socket, "gethostbyaddr", lambda ip: ("crawl-66-249-66-1.googlebot.com", [], [ip]))
    monkeypatch.setattr(cv.socket, "getaddrinfo", lambda host, port, family: [(family, 1, 6, "", ("66.249.66.1", 0))])
    assert cv.is_verified_crawler(GOOGLEBOT, "66.249.66.1")
    cv.clear_cache()
    # The name is Google's, but it doesn't resolve back to this address.
    monkeypatch.setattr(cv.socket, "getaddrinfo", lambda host, port, family: [(family, 1, 6, "", ("66.249.66.2", 0))])
    assert not cv.is_verified_crawler(GOOGLEBOT, "66.249.66.1")
    cv.clear_cache()
    # A name outside Google's domains, even one ending in a lookalike.
    monkeypatch.setattr(cv.socket, "gethostbyaddr", lambda ip: ("crawl.notgooglebot.com", [], [ip]))
    monkeypatch.setattr(cv.socket, "getaddrinfo", lambda host, port, family: [(family, 1, 6, "", ("66.249.66.1", 0))])
    assert not cv.is_verified_crawler(GOOGLEBOT, "66.249.66.1")


def test_user_agent_refusals_are_recognised():
    assert cv.is_user_agent_only("Suspicious user agent: Pattern: curl")
    assert cv.is_user_agent_only(cv.UNVERIFIED_CRAWLER_REASON)
    assert not cv.is_user_agent_only("Missing required headers: accept")
    assert not cv.is_user_agent_only(None)
