"""Search engine crawlers confirmed by DNS.

A User-Agent can claim anything, so a request naming Googlebot, Bingbot, Applebot, YandexBot or
Baiduspider is trusted only when its address is confirmed as the search engine's: the address's
reverse DNS name ends in one of the engine's domains, and that name resolves back to the address.
Other listed bots (link previews, uptime monitors) publish no such check and are still trusted on
their User-Agent.
"""

import ipaddress
import re
import socket
import threading
import time

VERIFIABLE_CRAWLERS = (
    (
        re.compile(r"googlebot|google-inspectiontool|googleother|storebot-google|adsbot-google|mediapartners-google|feedfetcher-google", re.I),
        (".googlebot.com", ".google.com", ".googleusercontent.com"),
    ),
    (re.compile(r"bingbot|adidxbot|bingpreview|msnbot", re.I), (".search.msn.com",)),
    (re.compile(r"applebot", re.I), (".applebot.apple.com",)),
    (re.compile(r"yandex(bot|images|mobilebot)", re.I), (".yandex.ru", ".yandex.net", ".yandex.com")),
    (re.compile(r"baiduspider", re.I), (".crawl.baidu.com", ".crawl.baidu.jp")),
)

UNVERIFIED_CRAWLER_REASON = "Suspicious user agent: unverified crawler"

_CACHE_SECONDS = 86400
_CACHE_MAX = 10000
_cache = {}
_cache_lock = threading.Lock()


def claimed_crawler_domains(user_agent):
    """The DNS domains of the search crawler `user_agent` names, or None when it names none."""
    if not user_agent:
        return None
    for pattern, domains in VERIFIABLE_CRAWLERS:
        if pattern.search(user_agent):
            return domains
    return None


def _public_ip(ip):
    try:
        address = ipaddress.ip_address(str(ip))
    except ValueError:
        return False
    return address.is_global


def _confirm_by_dns(ip, domains):
    try:
        host = socket.gethostbyaddr(ip)[0]
    except (OSError, UnicodeError):
        return False
    host = host.lower().rstrip(".")
    if not host.endswith(domains):
        return False
    try:
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None, family)}
    except (OSError, UnicodeError):
        return False
    wanted = ipaddress.ip_address(ip)
    return any(_same_address(candidate, wanted) for candidate in addresses)


def _same_address(candidate, wanted):
    try:
        return ipaddress.ip_address(candidate.split("%", 1)[0]) == wanted
    except ValueError:
        return False


def is_verified_crawler(user_agent, ip, *, resolver=None):
    """True when `user_agent` names a search crawler and DNS confirms `ip` is one of its addresses.

    Answers are cached per process for a day. `resolver(ip, domains) -> bool` replaces the DNS
    lookups (for tests).
    """
    domains = claimed_crawler_domains(user_agent)
    if domains is None or not _public_ip(ip):
        return False
    key = (str(ip), domains)
    now = time.monotonic()
    with _cache_lock:
        cached = _cache.get(key)
        if cached is not None and cached[1] > now:
            return cached[0]
    verified = bool((resolver or _confirm_by_dns)(str(ip), domains))
    with _cache_lock:
        if len(_cache) >= _CACHE_MAX:
            _cache.clear()
        _cache[key] = (verified, now + _CACHE_SECONDS)
    return verified


def crawler_issue(user_agent, ip, *, verify=True, resolver=None):
    """A refusal reason when `user_agent` claims to be a search crawler DNS doesn't confirm.

    None when it claims none, when it is confirmed, or when `verify` is off (the User-Agent is then
    trusted, as before).
    """
    if not verify or claimed_crawler_domains(user_agent) is None:
        return None
    if is_verified_crawler(user_agent, ip, resolver=resolver):
        return None
    return UNVERIFIED_CRAWLER_REASON


def is_user_agent_only(reason):
    """True for a refusal made on the User-Agent alone, which is refused but not blocklisted:
    a User-Agent is easy to get wrong (an unverified crawler, a script) and easy to change."""
    return str(reason or "").startswith("Suspicious user agent")


def clear_cache():
    with _cache_lock:
        _cache.clear()
