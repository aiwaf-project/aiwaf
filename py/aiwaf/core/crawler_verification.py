"""Known bots confirmed by their published IP ranges, or by DNS.

A User-Agent can claim anything, so a request naming a bot in bot_registry.json (Googlebot,
Bingbot, OAI-SearchBot...) is trusted only when its address is the bot's: it is in the ranges the
provider publishes, or its reverse DNS name ends in one of the provider's domains and that name
resolves back to the address. The ranges are checked first, so most requests need no DNS.

Search engines are always checked. AI search bots and AI assistants (which open a page for someone who
asked about it) are let in by default; AI training bots and SEO crawlers are only when
AIWAF_ALLOWED_BOTS names them or their category. A bot that isn't let in goes through the ordinary
header checks, which refuse a User-Agent with a word like "bot" (Claude-User's and
Perplexity-User's have none). Other
listed bots (link previews, uptime monitors) publish no such check and are still trusted on their
User-Agent.

With AIWAF_BOT_LIST_REFRESH on (the default outside monitor mode), the AI bots' lists are downloaded again every day (bot_lists.py).

aiwaf-rust matches the ranges when it is installed with a registry at least as new as this one.
"""

import bisect
import concurrent.futures
import functools
import ipaddress
import json
import logging
import os
import re
import socket
import threading
import time
from pathlib import Path

from . import bot_lists, profiles, rust_backend

LOGGER = logging.getLogger("aiwaf")

SEARCH_ENGINES = "search_engine"
# Bot categories let in by default, besides search engines.
DEFAULT_ALLOWED_BOTS = ("ai_search", "ai_assistant")

UNVERIFIED_CRAWLER_REASON = "Suspicious user agent: unverified crawler"

_CACHE_SECONDS = 86400
# A lookup that got no answer proves nothing, so it is tried again soon.
_UNRESOLVED_SECONDS = 300
# An event loop has an answer with less than this left looked up again in a thread.
EXPIRING_SECONDS = 5
_CACHE_MAX = 10000
_cache = {}
_cache_lock = threading.Lock()
# Lookups under way, so requests from one address wait for the same one.
_pending = {}


@functools.lru_cache(maxsize=1)
def _registry():
    return json.loads(Path(__file__).with_name("bot_registry.json").read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=None)
def _ranges(bot_id):
    """The bot's ranges as sorted (first, last) numbers for IPv4 and for IPv6, without overlaps."""
    texts = _refreshed.get(bot_id)
    if texts is None:
        texts = next(bot["ranges"] for bot in _registry()["bots"] if bot["id"] == bot_id)
    found = {4: [], 6: []}
    for network in sorted(map(ipaddress.ip_network, texts), key=lambda n: (n.version, int(n[0]), n.prefixlen)):
        ranges = found[network.version]
        if not ranges or int(network[-1]) > ranges[-1][1]:
            ranges.append((int(network[0]), int(network[-1])))
    return found


# Downloaded ranges used in place of the registry's, by bot id.
_refreshed = {}
_lists = {}
_store = bot_lists.Store()
_lists_lock = threading.Lock()


def _set_ranges(bot_id, ranges):
    if ranges is None:
        _refreshed.pop(bot_id, None)
    else:
        _refreshed[bot_id] = ranges
    _ranges.cache_clear()
    native = getattr(rust_backend.aiwaf_rust, "set_bot_ranges", None)
    if native is not None:
        native(bot_id, ranges)


def _after_fork():
    # Other threads don't survive a fork: a lock one held would stay held, and its lookup never end.
    global _lists_lock, _store, _cache_lock
    _lists_lock = threading.Lock()
    _store = bot_lists.Store()
    _lists.clear()
    _cache_lock = threading.Lock()
    _pending.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def list_file(enabled, data_dir, *, monitor=False):
    """Where the downloaded lists are kept, or None when they aren't refreshed.

    `enabled` is AIWAF_BOT_LIST_REFRESH. Not set (None), the environment variable decides, then the
    profile: on in balanced and strict, off in monitor (or when `monitor` says this pipeline is one).
    """
    if enabled in (None, ""):
        enabled = os.environ.get("AIWAF_BOT_LIST_REFRESH") or not (monitor or profiles.monitoring())
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() in ("1", "true", "yes", "on")
    return os.path.join(str(data_dir or "aiwaf_data"), bot_lists.FILE_NAME) if enabled else None


def _check_lists(path, user_agent, allowed):
    """Keeps the lists current when `user_agent` names a bot only a list can confirm. Never waits."""
    bot = _claimed(user_agent, allowed)
    if bot is None or not bot_lists.refreshable([bot]):
        return
    try:
        with _lists_lock:
            lists = _lists.get(path)
            if lists is None:
                lists = _lists[path] = bot_lists.BotLists(path, _registry(), _set_ranges, _store)
        lists.check([entry for entry in _registry()["bots"] if entry["id"] in allowed or entry["category"] in allowed])
    except Exception:
        LOGGER.warning("AIWAF could not check its bot IP lists", exc_info=True)


def _claimed(user_agent, allowed):
    agent = str(user_agent or "").lower()
    if not agent:
        return None
    for bot in _registry()["bots"]:
        if any(token in agent for token in bot["user_agents"]):
            if bot["category"] == SEARCH_ENGINES or bot["id"] in allowed or bot["category"] in allowed:
                return bot
            return None
    return None


def _in_ranges(bot_id, ip):
    try:
        address = ipaddress.ip_address(str(ip))
    except ValueError:
        return False
    if "%" in str(ip):
        return False
    address = getattr(address, "ipv4_mapped", None) or address
    ranges = _ranges(bot_id)[address.version]
    after = bisect.bisect_right(ranges, int(address), key=lambda item: item[0])
    return after > 0 and int(address) <= ranges[after - 1][1]


def _identify_python(user_agent, ip, allowed):
    bot = _claimed(user_agent, allowed)
    if bot is None:
        return None
    if _in_ranges(bot["id"], ip):
        status = "verified"
    else:
        status = "dns" if bot["dns_suffixes"] else "unknown"
    return bot["id"], bot["category"], status, bot["dns_suffixes"]


def _native():
    """aiwaf-rust's matcher, unless it is missing or its ranges are older than these."""
    module = rust_backend.aiwaf_rust
    version = getattr(module, "bot_registry_version", None)
    if version is None or version() < _registry()["version"] or not hasattr(module, "set_bot_ranges"):
        return None
    return module.identify_bot


def identify_bot(user_agent, ip, allowed=DEFAULT_ALLOWED_BOTS):
    """The registry bot `user_agent` names, as `(id, category, status, dns_suffixes)`.

    `status` is "verified" when `ip` is in the bot's published ranges, "dns" when only DNS can
    confirm it, and "unknown" when it isn't in them and nothing else can be checked. None when the
    User-Agent names no bot, or one that `allowed` (ids and categories) leaves out.
    """
    if not user_agent:
        return None
    native = _native()
    if native is not None:
        return native(str(user_agent), str(ip or ""), list(allowed))
    return _identify_python(user_agent, ip, allowed)


def needs_dns(user_agent, ip, allowed=DEFAULT_ALLOWED_BOTS):
    """Whether `bot_verdict` may wait for DNS, so an event loop should ask it in a thread."""
    bot = identify_bot(user_agent, ip, allowed)
    if bot is None or bot[2] != "dns" or not _public_ip(ip):
        return False
    with _cache_lock:
        cached = _cache.get((str(ip), tuple(bot[3])))
    # An answer about to expire could be gone by the time `bot_verdict` looks.
    return cached is None or cached[1] <= time.monotonic() + EXPIRING_SECONDS


def allowed_bots(value):
    """AIWAF_ALLOWED_BOTS as a tuple: a list, or a comma-separated string. None is the default.

    Names that match no bot or category are reported and ignored.
    """
    if value is None:
        return DEFAULT_ALLOWED_BOTS
    names = value.split(",") if isinstance(value, str) else value
    return _known_bots(tuple(str(name).strip().lower() for name in names))


@functools.lru_cache(maxsize=64)
def _known_bots(names):
    known = {name for bot in _registry()["bots"] for name in (bot["id"], bot["category"])}
    unknown = sorted({name for name in names if name and name not in known})
    if unknown:
        LOGGER.warning("AIWAF_ALLOWED_BOTS: ignored %s. Use a bot or category from bot_registry.json: %s",
                       ", ".join(unknown), ", ".join(sorted(known)))
    return tuple(name for name in names if name in known)


def claimed_crawler_domains(user_agent):
    """The DNS domains of the search crawler `user_agent` names, or None when it names none."""
    bot = _claimed(user_agent, ())
    return tuple(bot["dns_suffixes"]) if bot else None


def _public_ip(ip):
    try:
        address = ipaddress.ip_address(str(ip))
    except ValueError:
        return False
    return address.is_global


def _confirm_by_dns(ip, domains):
    """True or False when DNS answers, None when a lookup fails."""
    try:
        host = socket.gethostbyaddr(ip)[0]
    except (OSError, UnicodeError):
        return None
    host = host.lower().rstrip(".")
    if not host.endswith(domains):
        return False
    try:
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None, family)}
    except (OSError, UnicodeError):
        return None
    wanted = ipaddress.ip_address(ip)
    return any(_same_address(candidate, wanted) for candidate in addresses)


def _same_address(candidate, wanted):
    try:
        return ipaddress.ip_address(candidate.split("%", 1)[0]) == wanted
    except ValueError:
        return False


def _dns_confirms(ip, domains, resolver, fresh_for=0):
    if not _public_ip(ip):
        return False
    domains = tuple(domains)
    key = (str(ip), domains)
    now = time.monotonic()
    with _cache_lock:
        cached = _cache.get(key)
        if cached is not None and cached[1] > now + fresh_for:
            return cached[0]
        lookup = _pending.get(key)
        if lookup is None:
            mine = _pending[key] = concurrent.futures.Future()
    if lookup is not None:
        return lookup.result()
    try:
        answer = (resolver or _confirm_by_dns)(str(ip), domains)
    except BaseException as error:
        with _cache_lock:
            _pending.pop(key, None)
        mine.set_exception(error)
        raise
    verified = bool(answer)
    lifetime = _UNRESOLVED_SECONDS if answer is None else _CACHE_SECONDS
    with _cache_lock:
        if len(_cache) >= _CACHE_MAX:
            _cache.clear()
        _cache[key] = (verified, now + lifetime)
        _pending.pop(key, None)
    mine.set_result(verified)
    return verified


def bot_verdict(user_agent, ip, allowed=DEFAULT_ALLOWED_BOTS, *, blocked=(), lists=None, resolver=None, fresh_for=0):
    """What to do with a request naming a known bot.

    "verified": the address is the bot's, so the header checks are skipped. "unverified": DNS says
    it isn't, so the request is refused. None: no such bot is named, the site's own patterns refuse
    it (`blocked`; search engines excepted), or nothing can settle it (an address missing from the
    ranges of a bot without DNS names isn't proof of a fake), and the ordinary header checks decide.

    `lists` is the file from `list_file()` when the AI bots' lists are to be kept current. DNS
    answers are cached per process for a day, a failed lookup for five minutes. `resolver(ip, domains) -> bool | None` replaces the lookups (for tests); None means they failed.
    A cached answer with `fresh_for` seconds or less left is looked up again.
    """
    if lists:
        _check_lists(lists, user_agent, allowed)
    bot = identify_bot(user_agent, ip, allowed)
    if bot is None or bot[2] == "unknown":
        return None
    if bot[1] != SEARCH_ENGINES and any(re.search(pattern, user_agent, re.IGNORECASE) for pattern in blocked):
        return None
    if bot[2] == "verified" or _dns_confirms(ip, bot[3], resolver, fresh_for):
        return "verified"
    return "unverified"


def is_verified_crawler(user_agent, ip, *, resolver=None):
    """True when `user_agent` names a search crawler and `ip` is confirmed as one of its addresses."""
    return bot_verdict(user_agent, ip, (), resolver=resolver) == "verified"


def crawler_issue(user_agent, ip, *, verify=True, resolver=None):
    """A refusal reason when `user_agent` claims to be a search crawler that isn't confirmed.

    None when it claims none, when it is confirmed, or when `verify` is off (the User-Agent is then
    trusted, as before).
    """
    if verify and bot_verdict(user_agent, ip, (), resolver=resolver) == "unverified":
        return UNVERIFIED_CRAWLER_REASON
    return None


def is_user_agent_only(reason):
    """True for a refusal made on the User-Agent alone, which is refused but not blocklisted:
    a User-Agent is easy to get wrong (an unverified crawler, a script) and easy to change."""
    return str(reason or "").startswith("Suspicious user agent")


def clear_cache():
    with _cache_lock:
        _cache.clear()
