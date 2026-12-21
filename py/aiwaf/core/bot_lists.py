"""Daily downloads of the IP lists AI providers publish, when AIWAF_BOT_LIST_REFRESH is on.

An AI bot can be confirmed only by its provider's IP list (search engines have DNS as well), so a
list older than the provider's newest address refuses a real bot. With the setting on, a request
naming such a bot makes this module check, at most once a day, the lists of the AI bots the site
allows. The download runs in a background thread: that request and every other one use the lists
already here.

A list is taken whole or not at all, and only over HTTPS from the address in bot_registry.json. The
last good lists are kept in one file, which the site's worker processes share, for up to seven days;
then the ones that came with AIWAF are used again.
"""

import ipaddress
import json
import logging
import os
import re
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone

LOGGER = logging.getLogger("aiwaf")

FILE_NAME = "bot_lists.json"
REFRESH_SECONDS = 24 * 60 * 60
# Between attempts, so a provider that is down isn't asked again on every request.
RETRY_SECONDS = 60 * 60
STALE_SECONDS = 7 * 24 * 60 * 60
# How often a process looks for lists another one downloaded.
REREAD_SECONDS = 60
DOWNLOAD_TIMEOUT = 5
MAX_BYTES = 1_000_000
MAX_RANGES = 10_000
# A published range wider than this is taken for a mistake.
WIDEST = {4: 14, 6: 32}
# Addresses that aren't on the public internet. A range that only partly covers one is refused too.
RESERVED = tuple(map(ipaddress.ip_network, (
    "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12",
    "192.0.0.0/24", "192.0.2.0/24", "192.168.0.0/16", "198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24",
    "224.0.0.0/3", "::/3", "2001::/23", "2001:db8::/32", "2002::/16", "3fff::/20",
    "4000::/2", "8000::/1")))
_RANGE = re.compile(r"[0-9A-Fa-f.:]+/\d{1,3}")


def is_public(network):
    """Whether no address of `network` is reserved. `is_global` is true for one only partly private."""
    return not any(network.version == other.version and network.overlaps(other) for other in RESERVED)


def parse_ranges(ranges):
    """`ranges` when every one is a public network of a believable size; ValueError otherwise."""
    if not isinstance(ranges, list) or not 0 < len(ranges) <= MAX_RANGES:
        raise ValueError("not a list of ranges")
    for text in ranges:
        if not isinstance(text, str) or not _RANGE.fullmatch(text):
            raise ValueError("not a range")
        network = ipaddress.ip_network(text)
        if network.prefixlen < WIDEST[network.version] or not is_public(network):
            raise ValueError(f"unexpected range {text}")
    return ranges


def parse_list(body):
    """The ranges in a provider's published list; ValueError when it isn't one."""
    data = json.loads(body)
    prefixes = data.get("prefixes") if isinstance(data, dict) else None
    if not isinstance(prefixes, list) or not all(isinstance(entry, dict) for entry in prefixes):
        raise ValueError("not a list of prefixes")
    return parse_ranges([entry.get("ipv4Prefix", entry.get("ipv6Prefix")) for entry in prefixes])


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def download(url):
    if not url.startswith("https://"):
        raise ValueError("not an https address")
    request = urllib.request.Request(url, headers={"User-Agent": "aiwaf-bot-lists", "Accept": "application/json"})
    with urllib.request.build_opener(_NoRedirects).open(request, timeout=DOWNLOAD_TIMEOUT) as response:
        body = response.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise ValueError("the list is too large")
    return parse_list(body)


def refreshable(bots):
    """The bots only a list can confirm."""
    return [bot for bot in bots if bot["sources"] and not bot["dns_suffixes"]]


class Store:
    """The lists one process holds. Apps with different files share it, as they share the ranges in use."""

    def __init__(self):
        self.lock = threading.Lock()
        self.lists = {}
        self.applied = {}


class BotLists:
    """The downloaded lists in one file. `apply(bot_id, ranges)` is told which ranges to use for a
    bot, or None for the built-in ones. `store` is shared by files whose `apply` is the same."""

    def __init__(self, path, registry, apply, store=None):
        store = store or Store()
        self.path = str(path)
        self._bots = refreshable(registry["bots"])
        # Lists that came with AIWAF replace older downloads.
        built_in = datetime.strptime(registry["version"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        self._built_in = built_in.timestamp()
        self._apply = apply
        self._lock = store.lock
        self._attempted = 0
        self._lists = store.lists
        self._applied = store.applied
        self._read_at = None
        self._running = False

    def check(self, bots, *, background=True):
        """Uses the newest lists on disk and starts a download when one of `bots`' lists is due."""
        now = time.time()
        with self._lock:
            if self._read_at is None or not 0 <= now - self._read_at < REREAD_SECONDS:
                self._read(now)
            urls = {url for bot in refreshable(bots) for url in bot["sources"]}
            due = sorted(url for url in urls if self._age(url, now) >= REFRESH_SECONDS)
            if not due or self._running or 0 <= now - self._attempted < RETRY_SECONDS:
                return
            self._running = True
        if background:
            try:
                threading.Thread(target=self._refresh, args=(due,), name="aiwaf-bot-lists", daemon=True).start()
            except RuntimeError:  # no more threads, or the interpreter is stopping
                self._running = False
        else:
            self._refresh(due)

    def _age(self, url, now):
        entry = self._lists.get(url)
        # A time in the future (a clock set back) counts as too old.
        age = now - entry["fetched"] if entry else -1
        return age if age >= 0 else float("inf")

    def _refresh(self, urls):
        try:
            with self._lock:
                # Saved first, so the site's other processes don't download the same lists.
                self._attempted = time.time()
                self._write()
            for url in urls:
                try:
                    ranges = download(url)
                except Exception as error:
                    LOGGER.warning("AIWAF kept its IP list for %s: the download failed (%s)", url, type(error).__name__)
                    continue
                with self._lock:
                    self._lists[url] = {"fetched": int(time.time()), "ranges": ranges}
            with self._lock:
                self._write()
                self._use(time.time())
        except Exception:
            LOGGER.warning("AIWAF could not refresh its bot IP lists", exc_info=True)
        finally:
            self._running = False

    def _read(self, now):
        self._read_at = now
        try:
            with open(self.path, encoding="utf-8") as file:
                data = json.load(file)
            self._attempted = max(self._attempted, min(float(data["attempted"]), now))
            for url, entry in data["lists"].items():
                fetched = float(entry["fetched"])
                if url not in self._lists or fetched > self._lists[url]["fetched"]:
                    self._lists[url] = {"fetched": fetched, "ranges": parse_ranges(entry["ranges"])}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            LOGGER.warning("AIWAF ignored %s: it isn't a list file AIWAF wrote", self.path)
        self._use(now)

    def _use(self, now):
        for bot in self._bots:
            fresh = all(self._age(url, now) <= STALE_SECONDS and self._lists[url]["fetched"] >= self._built_in
                        for url in bot["sources"])
            ranges = [text for url in bot["sources"] for text in self._lists[url]["ranges"]] if fresh else None
            if self._applied.get(bot["id"], "nothing yet") != ranges:
                self._apply(bot["id"], ranges)
                self._applied[bot["id"]] = ranges

    def _write(self):
        try:
            directory = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(directory, exist_ok=True)
            handle, temporary = tempfile.mkstemp(prefix=FILE_NAME, dir=directory)
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as file:
                    json.dump({"attempted": int(self._attempted), "lists": self._lists}, file)
                os.replace(temporary, self.path)
            except BaseException:
                os.unlink(temporary)
                raise
        except OSError as error:
            # The lists still work in this process.
            LOGGER.warning("AIWAF could not save its bot IP lists in %s: %s", self.path, error)
