"""Shared rate-limiting helpers for framework adapters."""

from dataclasses import dataclass
import ipaddress
from typing import Iterable, List
import threading
from .native_runtime import function as native_function

_bucket_lock = threading.RLock()


ALLOW = "allow"
THROTTLE = "throttle"
FLOOD_BLOCK = "flood_block"


@dataclass(frozen=True)
class RateLimitDecision:
    action: str
    count: int
    timestamps: List[float]


class RateCacheUnavailable(RuntimeError):
    """A backend failure must not turn a shared rate limit into an allow."""


def normalize_rate_key_mode(mode: str) -> str:
    """Normalize configured key mode to a supported value."""
    mode_value = (mode or "").strip().lower()
    if mode_value in {"ip", "ip_only"}:
        return "ip"
    return "ip_path"


def rate_limit_address(ip: str) -> str:
    """The address a rate limit counts by: an IPv6 address's /64 network, otherwise the address.

    A single machine is usually given a whole /64, so counting each IPv6 address on its own would
    let one client take a fresh address for every request."""
    try:
        address = ipaddress.ip_address(str(ip or "").split("%", 1)[0])
    except ValueError:
        return ip
    if address.version == 6 and address.ipv4_mapped is None:
        return str(ipaddress.ip_network(f"{address}/64", strict=False))
    return ip


def build_rate_limit_key(prefix: str, ip: str, path: str, key_mode: str = "ip_path", app_key: str = "",
                         window=None, default_window=None) -> str:
    """Build a consistent cache key for rate limiting.

    Per address, a route whose window differs from the configured one (a path rule's RATE_LIMIT
    WINDOW) keeps its own count: one shared count is cut to each request's window, so a long
    window would never fill.
    """
    mode = normalize_rate_key_mode(key_mode)
    ip_value = rate_limit_address(ip) if ip else "unknown"
    path_value = path or "unknown"
    app_part = f"{app_key}:" if app_key else ""
    if mode == "ip":
        own_window = _own_window(window, default_window)
        suffix = f":w{own_window}" if own_window else ""
        return f"{prefix}:{app_part}{ip_value}{suffix}"
    return f"{prefix}:{app_part}{ip_value}:{path_value}"


def _own_window(window, default_window):
    try:
        own, default = float(window), float(default_window)
    except (TypeError, ValueError):
        return ""
    return "" if own == default else f"{own:g}"


def evaluate_rate_limit(
    timestamps: Iterable[float],
    now: float,
    window_seconds: float,
    max_requests: int,
    flood_threshold: int,
) -> RateLimitDecision:
    """
    Evaluate request rate and return action + updated timestamp window.

    Actions:
    - allow: request is allowed
    - throttle: request exceeds soft limit (429)
    - flood_block: request exceeds hard limit (403 + blocklist)
    """
    window = max(float(window_seconds), 1.0)
    native = native_function('policy_rate')
    if native is not None:
        action, count, updated = native(list(timestamps or []), float(now), window,
                                        int(max_requests), int(flood_threshold))
        return RateLimitDecision(action, count, updated)
    trimmed = [t for t in list(timestamps or []) if now - t < window]
    trimmed.append(now)
    count = len(trimmed)

    action = ALLOW
    if count > int(flood_threshold):
        action = FLOOD_BLOCK
    elif count > int(max_requests):
        action = THROTTLE

    return RateLimitDecision(action=action, count=count, timestamps=trimmed)


def consume_rate_limit(cache, key, *, now, window_seconds, max_requests, flood_threshold):
    try:
        return _consume_rate_limit(cache, key, now=now, window_seconds=window_seconds,
                                   max_requests=max_requests, flood_threshold=flood_threshold)
    except RateCacheUnavailable:
        raise
    except Exception:
        raise RateCacheUnavailable('Rate cache unavailable') from None


def _consume_rate_limit(cache, key, *, now, window_seconds, max_requests, flood_threshold):
    """Update a bucket atomically, including across workers for Redis backends."""
    atomic = getattr(cache, "consume_rate_limit", None)
    if callable(atomic):
        return atomic(key, now=now, window_seconds=window_seconds,
                      max_requests=max_requests, flood_threshold=flood_threshold)
    # Legacy dict/custom local caches still need one lock around read/modify/write.
    with _bucket_lock:
        decision = evaluate_rate_limit(cache.get(key) or [], now, window_seconds,
                                       max_requests, flood_threshold)
        cache.set(key, decision.timestamps, ttl_seconds=max(float(window_seconds), 1.0))
        return decision
