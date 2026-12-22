import os
import time
import uuid
import multiprocessing as mp

import pytest

from aiwaf.core.cache_backend import CacheBackendConfig, make_cache_backend
from aiwaf.core.rate_limit import build_rate_limit_key, evaluate_rate_limit, rate_limit_address, THROTTLE


def _worker(redis_url: str, key: str, window: int, max_requests: int, flood: int, conn):
    try:
        cache = make_cache_backend(CacheBackendConfig(backend="redis", redis_url=redis_url, key_prefix=""))
        now = time.time()
        timestamps = cache.get(key) or []
        decision = evaluate_rate_limit(
            timestamps=timestamps,
            now=now,
            window_seconds=window,
            max_requests=max_requests,
            flood_threshold=flood,
        )
        cache.set(key, decision.timestamps, ttl_seconds=window)
        conn.send(decision.action)
    except Exception as exc:  # pragma: no cover
        conn.send({"error": str(exc)})
    finally:
        conn.close()


@pytest.mark.slow
def test_rate_limit_redis_backend_shared_across_processes():
    """
    Verifies the Redis cache backend shares rate-limit buckets across processes.

    This is the property you need for "multiple workers": process A increments the
    same counter that process B reads.
    """
    redis_url = os.environ.get("AIWAF_TEST_REDIS_URL") or os.environ.get("AIWAF_REDIS_URL")
    if not redis_url:
        pytest.skip("Set AIWAF_TEST_REDIS_URL to run Redis multi-worker integration test")

    try:
        cache = make_cache_backend(CacheBackendConfig(backend="redis", redis_url=redis_url, key_prefix=""))
        # Best-effort connectivity check (works for redis-py client).
        cache._redis.ping()  # type: ignore[attr-defined]
    except Exception:
        pytest.skip("Redis unavailable or redis package missing")

    unique = uuid.uuid4().hex
    key = build_rate_limit_key("ratelimit", "198.51.100.10", f"/rl/{unique}", key_mode="ip_path", app_key="")

    window = 60
    max_requests = 1
    flood = 100

    ctx = mp.get_context("spawn")

    parent1, child1 = ctx.Pipe(duplex=False)
    p1 = ctx.Process(target=_worker, args=(redis_url, key, window, max_requests, flood, child1))
    p1.start()
    action1 = parent1.recv()
    p1.join(10)
    assert p1.exitcode == 0
    assert action1 != THROTTLE

    parent2, child2 = ctx.Pipe(duplex=False)
    p2 = ctx.Process(target=_worker, args=(redis_url, key, window, max_requests, flood, child2))
    p2.start()
    action2 = parent2.recv()
    p2.join(10)
    assert p2.exitcode == 0

    # Second process sees the first process's timestamp and hits soft limit.
    assert action2 == THROTTLE


def test_ipv6_addresses_are_counted_by_their_network():
    assert rate_limit_address("2001:db8:1:2:aaaa:bbbb:cccc:dddd") == "2001:db8:1:2::/64"
    assert build_rate_limit_key("ratelimit", "2001:db8:1:2::1", "/x") == build_rate_limit_key("ratelimit", "2001:db8:1:2::ffff", "/x")
    assert build_rate_limit_key("ratelimit", "2001:db8:1:2::1", "/x", key_mode="ip") != build_rate_limit_key("ratelimit", "2001:db8:1:3::1", "/x", key_mode="ip")
    assert rate_limit_address("203.0.113.5") == "203.0.113.5"
    assert rate_limit_address("::ffff:203.0.113.5") == "::ffff:203.0.113.5"
    assert rate_limit_address("unknown") == "unknown"


def test_a_route_with_its_own_window_keeps_its_own_count_per_address():
    # Per address, a login rule allowing 5 an hour must count attempts over the whole hour,
    # though page views between them are counted over the 60-second default.
    from aiwaf.core.rate_limit import consume_rate_limit, FLOOD_BLOCK

    class Cache(dict):
        def set(self, key, value, ttl_seconds=None):
            self[key] = value

    cache = Cache()
    login_key = build_rate_limit_key("ratelimit", "203.0.113.7", "/login", key_mode="ip", window=3600, default_window=60)
    page_key = build_rate_limit_key("ratelimit", "203.0.113.7", "/", key_mode="ip", window=60, default_window=60)
    assert page_key == "ratelimit:203.0.113.7"
    assert login_key == "ratelimit:203.0.113.7:w3600"
    actions = []
    for i in range(6):
        now = 1000.0 + 120 * i
        for v in range(3):
            consume_rate_limit(cache, page_key, now=now + 1 + v, window_seconds=60, max_requests=100, flood_threshold=200)
        decision = consume_rate_limit(cache, login_key, now=now, window_seconds=3600, max_requests=5, flood_threshold=50)
        actions.append(decision.action)
    assert actions[:5] == ["allow"] * 5
    assert actions[5] == THROTTLE
    assert FLOOD_BLOCK not in actions
