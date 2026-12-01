"""Shared rate counts for the native pipeline: Redis counts, aiwaf-rust decides."""
import builtins
import json
import socket
import threading

import pytest

from aiwaf.core.cache_backend import RedisJSONCache
from aiwaf.core.rate_counter import RateCounter, RedisRateCounter, bounded_key
from aiwaf.core.rate_limit import RateCacheUnavailable, consume_rate_limit

rust = pytest.importorskip("aiwaf_rust")
needs_rate_counter = pytest.mark.skipif(
    not getattr(getattr(rust, "NativeCSVPipeline", None), "supports", None)
    or not rust.NativeCSVPipeline.supports("rate_counter"), reason="aiwaf-rust without rate counters")


class FakeRedis:
    """Runs the regular limiter's sliding-window script the way Redis would."""

    def __init__(self):
        self.values = {}

    def eval(self, script, numkeys, key, now, window):
        now, window = float(now), float(window)
        current = [t for t in json.loads(self.values.get(key, "[]")) if now - t < window] + [now]
        self.values[key] = json.dumps(current)
        return self.values[key]


@pytest.fixture
def redis(monkeypatch):
    from aiwaf.core import cache_backend

    fake = FakeRedis()
    monkeypatch.setattr(cache_backend, "_redis_from_url", lambda url, **kwargs: fake)
    return fake


def test_redis_counter_counts_one_window_per_key_under_bounded_keys(redis):
    counter = RedisRateCounter("redis://cache:6379/0")
    assert [counter.count("ratelimit:1.2.3.4:/x", now, 10) for now in (100.0, 101.0, 111.0)] == [1, 2, 1]
    assert list(redis.values) == [bounded_key("aiwaf:native:rate:v1", "ratelimit:1.2.3.4:/x")]
    assert len(next(iter(redis.values))) == len("aiwaf:native:rate:v1:") + 64


@needs_rate_counter
def test_redis_backend_shares_one_limit_across_pipelines(tmp_path, redis):
    from aiwaf.core.csv_pipeline import CSVPipeline

    def worker(name):
        return CSVPipeline({"data_dir": str(tmp_path / name), "exempt_paths": [], "enabled": ["rate_limit"],
                            "manifest_path": str(tmp_path / "none.json"), "rate_max": 3, "rate_flood": 5,
                            "rate_backend": "redis", "rate_redis_url": "redis://cache:6379/0"})

    statuses = []
    for i, pipeline in enumerate([worker("a"), worker("b")] * 2):
        ctx, status, _ = pipeline.begin(ip="8.8.8.8", path="/x" * 500, method="GET", headers={}, query=b"",
                                        body=b"", exists=True, methods={"GET"})
        pipeline.finish(ctx, status or 200)
        statuses.append(status)
    assert statuses == [0, 0, 0, 429]


def test_the_interface_and_redis_settings_are_checked():
    with pytest.raises(NotImplementedError):
        RateCounter().count("k", 1.0, 1.0)
    with pytest.raises(ValueError, match="rate_redis_url"):
        RedisRateCounter("")
    with pytest.raises(ValueError, match="namespace"):
        RedisRateCounter("redis://cache", namespace="x" * 101)


class _RespSocketServer:
    """Minimal RESP TCP server that can drop all active sockets and reject or resume traffic."""

    def __init__(self):
        self.values = {}
        self.offline = False
        self._closed = False
        self._conns = []
        self._lock = threading.Lock()
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", 0))
        self.port = self._server.getsockname()[1]
        self._server.listen(16)
        threading.Thread(target=self._accept_loop, daemon=True).start()

    @staticmethod
    def _close_socket(sock):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass

    def _accept_loop(self):
        while not self._closed:
            try:
                conn, _ = self._server.accept()
            except OSError:
                break
            with self._lock:
                offline = self.offline or self._closed
                if not offline:
                    self._conns.append(conn)
            if offline:
                self._close_socket(conn)
                continue
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        reader = conn.makefile("rb")
        try:
            while not self.offline and not self._closed:
                line = reader.readline()
                if not line or not line.startswith(b"*"):
                    break
                argc = int(line[1:].strip())
                cmd = []
                for _ in range(argc):
                    size = int(reader.readline()[1:].strip())
                    cmd.append(reader.read(size).decode("utf-8"))
                    reader.read(2)
                op = cmd[0].upper()
                if op == "PING":
                    conn.sendall(b"+PONG\r\n")
                elif op == "HELLO":
                    conn.sendall(b"%1\r\n+proto\r\n:3\r\n")
                elif op == "EVAL":
                    key, now, win = cmd[3], float(cmd[4]), float(cmd[5])
                    current = [t for t in json.loads(self.values.get(key, "[]")) if now - t < win] + [now]
                    encoded = json.dumps(current)
                    self.values[key] = encoded
                    payload = encoded.encode("utf-8")
                    conn.sendall(f"${len(payload)}\r\n".encode("ascii") + payload + b"\r\n")
                else:
                    conn.sendall(b"+OK\r\n")
        except OSError:
            pass
        finally:
            try:
                reader.close()
            except OSError:
                pass
            self._close_socket(conn)

    def disconnect(self):
        with self._lock:
            self.offline = True
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            self._close_socket(conn)

    def reconnect(self):
        with self._lock:
            self.offline = False

    def close(self):
        self._closed = True
        self.disconnect()
        self._close_socket(self._server)


@needs_rate_counter
@pytest.mark.parametrize("use_builtin_client", [False, True])
def test_redis_pipeline_fails_closed_on_disconnect_and_recovers(tmp_path, monkeypatch, use_builtin_client):
    from aiwaf.core.csv_pipeline import CSVPipeline

    if use_builtin_client:
        real_import = builtins.__import__
        monkeypatch.setattr(
            builtins,
            "__import__",
            lambda name, *args, **kwargs: (_ for _ in ()).throw(ImportError())
            if name == "redis"
            else real_import(name, *args, **kwargs),
        )

    server = _RespSocketServer()
    try:
        url = f"redis://127.0.0.1:{server.port}/0"
        cfg = {
            "exempt_paths": [],
            "enabled": ["rate_limit"],
            "manifest_path": str(tmp_path / "none.json"),
            "rate_max": 3,
            "rate_flood": 10,
            "rate_backend": "redis",
            "rate_redis_url": url,
        }
        w1 = CSVPipeline({**cfg, "data_dir": str(tmp_path / "a")})
        w2 = CSVPipeline({**cfg, "data_dir": str(tmp_path / "b")})

        def send(pipeline):
            ctx, status, payload = pipeline.begin(
                ip="198.51.100.20", path="/api", method="GET", headers={},
                query=b"", body=b"", exists=True, methods={"GET"},
            )
            pipeline.finish(ctx, status or 200)
            return status, json.loads(payload)

        assert send(w1) == (0, None)
        assert send(w2) == (0, None)

        server.disconnect()
        assert send(w1) == (503, {"error": "temporarily_unavailable"})
        assert send(w2) == (503, {"error": "temporarily_unavailable"})

        server.reconnect()
        assert send(w1) == (0, None)
        assert send(w2) == (429, {"error": "too_many_requests"})

        # Regular RedisJSONCache + consume_rate_limit recovers identically on the same client.
        cache = RedisJSONCache(url, key_prefix="reg:")
        assert consume_rate_limit(cache, "bucket", now=100.0, window_seconds=60, max_requests=2, flood_threshold=5).action == "allow"
        server.disconnect()
        with pytest.raises(RateCacheUnavailable, match="^Rate cache unavailable$"):
            consume_rate_limit(cache, "bucket", now=101.0, window_seconds=60, max_requests=2, flood_threshold=5)
        server.reconnect()
        assert consume_rate_limit(cache, "bucket", now=102.0, window_seconds=60, max_requests=2, flood_threshold=5).action == "allow"
        assert consume_rate_limit(cache, "bucket", now=103.0, window_seconds=60, max_requests=2, flood_threshold=5).action == "throttle"
    finally:
        server.close()
