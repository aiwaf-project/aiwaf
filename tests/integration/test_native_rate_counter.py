"""Native rate limits shared through a real Redis."""
import json
import os
import socket
import threading
import uuid
from urllib.parse import urlparse, urlunparse

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get('AIWAF_TEST_REDIS_URL'),
    reason='Set AIWAF_TEST_REDIS_URL to a dedicated test Redis instance')


class _RedisTcpProxy:
    """Forwards TCP traffic to live Redis and lets tests simulate an outage cleanly."""

    def __init__(self, target_host: str, target_port: int):
        self._target = (target_host, target_port)
        self._lock = threading.Lock()
        self._active: list[socket.socket] = []
        self._offline = False
        self._closed = False
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(('127.0.0.1', 0))
        self.port = self._server.getsockname()[1]
        self._server.listen(16)
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _accept_loop(self):
        while not self._closed:
            try:
                client, _ = self._server.accept()
            except OSError:
                break
            with self._lock:
                offline = self._offline or self._closed
            if offline:
                self._close_socket(client)
                continue
            try:
                upstream = socket.create_connection(self._target, timeout=2.0)
                upstream.settimeout(None)
            except OSError:
                self._close_socket(client)
                continue
            with self._lock:
                if self._offline or self._closed:
                    self._close_socket(client)
                    self._close_socket(upstream)
                    continue
                self._active.extend((client, upstream))
            threading.Thread(target=self._pump, args=(client, upstream), daemon=True).start()
            threading.Thread(target=self._pump, args=(upstream, client), daemon=True).start()

    def _pump(self, src: socket.socket, dst: socket.socket):
        try:
            while True:
                data = src.recv(65536)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass
        finally:
            self._close_socket(src)
            self._close_socket(dst)

    @staticmethod
    def _close_socket(sock: socket.socket):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass

    def disconnect(self):
        with self._lock:
            self._offline = True
            sockets = list(self._active)
            self._active.clear()
        for sock in sockets:
            self._close_socket(sock)

    def reconnect(self):
        with self._lock:
            self._offline = False

    def close(self):
        self._closed = True
        self.disconnect()
        self._close_socket(self._server)


def _proxy_redis_url(redis_url: str, proxy_port: int) -> str:
    parsed = urlparse(redis_url)
    auth = ''
    if parsed.username is not None:
        auth = parsed.username
        if parsed.password is not None:
            auth += f':{parsed.password}'
        auth += '@'
    return urlunparse(parsed._replace(netloc=f'{auth}127.0.0.1:{proxy_port}'))


def test_two_pipelines_share_one_redis_limit(tmp_path):
    rust = pytest.importorskip('aiwaf_rust')
    if not rust.NativeCSVPipeline.supports('rate_counter'):
        pytest.skip('aiwaf-rust without rate counters')
    from aiwaf.core.csv_pipeline import CSVPipeline

    namespace = f'aiwaf:test:{uuid.uuid4().hex}'

    def worker(name):
        return CSVPipeline({'data_dir': str(tmp_path / name), 'exempt_paths': [], 'enabled': ['rate_limit'],
                            'manifest_path': str(tmp_path / 'none.json'), 'rate_max': 2, 'rate_flood': 10,
                            'rate_backend': 'redis', 'rate_redis_url': os.environ['AIWAF_TEST_REDIS_URL'],
                            'rate_cache_namespace': namespace})

    workers = [worker('a'), worker('b')]
    statuses = []
    for i in range(3):
        ctx, status, _ = workers[i % 2].begin(ip='198.51.100.9', path='/api', method='GET', headers={},
                                              query=b'', body=b'', exists=True, methods={'GET'})
        workers[i % 2].finish(ctx, status or 200)
        statuses.append(status)
    assert statuses == [0, 0, 429]


def test_two_pipelines_fail_closed_when_redis_disconnects_and_recover(tmp_path):
    rust = pytest.importorskip('aiwaf_rust')
    if not rust.NativeCSVPipeline.supports('rate_counter'):
        pytest.skip('aiwaf-rust without rate counters')
    from aiwaf.core.csv_pipeline import CSVPipeline

    parsed = urlparse(os.environ['AIWAF_TEST_REDIS_URL'])
    if (parsed.scheme or '').lower() != 'redis':
        pytest.skip('TCP proxy disconnect test requires plain redis:// URL')

    proxy = _RedisTcpProxy(parsed.hostname or '127.0.0.1', parsed.port or 6379)
    try:
        proxy_url = _proxy_redis_url(os.environ['AIWAF_TEST_REDIS_URL'], proxy.port)
        namespace = f'aiwaf:test:{uuid.uuid4().hex}'

        def worker(name):
            return CSVPipeline({'data_dir': str(tmp_path / name), 'exempt_paths': [], 'enabled': ['rate_limit'],
                                'manifest_path': str(tmp_path / 'none.json'), 'rate_max': 3, 'rate_flood': 10,
                                'rate_backend': 'redis', 'rate_redis_url': proxy_url,
                                'rate_cache_namespace': namespace})

        def send(p):
            ctx, status, payload = p.begin(ip='198.51.100.11', path='/api', method='GET', headers={},
                                           query=b'', body=b'', exists=True, methods={'GET'})
            p.finish(ctx, status or 200)
            return status, json.loads(payload)

        worker_a, worker_b = worker('a'), worker('b')
        assert send(worker_a) == (0, None)
        assert send(worker_b) == (0, None)

        proxy.disconnect()
        assert send(worker_a) == (503, {'error': 'temporarily_unavailable'})
        assert send(worker_b) == (503, {'error': 'temporarily_unavailable'})

        proxy.reconnect()
        assert send(worker_a) == (0, None)
        assert send(worker_b) == (429, {'error': 'too_many_requests'})
        assert send(worker_a) == (429, {'error': 'too_many_requests'})
    finally:
        proxy.close()
