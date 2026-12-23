from flask import Flask, request
from aiwaf.flask import storage, utils
from aiwaf.core import rust_backend
import pytest


def test_request_reuse_observes_file_and_config_updates(tmp_path, monkeypatch):
    native = pytest.importorskip('aiwaf_rust')
    monkeypatch.setattr(rust_backend, 'aiwaf_rust', native)
    app = Flask(__name__)
    app.config.update(AIWAF_DATA_DIR=str(tmp_path), AIWAF_USE_CSV=True, AIWAF_EXEMPT_PATHS=[])
    calls = []
    original = utils.csv_function
    def counted(name):
        function = original(name)
        return lambda *args: (calls.append(name), function(*args))[1]
    monkeypatch.setattr(utils, 'csv_function', counted)
    with app.test_request_context('/unknown', environ_base={'REMOTE_ADDR': '127.0.0.1'}):
        assert not utils.is_exempt(request)
        assert not utils.is_exempt(request)
        assert calls == ['csv_request_exempt']
        storage.add_path_exemption('/unknown')
        assert utils.is_exempt(request)
        storage.remove_path_exemption('/unknown')
        assert not utils.is_exempt(request)
        app.config['AIWAF_EXEMPT_PATHS'] = ['/unknown']
        assert utils.is_exempt(request)
        app.config['AIWAF_EXEMPT_PATHS'] = []
        storage.add_ip_allowlist('127.0.0.1')
        assert utils.is_exempt(request)
    with app.test_request_context('/unknown', environ_base={'REMOTE_ADDR': '127.0.0.1'}):
        assert utils.is_exempt(request)
        assert len(calls) == 6


def test_the_client_address_is_resolved_once_and_follows_its_inputs(monkeypatch):
    from aiwaf.core import request_context

    app = Flask(__name__)
    calls = []
    resolve = request_context.resolve_client_ip
    monkeypatch.setattr(request_context, 'resolve_client_ip', lambda *args: (calls.append(args), resolve(*args))[1])
    headers = {'X-Forwarded-For': '203.0.113.7', 'X-Real-IP': '203.0.113.8'}
    # One application context, as a shell or test may hold open around several requests.
    with app.app_context():
        with app.test_request_context('/', headers=headers, environ_base={'REMOTE_ADDR': '10.0.0.1'}):
            assert [utils.get_ip(), utils.get_ip()] == ['203.0.113.7'] * 2
            assert len(calls) == 1
            app.config['AIWAF_PROXY_HEADER'] = 'x-real-ip'
            assert utils.get_ip() == '203.0.113.8'
            app.config['AIWAF_TRUSTED_PROXIES'] = ['192.0.2.1']
            assert utils.get_ip() == '10.0.0.1'
            app.config['AIWAF_TRUSTED_PROXIES'].append('10.0.0.1')
            assert utils.get_ip() == '203.0.113.8'
            request.environ['HTTP_X_REAL_IP'] = '203.0.113.9'
            assert utils.get_ip() == '203.0.113.9'
        with app.test_request_context('/', environ_base={'REMOTE_ADDR': '198.51.100.4'}):
            assert utils.get_ip() == '198.51.100.4'
