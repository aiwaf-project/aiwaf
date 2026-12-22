"""Wheel-level coverage: no dependency on the Python AIWAF source tree."""
import json
import csv
import pytest
import aiwaf_rust


def test_wheel_exposes_complete_csv_pipeline(tmp_path):
    engine = aiwaf_rust.NativeCSVPipeline(json.dumps({
        'data_dir':str(tmp_path), 'enabled':['ip_keyword_block', 'logging'], 'exempt_paths':[]}))
    context, status, payload = engine.begin('8.8.8.8', '/docs', 'GET', {}, b'q=1+union+select+2', b'',
        True, True, True, True, False, set(), False, 100., '2026-10-12T00:00:00+00:00')
    assert status == 403
    assert json.loads(payload)['error'] == 'sql_breakout_numeric'
    assert engine.finish(context, status, 100.1, str(len(payload)))[0] == 403
    assert engine.processed_requests == 1
    with (tmp_path / 'requests.csv').open(newline='') as file:
        assert list(csv.DictReader(file))[0]['status_code'] == '403'
    with pytest.raises(RuntimeError, match='already finalized'):
        engine.finish(context, status, 100.1, '0')


def test_wheel_memory_honeypot_is_local_and_keeps_timing_policy(tmp_path):
    config = json.dumps({'data_dir':str(tmp_path), 'enabled':['honeypot'],
                         'exempt_paths':[], 'honeypot_backend':'memory'})
    engine = aiwaf_rust.NativeCSVPipeline(config)
    other = aiwaf_rust.NativeCSVPipeline(config)
    def call(owner, method, now):
        # Only an HTML form post is timed.
        headers = {'CONTENT_TYPE': 'application/x-www-form-urlencoded'} if method == 'POST' else {}
        ctx, status, _ = owner.begin('8.8.8.8', '/form', method, headers, b'', b'', True,
            True, True, True, False, set(), False, now, 'wheel-test')
        owner.finish(ctx, status or 200, now+.01, '0')
        return status
    assert call(engine, 'GET', 100.) == 0
    assert call(other, 'POST', 100.05) == 0
    assert call(engine, 'POST', 100.05) == 403
    assert not (tmp_path / 'pipeline_state.csv').exists()


def test_csv_pipeline_checks_sql_in_headers(tmp_path):
    engine = aiwaf_rust.NativeCSVPipeline(json.dumps({
        'data_dir': str(tmp_path), 'enabled': ['ip_keyword_block'], 'exempt_paths': []}))
    begin = lambda headers: engine.begin('8.8.8.8', '/docs', 'GET', headers, b'q=ok', b'',
        True, True, True, True, False, set(), False, 100., '2026-10-12T00:00:00+00:00')
    _, status, payload = begin({'HTTP_COOKIE': "theme=dark; session=' OR '1'='x'--"})
    assert (status, json.loads(payload)['error']) == (403, 'sql_breakout_single_quote')
    _, status, payload = begin({'HTTP_USER_AGENT': "1' and lo_get(16400)::text::bool and 'true"})
    assert status == 403
    _, status, _ = begin({'HTTP_USER_AGENT': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)', 'HTTP_COOKIE': '_ga=GA1.2.1.1',
                          'HTTP_AUTHORIZATION': "Bearer ' OR 1=1--"})
    assert status != 403
    _, status, _ = begin({'HTTP_X_FORWARDED_FOR': "127.0.0.1' AND SLEEP(5)--"})
    assert status == 403


def test_csv_pipeline_checks_sql_in_the_path(tmp_path):
    engine = aiwaf_rust.NativeCSVPipeline(json.dumps({
        'data_dir': str(tmp_path), 'enabled': ['ip_keyword_block'], 'exempt_paths': []}))
    begin = lambda path: engine.begin('8.8.8.8', path, 'GET', {}, b'', b'',
        True, True, True, True, False, set(), False, 100., '2026-10-12T00:00:00+00:00')
    _, status, payload = begin('/post/1234%20OR%201=1')
    assert (status, json.loads(payload)['error']) == (403, 'sql_breakout_numeric')
    _, status, _ = begin("/users/o'reilly")
    assert status != 403


@pytest.mark.skipif(not __import__("os").path.exists("/dev/full"), reason="needs /dev/full")
def test_a_request_log_that_cant_be_written_doesnt_fail_requests(tmp_path, caplog):
    import logging
    import os

    log = tmp_path / "requests.csv"
    engine = aiwaf_rust.NativeCSVPipeline(json.dumps({
        'data_dir': str(tmp_path), 'enabled': ['logging'], 'exempt_paths': [], 'log_path': str(log)}))
    def request():
        context, status, _ = engine.begin('8.8.8.8', '/docs', 'GET', {}, b'', b'', True, True, True, True, False,
                                          set(), False, 100., '2026-10-12T00:00:00+00:00')
        return engine.finish(context, 200, 100.1, '0')
    assert request()[0] == 200
    # The disk fills up: writes now fail with "no space left on device".
    log.unlink()
    os.symlink("/dev/full", log)
    with caplog.at_level(logging.WARNING, "aiwaf.native"):
        assert [request()[0] for _ in range(3)] == [200, 200, 200]
    assert caplog.text.count("couldn't write the request log") <= 1
