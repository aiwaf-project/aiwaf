import sys
import types

import pytest

from aiwaf.core import telemetry_hook
from aiwaf.core.telemetry_hook import InitRun, aiwaf_version, load_client, manifest_counts


class FakeTelemetry:
    def __init__(self, consent=True):
        self.consent = consent
        self.calls = []

    def ask_consent(self):
        self.calls.append(("ask_consent",))
        return self.consent

    def configure(self, **kwargs):
        self.calls.append(("configure", kwargs))

    def report_exception(self, exc):
        self.calls.append(("report_exception", type(exc).__name__))

    def report_init(self, *args):
        self.calls.append(("report_init",) + args)

    def flush(self):
        self.calls.append(("flush",))

    def named(self, name):
        return [call for call in self.calls if call[0] == name]


MANIFEST = {"routes": {
    "/a": {"inputs_complete": True},
    "/b": {"inputs_complete": False, "inputs_incomplete": [
        {"code": "unread_view", "detail": "the audit didn't read app/views.py"},
        {"code": "unread_view", "detail": "again"},
        {"code": "helper_not_followed", "detail": "x"},
    ]},
    "/c": {"inputs_complete": False, "inputs_incomplete": [{"code": "unread_view"}, "not a reason", {"detail": "no code"}]},
    "/d": "not a route",
}}


def test_manifest_counts_routes_and_reason_codes_once_per_route():
    assert manifest_counts(MANIFEST) == (4, 2, {"unread_view": 2, "helper_not_followed": 1})
    assert manifest_counts(None) == (0, 0, {})
    assert manifest_counts({"routes": []}) == (0, 0, {})


def test_load_client_is_none_without_the_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "aiwaf_telemetry", None)
    assert load_client() is None


def test_load_client_returns_the_package(monkeypatch):
    module = types.ModuleType("aiwaf_telemetry")
    monkeypatch.setitem(sys.modules, "aiwaf_telemetry", module)
    assert load_client() is module


def test_aiwaf_version_is_the_running_code_and_matches_pyproject():
    import re
    from pathlib import Path

    pyproject = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text()
    assert aiwaf_version() == re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1)


def test_aiwaf_version_is_none_when_it_cannot_be_read(monkeypatch):
    monkeypatch.setitem(sys.modules, "aiwaf", None)
    assert aiwaf_version() is None


def test_a_successful_run_sends_one_report():
    fake = FakeTelemetry()
    run = InitRun("init", telemetry=fake)
    run.framework, run.manifest = "fast", MANIFEST
    run.finish(True)
    assert fake.named("configure")[0][1]["framework"] == "fastapi"
    assert fake.named("report_init") == [("report_init", "init", "ok", None, 4, 2, {"unread_view": 2, "helper_not_followed": 1})]
    assert fake.calls[-1] == ("flush",)


def test_a_failed_run_reports_its_step_and_the_exception():
    fake = FakeTelemetry()
    run = InitRun("init", telemetry=fake)
    run.stage = telemetry_hook.BUILD
    run.finish(False, ValueError("secret"))
    assert fake.named("report_exception") == [("report_exception", "ValueError")]
    assert fake.named("report_init")[0][2:4] == ("failed", "build_failed")


def test_an_error_loading_the_users_app_is_not_reported_as_a_crash():
    fake = FakeTelemetry()
    run = InitRun(telemetry=fake)
    run.stage = telemetry_hook.APP_LOAD
    run.finish(False, ModuleNotFoundError("myapp"))
    assert fake.named("report_exception") == []
    assert fake.named("report_init")[0][2:4] == ("failed", "app_load_failed")


def test_a_system_exit_is_not_reported_as_a_crash():
    fake = FakeTelemetry()
    InitRun(telemetry=fake).finish(False, SystemExit(1))
    assert fake.named("report_exception") == []


def test_nothing_is_sent_without_consent():
    fake = FakeTelemetry(consent=False)
    InitRun(telemetry=fake).finish(True)
    assert fake.calls == [("ask_consent",)]


def test_nothing_happens_without_the_package(monkeypatch):
    monkeypatch.setattr(telemetry_hook, "load_client", lambda: None)
    InitRun().finish(True)


def test_a_broken_client_never_breaks_init():
    class Broken(FakeTelemetry):
        def report_init(self, *args):
            raise RuntimeError("boom")

    InitRun(telemetry=Broken()).finish(True)


@pytest.fixture
def fake_client(monkeypatch):
    fake = FakeTelemetry()
    monkeypatch.setattr(telemetry_hook, "load_client", lambda: fake)
    return fake


def test_cli_init_reports_a_successful_run(fake_client, tmp_path, monkeypatch):
    from aiwaf.cli import _handle_init

    (tmp_path / "app.py").write_text(
        "from flask import Flask, request\n"
        "app = Flask(__name__)\n"
        "@app.route('/items')\n"
        "def items():\n"
        "    return request.args.get('q', '')\n"
    )
    monkeypatch.chdir(tmp_path)
    _handle_init(["--framework", "flask", "--app", "app:app", "--output", str(tmp_path / "paths.json"), "--no-native"])
    report = fake_client.named("report_init")[0]
    assert report[1:4] == ("init", "ok", None)
    assert report[4] >= 1
    assert fake_client.named("configure")[0][1]["framework"] == "flask"


def test_cli_init_reports_a_missing_app(fake_client, tmp_path, monkeypatch):
    from aiwaf.cli import _handle_init

    (tmp_path / "empty_app.py").write_text("x = 1\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        _handle_init(["--framework", "flask", "--app", "empty_app:app", "--no-native"])
    assert fake_client.named("report_init")[0][2:4] == ("failed", "no_app")


def test_cli_init_reports_a_usage_error(fake_client):
    from aiwaf.cli import _handle_init

    with pytest.raises(SystemExit):
        _handle_init(["--framework", "nope"])
    assert fake_client.named("report_init")[0][2:4] == ("failed", "usage")


def test_cli_init_reports_an_unexpected_error(fake_client, monkeypatch):
    import aiwaf.cli

    def boom(argv, run):
        run.stage = telemetry_hook.BUILD
        raise RuntimeError("boom")

    monkeypatch.setattr(aiwaf.cli, "_run_init", boom)
    with pytest.raises(RuntimeError):
        aiwaf.cli._handle_init([])
    assert fake_client.named("report_exception") == [("report_exception", "RuntimeError")]
    assert fake_client.named("report_init")[0][2:4] == ("failed", "build_failed")


def test_csv_pipeline_counts_stage_only_on_real_block(tmp_path, monkeypatch):
    from aiwaf.core.csv_pipeline import CSVPipeline

    recorded = []
    monkeypatch.setattr(
        telemetry_hook,
        "count_runtime_rule",
        lambda rule, *, framework, mode="block": recorded.append((rule, framework, mode)),
    )

    class FakeContext:
        sql_monitor = None
        schema_event = None
        blocked_stage = "geo_block"

        def take_effects(self):
            return []

    class FakeNative:
        def begin(self, *args, **kwargs):
            return (FakeContext(), 403, '{"error":"blocked"}')

        def finish(self, context, *args, **kwargs):
            return (200, "null") if context.blocked_stage is None else (403, '{"error":"blocked"}')

    pipe = CSVPipeline.__new__(CSVPipeline)
    pipe.monitor = False
    pipe.framework = "flask"
    pipe.stores = None
    pipe.native = FakeNative()
    pipe._monitor_meta = {}
    pipe._store_cache = {}
    pipe._store_cache_seconds = 0
    pipe.rate_override = lambda _path: {}
    pipe.route_rule = lambda *_a: None

    pipe._route = lambda *_a: (set(), {}, None)
    pipe.begin(ip="1.2.3.4", path="/blocked", method="GET", headers={}, query=b"", body=b"",
               exists=False, methods={"GET"})
    assert recorded == [("geo_block", "flask", "block")]

    recorded.clear()
    allow_ctx = FakeContext()
    allow_ctx.blocked_stage = None
    pipe.finish(allow_ctx, 200)
    assert recorded == []

    post_ctx = FakeContext()
    post_ctx.blocked_stage = "ai_anomaly"
    pipe.finish(post_ctx, 200)
    assert recorded == [("ai_anomaly", "flask", "block")]


def test_runtime_exception_and_after_fork_reset(monkeypatch):
    class RuntimeFake(FakeTelemetry):
        def count_rule(self, rule, mode="block"):
            self.calls.append(("count_rule", rule, mode))

        def add_exemptions(self, mode="block"):
            self.calls.append(("add_exemptions", mode))

    fake = RuntimeFake()
    monkeypatch.setattr(telemetry_hook, "load_client", lambda: fake)
    telemetry_hook._after_fork()

    telemetry_hook.report_runtime_exception(RuntimeError("store boom"), framework="flask")
    assert fake.named("configure")[0][1]["framework"] == "flask"
    assert fake.named("report_exception") == [("report_exception", "RuntimeError")]
    assert "flask" in telemetry_hook._configured

    telemetry_hook._after_fork()
    assert telemetry_hook._configured == set()

    # Re-calling after fork configures again and swallows client errors.
    fake.report_exception = lambda _exc: (_ for _ in ()).throw(RuntimeError("telemetry boom"))
    telemetry_hook.report_runtime_exception(ValueError("x"), framework="flask")
    assert len(fake.named("configure")) == 2
    telemetry_hook._after_fork()
