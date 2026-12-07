"""`aiwaf init` with the real aiwaf-telemetry package, sending to a local endpoint.

Each run is a separate process, as it is for users, so the package reads its settings from the
environment the way it does in the field. Nothing leaves the machine: the endpoint is a server
on 127.0.0.1 that records what it receives.
"""

import http.server
import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

import aiwaf
import aiwaf_telemetry  # noqa: F401  (a test dependency: these tests are about the real package)

pytest.importorskip("flask")

REPO = Path(__file__).resolve().parents[2]

APP = textwrap.dedent(
    """
    from flask import Flask, request

    app = Flask(__name__)


    @app.get("/secret-reports/<int:report_id>")
    def report(report_id):
        return {"id": report_id, "page": request.args.get("page", type=int)}


    @app.post("/private-login")
    def login():
        return {"user": request.form["username"]}
    """
)


class Collector:
    """A local telemetry endpoint that records each request's body."""

    def __init__(self):
        self.bodies = []
        collector = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                collector.bodies.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
                self.send_response(202)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}/api/telemetry/v1/events"

    @property
    def events(self):
        return [event for body in self.bodies for event in json.loads(body)["events"]]

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def project(tmp_path):
    (tmp_path / "secretapp.py").write_text(APP)
    return tmp_path


def run_init(project, collector, *args, **env):
    clean = {k: v for k, v in os.environ.items()
             if not k.startswith("AIWAF_TELEMETRY") and k not in ("DO_NOT_TRACK", "CI", "GITHUB_ACTIONS")}
    clean.update({
        "AIWAF_TELEMETRY_CONFIG": str(project / "telemetry.json"),
        "AIWAF_TELEMETRY_ENDPOINT": collector.url,
        "PYTHONPATH": os.pathsep.join([str(REPO / "py"), clean.get("PYTHONPATH", "")]),
    })
    clean.update(env)
    return subprocess.run(
        [sys.executable, "-m", "aiwaf.cli", "init", "--framework", "flask", *args,
         "--output", str(project / ".aiwaf" / "paths.json"), "--no-audit", "--no-native"],
        cwd=project, env=clean, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
    )


def assert_nothing_private_was_sent(collector, project):
    sent = "".join(collector.bodies)
    for private in ("secret-reports", "private-login", "secretapp", "username", "page", str(project)):
        assert private not in sent, private


def test_a_successful_init_sends_one_init_event(project):
    with Collector() as collector:
        result = run_init(project, collector, "--app", "secretapp:app", AIWAF_TELEMETRY="on")
    assert result.returncode == 0, result.stderr
    assert (project / ".aiwaf" / "paths.json").exists()

    assert len(collector.bodies) == 1
    (event,) = collector.events
    assert event["type"] == "init"
    assert event["command"] == "init" and event["outcome"] == "ok"
    assert event.get("failure") is None
    assert event["route_count"] >= 2
    assert event["runtime"]["language"] == "python"
    assert event["runtime"]["framework"] == "flask"
    assert event["runtime"]["aiwaf_version"] == aiwaf.__version__
    assert_nothing_private_was_sent(collector, project)


def test_a_missing_app_is_reported_as_no_app_without_a_crash(project):
    with Collector() as collector:
        result = run_init(project, collector, "--app", "secretapp:missing", AIWAF_TELEMETRY="on")
    assert result.returncode != 0
    (event,) = collector.events
    assert event["type"] == "init"
    assert event["outcome"] == "failed" and event["failure"] == "no_app"
    assert_nothing_private_was_sent(collector, project)


def test_without_consent_nothing_is_sent_and_nothing_is_saved(project):
    # No AIWAF_TELEMETRY, no saved answer, and no terminal to ask in.
    with Collector() as collector:
        result = run_init(project, collector, "--app", "secretapp:app")
    assert result.returncode == 0, result.stderr
    assert collector.bodies == []
    assert not (project / "telemetry.json").exists()


@pytest.mark.parametrize("env", [{"AIWAF_TELEMETRY": "off"}, {"AIWAF_TELEMETRY": "on", "DO_NOT_TRACK": "1"}])
def test_an_explicit_no_sends_nothing(project, env):
    with Collector() as collector:
        result = run_init(project, collector, "--app", "secretapp:app", **env)
    assert result.returncode == 0, result.stderr
    assert collector.bodies == []


def test_a_saved_yes_sends_with_the_saved_install_id(project):
    (project / "telemetry.json").write_text(json.dumps({"enabled": True, "install_id": "6f1c2a3e-4b5d-4c6e-8f70-123456789abc"}))
    with Collector() as collector:
        result = run_init(project, collector, "--app", "secretapp:app")
    assert result.returncode == 0, result.stderr
    (event,) = collector.events
    assert event["install_id"] == "6f1c2a3e-4b5d-4c6e-8f70-123456789abc"
