from aiwaf.core.path_manifest import (
    build_manifest,
    build_route_entry,
    compile_manifest_to_path_rules,
    compute_context_hash,
    is_internal_aiwaf_path,
)


def test_manifest_context_hash_is_stable_for_same_routes():
    routes = {
        "/login/": {
            "methods": ["GET", "POST"],
            "view": "LoginView",
            "protections": {"rate_limit": {"requests": 30, "window_seconds": 60}},
        }
    }

    assert compute_context_hash(routes) == compute_context_hash(dict(routes))


def test_internal_aiwaf_paths_are_reserved():
    assert is_internal_aiwaf_path("/aiwaf")
    assert is_internal_aiwaf_path("/aiwaf/status")
    assert is_internal_aiwaf_path("aiwaf/admin")
    assert is_internal_aiwaf_path("/.aiwaf")
    assert is_internal_aiwaf_path("/.aiwaf/paths.json")
    assert not is_internal_aiwaf_path("/docs/aiwaf/")
    assert not is_internal_aiwaf_path("/api/aiwaf-status/")


def test_build_route_entry_classifies_api_route():
    path, entry = build_route_entry(
        path="/api/users/",
        methods=["GET", "POST"],
        view="UserViewSet",
        metadata={"response_type": "json", "auth_required": True},
    )

    assert path == "/api/users/"
    assert entry["category"] == "api"
    assert entry["response_type"] == "json"
    assert entry["auth_required"] is True
    assert entry["protections"]["rate_limit"]["requests"] == 120


def test_build_route_entry_classifies_portal_route_as_authenticated_app():
    path, entry = build_route_entry(
        path="/portal/classes/",
        methods=["GET"],
        view="portal.views.classes",
    )

    assert path == "/portal/classes/"
    assert entry["methods"] == ["GET"]
    assert entry["category"] == "app"
    assert entry["auth_required"] is True


def test_build_route_entry_keeps_portal_upload_detection_authenticated():
    path, entry = build_route_entry(
        path="/portal/profile/upload/photo/",
        methods=["GET", "POST"],
        view="portal.views.upload_photo",
    )

    assert path == "/portal/profile/upload/photo/"
    assert entry["category"] == "upload"
    assert entry["auth_required"] is True
    assert "payload_validation" in entry["protections"]


def test_build_route_entry_uses_auth_detector_metadata():
    path, entry = build_route_entry(
        path="/token/",
        methods=["POST"],
        view="app.login",
        metadata={
            "auth_action": "token_login",
            "auth_confidence": 0.9,
            "auth_signals": ["OAuth2PasswordRequestForm", "create_access_token"],
        },
    )

    assert path == "/token/"
    assert entry["category"] == "auth"
    assert entry["auth_action"] == "token_login"
    assert entry["auth_confidence"] == 0.9
    assert "create_access_token" in entry["auth_signals"]


def test_build_route_entry_uses_api_detector_metadata():
    path, entry = build_route_entry(
        path="/users/",
        methods=["POST"],
        view="app.users",
        metadata={
            "response_type": "json",
            "payload_type": "json",
            "api_confidence": 0.94,
            "api_signals": ["JsonResponse", "request.body"],
            "request_body": True,
        },
    )

    assert path == "/users/"
    assert entry["category"] == "api"
    assert entry["response_type"] == "json"
    assert entry["payload_type"] == "json"
    assert entry["api_confidence"] == 0.94
    assert entry["request_body"] is True
    assert "payload_validation" in entry["protections"]
    assert "content_type_validation" in entry["protections"]


def test_build_route_entry_uses_form_payload_metadata():
    path, entry = build_route_entry(
        path="/contact/",
        methods=["GET", "POST"],
        view="app.contact",
        metadata={
            "response_type": "mixed",
            "payload_type": "form",
            "form_confidence": 0.75,
            "form_signals": ["request.POST", "render", "redirect"],
            "request_body": True,
        },
    )

    assert path == "/contact/"
    assert entry["category"] == "form"
    assert entry["response_type"] == "mixed"
    assert entry["payload_type"] == "form"
    assert entry["form_confidence"] == 0.75
    assert entry["request_body"] is True
    assert "request.POST" in entry["form_signals"]
    assert entry["protections"]["rate_limit"]["requests"] == 30
    assert "payload_validation" in entry["protections"]


def test_compile_manifest_to_path_rules_maps_protections_to_existing_rules():
    manifest = build_manifest(
        framework="test",
        routes={
            "/api/users/": {
                "methods": ["GET"],
                "view": "UserViewSet",
                "protections": {
                    "rate_limit": {"requests": 120, "window_seconds": 60, "flood": 200},
                    "header_validation": {"enabled": False},
                    "honeypot": {"enabled": False},
                },
            }
        },
    )

    rules = compile_manifest_to_path_rules(manifest)

    assert rules == [
        {
            "PREFIX": "/api/users/",
            "DISABLE": ["header_validation", "honeypot"],
            "RATE_LIMIT": {"WINDOW": 60, "MAX": 120, "FLOOD": 200},
        }
    ]


def test_write_found_manifest_refuses_one_with_no_routes(tmp_path):
    import json

    import pytest

    from aiwaf.core.path_manifest import EmptyManifestError, write_found_manifest

    output = tmp_path / "paths.json"
    output.write_text('{"routes": {"/kept": {}}}', encoding="utf-8")
    with pytest.raises(EmptyManifestError, match="No routes found in app:app, so .*paths.json was not written"):
        write_found_manifest({"routes": {}}, output, "app:app")
    assert json.loads(output.read_text(encoding="utf-8")) == {"routes": {"/kept": {}}}
    write_found_manifest({"routes": {"/a": {}}}, output, "app:app")
    assert json.loads(output.read_text(encoding="utf-8")) == {"routes": {"/a": {}}}


def test_write_manifest_is_atomic(tmp_path):
    import json

    import pytest

    from aiwaf.core.path_manifest import write_manifest

    output = tmp_path / "paths.json"
    write_manifest({"routes": {"/a": {}}}, output)
    with pytest.raises(TypeError):
        write_manifest({"routes": {"/b": object()}}, output)
    assert json.loads(output.read_text(encoding="utf-8")) == {"routes": {"/a": {}}}
    assert [path.name for path in tmp_path.iterdir()] == ["paths.json"]


def test_policy_hash_tracks_post_audit_inputs_while_preserving_context_hash(tmp_path, monkeypatch):
    from aiwaf.core.route_risks import audit_into_manifest

    source = tmp_path / "app.py"
    source.write_text("def search(request):\n    return request.args.get('q')\n", encoding="utf-8")

    routes = {"/search": {"methods": ["GET"], "view": "search"}}
    without_inputs = build_manifest(framework="flask", routes=routes)
    with_inputs = build_manifest(framework="flask", routes=routes)

    monkeypatch.delenv("AIWAF_INPUTS_FILE", raising=False)
    monkeypatch.chdir(tmp_path)
    audit_into_manifest(without_inputs, str(tmp_path))

    inputs_file = tmp_path / ".aiwaf" / "inputs.json"
    inputs_file.parent.mkdir(parents=True, exist_ok=True)
    inputs_file.write_text('{"/search": {"inputs": {"page": "int"}, "complete": true}}', encoding="utf-8")
    audit_into_manifest(with_inputs, str(tmp_path))

    assert without_inputs["context_hash"] == with_inputs["context_hash"]
    assert without_inputs["policy_hash"] != with_inputs["policy_hash"]
    assert with_inputs["routes"]["/search"]["inputs"] == {"q": "text", "page": "int"}


def test_policy_hash_stays_portable_when_moving_checkouts_and_changes_on_rule_change(tmp_path):
    from aiwaf.core.route_risks import audit_into_manifest

    checkout_a = tmp_path / "checkout-a"
    checkout_b = tmp_path / "checkout-b"
    routes_data = {"/items": {"methods": ["GET"], "view": "list_items"}}
    for checkout in (checkout_a, checkout_b):
        checkout.mkdir(parents=True, exist_ok=True)
        (checkout / "app.py").write_text("def list_items(request):\n    return request.args.get('q')\n", encoding="utf-8")

    manifest_a = build_manifest(framework="flask", routes={
        "/items": {**routes_data["/items"], "source_file": str(checkout_a / "app.py")},
    })
    manifest_b = build_manifest(framework="flask", routes={
        "/items": {**routes_data["/items"], "source_file": str(checkout_b / "app.py")},
    })
    audit_into_manifest(manifest_a, str(checkout_a))
    audit_into_manifest(manifest_b, str(checkout_b))

    assert manifest_a["routes"]["/items"]["source_file"] != manifest_b["routes"]["/items"]["source_file"]
    assert manifest_a["policy_hash"] == manifest_b["policy_hash"]

    changed = build_manifest(framework="flask", routes=routes_data)
    audit_into_manifest(changed, str(checkout_b))
    changed["routes"]["/items"]["protections"] = {"rate_limit": {"enabled": True}}
    from aiwaf.core.path_manifest import compute_policy_hash
    changed["policy_hash"] = compute_policy_hash(changed["routes"])
    assert changed["policy_hash"] != manifest_a["policy_hash"]


def test_a_new_manifest_follows_the_umask(tmp_path):
    import os
    import stat

    from aiwaf.core.path_manifest import write_manifest

    previous = os.umask(0o077)
    try:
        written = write_manifest({"routes": {}}, tmp_path / "private" / "paths.json")
    finally:
        os.umask(previous)
    assert stat.S_IMODE(written.stat().st_mode) == 0o600


def test_routes_are_static_only_when_a_file_view_answers_them():
    from aiwaf.core.path_manifest import classify_route

    # App routes named like files or folders keep every check.
    for path in ("/media/export", "/api/export/report.js", "/static/app.css"):
        entry = classify_route(path)
        assert entry["category"] != "static"
        assert entry["protections"]["header_validation"] == {"enabled": True}
    assert classify_route("/static/<path>", metadata={"static_handler": True})["category"] == "static"


def test_current_path_rules_are_reused_until_the_manifest_or_settings_change(tmp_path):
    import json
    import os

    from aiwaf.core.path_manifest import current_path_rules

    manifest = tmp_path / "paths.json"
    explicit = [{"PREFIX": "/api/", "DISABLE": ["honeypot"]}]

    def write(name, age):
        manifest.write_text(json.dumps({"routes": {"/x": {"protections": {name: {"enabled": False}}}}}), encoding="utf-8")
        when = manifest.stat().st_mtime - age
        os.utime(manifest, (when, when))

    def disabled():
        return [rule["DISABLE"] for rule in current_path_rules(explicit, manifest_path=manifest)]

    assert disabled() == [["honeypot"]]
    write("rate_limit", 60)
    assert disabled() == [["honeypot"], ["rate_limit"]]
    assert current_path_rules(explicit, manifest_path=manifest) is current_path_rules(list(explicit), manifest_path=manifest)
    # A rule edited in place, as the settings of a running app can be.
    explicit[0]["DISABLE"].append("logging")
    assert disabled() == [["honeypot", "logging"], ["rate_limit"]]
    # A name of the same length, so only the file's times tell. A file just written is always read.
    write("ai_anomaly", 30)
    assert disabled()[1] == ["ai_anomaly"]
    for name in ("rate_limit", "ai_anomaly", "rate_limit"):
        write(name, 0)
        assert disabled()[1] == [name]
    manifest.unlink()
    assert disabled() == [["honeypot", "logging"]]


def test_current_path_rules_are_read_again_after_a_failed_read(tmp_path, monkeypatch):
    import json
    import os
    from pathlib import Path

    from aiwaf.core.path_manifest import current_path_rules

    manifest = tmp_path / "paths.json"
    manifest.write_text(json.dumps({"routes": {"/login": {"protections": {"rate_limit": {"requests": 3}}}}}), encoding="utf-8")
    os.utime(manifest, (1_700_000_000, 1_700_000_000))

    def failing(*_args, **_kwargs):
        raise OSError(24, "Too many open files")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", failing)
        assert current_path_rules([], manifest_path=manifest) == []
    rules = current_path_rules([], manifest_path=manifest)
    assert rules == [{"PREFIX": "/login/", "RATE_LIMIT": {"MAX": 3}}]
    # Once read, the rules outlast a later failure.
    monkeypatch.setattr(Path, "read_text", failing)
    assert current_path_rules([], manifest_path=manifest) is rules
