import json
import sys

import pytest

from aiwaf.cli import _handle_audit, _handle_init, main


def _drop_app_module():
    sys.modules.pop("app", None)


def test_unified_init_imports_flask_app_from_current_project_directory(monkeypatch, tmp_path):
    pytest.importorskip("flask")
    _drop_app_module()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text(
        "from flask import Flask\n"
        "app = Flask(__name__)\n"
        "@app.get('/health/')\n"
        "def health():\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )

    _handle_init(["--framework", "flask", "--app", "app:app"])

    manifest = json.loads((tmp_path / ".aiwaf" / "paths.json").read_text(encoding="utf-8"))
    assert manifest["framework"] == "flask"
    assert "/health/" in manifest["routes"]


def test_unified_init_imports_fastapi_app_from_current_project_directory(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    _drop_app_module()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text(
        "from fastapi import FastAPI\n"
        "app = FastAPI()\n"
        "@app.get('/health/')\n"
        "def health():\n"
        "    return {'ok': True}\n",
        encoding="utf-8",
    )

    _handle_init(["--framework", "fastapi", "--app", "app:app"])

    manifest = json.loads((tmp_path / ".aiwaf" / "paths.json").read_text(encoding="utf-8"))
    assert manifest["framework"] == "fastapi"
    assert "/health/" in manifest["routes"]
@pytest.mark.parametrize("framework", ["flask", "fastapi", "django"])
def test_installed_frameworks_detect_and_main_dispatch(monkeypatch, framework):
    import types
    from aiwaf import cli

    calls = []
    monkeypatch.setattr(cli, "_installed_frameworks", lambda: [framework])
    if framework == "django":
        module = types.ModuleType("django.core.management")
        module.execute_from_command_line = lambda argv: calls.append(argv)
        monkeypatch.setitem(sys.modules, "django.core.management", module)
    else:
        module_name = "aiwaf.flask.cli" if framework == "flask" else "aiwaf.fast.cli"
        module = types.ModuleType(module_name)
        module.main = lambda: calls.append(list(sys.argv))
        monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(sys, "argv", ["aiwaf", "status"])
    cli.main()
    assert calls == [["aiwaf " + framework, "status"]]


@pytest.mark.parametrize("installed", [[], ["flask", "fastapi"]])
def test_bare_command_requires_explicit_choice_when_no_single_framework(monkeypatch, installed):
    from aiwaf import cli

    monkeypatch.setattr(cli, "_installed_frameworks", lambda: installed)
    monkeypatch.setattr(sys, "argv", ["aiwaf", "status"])
    with pytest.raises(SystemExit, match="aiwaf flask"):
        cli.main()


@pytest.mark.parametrize("alias", ["flask", "fast", "fastapi"])
def test_explicit_framework_bypasses_installed_detection(monkeypatch, alias):
    import types
    from aiwaf import cli

    monkeypatch.setattr(cli, "_installed_frameworks", lambda: pytest.fail("explicit framework should bypass detection"))
    calls = []
    module_name = "aiwaf.flask.cli" if alias == "flask" else "aiwaf.fast.cli"
    module = types.ModuleType(module_name)
    module.main = lambda: calls.append(list(sys.argv))
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(sys, "argv", ["aiwaf", alias, "status"])
    cli.main()
    assert calls == [["aiwaf " + alias, "status"]]


def test_detect_calls_django_trainer(monkeypatch):
    from aiwaf import cli

    calls = []
    monkeypatch.setattr("aiwaf.django.trainer.train", lambda: calls.append(True))
    cli.aiwaf_detect([])
    assert calls == [True]


def test_detect_reads_its_arguments_from_the_command_line(monkeypatch):
    from aiwaf import cli

    calls = []
    monkeypatch.setattr("aiwaf.django.trainer.train", lambda: calls.append(True))
    monkeypatch.setattr(sys, "argv", ["aiwaf-detect"])
    cli.aiwaf_detect()
    assert calls == [True]


def test_detect_without_django_says_to_install_it(monkeypatch, capsys):
    from aiwaf import cli

    monkeypatch.setitem(sys.modules, "django", None)
    with pytest.raises(SystemExit) as exit_info:
        cli.aiwaf_detect([])
    assert exit_info.value.code == 1
    assert "pip install aiwaf[django]" in capsys.readouterr().err


def test_detect_sets_up_django_when_settings_are_configured_but_apps_are_not(monkeypatch):
    import django
    from django.apps import apps
    from aiwaf import cli

    calls = []
    monkeypatch.setattr(apps, "ready", False)
    monkeypatch.setattr(django, "setup", lambda: calls.append("setup"))
    monkeypatch.setattr("aiwaf.django.trainer.train", lambda: calls.append("train"))
    cli.aiwaf_detect([])
    assert calls == ["setup", "train"]


def test_detect_reports_a_django_setup_failure(monkeypatch):
    import django
    from django.apps import apps
    from aiwaf import cli

    def broken():
        raise RuntimeError("bad INSTALLED_APPS")

    monkeypatch.setattr(apps, "ready", False)
    monkeypatch.setattr(django, "setup", broken)
    with pytest.raises(SystemExit) as exit_info:
        cli.aiwaf_detect([])
    assert str(exit_info.value) == "Could not initialize Django settings: bad INSTALLED_APPS"


def test_detect_reports_why_the_trainer_could_not_load(monkeypatch):
    from aiwaf import cli

    monkeypatch.setitem(sys.modules, "aiwaf.django.trainer", None)
    with pytest.raises(SystemExit) as exit_info:
        cli.aiwaf_detect([])
    message = str(exit_info.value)
    assert message.startswith("Could not load the AIWAF Django trainer:")
    assert "pip install" not in message


def _run_detect(cwd, *args):
    import os
    import subprocess
    from pathlib import Path

    env = {key: value for key, value in os.environ.items() if key != "DJANGO_SETTINGS_MODULE"}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "py")
    return subprocess.run(
        [sys.executable, "-c", "from aiwaf.cli import aiwaf_detect; aiwaf_detect()", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_detect_outside_a_project_says_how_to_point_at_settings(tmp_path):
    result = _run_detect(tmp_path)
    assert result.returncode == 1
    assert "Django settings are not configured" in result.stderr
    assert "--settings" in result.stderr
    assert "pip install" not in result.stderr


def test_detect_finds_the_settings_manage_py_names(tmp_path):
    (tmp_path / "manage.py").write_text(
        "import os\nos.environ.setdefault('DJANGO_SETTINGS_MODULE', 'missingproject.settings')\n",
        encoding="utf-8",
    )
    result = _run_detect(tmp_path)
    assert result.returncode == 1
    assert "Could not initialize Django settings" in result.stderr
    assert "missingproject" in result.stderr


def test_detect_settings_flag_names_the_module(tmp_path):
    result = _run_detect(tmp_path, "--settings", "otherproject.settings")
    assert result.returncode == 1
    assert "otherproject" in result.stderr


VULNERABLE_VIEW = (
    "import os\n"
    "def view(request):\n"
    "    os.system(request.GET['cmd'])\n"
)


def test_audit_exit_codes_and_reports(tmp_path, capsys):
    (tmp_path / "views.py").write_text(VULNERABLE_VIEW, encoding="utf-8")

    assert _handle_audit([str(tmp_path)]) == 0
    assert "found 1 possible" in capsys.readouterr().out
    assert _handle_audit([str(tmp_path), "--fail-on-findings"]) == 1
    capsys.readouterr()

    report = tmp_path / "report.json"
    assert _handle_audit([str(tmp_path), "--format", "json", "--output", str(report)]) == 0
    assert json.loads(report.read_text(encoding="utf-8"))["language"] == "python"
    assert capsys.readouterr().out == ""


def test_audit_reports_a_missing_path(tmp_path, capsys):
    assert _handle_audit([str(tmp_path / "missing")]) == 2
    assert "missing" in capsys.readouterr().err


def test_main_dispatches_audit(monkeypatch, tmp_path, capsys):
    (tmp_path / "views.py").write_text(VULNERABLE_VIEW, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["aiwaf", "audit", str(tmp_path), "--fail-on-findings"])

    with pytest.raises(SystemExit) as stopped:
        main()

    assert stopped.value.code == 1
    assert "os.system" in capsys.readouterr().out


FLASK_APP_WITH_SQL = (
    "from flask import Flask, request\n"
    "app = Flask(__name__)\n"
    "@app.get('/search')\n"
    "def search():\n"
    "    return db.execute('SELECT * FROM t WHERE q = ' + request.args['q'])\n"
    "@app.get('/health')\n"
    "def health():\n"
    "    return 'ok'\n"
)


@pytest.mark.parametrize("no_audit", [False, True])
def test_init_saves_injection_checks_unless_asked_not_to(monkeypatch, tmp_path, capsys, no_audit):
    pytest.importorskip("flask")
    _drop_app_module()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text(FLASK_APP_WITH_SQL, encoding="utf-8")

    _handle_init(["--framework", "flask", "--app", "app:app"] + (["--no-audit"] if no_audit else []))

    routes = json.loads((tmp_path / ".aiwaf" / "paths.json").read_text(encoding="utf-8"))["routes"]
    output = capsys.readouterr().out
    if no_audit:
        assert "injection_risks" not in routes["/search"]
        assert "Injection checks: not run" in output
    else:
        assert routes["/search"]["injection_risks"] == [{"confidence": "high", "input": "q", "sink": "sql"}]
        assert "injection_risks" not in routes["/health"]
        assert "Injection checks: 1 routes from 1 files" in output


@pytest.mark.parametrize("framework, snippet", [("flask", 'NativeAIWAF(app, "from_settings")'),
                                                ("fastapi", 'config="from_settings"')])
def test_init_prints_the_native_setup_unless_asked_not_to(monkeypatch, tmp_path, capsys, framework, snippet):
    pytest.importorskip(framework)
    _drop_app_module()
    monkeypatch.chdir(tmp_path)
    source = ("from flask import Flask\napp = Flask(__name__)\napp.config['AIWAF_RATE_MAX'] = 7\n"
              "app.add_url_rule('/health', 'health', lambda: 'ok')\n" if framework == "flask"
              else "from fastapi import FastAPI\napp = FastAPI()\napp.get('/health')(lambda: {'ok': True})\n")
    (tmp_path / "app.py").write_text(source, encoding="utf-8")

    _handle_init(["--framework", framework, "--app", "app:app"])
    output = capsys.readouterr().out
    assert "Native pipeline (recommended for new installs)" in output and snippet in output
    assert "Native pipeline settings:" in output
    if framework == "flask":
        assert "AIWAF_RATE_MAX:" not in output  # Carried over, so not listed as a difference.

    _drop_app_module()
    _handle_init(["--framework", framework, "--app", "app:app", "--no-native"])
    assert "Native pipeline" not in capsys.readouterr().out


def test_native_setup_tells_an_existing_django_install_how_to_switch(monkeypatch):
    from aiwaf.core import native_settings
    from aiwaf.core.native_settings import describe_native_setup, native_config

    regular = ["aiwaf.django.middleware.IPAndKeywordBlockMiddleware"]
    text = describe_native_setup(native_config({}, "django", middleware=regular, environ={}), "django", middleware=regular)
    assert "uses the regular middleware, which keeps working" in text or "runs as the native pipeline automatically" in text
    assert "aiwaf.django.csv_pipeline.NativeAIWAFMiddleware" in text and 'AIWAF_CSV_PIPELINE = "from_settings"' in text
    monkeypatch.setattr(native_settings, "_engine_supports", lambda feature: False)
    new = describe_native_setup(native_config({}, "django", middleware=[], environ={}), "fast", middleware=[])
    assert "regular middleware" not in new and "pip install -U aiwaf-rust" in new
    assert 'config="from_settings"' in new


def test_native_setup_says_when_the_switch_is_automatic(monkeypatch):
    from aiwaf.core import native_settings
    from aiwaf.core.native_settings import NativeConversion, describe_native_setup

    monkeypatch.setattr(native_settings, "_engine_supports", lambda feature: True)
    monkeypatch.delenv("AIWAF_NATIVE_PIPELINE", raising=False)
    text = describe_native_setup(NativeConversion(config={}), "flask")
    assert "runs as the native pipeline automatically" in text and "AIWAF_NATIVE_PIPELINE = False" in text


def test_init_writes_nothing_for_an_app_with_no_routes(monkeypatch, tmp_path, capsys):
    pytest.importorskip("flask")
    _drop_app_module()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text("from flask import Flask\napp = Flask(__name__)\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exited:
        _handle_init(["--framework", "flask", "--app", "app:app", "--no-native"])
    assert exited.value.code == 1
    assert "No routes found in app:app (flask)" in capsys.readouterr().err
    assert not (tmp_path / ".aiwaf" / "paths.json").exists()


def test_init_lists_the_keys_of_a_nested_pydantic_body(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    _drop_app_module()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text(
        "from fastapi import FastAPI\n"
        "from pydantic import BaseModel\n"
        "class Customer(BaseModel):\n    email: str\n"
        "class Order(BaseModel):\n    sku: str\n    customer: Customer\n"
        "app = FastAPI()\n"
        "@app.post('/orders')\n"
        "def create(order: Order):\n    return {'email': order.customer.email}\n",
        encoding="utf-8",
    )
    _handle_init(["--framework", "fastapi", "--app", "app:app", "--no-native"])
    route = json.loads((tmp_path / ".aiwaf" / "paths.json").read_text(encoding="utf-8"))["routes"]["/orders"]
    assert route["inputs_nested"] == {"customer": ["email"]}
    assert route["inputs_complete"] is True


def test_init_keeps_the_old_manifest_when_the_audit_source_is_missing(monkeypatch, tmp_path, capsys):
    pytest.importorskip("flask")
    _drop_app_module()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text("from flask import Flask\napp = Flask(__name__)\napp.add_url_rule('/a', 'a', lambda: 'ok')\n",
                                     encoding="utf-8")
    output = tmp_path / "paths.json"
    output.write_text('{"routes": {"/kept": {}}}', encoding="utf-8")
    with pytest.raises(SystemExit) as exited:
        _handle_init(["--framework", "flask", "--app", "app:app", "--source", "nowhere", "--output", str(output), "--no-native"])
    assert exited.value.code == 1
    assert "The audit source nowhere doesn't exist" in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == '{"routes": {"/kept": {}}}'


def test_init_marks_a_route_the_audit_never_read_incomplete(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    _drop_app_module()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text(
        "from fastapi import FastAPI\nfrom pydantic import BaseModel\n"
        "class Order(BaseModel):\n    sku: str\n    quantity: int\n"
        "app = FastAPI()\n@app.post('/orders')\ndef create(order: Order):\n    return {'sku': order.sku}\n",
        encoding="utf-8",
    )
    (tmp_path / "unrelated").mkdir()
    (tmp_path / "unrelated" / "other.py").write_text("def other():\n    return 1\n", encoding="utf-8")
    _handle_init(["--framework", "fastapi", "--app", "app:app", "--source", "unrelated", "--no-native"])
    route = json.loads((tmp_path / ".aiwaf" / "paths.json").read_text(encoding="utf-8"))["routes"]["/orders"]
    assert route["inputs"] == {"quantity": "int", "sku": "text"} and route["inputs_complete"] is False
    assert [reason["code"] for reason in route["inputs_incomplete"]] == ["unread_view"]
    _drop_app_module()
    _handle_init(["--framework", "fastapi", "--app", "app:app", "--source", ".", "--no-native"])
    route = json.loads((tmp_path / ".aiwaf" / "paths.json").read_text(encoding="utf-8"))["routes"]["/orders"]
    assert route["inputs_complete"] is True


def test_init_keeps_a_post_type_from_a_get_on_the_same_path(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    _drop_app_module()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text(
        "from fastapi import FastAPI\nfrom pydantic import BaseModel\n"
        "class NewOrder(BaseModel):\n    ref: int\n    note: str\n"
        "app = FastAPI()\n"
        "@app.get('/orders')\ndef list_orders(ref: str = ''):\n    return {'ref': ref}\n"
        "@app.post('/orders')\ndef create_order(order: NewOrder):\n    return {'ref': order.ref}\n",
        encoding="utf-8",
    )
    _handle_init(["--framework", "fastapi", "--app", "app:app", "--source", ".", "--no-native"])
    route = json.loads((tmp_path / ".aiwaf" / "paths.json").read_text(encoding="utf-8"))["routes"]["/orders"]
    assert route["inputs"] == {"note": "text", "ref": "text"}
    assert route["inputs_by_method"] == {"GET": ["ref"], "POST": ["note", "ref"]}
    # POST's own integer ref, for engines that check a method's own type.
    assert route["inputs_types_by_method"] == {"POST": {"ref": "int"}}


def _init_fastapi(monkeypatch, tmp_path, source: str) -> dict:
    pytest.importorskip("fastapi")
    _drop_app_module()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text(source, encoding="utf-8")
    _handle_init(["--framework", "fastapi", "--app", "app:app", "--source", ".", "--no-native"])
    return json.loads((tmp_path / ".aiwaf" / "paths.json").read_text(encoding="utf-8"))["routes"]


def test_init_keeps_a_query_and_body_type_for_one_name_apart(monkeypatch, tmp_path):
    routes = _init_fastapi(monkeypatch, tmp_path,
                           "from fastapi import FastAPI\nfrom pydantic import BaseModel\n"
                           "class Filters(BaseModel):\n    limit: str\n"
                           "app = FastAPI()\n@app.post('/reports')\ndef run(filters: Filters, limit: int = 10):\n    return {}\n")
    assert routes["/reports"]["inputs"] == {"limit": "text"}
    assert routes["/reports"]["inputs_types_by_location"] == {"POST": {"query": {"limit": "int"}}}


def test_init_lists_request_keys_not_attribute_names(monkeypatch, tmp_path):
    routes = _init_fastapi(monkeypatch, tmp_path,
                           "from fastapi import FastAPI\nfrom pydantic import BaseModel, Field\n"
                           "class Delivery(BaseModel):\n    event_id: str = Field(alias='eventId')\n    successful: bool\n"
                           "app = FastAPI()\n@app.post('/hooks')\ndef receive(event: Delivery):\n    return {'id': event.event_id}\n")
    assert routes["/hooks"]["inputs"] == {"eventId": "text", "successful": "bool"}
    assert routes["/hooks"]["inputs_complete"] is True


def test_init_includes_what_include_router_dependencies_read(monkeypatch, tmp_path):
    routes = _init_fastapi(monkeypatch, tmp_path,
                           "from fastapi import APIRouter, Depends, FastAPI, Query\n"
                           "def current_tenant(tenant: str = Query(...)):\n    return tenant\n"
                           "router = APIRouter()\n@router.get('/invoices')\ndef invoices(page: int = 1):\n    return {}\n"
                           "app = FastAPI()\napp.include_router(router, dependencies=[Depends(current_tenant)])\n")
    assert routes["/invoices"]["inputs"] == {"page": "int", "tenant": "text"}


def test_init_saves_nested_keys_by_path(monkeypatch, tmp_path):
    routes = _init_fastapi(monkeypatch, tmp_path,
                           "from typing import List, Optional\nfrom fastapi import FastAPI\nfrom pydantic import BaseModel\n"
                           "class Address(BaseModel):\n    city: str\n    zip: str\n"
                           "class Customer(BaseModel):\n    email: str\n    address: Address\n"
                           "class Line(BaseModel):\n    sku: str\n    qty: int\n"
                           "class Order(BaseModel):\n    customer: Customer\n    lines: List[Line]\n    gift: Optional[Line] = None\n"
                           "app = FastAPI()\n@app.post('/orders')\ndef create(order: Order):\n    return {}\n")
    assert routes["/orders"]["inputs_nested"] == {
        "customer": ["address", "email"], "customer.address": ["city", "zip"], "gift": ["qty", "sku"], "lines[]": ["qty", "sku"]}


def test_init_says_when_the_engine_cant_check_a_manifest(monkeypatch, tmp_path, capsys):
    from aiwaf.core import route_risks

    monkeypatch.setattr(route_risks, "engine_gaps", lambda manifest, supports=None: ["per-method types (inputs_types_by_method)"])
    _init_fastapi(monkeypatch, tmp_path, "from fastapi import FastAPI\napp = FastAPI()\n@app.get('/a')\ndef a():\n    return {}\n")
    assert "can't check per-method types" in capsys.readouterr().err


def test_init_reads_an_optional_body_model_by_its_keys(monkeypatch, tmp_path):
    routes = _init_fastapi(monkeypatch, tmp_path,
                           "from typing import Optional\nfrom fastapi import FastAPI\nfrom pydantic import BaseModel\n"
                           "class Filters(BaseModel):\n    limit: str\n"
                           "app = FastAPI()\n@app.post('/reports')\ndef run(limit: int = 10, body: Optional[Filters] = None):\n    return {}\n")
    assert routes["/reports"]["inputs"] == {"limit": "text"}
    assert routes["/reports"]["inputs_types_by_location"] == {"POST": {"query": {"limit": "int"}}}


def test_init_follows_a_route_dependency_that_reads_the_request(monkeypatch, tmp_path):
    routes = _init_fastapi(monkeypatch, tmp_path,
                           "from fastapi import Depends, FastAPI, Request\n"
                           "def current_tenant(request: Request):\n    return request.query_params.get('tenant')\n"
                           "def anything(request: Request):\n    return dict(request.query_params)\n"
                           "app = FastAPI()\n"
                           "@app.get('/invoices', dependencies=[Depends(current_tenant)])\ndef invoices(page: int = 1):\n    return {}\n"
                           "@app.get('/open', dependencies=[Depends(anything)])\ndef open_route():\n    return {}\n"
                           "@app.get('/plain')\ndef plain(page: int = 1):\n    return {}\n")
    assert routes["/invoices"]["inputs"] == {"page": "int", "tenant": "text"} and routes["/invoices"]["inputs_complete"] is True
    assert routes["/plain"]["inputs"] == {"page": "int"}
    assert routes["/open"]["inputs_complete"] is False


def test_init_links_handlers_a_factory_makes(monkeypatch, tmp_path):
    routes = _init_fastapi(monkeypatch, tmp_path,
                           "from fastapi import FastAPI\napp = FastAPI()\n"
                           "def make_export(fmt):\n    def export(since: str = ''):\n        return {'format': fmt}\n    return export\n"
                           "for fmt in ('csv', 'pdf'):\n    app.add_api_route(f'/exports/{fmt}', make_export(fmt), methods=['GET'])\n"
                           "app.add_api_route('/opaque', lambda: {}, methods=['GET'])\n")
    for path in ("/exports/csv", "/exports/pdf"):
        assert routes[path]["inputs"] == {"since": "text"} and routes[path]["inputs_complete"] is True
    assert [reason["code"] for reason in routes["/opaque"]["inputs_incomplete"]] == ["unread_view"]


def test_init_takes_an_annotated_body_alias_as_the_wire_key(monkeypatch, tmp_path):
    routes = _init_fastapi(monkeypatch, tmp_path,
                           "from typing import Annotated\nfrom fastapi import Body, FastAPI, Query\napp = FastAPI()\n"
                           "@app.post('/reports')\n"
                           "def run(body: Annotated[str, Body(embed=True, alias='limit')], limit: Annotated[int, Query()] = 10):\n"
                           "    return {}\n")
    route = routes["/reports"]
    assert route["inputs"] == {"limit": "text"} and route["inputs_complete"] is True
    assert route["inputs_types_by_location"] == {"POST": {"query": {"limit": "int"}}}


@pytest.mark.parametrize("framework", ["flask", "fastapi", "django"])
def test_init_fails_clearly_and_preserves_manifest_when_configured_policy_inputs_fail(monkeypatch, tmp_path, capsys, framework):
    _drop_app_module()
    monkeypatch.chdir(tmp_path)
    if framework == "flask":
        pytest.importorskip("flask")
        (tmp_path / "app.py").write_text(
            "from flask import Flask\napp = Flask(__name__)\n@app.get('/health/')\ndef health():\n    return 'ok'\n",
            encoding="utf-8",
        )
        cli_args = ["--framework", "flask", "--app", "app:app"]
    elif framework == "fastapi":
        pytest.importorskip("fastapi")
        (tmp_path / "app.py").write_text(
            "from fastapi import FastAPI\napp = FastAPI()\n@app.get('/health/')\ndef health():\n    return {'ok': True}\n",
            encoding="utf-8",
        )
        cli_args = ["--framework", "fastapi", "--app", "app:app"]
    else:
        pytest.importorskip("django")
        cli_args = ["--framework", "django"]

    for name in ("AIWAF_INPUTS_FILE", "AIWAF_OPENAPI_SPEC", "AIWAF_OBSERVED_INPUTS"):
        monkeypatch.delenv(name, raising=False)

    manifest_path = tmp_path / ".aiwaf" / "paths.json"
    _handle_init([*cli_args, "--output", str(manifest_path)])
    assert manifest_path.is_file()

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{bad json", encoding="utf-8")
    empty_spec = tmp_path / "empty-spec.json"
    empty_spec.write_text("{}", encoding="utf-8")
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text("not json\n", encoding="utf-8")
    array_json = tmp_path / "array.json"
    array_json.write_text("[]", encoding="utf-8")
    bad_route_json = tmp_path / "bad-route.json"
    bad_route_json.write_text(json.dumps({"/health/": "bad"}), encoding="utf-8")
    bad_type_json = tmp_path / "bad-type.json"
    bad_type_json.write_text(json.dumps({"/health/": {"inputs": {"q": 123}}}), encoding="utf-8")
    typo_key_json = tmp_path / "typo-inputs.json"
    typo_key_json.write_text(json.dumps({"/health/": {"complet": False}}), encoding="utf-8")
    previous = json.dumps({"schema_version": "1.0", "routes": {"/kept": {"methods": ["GET"]}}})

    for env_var, value, checks in (
        ("AIWAF_OPENAPI_SPEC", str(tmp_path / "missing-spec.json"), ()),
        ("AIWAF_OPENAPI_SPEC", str(bad_json), ()),
        ("AIWAF_OPENAPI_SPEC", str(empty_spec), ()),
        ("AIWAF_INPUTS_FILE", str(tmp_path / "missing.json"), ()),
        ("AIWAF_INPUTS_FILE", str(bad_json), ()),
        ("AIWAF_INPUTS_FILE", str(array_json), ()),
        ("AIWAF_INPUTS_FILE", str(bad_route_json), ()),
        ("AIWAF_INPUTS_FILE", str(bad_type_json), ()),
        ("AIWAF_INPUTS_FILE", str(typo_key_json), ("typo-inputs.json", "/health/", "complet")),
        ("AIWAF_OBSERVED_INPUTS", str(tmp_path / "missing.jsonl"), ()),
        ("AIWAF_OBSERVED_INPUTS", str(bad_jsonl), ()),
    ):
        manifest_path.write_text(previous, encoding="utf-8")
        for name in ("AIWAF_INPUTS_FILE", "AIWAF_OPENAPI_SPEC", "AIWAF_OBSERVED_INPUTS"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv(env_var, value)
        with pytest.raises(SystemExit) as exit_info:
            _handle_init([*cli_args, "--output", str(manifest_path)])
        assert exit_info.value.code == 1
        captured = capsys.readouterr().err
        assert env_var in captured
        for token in checks:
            assert token in captured
        assert manifest_path.read_text(encoding="utf-8") == previous

    if framework == "flask":
        # Misspelled key in default .aiwaf/inputs.json fails too; correctly spelled "complete": false keeps open routes open.
        open_app = tmp_path / "app.py"
        open_app.write_text(
            "import json\n"
            "from flask import Flask, request\n"
            "app = Flask(__name__)\n"
            "@app.post('/open')\n"
            "def open_route():\n"
            "    return json.loads(request.get_data())\n",
            encoding="utf-8",
        )
        default_inputs = tmp_path / ".aiwaf" / "inputs.json"
        default_inputs.parent.mkdir(parents=True, exist_ok=True)
        default_inputs.write_text(json.dumps({"/open": {"complet": False}}), encoding="utf-8")
        manifest_path.write_text(previous, encoding="utf-8")
        for name in ("AIWAF_INPUTS_FILE", "AIWAF_OPENAPI_SPEC", "AIWAF_OBSERVED_INPUTS"):
            monkeypatch.delenv(name, raising=False)
        with pytest.raises(SystemExit) as exit_info:
            _handle_init([*cli_args, "--output", str(manifest_path)])
        assert exit_info.value.code == 1
        captured = capsys.readouterr().err
        assert "inputs.json" in captured
        assert "/open" in captured
        assert "complet" in captured
        assert manifest_path.read_text(encoding="utf-8") == previous

        import importlib
        import sys
        sys.modules.pop("app", None)
        importlib.invalidate_caches()
        default_inputs.write_text(json.dumps({"/open": {"inputs": {"note": "text"}, "complete": False}}), encoding="utf-8")
        _handle_init([*cli_args, "--output", str(manifest_path)])
        written = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert written["routes"]["/open"]["inputs_complete"] is False
        assert written["routes"]["/open"]["inputs"]["note"] == "text"
