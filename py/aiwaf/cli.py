from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import List, Optional


_FRAMEWORK_MODULES = {
    "django": "django",
    "flask": "flask",
    "fastapi": "fastapi",
}


def _normalize_framework(framework: Optional[str]) -> Optional[str]:
    if framework == "fast":
        return "fastapi"
    return framework


def _installed_frameworks() -> List[str]:
    import importlib.util

    return [
        framework
        for framework, module_name in _FRAMEWORK_MODULES.items()
        if importlib.util.find_spec(module_name) is not None
    ]


def _infer_framework_from_app(app) -> Optional[str]:
    if hasattr(app, "url_map"):
        return "flask"
    if hasattr(app, "routes"):
        return "fastapi"
    return None


def _detect_framework(
    explicit_framework: Optional[str], app=None, *,
    selection_hint: str = "Pass --framework or --app so AIWAF can choose the correct adapter.",
) -> str:
    framework = _normalize_framework(explicit_framework)
    if framework:
        return framework

    if app is not None:
        framework = _infer_framework_from_app(app)
        if framework:
            return framework

    installed = _installed_frameworks()
    if len(installed) == 1:
        return installed[0]
    if not installed:
        raise SystemExit(
            "Could not detect a supported framework. Install Django, Flask, or FastAPI, "
            + selection_hint
        )
    raise SystemExit(
        "Multiple supported frameworks are installed: "
        + ", ".join(installed)
        + ". "
        + selection_hint
    )


def _detect_django_settings_module_from_manage_py(start_path: Optional[Path] = None) -> Optional[str]:
    manage_py = (start_path or Path.cwd()) / "manage.py"
    if not manage_py.exists():
        return None
    try:
        text = manage_py.read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(
        r"DJANGO_SETTINGS_MODULE['\"]\s*,\s*['\"]([^'\"]+)['\"]",
        text,
    )
    if not match:
        return None
    return match.group(1)


def _configure_django_for_init(settings_module: Optional[str] = None) -> None:
    _prepend_cwd_to_syspath()

    if settings_module:
        os.environ["DJANGO_SETTINGS_MODULE"] = settings_module
    elif not os.environ.get("DJANGO_SETTINGS_MODULE"):
        detected = _detect_django_settings_module_from_manage_py()
        if detected:
            os.environ["DJANGO_SETTINGS_MODULE"] = detected

    if not os.environ.get("DJANGO_SETTINGS_MODULE"):
        raise SystemExit(
            "Django settings are not configured. Run from the Django project root "
            "with manage.py, set DJANGO_SETTINGS_MODULE, or pass "
            "--settings project.settings."
        )

    try:
        import django

        django.setup()
    except Exception as exc:
        raise SystemExit(f"Could not initialize Django settings: {exc}") from exc


def _prepend_cwd_to_syspath() -> None:
    project_root = str(Path.cwd())
    while project_root in sys.path:
        sys.path.remove(project_root)
    sys.path.insert(0, project_root)


def _handle_audit(argv) -> int:
    """Report possible injection paths. This reads source files and runs no application code."""
    import argparse

    import json

    from aiwaf.core.injection_analysis import analyze_path, apply_baseline, format_report, to_json, to_sarif

    parser = argparse.ArgumentParser(
        prog="aiwaf audit",
        description="Report where request input reaches SQL, commands, files and other dangerous operations.",
    )
    parser.add_argument("path", nargs="?", default=".", help="File or folder to scan (default: current folder)")
    parser.add_argument("--format", choices=["text", "json", "sarif"], default="text",
                        help="sarif is for GitHub code scanning and other SARIF readers")
    parser.add_argument("--output", help="Write the report to this file")
    parser.add_argument("--include-tests", action="store_true", help="Also scan test files")
    parser.add_argument("--fail-on-findings", action="store_true", help="Exit with status 1 if anything is found")
    parser.add_argument("--manifest", help="Save findings to this route manifest for AIWAF_INJECTION_RISK_MODE=log")
    parser.add_argument("--baseline", help="Leave out findings already in this earlier JSON report")
    args = parser.parse_args(argv)
    try:
        report = analyze_path(args.path, include_tests=args.include_tests)
        if args.baseline:
            report = apply_baseline(report, json.loads(Path(args.baseline).read_text(encoding="utf-8")))
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    content = {"json": to_json, "sarif": to_sarif}.get(args.format, format_report)(report)
    if args.output:
        Path(args.output).write_text(content + "\n", encoding="utf-8")
    else:
        print(content)
    if args.manifest:
        from aiwaf.core.route_risks import format_counts, update_manifest

        try:
            print(format_counts(update_manifest(report, args.manifest), args.manifest))
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            return 2
    return 1 if args.fail_on_findings and report["findings"] else 0


def _handle_init(argv) -> None:
    """aiwaf init, reported to aiwaf-telemetry when it's installed and the operator opted in."""
    from aiwaf.core.telemetry_hook import InitRun

    run = InitRun("init")
    try:
        _run_init(argv, run)
    except SystemExit as exc:
        run.finish(exc.code in (0, None), exc)
        raise
    except Exception as exc:
        run.finish(False, exc)
        raise
    run.finish(True)


def _run_init(argv, run) -> None:
    import argparse
    import importlib

    from aiwaf.core import telemetry_hook as steps

    parser = argparse.ArgumentParser(description="Generate .aiwaf/paths.json")
    parser.add_argument("--framework", choices=["flask", "fastapi", "fast", "django"])
    parser.add_argument("--app", help="App import path for Flask/FastAPI (module:app or module:create_app)")
    parser.add_argument("--settings", help="Django settings module for standalone `aiwaf init`")
    parser.add_argument("--output", default=".aiwaf/paths.json", help="Output manifest path")
    parser.add_argument("--source", default=".", help="Source to audit for injection checks (default: current folder)")
    parser.add_argument("--no-audit", action="store_true", help="Don't audit source or save injection checks")
    parser.add_argument("--no-native", action="store_true", help="Don't print the native pipeline setup")
    args = parser.parse_args(argv)
    audit_source = None if args.no_audit else args.source
    run.stage = steps.APP_LOAD

    framework = _normalize_framework(args.framework)
    app = None
    if args.app:
        module_path, _, obj = args.app.partition(":")
        if not module_path or not obj:
            parser.error("--app must be module:app or module:create_app")
        _prepend_cwd_to_syspath()
        module = importlib.import_module(module_path)
        target = getattr(module, obj, None)
        if target is None:
            run.stage = steps.NO_APP
            raise SystemExit(f"App not found: {args.app}")
        inferred_framework = framework or _infer_framework_from_app(target)
        if inferred_framework == "flask":
            app = target() if callable(target) and not hasattr(target, "url_map") else target
        elif inferred_framework == "fastapi":
            app = target() if callable(target) and not hasattr(target, "routes") else target
        else:
            app = target() if callable(target) else target
        framework = framework or _infer_framework_from_app(app)

    run.stage = steps.FRAMEWORK
    framework = _detect_framework(framework, app)
    run.framework = framework
    run.stage = steps.BUILD
    from aiwaf.core.route_risks import AuditError

    try:
        if framework == "django":
            _configure_django_for_init(args.settings)

            from aiwaf.django.path_manifest import generate_django_manifest

            manifest = generate_django_manifest(args.output, audit_source=audit_source, write=False, source_root=args.source)
        else:
            if app is None:
                run.stage = steps.USAGE
                parser.error("--app is required for Flask/FastAPI")
            if framework == "flask":
                from aiwaf.flask.path_manifest import generate_flask_manifest

                manifest = generate_flask_manifest(app, args.output, audit_source=audit_source, write=False, source_root=args.source)
            else:
                from aiwaf.fast.path_manifest import generate_fastapi_manifest

                manifest = generate_fastapi_manifest(app, args.output, audit_source=audit_source, write=False, source_root=args.source)
    except AuditError as exc:
        run.stage = steps.AUDIT
        sys.stderr.write(f"{exc} {args.output} was not written.\n")
        raise SystemExit(1) from None

    from aiwaf.core.path_manifest import EmptyManifestError, write_found_manifest
    from aiwaf.core.route_risks import describe_audit, describe_review

    where = args.app or args.settings or os.environ.get("DJANGO_SETTINGS_MODULE") or "the Django project"
    run.manifest = manifest
    run.stage = steps.WRITE
    try:
        write_found_manifest(manifest, args.output, f"{where} ({framework})")
    except EmptyManifestError as exc:
        sys.stderr.write(f"{exc}\n")
        raise SystemExit(1) from None

    run.stage = steps.AFTER_WRITE
    print(f"Generated {args.output}")
    print(f"Framework: {manifest['framework']}")
    print(f"Routes: {len(manifest.get('routes', {}))}")
    print(f"Context hash: {manifest['context_hash']}")
    print(f"Policy hash: {manifest.get('policy_hash', '')}")
    print(describe_audit(manifest))
    review_summary = describe_review(manifest)
    if review_summary:
        print(review_summary)
    from aiwaf.core.route_risks import engine_gaps

    gaps = engine_gaps(manifest)
    if gaps:
        sys.stderr.write("The installed aiwaf-rust can't check " + ", ".join(gaps) + "; it checks the type every method "
                         "agrees on instead. Run: pip install -U aiwaf-rust\n")
    if not args.no_native:
        print(_native_setup(framework, app))


def _native_setup(framework, app) -> str:
    """The native pipeline setup for this project, with what its settings carry over."""
    from aiwaf.core.native_settings import describe_native_setup, native_config, native_config_fastapi

    if framework == "django":
        from django.conf import settings
        from aiwaf.django.settings_compat import apply_legacy_settings

        apply_legacy_settings()
        names = {name: getattr(settings, name) for name in dir(settings) if name.startswith("AIWAF_")}
        middleware = getattr(settings, "MIDDLEWARE", None)
        return describe_native_setup(native_config(names, "django", middleware=middleware), "django", middleware=middleware)
    if framework == "flask":
        names = {name: value for name, value in app.config.items() if name.startswith("AIWAF_")}
        return describe_native_setup(native_config(names, "flask"), "flask")
    return describe_native_setup(native_config_fastapi(), "fastapi")


def aiwaf_detect(argv=None) -> None:
    """Train AIWAF for a Django project, finding its settings the way `aiwaf django init` does."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="aiwaf-detect",
        description="Train AIWAF from a Django project's access logs.",
    )
    parser.add_argument(
        "--settings",
        help="Django settings module, such as project.settings. Defaults to "
        "DJANGO_SETTINGS_MODULE, then the one manage.py in this directory names.",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    try:
        import django  # noqa: F401
    except ImportError as exc:
        sys.stderr.write(
            "aiwaf-detect requires Django integration. Install with:\n"
            "  pip install aiwaf[django]\n"
        )
        raise SystemExit(1) from exc

    from django.conf import settings

    if args.settings or not settings.configured:
        _configure_django_for_init(args.settings)
    else:
        from django.apps import apps

        if not apps.ready:
            try:
                django.setup()
            except Exception as exc:
                raise SystemExit(f"Could not initialize Django settings: {exc}") from exc

    try:
        from aiwaf.django.trainer import train
    except Exception as exc:
        raise SystemExit(f"Could not load the AIWAF Django trainer: {exc}") from exc

    train()


def main() -> None:
    """Top-level AIWAF CLI entrypoint.

    Supports both styles:
    - `aiwaf <command> ...` (detect the single installed framework)
    - `aiwaf <framework> <command> ...` where framework is flask|fastapi|fast|django
    """
    frameworks = {"django", "flask", "fast", "fastapi"}
    argv = list(sys.argv[1:])

    if argv and argv[0] == "init":
        _handle_init(argv[1:])
        return

    if argv and argv[0] == "audit":
        raise SystemExit(_handle_audit(argv[1:]))

    if argv and argv[0] in frameworks:
        framework = _normalize_framework(argv[0])
        framework_args = argv[1:]
    else:
        framework = _detect_framework(
            None,
            selection_hint="Choose explicitly with `aiwaf flask ...`, `aiwaf fastapi ...`, or `aiwaf django ...`.",
        )
        framework_args = argv

    if framework == "flask":
        from aiwaf.flask.cli import main as flask_main

        sys.argv = ["aiwaf flask"] + list(framework_args)
        flask_main()
        return
    if framework == "fastapi":
        from aiwaf.fast.cli import main as fast_main

        command_name = argv[0] if argv and argv[0] in {"fast", "fastapi"} else "fastapi"
        sys.argv = ["aiwaf " + command_name] + list(framework_args)
        fast_main()
        return
    if framework == "django":
        try:
            from django.core.management import execute_from_command_line
        except Exception as exc:
            sys.stderr.write(
                "aiwaf django requires Django integration. Install with:\n"
                "  pip install aiwaf[django]\n"
            )
            raise SystemExit(1) from exc

        if not framework_args:
            sys.stderr.write(
                "Usage: aiwaf django <management-command> [args]\n"
                "Example: aiwaf django aiwaf_list --all\n"
            )
            raise SystemExit(2)

        if framework_args[:2] == ["blocklist", "migrate"]:
            framework_args = ["aiwaf_migrate_blocklist"] + framework_args[2:]
        execute_from_command_line(["aiwaf django"] + list(framework_args))
        return


if __name__ == "__main__":
    main()
