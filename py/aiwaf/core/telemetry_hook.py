"""Optional, privacy-reduced telemetry for init and middleware runtime paths.

The init command asks for consent in a terminal. Runtime calls only use saved or environment
consent, and send fixed rule names or sanitized exceptions. No request data crosses this module.
Telemetry failures never affect AIWAF.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import threading
from collections import Counter
from typing import Any, Mapping, Optional

# Steps of init, as reported when it fails at that step.
USAGE = "usage"
APP_LOAD = "app_load_failed"
NO_APP = "no_app"
FRAMEWORK = "framework_unknown"
BUILD = "build_failed"
AUDIT = "audit_failed"
WRITE = "empty_manifest"
AFTER_WRITE = "error"
# Steps where an exception comes from the user's app or arguments, not from AIWAF itself.
NOT_AIWAF = {USAGE, APP_LOAD, NO_APP}
_RUNTIME_RULES = frozenset({
    "native_pipeline", "ip_keyword_block", "rate_limit", "ai_anomaly", "honeypot",
    "uuid_tamper", "header_validation", "geo_block", "logging", "request_shape",
    "method_validation", "injection_risk", "sql_injection", "blocklist",
})
_MIDDLEWARE_RULES = {
    "IPAndKeywordBlockMiddleware": "ip_keyword_block",
    "RateLimitMiddleware": "rate_limit",
    "GeoBlockMiddleware": "geo_block",
    "AIAnomalyMiddleware": "ai_anomaly",
    "HoneypotTimingMiddleware": "honeypot",
    "UUIDTamperMiddleware": "uuid_tamper",
    "HeaderValidationMiddleware": "header_validation",
}


def rule_for_middleware(name: str) -> str | None:
    return _MIDDLEWARE_RULES.get(name)


_configured = set()
_configure_lock = threading.Lock()


def _after_fork() -> None:
    global _configure_lock
    _configure_lock = threading.Lock()
    _configured.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def load_client() -> Any:
    """The aiwaf_telemetry module, or None when it isn't installed or can't load."""
    try:
        return importlib.import_module("aiwaf_telemetry")
    except Exception:
        return None


def aiwaf_version() -> Optional[str]:
    """The version of the aiwaf code that is running (installed metadata can be stale in a checkout)."""
    try:
        from aiwaf import __version__

        return __version__
    except Exception:
        return None


def runtime_client(framework: str, *, aiwaf_mode: str | None = None,
                   storage_backend: str | None = None) -> Any:
    """Get the optional client and set stable runtime metadata once per framework."""
    client = load_client()
    if client is None:
        return None
    try:
        with _configure_lock:
            if framework not in _configured:
                try:
                    framework_version = importlib.metadata.version(framework)
                except importlib.metadata.PackageNotFoundError:
                    framework_version = None
                try:
                    client.configure(aiwaf_version=aiwaf_version(), framework=framework,
                                     framework_version=framework_version, aiwaf_mode=aiwaf_mode,
                                     storage_backend=storage_backend)
                except TypeError:
                    # Older optional telemetry clients still support the core event API.
                    client.configure(aiwaf_version=aiwaf_version(), framework=framework,
                                     framework_version=framework_version)
                _configured.add(framework)
            elif aiwaf_mode is not None or storage_backend is not None:
                try:
                    client.configure(aiwaf_mode=aiwaf_mode, storage_backend=storage_backend)
                except TypeError:
                    pass
        return client
    except Exception:
        return None


def count_runtime_rule(rule: str, *, framework: str, mode: str = "block") -> None:
    """Count fixed AIWAF stage names only; never pass freeform reasons or request data."""
    if rule not in _RUNTIME_RULES or mode not in ("block", "monitor"):
        return
    try:
        if mode == "block":
            from . import profiles
            if profiles.monitoring():
                return
        client = runtime_client(framework)
        if client is not None:
            client.count_rule(rule, mode=mode)
    except Exception:
        pass


def report_runtime_exception(error: BaseException, *, framework: str) -> None:
    try:
        client = runtime_client(framework)
        if client is not None:
            client.report_exception(error)
    except Exception:
        pass


def add_runtime_exemption(*, framework: str, mode: str | None = None) -> None:
    try:
        if mode is None:
            from . import profiles
            mode = "monitor" if profiles.monitoring() else "block"
        client = runtime_client(framework)
        if client is not None and mode in ("block", "monitor"):
            client.add_exemptions(mode=mode)
    except Exception:
        pass


def report_native_fallback(framework: str, error: BaseException) -> None:
    try:
        client = runtime_client(framework.lower())
        if client is not None:
            client.report_coverage("native_fallback", "startup_error")
            client.report_exception(error)
    except Exception:
        pass


def manifest_counts(manifest: Optional[Mapping[str, Any]]) -> tuple[int, int, dict[str, int]]:
    """(routes, routes whose inputs list is incomplete, reason code -> routes)."""
    routes = manifest.get("routes") if isinstance(manifest, Mapping) else None
    if not isinstance(routes, Mapping):
        return 0, 0, {}
    incomplete = 0
    reasons: Counter[str] = Counter()
    for entry in routes.values():
        if not isinstance(entry, Mapping):
            continue
        if entry.get("inputs_complete") is False:
            incomplete += 1
        codes = {reason.get("code") for reason in entry.get("inputs_incomplete") or [] if isinstance(reason, Mapping)}
        reasons.update(code for code in codes if isinstance(code, str))
    return len(routes), incomplete, dict(reasons)


class InitRun:
    """Tracks one init run: set ``stage`` as it goes, ``framework`` and ``manifest`` once known."""

    def __init__(self, command: str = "init", telemetry: Any = None) -> None:
        self.command = command
        self.stage = USAGE
        self.framework: Optional[str] = None
        self.manifest: Optional[Mapping[str, Any]] = None
        self._telemetry = telemetry if telemetry is not None else load_client()

    def finish(self, succeeded: bool, error: Optional[BaseException] = None) -> None:
        """Asks for consent if needed, then sends this run's report. Never raises."""
        telemetry = self._telemetry
        if telemetry is None:
            return
        try:
            if not telemetry.ask_consent():
                return
            framework = "fastapi" if self.framework == "fast" else self.framework
            telemetry.configure(aiwaf_version=aiwaf_version(), framework=framework)
            if error is not None and self.stage not in NOT_AIWAF and not isinstance(error, (SystemExit, KeyboardInterrupt)):
                telemetry.report_exception(error)
            routes, incomplete, reasons = manifest_counts(self.manifest)
            telemetry.report_init(self.command, "ok" if succeeded else "failed",
                                  None if succeeded else self.stage, routes, incomplete, reasons)
            telemetry.flush()
        except Exception:
            pass
