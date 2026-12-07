"""Reports each ``aiwaf init`` run to the optional aiwaf-telemetry package.

Nothing happens unless aiwaf-telemetry is installed. When it is, the first ``init`` run in a
terminal asks whether to send reports (never in CI, and never again once answered), and every
``init`` run after that sends one report when the operator said yes: the outcome, the step that
failed, the number of routes, and how many have incomplete inputs with their reason codes. The
manifest's paths, files and reason details are never sent. A failure here never affects init.
"""

from __future__ import annotations

import importlib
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
