"""Path manifest generation and compilation helpers."""

from __future__ import annotations

import hashlib
import json
import os
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .exemptions import normalize_path

SCHEMA_VERSION = "1.0"
DEFAULT_MANIFEST_PATH = ".aiwaf/paths.json"
INTERNAL_AIWAF_PATH_PREFIXES = ("/aiwaf", "/.aiwaf")

MIDDLEWARE_NAMES = {
    "geo_block",
    "ip_keyword_block",
    "rate_limit",
    "ai_anomaly",
    "honeypot",
    "uuid_tamper",
    "header_validation",
    "logging",
}


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def compute_context_hash(routes: Mapping[str, Any] | Iterable[Mapping[str, Any]]) -> str:
    return hashlib.sha256(stable_json(routes).encode("utf-8")).hexdigest()


_POLICY_ROUTE_FIELDS = (
    "methods",
    "implicit_methods",
    "protections",
    "injection_risks",
    "inputs",
    "inputs_complete",
    "inputs_by_method",
    "inputs_types_by_method",
    "inputs_types_by_location",
    "inputs_nested",
    "inputs_lists_by_method",
)


def _policy_route_data(entry: Any) -> Any:
    if not isinstance(entry, Mapping):
        return entry
    return {field: entry[field] for field in _POLICY_ROUTE_FIELDS if field in entry}


def compute_policy_hash(manifest: Mapping[str, Any]) -> str:
    raw_routes = manifest.get("routes") if isinstance(manifest, Mapping) else {}
    routes = {
        normalize_path(path, trailing_slash=None): _policy_route_data(data)
        for path, data in sorted((raw_routes or {}).items(), key=lambda item: normalize_path(item[0], trailing_slash=None))
    }
    return compute_context_hash({
        "schema_version": (manifest.get("schema_version") if isinstance(manifest, Mapping) else None) or SCHEMA_VERSION,
        "framework": (manifest.get("framework") if isinstance(manifest, Mapping) else None) or "",
        "routes": routes,
    })


def is_internal_aiwaf_path(path: str) -> bool:
    normalized = normalize_path(path, trailing_slash=False)
    return any(normalized == prefix or normalized.startswith(prefix + "/") for prefix in INTERNAL_AIWAF_PATH_PREFIXES)


def classify_route(path: str, *, methods: Iterable[str] | None = None, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    normalized = normalize_path(path, trailing_slash=None)
    path_lower = normalized.lower()
    methods_set = {str(method).upper() for method in (methods or []) if method}
    metadata = metadata or {}

    category = "unknown"
    response_type = "html"
    protected_app_prefixes = (
        "/portal/",
        "/dashboard/",
        "/account/",
        "/accounts/",
        "/profile/",
        "/settings/",
    )
    auth_required = bool(metadata.get("auth_required", False)) or path_lower.startswith(protected_app_prefixes)
    protections: dict[str, Any] = {
        "rate_limit": {"requests": 60, "window_seconds": 60},
        "header_validation": {"enabled": True},
        "ip_keyword_block": {"enabled": True},
        "ai_anomaly": {"enabled": True},
    }

    # Only the framework's own file view: a route's path (/media/..., *.js) says nothing about
    # what answers it, and every route listed here is the app's.
    if metadata.get("static_handler"):
        category = "static"
        protections.update({
            "header_validation": {"enabled": False},
            "ai_anomaly": {"enabled": False},
            "honeypot": {"enabled": False},
        })
    elif any(part in path_lower for part in ("/admin/", "/admin")):
        category = "admin"
        auth_required = True
        protections["rate_limit"] = {"requests": 30, "window_seconds": 60}
    elif metadata.get("auth_action") or metadata.get("auth_confidence") or any(part in path_lower for part in ("/login", "/signin", "/auth/login")):
        category = "auth"
        protections["rate_limit"] = {"requests": 30, "window_seconds": 60}
        protections["honeypot"] = {"enabled": True}
    elif metadata.get("payload_type") == "form" or metadata.get("form_confidence"):
        category = "form"
        response_type = str(metadata.get("response_type") or "mixed")
        protections["rate_limit"] = {"requests": 30, "window_seconds": 60}
        protections["payload_validation"] = {"max_body_bytes": 1048576}
        protections["honeypot"] = {"enabled": True}
    elif metadata.get("api_confidence") or path_lower.startswith("/api/") or (
        metadata.get("response_type") == "json" and metadata.get("payload_type") != "form"
    ):
        category = "api"
        response_type = "json"
        protections["rate_limit"] = {"requests": 120, "window_seconds": 60}
        protections["api_rate_limit"] = {"requests": 120, "window_seconds": 60}
        protections["payload_validation"] = {"max_body_bytes": 1048576, "max_json_depth": 8}
        protections["content_type_validation"] = {"require_valid_content_type": True}
        protections["honeypot"] = {"enabled": False}
    elif any(token in path_lower for token in ("/upload", "/uploads", "/files")):
        category = "upload"
        protections["rate_limit"] = {"requests": 20, "window_seconds": 60}
        protections["payload_validation"] = {"max_body_bytes": 1048576}
    elif auth_required:
        category = "app"
        protections["rate_limit"] = {"requests": 90, "window_seconds": 60}

    if "POST" in methods_set and category not in {"api", "upload"}:
        protections["rate_limit"] = {"requests": 30, "window_seconds": 60}

    result = {
        "category": category,
        "response_type": str(metadata.get("response_type") or response_type),
        "auth_required": auth_required,
        "protections": protections,
    }
    if metadata.get("auth_action"):
        result["auth_action"] = str(metadata["auth_action"])
    if metadata.get("auth_confidence") is not None:
        result["auth_confidence"] = metadata["auth_confidence"]
    if metadata.get("auth_signals"):
        result["auth_signals"] = list(metadata["auth_signals"])
    if metadata.get("api_confidence") is not None:
        result["api_confidence"] = metadata["api_confidence"]
    if metadata.get("api_signals"):
        result["api_signals"] = list(metadata["api_signals"])
    if metadata.get("payload_type"):
        result["payload_type"] = str(metadata["payload_type"])
    if metadata.get("payload_fields"):
        result["payload_fields"] = list(metadata["payload_fields"])
    if metadata.get("form_confidence") is not None:
        result["form_confidence"] = metadata["form_confidence"]
    if metadata.get("form_signals"):
        result["form_signals"] = list(metadata["form_signals"])
    if metadata.get("request_body") is not None:
        result["request_body"] = bool(metadata["request_body"])
    return result


def build_route_entry(
    *,
    path: str,
    methods: Iterable[str] | None = None,
    view: str = "",
    name: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    normalized = normalize_path(path, trailing_slash=None)
    methods_list = sorted({str(method).upper() for method in (methods or []) if method and str(method).upper() not in {"HEAD", "OPTIONS"}})
    classified = classify_route(normalized, methods=methods_list, metadata=metadata)
    entry = {
        "methods": methods_list,
        "view": str(view or ""),
        "name": str(name or ""),
        **classified,
    }
    return normalized, entry


def build_manifest(*, framework: str, routes: Mapping[str, Any], app_context: Mapping[str, Any] | None = None) -> dict[str, Any]:
    normalized_routes = {
        normalize_path(path, trailing_slash=None): dict(data)
        for path, data in sorted(routes.items(), key=lambda item: normalize_path(item[0], trailing_slash=None))
    }
    context = {
        "framework": framework,
        "routes": normalized_routes,
        "app_context": dict(app_context or {}),
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "framework": framework,
        "context_hash": compute_context_hash(context),
        "generated_at": now_utc_iso(),
        "routes": normalized_routes,
    }
    manifest["policy_hash"] = compute_policy_hash(manifest)
    return manifest


def write_manifest(manifest: Mapping[str, Any], output_path: str | Path = DEFAULT_MANIFEST_PATH) -> Path:
    """Write the manifest atomically: to a temporary file beside it, then replacing the old one,
    so a write that fails (a full disk, a value that can't be serialized) leaves it intact."""
    import os
    import tempfile

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        if path.exists():
            os.chmod(temporary, path.stat().st_mode & 0o777)
        else:
            # As a plain write would create it: 0o666 less the process's umask.
            umask = os.umask(0)
            os.umask(umask)
            os.chmod(temporary, 0o666 & ~umask)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return path


class EmptyManifestError(ValueError):
    """init found no routes, so it wrote nothing."""


def write_found_manifest(manifest: Mapping[str, Any], output_path: str | Path, where: str) -> Path:
    """Write init's manifest, or raise EmptyManifestError when it has no routes.

    An empty manifest would look configured while protecting no route, and would replace a
    working one, so it is never written.
    """
    if not manifest.get("routes"):
        raise EmptyManifestError(
            f"No routes found in {where}, so {output_path} was not written. Check that the app is "
            "loaded after its routes, blueprints and routers are registered."
        )
    return write_manifest(manifest, output_path)


def load_manifest(path: str | Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any] | None:
    manifest_path = Path(path)
    if not manifest_path.exists():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _rate_limit_override(config: Mapping[str, Any]) -> dict[str, Any]:
    override: dict[str, Any] = {}
    if "WINDOW" in config:
        override["WINDOW"] = config["WINDOW"]
    if "MAX" in config:
        override["MAX"] = config["MAX"]
    if "FLOOD" in config:
        override["FLOOD"] = config["FLOOD"]
    if "window_seconds" in config:
        override["WINDOW"] = config["window_seconds"]
    if "requests" in config:
        override["MAX"] = config["requests"]
    if "flood" in config:
        override["FLOOD"] = config["flood"]
    return override


def compile_manifest_to_path_rules(manifest: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(manifest, Mapping):
        return []
    routes = manifest.get("routes")
    if not isinstance(routes, Mapping):
        return []

    rules: list[dict[str, Any]] = []
    for path, entry in routes.items():
        if not isinstance(entry, Mapping):
            continue
        protections = entry.get("protections", {})
        if not isinstance(protections, Mapping):
            protections = {}
        rule: dict[str, Any] = {"PREFIX": normalize_path(str(path), trailing_slash=True)}
        disabled: list[str] = []
        for name, config in protections.items():
            normalized_name = str(name).strip().lower()
            if normalized_name not in MIDDLEWARE_NAMES:
                continue
            if isinstance(config, Mapping) and config.get("enabled") is False:
                disabled.append(normalized_name)
            elif config is False:
                disabled.append(normalized_name)
        rate_cfg = protections.get("rate_limit") or protections.get("api_rate_limit")
        if isinstance(rate_cfg, Mapping):
            override = _rate_limit_override(rate_cfg)
            if override:
                rule["RATE_LIMIT"] = override
        if disabled:
            rule["DISABLE"] = sorted(set(disabled))
        if "DISABLE" in rule or "RATE_LIMIT" in rule:
            rules.append(rule)
    return rules


def get_effective_path_rules(
    explicit_rules: Iterable[dict] | None = None,
    *,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> list[dict]:
    manifest_rules = compile_manifest_to_path_rules(load_manifest(manifest_path))
    explicit = list(explicit_rules or [])
    return explicit + manifest_rules


# The rules last built for each manifest: path -> (the file's stamp, the explicit rules, the result).
_current: dict[str, tuple] = {}


def current_path_rules(explicit_rules: Iterable[dict] | None = None, *,
                       manifest_path: str | Path = DEFAULT_MANIFEST_PATH) -> list[dict]:
    """get_effective_path_rules for code that asks on every request. It returns the same list, which
    must not be changed, until the manifest file or the explicit rules change."""
    explicit = list(explicit_rules or [])
    key = str(manifest_path)
    try:
        meta = os.stat(manifest_path)
        stamp = (meta.st_dev, meta.st_ino, meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns)
        # A second write in the same clock tick would leave the same stamp.
        settled = abs(time.time() - meta.st_mtime) > 2
    except OSError:
        stamp, settled = None, True
    known = _current.get(key)
    if known is not None and settled and known[0] == stamp and known[1] == explicit:
        return known[2]
    manifest = load_manifest(manifest_path)
    rules = explicit + compile_manifest_to_path_rules(manifest)
    # A file that's there but couldn't be read, as when the process has too many open, is tried again.
    if settled and (stamp is None or manifest is not None):
        if len(_current) >= 32:
            _current.clear()
        _current[key] = (stamp, deepcopy(explicit), rules)
    return rules
