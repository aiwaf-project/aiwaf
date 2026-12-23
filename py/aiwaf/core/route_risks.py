"""Use audit findings to check the inputs of risky routes on live requests.

``init`` and ``audit --manifest`` save which operation each route's input reaches. Requests to
those routes are then checked for patterns that matter to that operation. Matches are logged
and, with ``AIWAF_INJECTION_RISK_MODE=block`` (the default), the request is blocked. ``log``
only logs, and ``off`` turns this off. A route with no saved risks keeps its normal checks.
Log events carry names from the manifest and rule names only, never request values.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Iterable, Mapping, Optional

from .path_manifest import DEFAULT_MANIFEST_PATH, compute_policy_hash, load_manifest, now_utc_iso, write_manifest
from .input_schema import merge_into
from . import input_sources
from .sql_injection import Finding, _as_bytes, _sent_as, rust

LOGGER = logging.getLogger("aiwaf.injection_risk")
SCHEMA_LOGGER = logging.getLogger("aiwaf.route_schema")
MODE_SETTING = "AIWAF_INJECTION_RISK_MODE"
# What the inputs init saved for each route do: enforce blocks a typed input sent with a value
# of another type and lets through findings the schema clears; monitor only logs both.
SCHEMA_SETTING = "AIWAF_ROUTE_SCHEMA_MODE"
SCHEMA_MODES = ("enforce", "monitor", "off")
# Strict inputs, off by default: on a route whose saved input list is complete, a query or body
# name the route never reads is unexpected, logged in monitor mode and blocked in enforce mode.
# AIWAF_STRICT_INPUTS_ALLOW adds names to always allow (a trailing * matches any rest) to the
# engine's own: CSRF tokens, utm_*, fbclid, gclid, msclkid and _.
STRICT_SETTING = "AIWAF_STRICT_INPUTS"
STRICT_ALLOW_SETTING = "AIWAF_STRICT_INPUTS_ALLOW"
# Path prefixes strict inputs skips, as /webhooks/ or /legacy/*.
STRICT_EXEMPT_SETTING = "AIWAF_STRICT_INPUTS_EXEMPT"
STRICT_WARNING = ("Strict inputs need aiwaf-rust 0.2.16 or newer, so they aren't checked. "
                  "Run: pip install -U aiwaf-rust")
STRICT_EXEMPT_WARNING = ("AIWAF_STRICT_INPUTS_EXEMPT needs aiwaf-rust 0.2.17 or newer, so strict inputs aren't checked "
                         "rather than checked on exempt paths. Run: pip install -U aiwaf-rust")


def _names(value: Any, setting: str) -> list[str]:
    listed = value if value is not None else os.getenv(setting, "")
    names = listed if isinstance(listed, (list, tuple, set)) else str(listed).split(",")
    return [str(name).strip() for name in names if str(name).strip()]


def strict_inputs(value: Any = None, allow: Any = None, exempt: Any = None) -> Optional[dict]:
    """{"allow": [...], "exempt": [...]} when strict inputs is on (the setting, or
    AIWAF_STRICT_INPUTS), else None."""
    raw = value if value is not None else os.getenv(STRICT_SETTING, "")
    if not (raw is True or str(raw).strip().lower() in {"1", "true", "yes", "on"}):
        return None
    return {"allow": _names(allow, STRICT_ALLOW_SETTING), "exempt": _names(exempt, STRICT_EXEMPT_SETTING)}

# The operations a saved finding can name. The rules for each run in aiwaf-rust.
SINKS = (
    "sql", "nosql", "command", "path", "ssrf", "code", "template", "deserialization", "xss", "redirect", "ldap", "xpath",
    "xxe", "redos", "prototype",
)

_KEY_IN_SOURCE = re.compile(r"\['(.+?)'\]")


def rule_for(sink: str, value: str) -> Optional[str]:
    """Return the first rule for this operation that matches the value."""
    return rust().policy_route_rule(str(sink), str(value))


class RouteRisks:
    """Saved risks for one manifest, compiled in aiwaf-rust for lookup by request path."""

    def __init__(self, manifest: Optional[Mapping[str, Any]], strict: Optional[dict] = None):
        # Strict inputs ride in the manifest the engine gets.
        given = {**manifest, "strict_inputs": strict} if strict and isinstance(manifest, Mapping) else manifest
        self._checker = rust().RouteRiskChecker(json.dumps(given if isinstance(given, Mapping) else None))
        if strict and strict.get("exempt") and not getattr(self._checker, "strict_exempt", False):
            # An older engine would check the exempt paths too: better none at all.
            SCHEMA_LOGGER.warning(STRICT_EXEMPT_WARNING)
            self._checker = rust().RouteRiskChecker(json.dumps(manifest if isinstance(manifest, Mapping) else None))
        elif strict and not getattr(self._checker, "strict", False):
            SCHEMA_LOGGER.warning(STRICT_WARNING)
        routes = manifest.get("routes") if isinstance(manifest, Mapping) else None
        self.has_inputs = isinstance(routes, Mapping) and any(
            isinstance(entry, Mapping) and isinstance(entry.get("inputs"), Mapping) for entry in routes.values())

    @property
    def empty(self) -> bool:
        return self._checker.empty

    def routed(self, path: str) -> bool:
        """Whether the manifest has a route for this path."""
        return self._checker.routed(str(path or "/"))

    def inspect(self, path: str, query: Any = None, body: Any = None) -> list[dict[str, str]]:
        if isinstance(query, (bytes, bytearray)):
            query = bytes(query).decode("utf-8", errors="replace")
        events = self._checker.inspect(str(path or "/"), str(query or ""), _as_bytes(body))
        return [dict(zip(("route", "sink", "input", "rule", "confidence"), event)) for event in events]

    def review(self, path: str, query: Any, body: Any, max_bytes: int, found: Optional[str], method: str = "") -> Optional[tuple]:
        """("mismatch", route, input, type), ("unexpected", route, input, ""), ("relax", route, rule,
        ""), or None. See aiwaf-rust. With method, strict inputs check that method's own list."""
        if isinstance(query, (bytes, bytearray)):
            query = bytes(query).decode("utf-8", errors="replace")
        by_method = getattr(self._checker, "review_method", None)
        if method and by_method is not None:
            return by_method(str(method), str(path or "/"), str(query or ""), _as_bytes(body), int(max_bytes), found)
        return self._checker.review(str(path or "/"), str(query or ""), _as_bytes(body), int(max_bytes), found)

    def review_path(self, path: str, max_bytes: int, found: str) -> Optional[tuple]:
        """A finding from the URL path, reviewed against the route's parameters, as review does."""
        return self._checker.review_path(str(path or "/"), int(max_bytes), str(found))


_cache: dict[str, RouteRisks] = {}


def clear_cache() -> None:
    _cache.clear()


MODES = ("block", "log", "off")


def observer_for(mode: Any, manifest_path: Any, path: Any, method: str = "", schema_mode: Any = None,
                 strict: Any = None, strict_allow: Any = None, strict_exempt: Any = None):
    """Return a callable taking (query, body, content_type), or None when there's nothing to check.

    ``path`` is the request's path, or several ways to write it, best first: the manifest has the
    routes without the prefix the app is served under. The first that it has a route for is used.

    The callable returns a blocking Finding in block mode, and None otherwise. Its ``review``
    attribute, when set, takes (query, body, finding, max_bytes) after the general check and
    returns the finding to use: see ``AIWAF_ROUTE_SCHEMA_MODE``.
    """
    selected = str(mode if mode is not None else os.getenv(MODE_SETTING, "block")).strip().lower()
    if selected not in MODES:
        raise ValueError("AIWAF_INJECTION_RISK_MODE must be block, log, or off")
    schema = str(schema_mode if schema_mode is not None else os.getenv(SCHEMA_SETTING, "monitor")).strip().lower()
    if schema not in SCHEMA_MODES:
        raise ValueError("AIWAF_ROUTE_SCHEMA_MODE must be enforce, monitor, or off")
    if selected == "off" and schema == "off":
        return None
    location = str(manifest_path or DEFAULT_MANIFEST_PATH)
    strictness = strict_inputs(strict, strict_allow, strict_exempt) if schema != "off" else None
    key = (location, json.dumps(strictness, sort_keys=True))
    risks = _cache.get(key)
    if risks is None:
        risks = _cache[key] = RouteRisks(load_manifest(location), strictness)
    if risks.empty or (selected == "off" and not risks.has_inputs):
        return None
    if not risks.has_inputs:
        schema = "off"

    if not isinstance(path, str):
        paths = list(path) or ["/"]
        path = next(filter(risks.routed, paths), paths[0])

    def observe(query: Any, body: Any, content_type: Any = None) -> Optional[Finding]:
        if selected == "off":
            return None
        try:
            events = risks.inspect(path, query, _sent_as(content_type, body))
            for event in events:
                LOGGER.warning("%s", json.dumps({"event": "aiwaf.injection_risk", "mode": selected, "method": str(method), **event}, sort_keys=True))
        except Exception:
            # A failing check must not break the request. Other protections still apply.
            LOGGER.debug("Injection risk check failed", exc_info=True)
            return None
        return Finding(events[0]["rule"]) if events and selected == "block" else None

    def review(query: Any, body: Any, finding: Optional[Finding], max_bytes: int) -> Optional[Finding]:
        found = finding.rule if finding is not None and finding.status == 403 else None
        return decide(lambda: risks.review(path, query, body, max_bytes, found, str(method or "")), finding)

    def review_path(request_path: str, finding: Finding, max_bytes: int) -> Optional[Finding]:
        if finding.status != 403:
            return finding
        return decide(lambda: risks.review_path(request_path, max_bytes, finding.rule), finding)

    def decide(run, finding: Optional[Finding]) -> Optional[Finding]:
        try:
            result = run()
        except Exception:
            SCHEMA_LOGGER.debug("Route schema review failed", exc_info=True)
            return finding
        if result is None:
            return finding
        action, route, name, kind = result
        event = {"event": "aiwaf.route_schema", "mode": schema, "method": str(method), "route": route, "action": action}
        if action == "mismatch":
            event.update({"input": name, "type": kind})
        elif action == "unexpected":
            event["input"] = name
        else:
            event["rule"] = name
        SCHEMA_LOGGER.warning("%s", json.dumps(event, sort_keys=True))
        if schema != "enforce":
            return finding
        if action == "mismatch":
            return Finding("schema_type_mismatch")
        return Finding("schema_unexpected_input") if action == "unexpected" else None

    if schema != "off":
        observe.review = review
        observe.review_path = review_path
    return observe


def input_from_source(source: str) -> str:
    """Find the request parameter named in a finding, or return "" when it isn't known."""
    text = str(source or "")
    if text.startswith("route parameter "):
        return text[len("route parameter "):]
    match = _KEY_IN_SOURCE.search(text)
    return match.group(1) if match else ""


def _view_matches(view: str, entry: str, filename: str) -> bool:
    parts = [part for part in str(view).split(".") if part]
    if not parts or not entry:
        return False
    names = entry.split(".")
    if parts[-1] != names[0] and parts[-1] != names[-1]:
        return False
    if len(names) > 1 and parts[-1] == names[-1] and (len(parts) < 2 or parts[-2] != names[0]):
        return False
    modules = [part for part in parts[:-1] if part != names[0]]
    if not modules or modules[-1] == "__main__":
        return True
    stem = re.sub(r"\.py$", "", str(filename).replace("\\", "/")).split("/")
    return stem[-1] == modules[-1] or (stem[-1] == "__init__" and len(stem) > 1 and stem[-2] == modules[-1])


def _views(data: Mapping[str, Any]) -> list[str]:
    """Every view serving a route: its views when several share the path, else its view."""
    views = data.get("views")
    return [str(view) for view in views] if isinstance(views, list) and views else [str(data.get("view", ""))]


def _matching_views(finding: Mapping[str, Any], data: Mapping[str, Any]) -> list[str]:
    entry = str(finding.get("function", "")).split(" -> ")[0]
    filename = str(finding.get("entry_file") or finding.get("file", ""))
    return [view for view in _views(data) if _view_matches(view, entry, filename)]


def _routes_for(finding: Mapping[str, Any], routes: Mapping[str, Any]) -> list[str]:
    return [path for path, data in routes.items() if isinstance(data, Mapping) and _matching_views(finding, data)]


# A class view's handler methods, by the HTTP method each serves (HEAD runs get).
_HANDLER_METHODS = {"get": ("GET", "HEAD"), "post": ("POST",), "put": ("PUT",), "patch": ("PATCH",), "delete": ("DELETE",),
                    "head": ("HEAD",), "options": ("OPTIONS",)}


def _entry_methods(entry: Mapping[str, Any], view_methods: Iterable[str], route_methods: Iterable[str]) -> list[str]:
    """The methods one entry's reads are for: a class view's get or post handler serves its own
    method; anything else (a function view, a helper, dispatch) serves every method of its view."""
    methods = [str(method).upper() for method in view_methods]
    function = str(entry.get("function", "")).split(" -> ")[0]
    if "." in function:
        own = [method for method in _HANDLER_METHODS.get(function.rsplit(".", 1)[1], ()) if method in methods]
        if own:
            return own
    return methods


def _merge_kind(inputs: dict, name: str, kind: str) -> None:
    """A name read as two types, or as text anywhere, is text."""
    inputs[name] = kind if inputs.get(name, kind) == kind else "text"


def apply_report(report: Mapping[str, Any], manifest: dict, sources: Optional[Mapping[str, Any]] = None) -> dict[str, int]:
    """Replace saved risks in a manifest with this report's findings, and count the results.

    sources, from input_sources.sources_from_environment, adds declared, OpenAPI and recorded
    inputs to what the report's code reading found.
    """
    routes = manifest.get("routes")
    if not isinstance(routes, dict):
        raise ValueError("The manifest has no routes")
    for data in routes.values():
        if isinstance(data, dict):
            for key in ("injection_risks", "inputs", "inputs_complete", "inputs_incomplete", "inputs_by_method", "inputs_nested",
                        "inputs_types_by_method", "inputs_types_by_location"):
                data.pop(key, None)
    linked, unlinked = 0, 0
    collected: dict[str, dict[tuple, dict[str, str]]] = {}
    for finding in report.get("findings", ()):
        matches = _routes_for(finding, routes)
        linked += bool(matches)
        unlinked += not matches
        for path in matches:
            risk = {"sink": str(finding["sink"]), "input": input_from_source(finding.get("source", "")), "confidence": str(finding["confidence"])}
            collected.setdefault(path, {})[(risk["sink"], risk["input"])] = risk
    for path, risks in collected.items():
        routes[path]["injection_risks"] = [risks[key] for key in sorted(risks)]
    # What each route reads, with types. A route whose views weren't all found gets none.
    typed = 0
    read: dict[str, set] = {}
    claims: dict[str, dict[str, set]] = {}
    # Each method's own types and locations from its code, and the names it reads where the
    # location isn't known.
    code_types: dict[str, dict[str, dict[str, str]]] = {}
    code_locations: dict[str, dict[str, dict[str, dict[str, str]]]] = {}
    code_unlocated: dict[str, dict[str, set]] = {}
    for entry in report.get("inputs", ()):
        for path in _routes_for(entry, routes):
            merge_into(routes, path, entry)
            matched = _matching_views(entry, routes[path])
            read.setdefault(path, set()).update(matched)
            # The names each method's views read, so strict inputs can check each method's own.
            view_methods = routes[path].get("view_methods") or {}
            route_methods = [str(method).upper() for method in routes[path].get("methods") or ()]
            branched = entry.get("method_reads") or None
            sited = {site["name"] for site in branched or ()}
            for view in matched:
                for method in _entry_methods(entry, view_methods.get(view, route_methods), route_methods):
                    types = code_types.setdefault(path, {}).setdefault(method, {})
                    where = code_locations.setdefault(path, {}).setdefault(method, {})
                    unlocated = code_unlocated.setdefault(path, {}).setdefault(method, set())
                    if branched:
                        # A view that branches on request.method: each method takes only the reads
                        # its branch can reach, and names read some other way.
                        reached = [site for site in branched if method in (site.get("only") or [method])
                                   and method not in (site.get("except") or ())]
                        names = {site["name"] for site in reached} | (set(entry["inputs"]) - sited)
                        claims.setdefault(path, {}).setdefault(method, set()).update(names)
                        for site in reached:
                            _merge_kind(types, site["name"], site["kind"])
                            if site["where"]:
                                _merge_kind(where.setdefault(site["where"], {}), site["name"], site["kind"])
                            else:
                                unlocated.add(site["name"])
                        for name in set(entry["inputs"]) - sited:
                            _merge_kind(types, name, entry["inputs"][name])
                            unlocated.add(name)
                        continue
                    claims.setdefault(path, {}).setdefault(method, set()).update(entry["inputs"])
                    for name, kind in entry["inputs"].items():
                        _merge_kind(types, name, kind)
                    for location, located in (entry.get("locations") or {}).items():
                        for name, kind in located.items():
                            _merge_kind(where.setdefault(location, {}), name, kind)
                    unlocated.update(entry.get("unlocated") or ())
    for path, methods in claims.items():
        routes[path]["_input_methods"] = {method: sorted(names) for method, names in methods.items()}
        routes[path]["_input_types"] = code_types.get(path, {})
        routes[path]["_input_locations"] = code_locations.get(path, {})
        routes[path]["_input_unlocated"] = {method: sorted(names) for method, names in code_unlocated.get(path, {}).items()}
    # A view defined in the audited source was read even when it reads nothing itself.
    for definition in report.get("definitions", ()):
        for path in _routes_for(definition, routes):
            read.setdefault(path, set()).update(_matching_views(definition, routes[path]))
    # A path several views serve is only complete when every one's code was read.
    for path, seen in read.items():
        data = routes[path]
        for view in sorted(set(_views(data)) - seen):
            data["inputs_complete"] = False
            reasons = data.setdefault("inputs_incomplete", [])
            reason = {"code": "unread_view", "detail": f"{view} also serves this path, and its code wasn't found"}
            if reason not in reasons:
                reasons.append(reason)
    # A framework list for a view the audit didn't read still goes in, as incomplete (finalize
    # skips a route it can't tell was read otherwise).
    for path, data in routes.items():
        framework = data.get("declared_inputs") if isinstance(data, dict) else None
        if path in read or not isinstance(framework, dict) or framework.get("standalone"):
            continue
        views = sorted(_views(data)) or ["its handler"]
        data["inputs_complete"] = False
        data["inputs_incomplete"] = [{"code": "unread_view", "detail": f"the audit didn't read {', '.join(views)}"}]
    completeness = input_sources.finalize(routes, **dict(sources or {}))
    # A route none of whose views the audit read has inputs only from the framework or a
    # declaration: complete as a list, but its risks weren't looked for. So it isn't complete.
    for path, data in routes.items():
        if not isinstance(data, dict) or path in read or "inputs" not in data or not data.get("inputs_complete"):
            continue
        views = sorted(_views(data)) or ["its handler"]
        data["inputs_complete"] = False
        data["inputs_incomplete"] = [{"code": "unread_view", "detail": f"the audit didn't read {', '.join(views)}"}]
        data.pop("inputs_by_method", None)
        data.pop("inputs_nested", None)
        completeness["complete"] -= 1
        completeness["incomplete"] += 1
        completeness["reasons"]["unread_view"] = completeness["reasons"].get("unread_view", 0) + 1
    for data in routes.values():
        if isinstance(data, dict) and "inputs" in data:
            typed += 1
    manifest["injection_audit"] = {
        "generated_at": now_utc_iso(),
        "files_scanned": int(report.get("files_scanned", 0)),
        "linked_findings": linked,
        "unlinked_findings": unlinked,
    }
    manifest["injection_audit"]["routes_with_inputs"] = typed
    manifest["injection_audit"]["routes_with_complete_inputs"] = completeness["complete"]
    if completeness["reasons"]:
        manifest["injection_audit"]["incomplete_input_reasons"] = dict(sorted(completeness["reasons"].items()))
    return {"routes": len(collected), "linked": linked, "unlinked": unlinked, "inputs": typed}


class AuditError(RuntimeError):
    """init's injection audit couldn't run, so init must not write a manifest."""


def audit_into_manifest(manifest: dict, source: Optional[str], *, source_root: Optional[str] = None) -> Optional[dict[str, int]]:
    """Scan source and save its findings into a manifest that's about to be written.

    Returns the counts, or None when there was no audit: source is None, or the scan read no
    files. Then the framework's and declared inputs are still saved, with their types, but not as
    complete, since only an audit can say a route reaches no risky call. Raises AuditError when
    source doesn't exist or the scan fails, so init stops without replacing a good manifest.
    """
    resolved_root = source_root or (str(source) if source else ".")
    try:
        sources = input_sources.sources_from_environment(resolved_root)
    except input_sources.ConfiguredSourceError as error:
        raise AuditError(str(error)) from error
    except (OSError, ValueError) as error:
        LOGGER.warning("Declared, OpenAPI or recorded inputs skipped: %s", error)
        sources = {}
    audited = False
    try:
        if source is None:
            return None
        if not os.path.exists(str(source)):
            raise AuditError(f"The audit source {source} doesn't exist. Pass the app's source folder with --source, or --no-audit.")
        from .injection_analysis import analyze_path

        try:
            report = analyze_path(str(source))
        except Exception as error:  # noqa: BLE001 - reported to init, which stops
            raise AuditError(f"The injection audit of {source} failed: {error}") from error
        if not report.get("files_scanned"):
            LOGGER.warning("The injection audit found no Python files in %s, so no route counts as audited.", source)
            return None
        counts = apply_report(report, manifest, sources)
        audited = True
        return counts
    finally:
        routes = manifest.get("routes") or {}
        if not audited:
            try:
                input_sources.finalize_without_code(routes, **sources)
            except Exception as error:  # noqa: BLE001 - framework inputs must not stop init
                LOGGER.warning("Framework inputs skipped: %s", error)
        # A declaration's raw form is only for combining; never saved itself.
        for data in routes.values():
            if isinstance(data, dict):
                data.pop("declared_inputs", None)
                data.pop("input_declaration", None)
                data.pop("declared_types", None)
                data.pop("declared_locations", None)
        if isinstance(manifest, dict) and isinstance(manifest.get("routes"), Mapping):
            manifest["policy_hash"] = compute_policy_hash(manifest)


# What each newer manifest entry needs from the engine, by the engine's feature name.
_ENGINE_FEATURES = {
    "method_types": "per-method types (inputs_types_by_method)",
    "location_types": "query and body types (inputs_types_by_location)",
    "nested_paths": "nested keys below the first level (inputs_nested)",
}


def engine_gaps(manifest: Mapping[str, Any], supports: Optional[Any] = None) -> list[str]:
    """The checks a manifest has that the installed aiwaf-rust can't make, described.

    The manifest stays as written: an engine that can't read an entry checks the type every
    method agrees on, as before. supports defaults to aiwaf_rust's feature probe.
    """
    used = set()
    for entry in (manifest.get("routes") or {}).values():
        if not isinstance(entry, Mapping):
            continue
        if entry.get("inputs_types_by_method"):
            used.add("method_types")
        if entry.get("inputs_types_by_location"):
            used.add("location_types")
        if any("." in key or key.endswith("[]") for key in (entry.get("inputs_nested") or {})):
            used.add("nested_paths")
    if not used:
        return []
    if supports is None:
        try:
            import aiwaf_rust

            supports = getattr(getattr(aiwaf_rust, "NativeCSVPipeline", None), "supports", None)
        except ImportError:
            supports = None
    return [_ENGINE_FEATURES[feature] for feature in sorted(used) if not (supports and supports(feature))]


def describe_review(manifest: Mapping[str, Any]) -> str:
    """Summarize known names, unknown types/nested shapes, and routes needing explicit declarations."""
    raw_routes = manifest.get("routes") if isinstance(manifest, Mapping) else None
    if not isinstance(raw_routes, Mapping) or not raw_routes:
        return ""
    routes = sorted(
        ((str(path), entry) for path, entry in raw_routes.items() if isinstance(entry, Mapping)),
        key=lambda item: item[0],
    )
    if not routes:
        return ""
    known_names = 0
    strict_ready = 0
    open_type_or_shape: list[str] = []
    need_declaration: list[str] = []
    declared_open_routes: list[str] = []
    for route_path, entry in routes:
        complete = entry.get("inputs_complete") is True
        declared_open = (entry.get("inputs_declared_open") is True) and not complete
        untyped = entry.get("inputs_untyped") if isinstance(entry.get("inputs_untyped"), list) else []
        unknown = entry.get("inputs_unknown") if isinstance(entry.get("inputs_unknown"), list) else []
        hints = entry.get("inputs_location_hints") if isinstance(entry.get("inputs_location_hints"), list) else []
        incomplete_reasons = entry.get("inputs_incomplete") if isinstance(entry.get("inputs_incomplete"), list) else []
        has_unknown = bool(untyped or unknown or not complete)
        if complete:
            known_names += 1
        if complete and not has_unknown and not hints:
            strict_ready += 1
        if has_unknown:
            fields = [str(item) for item in untyped] or [
                str(item["field"]) for item in unknown if isinstance(item, Mapping) and item.get("field")
            ]
            unique_fields = list(dict.fromkeys(fields))
            if complete and unique_fields:
                open_type_or_shape.append(f"{route_path} ({', '.join(unique_fields)})")
            else:
                open_type_or_shape.append(route_path)
        if declared_open:
            declared_open_routes.append(route_path)
        if (not complete and not declared_open) or hints:
            tags: list[str] = []
            if not declared_open:
                for reason in incomplete_reasons:
                    if isinstance(reason, Mapping) and reason.get("code"):
                        code = str(reason["code"])
                        if code not in tags:
                            tags.append(code)
            for hint in hints:
                if isinstance(hint, Mapping) and hint.get("field"):
                    prefix = f"{hint['method']}." if hint.get("method") else ""
                    tags.append(f"{prefix}{hint['field']} location")
            need_declaration.append(f"{route_path} ({', '.join(tags)})" if tags else route_path)

    def _fmt(items: list[str], limit: int = 6) -> str:
        if len(items) <= limit:
            return ", ".join(items)
        return f"{', '.join(items[:limit])} (+{len(items) - limit} more)"

    lines = [
        f"Strict-mode review: {strict_ready} of {len(routes)} routes have complete names and types; "
        f"{known_names} with known input names, {len(open_type_or_shape)} with unknown types or nested shapes, "
        f"{len(need_declaration)} need an explicit declaration"
    ]
    open_named_only = [item for item in open_type_or_shape if " (" in item]
    if open_named_only:
        lines.append(f"Routes with known input names but unknown types or nested shapes: {_fmt(open_named_only)}")
    if declared_open_routes:
        lines.append(f"Routes declared intentionally open: {_fmt(declared_open_routes)}")
    if need_declaration:
        lines.append(f"Routes needing an explicit declaration before strict mode: {_fmt(need_declaration)}")
    return "\n".join(lines)


def describe_audit(manifest: Mapping[str, Any]) -> str:
    """Describe a manifest's saved audit for init's summary."""
    audit = manifest.get("injection_audit")
    if not isinstance(audit, Mapping):
        return "Injection checks: not run"
    routes = sum(1 for entry in manifest.get("routes", {}).values() if isinstance(entry, Mapping) and entry.get("injection_risks"))
    text = f"Injection checks: {routes} routes from {audit.get('files_scanned', 0)} files"
    if audit.get("routes_with_inputs"):
        text += f"; inputs and types for {audit['routes_with_inputs']} routes"
        text += f", complete for {audit.get('routes_with_complete_inputs', 0)}"
        reasons = audit.get("incomplete_input_reasons") or {}
        if reasons:
            top = sorted(reasons.items(), key=lambda item: (-item[1], item[0]))[:4]
            text += " (incomplete because of " + ", ".join(f"{code} {count}" for code, count in top) + ")"
    if audit.get("unlinked_findings"):
        text += f" ({audit['unlinked_findings']} findings couldn't be tied to a route)"
    return text


def update_manifest(report: Mapping[str, Any], manifest_path: str) -> dict[str, int]:
    """Save a report's findings into an existing manifest file."""
    manifest = load_manifest(manifest_path)
    if manifest is None:
        raise FileNotFoundError(f"Manifest not found or unreadable: {manifest_path}. Generate it first with init.")
    counts = apply_report(report, manifest)
    manifest["policy_hash"] = compute_policy_hash(manifest)
    write_manifest(manifest, manifest_path)
    return counts


def format_counts(counts: Mapping[str, int], manifest_path: str) -> str:
    text = f"Saved {counts['linked']} possible injection paths to {counts['routes']} routes in {manifest_path}."
    if counts["unlinked"]:
        text += f" {counts['unlinked']} couldn't be tied to a route, so they get no route-specific checks."
    return text
