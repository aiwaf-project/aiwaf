"""Django route extraction for AIWAF path manifests."""

from __future__ import annotations

import inspect
from typing import Any

from django.urls import get_resolver
from django.urls.resolvers import URLPattern, URLResolver

from aiwaf.core.api_detection import detect_api_endpoint
from aiwaf.core.auth_detection import detect_auth_endpoint
from aiwaf.core.input_sources import combine, declared_on, django_inputs, view_arguments
from aiwaf.core.route_risks import audit_into_manifest
from aiwaf.core.path_manifest import build_manifest, build_route_entry, is_internal_aiwaf_path, write_manifest
from aiwaf.core.source_methods import (
    infer_methods_from_source,
    methods_from_route_hint as _methods_from_route_hint,
    normalize_methods as _normalize_methods,
)
from aiwaf.core.request_declarations import django_declarations, merge_entries, mask_shadowed_declarations


def _clean_pattern(pattern: Any) -> str:
    text = str(pattern).replace("^", "").replace("$", "").strip().lstrip("/")
    return text


# Django's file-serving views (static() and staticfiles_urlpatterns()).
_DJANGO_FILE_VIEWS = frozenset({"django.views.static.serve", "django.contrib.staticfiles.views.serve"})


def _view_name(callback: Any) -> str:
    callback = _unwrap_callback(callback)
    view_class = getattr(callback, "view_class", None)
    if view_class is not None:
        return f"{view_class.__module__}.{view_class.__name__}"
    return f"{getattr(callback, '__module__', '')}.{getattr(callback, '__name__', callback.__class__.__name__)}".strip(".")


def _unwrap_callback(callback: Any) -> Any:
    if callback is None:
        return callback
    try:
        unwrapped = inspect.unwrap(callback)
    except Exception:
        unwrapped = callback
    if unwrapped is not callback:
        return unwrapped

    if getattr(callback, "__name__", "") != "_wrapped_view":
        return callback
    closure = getattr(callback, "__closure__", None) or ()
    for cell in closure:
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if callable(value) and value is not callback and getattr(value, "__name__", "") != "_wrapped_view":
            return value
    return callback


def _auth_required(callback: Any, raw_path: str) -> bool:
    path_lower = f"/{raw_path.lstrip('/')}".lower()
    if path_lower.startswith(("/portal/", "/dashboard/", "/account/", "/accounts/", "/profile/", "/settings/")):
        return True

    candidates = [callback, _unwrap_callback(callback)]
    for candidate in candidates:
        if candidate is None:
            continue
        if getattr(candidate, "login_url", None) is not None or getattr(candidate, "redirect_field_name", None) is not None:
            return True
        view_class = getattr(candidate, "view_class", None)
        if view_class is None:
            continue
        for cls in getattr(view_class, "__mro__", ()):
            if cls.__name__ == "LoginRequiredMixin":
                return True
        if getattr(view_class, "login_url", None) is not None:
            return True
    return False


def _methods_from_closure(callback: Any) -> list[str]:
    closure = getattr(callback, "__closure__", None) or ()
    for cell in closure:
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if isinstance(value, (list, tuple, set)):
            methods = _normalize_methods(value)
            if methods:
                return methods
    return []


def _methods_from_view_class(view_class: Any) -> list[str]:
    if view_class is None:
        return []
    method_handlers = {
        "GET": ("get",),
        "POST": ("post", "form_valid", "form_invalid"),
        "PUT": ("put",),
        "PATCH": ("patch",),
        "DELETE": ("delete",),
    }
    method_names = getattr(view_class, "http_method_names", None)
    candidates = _normalize_methods(method_names) or sorted(method_handlers)
    detected = [
        method
        for method in candidates
        if any(hasattr(view_class, handler) for handler in method_handlers.get(method, ()))
    ]
    return detected


def _layers(callback: Any) -> list[Any]:
    """The callback and every function it wraps (__wrapped__), outermost first."""
    layers: list[Any] = []
    seen: set[int] = set()
    current = callback
    while current is not None and id(current) not in seen and len(layers) < 32:
        seen.add(id(current))
        layers.append(current)
        current = getattr(current, "__wrapped__", None)
    unwrapped = _unwrap_callback(callback)
    if unwrapped is not None and id(unwrapped) not in seen:
        layers.append(unwrapped)
    return layers


def _method_info(callback: Any, raw_path: str = "", route_name: str = "") -> tuple[list[str], bool]:
    """The methods a view serves, and whether the view declares them.

    Declared: DRF actions, a class view's handlers, http_method_names, or a method list held by
    any decorator layer (a decorator factory's methods=("POST",), which its wrapper enforces).
    Otherwise they're inferred from the view's source and its path, and may miss a method the
    view serves: edge method allowlists mustn't be built from them.
    """
    layers = _layers(callback)
    for layer in layers:
        actions = getattr(layer, "actions", None)
        if isinstance(actions, dict):
            methods = _normalize_methods(actions)
            if methods:
                return methods, True
    for layer in layers:
        methods = _methods_from_view_class(getattr(layer, "view_class", None))
        if methods:
            return methods, True
    for layer in layers:
        methods = _normalize_methods(getattr(layer, "http_method_names", None))
        if methods:
            return methods, True
        methods = _methods_from_closure(layer)
        if methods:
            return methods, True

    view = layers[-1] if layers else callback
    methods = set(infer_methods_from_source(view) or ["GET"])
    methods.update(_methods_from_route_hint(raw_path, route_name))
    path_lower = f"/{raw_path.lstrip('/')}".lower()
    if any(token in path_lower for token in ("/login", "/signin", "/upload", "/uploads", "/files")):
        methods.add("POST")
    return sorted(methods), False


def _methods(callback: Any, raw_path: str = "", route_name: str = "") -> list[str]:
    return _method_info(callback, raw_path, route_name)[0]


def _collect_routes(patterns: Any, prefix: str = "") -> dict[str, dict[str, Any]]:
    routes: dict[str, dict[str, Any]] = {}
    for pattern in patterns:
        if isinstance(pattern, URLResolver):
            nested = prefix + _clean_pattern(pattern.pattern)
            if nested and not nested.endswith("/"):
                nested += "/"
            for path, entry in _collect_routes(pattern.url_patterns, nested).items():
                routes[path] = merge_entries(routes.get(path), entry)
            continue
        if not isinstance(pattern, URLPattern):
            continue
        raw_path = prefix + _clean_pattern(pattern.pattern)
        if is_internal_aiwaf_path(raw_path or "/"):
            continue
        callback = getattr(pattern, "callback", None)
        name = getattr(pattern, "name", "") or ""
        methods, declared = _method_info(callback, raw_path, name)
        auth_detection = detect_auth_endpoint(callback, framework="django", methods=methods)
        api_detection = detect_api_endpoint(callback, framework="django", path=raw_path, methods=methods)
        path, entry = build_route_entry(
            path=raw_path or "/",
            methods=methods,
            view=_view_name(callback),
            name=name,
            metadata={
                "static_handler": _view_name(callback) in _DJANGO_FILE_VIEWS,
                "auth_required": _auth_required(callback, raw_path),
                "auth_action": auth_detection.action if auth_detection.is_auth else None,
                "auth_confidence": auth_detection.confidence if auth_detection.is_auth else None,
                "auth_signals": auth_detection.signals if auth_detection.is_auth else None,
                "response_type": api_detection.response_type if api_detection.response_type else ("json" if raw_path.startswith("api/") else None),
                "payload_type": api_detection.payload_type or None,
                "api_confidence": api_detection.confidence if api_detection.is_api else None,
                "api_signals": api_detection.signals if api_detection.is_api else None,
                "payload_fields": api_detection.payload_fields if api_detection.payload_fields else None,
                "form_confidence": api_detection.form_confidence if api_detection.form_confidence else None,
                "form_signals": api_detection.form_signals if api_detection.form_signals else None,
                "request_body": api_detection.request_body if api_detection.request_body else None,
            },
        )
        if not declared:
            entry["methods_inferred"] = True
        entry['request_constraints'] = django_declarations(callback, methods)
        framework_inputs = combine(django_inputs(callback, methods), view_arguments(callback, methods))
        if framework_inputs is not None:
            entry["declared_inputs"] = framework_inputs
        declaration = declared_on(callback)
        if declaration is not None:
            entry["input_declaration"] = declaration
        routes[path] = merge_entries(routes.get(path), entry)
    return routes

def extract_django_routes() -> dict[str, dict[str, Any]]:
    resolver = get_resolver()
    return mask_shadowed_declarations(_collect_routes(resolver.url_patterns))

def generate_django_manifest(output_path: str = ".aiwaf/paths.json", *, audit_source: str | None = None, write: bool = True, source_root: str | None = None) -> dict[str, Any]:
    """Write a manifest (or only build it, with write=False). With audit_source, also save that
    source's injection findings."""
    manifest = build_manifest(framework="django", routes=extract_django_routes())
    audit_into_manifest(manifest, audit_source, source_root=source_root)
    if write:
        write_manifest(manifest, output_path)
    return manifest
