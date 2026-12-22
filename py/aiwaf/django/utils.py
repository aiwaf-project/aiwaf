import re
from django.conf import settings
from .storage import get_exemption_store, get_path_exemption_store
from ..core.defaults import DEFAULT_EXEMPT_PATHS_DJANGO
from ..core.exemptions import (
    get_path_rule_for_path as core_get_path_rule_for_path,
    is_path_exempt as core_is_path_exempt,
    normalize_paths as core_normalize_paths,
)
from ..core.path_manifest import get_effective_path_rules
from ..core.route_plan import get_route_execution_plan
from ..core.utils import ip_in_allowlist
from ..core.request_context import extract_ip_from_django_request
from ..core.logs import read_rotated_logs, parse_log_line as core_parse_log_line


_EMPTY_PATH_RULES = ()

def get_ip(request):
    return extract_ip_from_django_request(request)

def parse_log_line(line):
    return core_parse_log_line(line)

def is_ip_exempted(ip):
    """Check if IP is in exemption list"""
    exempt_ips = getattr(settings, "AIWAF_EXEMPT_IPS", [])
    if ip_in_allowlist(ip, exempt_ips):
        return True
    store = get_exemption_store()
    return store.is_exempted(ip)

def is_view_exempt(request):
    """Check if the current view is marked as AI-WAF exempt"""
    fully_exempt, _, _ = _get_view_exemption_data(request)
    return fully_exempt

def is_exempt_path(path, urlconf=None):
    """Check if path should be exempt from AI-WAF. urlconf: the request's own URLconf, if any."""
    exempt_paths = list(DEFAULT_EXEMPT_PATHS_DJANGO) + get_exempt_paths()
    if core_is_path_exempt(path, exempt_paths, allow_wildcards=False, allow_prefix=True):
        return True
    return is_static_folder_path(path, urlconf)


def is_static_folder_path(path, urlconf=None):
    """True under STATIC_URL or MEDIA_URL, matched by exact case, unless a view of the app is
    routed there."""
    from ..core.static_paths import django_static_prefixes, under_static
    if not getattr(settings, "AIWAF_EXEMPT_STATIC", True):
        return False
    try:
        from django.urls import get_resolver, get_script_prefix, get_urlconf
        # The URLconf this request is routed with (host-routing middleware sets request.urlconf).
        resolver = get_resolver(urlconf or get_urlconf())
        script_prefix = get_script_prefix()
    except Exception:
        return False
    return under_static(path, django_static_prefixes(settings, resolver, script_prefix))

def is_exempt(request):
    """Check if request should be exempt (either by path or view decorator)"""
    return is_exempt_path(request.path, getattr(request, "urlconf", None)) or is_view_exempt(request)


def get_exempt_paths():
    """Return all exempt paths from settings and database."""
    paths = []
    settings_paths = getattr(settings, "AIWAF_EXEMPT_PATHS", [])
    if settings_paths:
        paths.extend(settings_paths)
    store = get_path_exemption_store()
    db_paths = store.get_all_exempted_paths()
    if db_paths:
        paths.extend(db_paths)
    return core_normalize_paths(paths)


def _configured_path_rules():
    """Return top-level AIWAF_PATH_RULES, falling back to legacy AIWAF_SETTINGS['PATH_RULES']."""
    rules = getattr(settings, "AIWAF_PATH_RULES", None)
    if rules is not None:
        return rules or []
    settings_block = getattr(settings, "AIWAF_SETTINGS", {}) or {}
    return settings_block.get("PATH_RULES", []) or []


def get_path_rule_for_path(path):
    """Return the most specific PATH_RULES entry matching the path."""
    if not path:
        return None
    rules = get_effective_path_rules(
        _configured_path_rules(),
        manifest_path=getattr(settings, "AIWAF_PATH_MANIFEST", ".aiwaf/paths.json"),
    )
    return core_get_path_rule_for_path(path, rules)


def is_middleware_disabled(request, middleware_name):
    """Check if middleware should be skipped for this request."""
    return not _get_request_route_plan(request).should_apply(middleware_name)


def _get_request_route_plan(request):
    path = getattr(request, "path", "")
    settings_block = getattr(settings, "AIWAF_SETTINGS", {}) or {}
    rules = get_effective_path_rules(
        _configured_path_rules(),
        manifest_path=getattr(settings, "AIWAF_PATH_MANIFEST", ".aiwaf/paths.json"),
    ) or _EMPTY_PATH_RULES
    policy_version = getattr(
        settings,
        "AIWAF_ROUTE_PLAN_VERSION",
        settings_block.get("ROUTE_PLAN_VERSION", 0),
    )
    fully_exempt, exempt_middlewares, required_middlewares = _get_view_exemption_data(request)
    request_key = (
        path,
        id(rules),
        repr(policy_version),
        fully_exempt,
        frozenset(exempt_middlewares),
        frozenset(required_middlewares),
    )
    if getattr(request, "_aiwaf_route_plan_key", None) == request_key:
        return request._aiwaf_route_plan

    plan = get_route_execution_plan(
        path,
        rules,
        policy_version=policy_version,
        fully_exempt=fully_exempt,
        exempt_middlewares=exempt_middlewares,
        required_middlewares=required_middlewares,
    )
    request._aiwaf_route_plan_key = request_key
    request._aiwaf_route_plan = plan
    return plan


def get_rate_limit_overrides(request):
    """Return rate limit overrides from PATH_RULES for this request."""
    return _get_request_route_plan(request).get_rate_limit_overrides()


def _get_view_exemption_data(request):
    """Return (fully_exempt, exempt_middlewares, required_middlewares) from resolver target."""
    fully_exempt = False
    exempt_middlewares = set()
    required_middlewares = set()
    resolver_match = getattr(request, "resolver_match", None)
    if not resolver_match:
        return fully_exempt, exempt_middlewares, required_middlewares

    view_func = getattr(resolver_match, "func", None)
    if view_func is None:
        return fully_exempt, exempt_middlewares, required_middlewares

    def _collect(target):
        nonlocal fully_exempt, exempt_middlewares, required_middlewares
        if target is None:
            return
        if bool(getattr(target, "aiwaf_exempt", False) or getattr(target, "_aiwaf_exempt", False)):
            fully_exempt = True
        exempt_middlewares.update(getattr(target, "_aiwaf_exempt_middlewares", set()) or set())
        required_middlewares.update(getattr(target, "_aiwaf_required_middlewares", set()) or set())

    _collect(view_func)
    view_class = getattr(view_func, "view_class", None)
    _collect(view_class)
    _collect(getattr(view_class, "dispatch", None) if view_class is not None else None)
    return fully_exempt, exempt_middlewares, required_middlewares
