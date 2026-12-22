"""The folders an app serves static files from, read from the app itself.

Each folder is exempt as a whole path segment, and only when no other route of the app sits under
it: there, every request is answered with a file and never reaches the app's own code. A pattern
such as ``*.js`` can't be used instead, as it also matches routes that end in a parameter.
"""
from __future__ import annotations

import re
from typing import Iterable

_UNSET = object()

# Django's own file views: a route to one of them under a folder still only answers with files.
_DJANGO_SERVE = {"django.views.static.serve", "django.contrib.staticfiles.views.serve"}


def _prefix(path) -> str:
    """``/static/`` for ``/static``, ``static/``, ``/static/<path:filename>``; '' for the root or a URL."""
    text = str(path or "").split("<", 1)[0].split("{", 1)[0].strip()
    if not text or "://" in text or text.startswith("//"):
        return ""
    text = "/" + text.strip("/")
    return "" if text == "/" else text + "/"


def under_static(path, prefixes: Iterable[str]) -> bool:
    """True if the path is under one of the folders, letter case included: routers match by exact
    case, so /ASSETS/x isn't the /assets/ folder and may reach another route."""
    path = str(path or "")
    # Something under the folder: the folder's own path (/media/) may be answered by a route.
    return any(p and path.startswith(p) and len(path) > len(p) for p in prefixes)


_DJANGO_PARAM = re.compile(r"<(?:([^>:]+):)?[^>]+>")
_STARLETTE_PARAM = re.compile(r"\{[^}:]+(?::([^}]+))?\}")


def _spans_segments(part: str) -> bool:
    """True if a parameter in this route segment can match a slash, by its converter's regex:
    path, or any converter an app registered (register_converter, register_url_convertor) whose
    regex allows one. A converter that can't be looked up counts as one that does."""
    if part == "**":
        return True
    for pattern, registry in ((_DJANGO_PARAM, _django_converters), (_STARLETTE_PARAM, _starlette_convertors)):
        for match in pattern.finditer(part):
            name = (match.group(1) or "str").strip()
            try:
                regex = registry()[name].regex
                if any(re.fullmatch(f"(?:{regex})", probe) for probe in ("a/b", "0/0", "/")):
                    return True
            except Exception:
                return True
    return False


def _django_converters():
    from django.urls.converters import get_converters
    return get_converters()


def _starlette_convertors():
    from starlette.convertors import CONVERTOR_TYPES
    return CONVERTOR_TYPES


def _may_match_under(route: str, folder: str) -> bool:
    """True if a route pattern could match a path under the folder (or the folder itself), read
    segment by segment: a segment with a parameter ({id}, <slug:s>) matches any one segment, and a
    parameter whose converter matches slashes ({p:path}, <path:p>, a registered one) or ** matches
    everything below."""
    parts = [part for part in str(route or "").strip("/").split("/") if part != ""]
    folder_parts = [part for part in folder.strip("/").split("/") if part != ""]
    for index, folder_part in enumerate(folder_parts):
        if index >= len(parts):
            return False
        part = parts[index]
        if _spans_segments(part):
            return True
        if "{" not in part and "<" not in part and part.lower() != folder_part.lower():
            return False
    return len(parts) > len(folder_parts) or [p.lower() for p in parts] == [p.lower() for p in folder_parts]


def _owned(prefixes: Iterable[str], others: Iterable[str]) -> list[str]:
    """The prefixes no other route starts under."""
    others = [str(o).lower() for o in others]
    return sorted(p for p in set(prefixes)
                  if p and not any(o == p[:-1].lower() or o.startswith(p.lower()) for o in others))


def django_static_prefixes(settings, resolver=None, script_prefix="/") -> list[str]:
    """STATIC_URL and MEDIA_URL, when they are paths on this site rather than another host.

    Given the URL resolver, a folder is left out when a view other than Django's file views is
    routed under it (a download view at ``media/<path:name>``, say, or a catch-all route). Django
    puts the script prefix (SCRIPT_NAME) before a relative STATIC_URL; the URLconf routes the path
    after it, so the folders are checked without it.
    """
    if not getattr(settings, "AIWAF_EXEMPT_STATIC", True):
        return []
    found = sorted({p for p in (_prefix(getattr(settings, name, "")) for name in ("STATIC_URL", "MEDIA_URL")) if p})
    if resolver is None or not found:
        return found
    # Read once per resolver: Django makes a new one when the URLconf changes. It is kept with the
    # answer and compared by identity, as a freed resolver's id() can be reused by the next.
    script_prefix = "/" + str(script_prefix or "/").strip("/") + "/" if str(script_prefix or "/").strip("/") else "/"
    key = (tuple(found), script_prefix)
    cached = _DJANGO_ROUTED.get(key)
    if cached is None or cached[0] is not resolver:
        routes = list(_django_routes(getattr(resolver, "url_patterns", ())))
        cached = (resolver, [p for p in found if not _django_routed_under(
            "/" + p[len(script_prefix):] if p.startswith(script_prefix) else p, routes, resolver)])
        if len(_DJANGO_ROUTED) > 32:
            _DJANGO_ROUTED.clear()
        _DJANGO_ROUTED[key] = cached
    return cached[1]


_DJANGO_ROUTED: dict = {}


def _view_name(func) -> str:
    func = getattr(func, "view_class", None) or func
    return f"{getattr(func, '__module__', '')}.{getattr(func, '__name__', '')}"


def _default_locale_prefix(locale_pattern) -> str:
    if not getattr(locale_pattern, "prefix_default_language", True):
        return ""
    from django.conf import settings
    return f"{settings.LANGUAGE_CODE}/"


def _django_routes(patterns, prefix="", route=""):
    """(literal start, route text or None, view) for each URL pattern, includes followed. The route
    text is the whole path() pattern; None once a regex (re_path) is part of it."""
    for pattern in patterns:
        kind = type(getattr(pattern, "pattern", None)).__name__
        text = str(getattr(pattern, "pattern", "")).lstrip("^")
        if kind == "LocalePrefixPattern":
            # Its text follows the language active now (fr/ during a French request). Read for the
            # default language instead, which may be served with no prefix at all.
            text = _default_locale_prefix(pattern.pattern)
        literal = prefix + re.split(r"[<(\[\\.*+?{|$]", text, maxsplit=1)[0]
        # i18n_patterns' locale prefix is plain text too ('' for an unprefixed default language).
        full = route + text if route is not None and kind in ("RoutePattern", "LocalePrefixPattern") else None
        if hasattr(pattern, "url_patterns"):
            if literal == prefix + text or full is not None:
                yield from _django_routes(pattern.url_patterns, literal if literal == prefix + text else prefix + "\0",
                                          full)
            else:
                yield literal, None, None  # an include behind a regex variable: anything may be under it
        else:
            yield literal, full, getattr(pattern, "callback", None)


def _django_routed_under(folder, routes, resolver) -> bool:
    lowered = folder.lower()
    for literal, route, view in routes:
        if view is not None and _view_name(view) in _DJANGO_SERVE:
            continue
        if route is not None:
            if _may_match_under(route, folder):
                return True
            continue
        start = "/" + literal.lower()
        # "\0": a re_path inside an include behind a path() variable, which may match the folder.
        if "\0" in literal or start == lowered[:-1] or start.startswith(lowered):
            return True
    # re_path routes whose groups reach into the folder, such as a catch-all page route.
    for probe in ("aiwaf-probe", "aiwaf-probe/0", "aiwaf-probe/0/0", "aiwaf-probe/0/0/0"):
        try:
            match = resolver.resolve(folder + probe)
        except Exception:
            continue
        if _view_name(match.func) not in _DJANGO_SERVE:
            return True
    return False


def _flask_static_view(view) -> bool:
    """Flask's own file view: a blueprint's send_static_file, or the app's lambda calling it. A view
    of the app's that is merely named ``static`` runs app code."""
    func = getattr(view, "__func__", view)
    module = str(getattr(func, "__module__", "") or "")
    name = str(getattr(func, "__qualname__", "") or "")
    return module.startswith("flask.") and (name.endswith(".send_static_file")
                                             or name == "Flask.__init__.<locals>.<lambda>")


def flask_static_prefixes(app) -> list[str]:
    """The app's and each blueprint's static folder (the ``static`` endpoints)."""
    cached = app.extensions.get("aiwaf_static_prefixes", _UNSET)
    if cached is not _UNSET:
        return cached
    prefixes, others = [], []
    if app.config.get("AIWAF_EXEMPT_STATIC", True):
        for rule in app.url_map.iter_rules():
            if ((rule.endpoint == "static" or rule.endpoint.endswith(".static"))
                    and _flask_static_view(app.view_functions.get(rule.endpoint))):
                prefixes.append(_prefix(rule.rule))
            else:
                others.append(str(rule.rule).split("<", 1)[0])
    result = _owned(prefixes, others)
    # Flask adds no routes once it serves requests, so the folders are read once.
    if getattr(app, "_got_first_request", False):
        app.extensions["aiwaf_static_prefixes"] = result
    return result


def _starlette_may_answer(route, folder) -> bool:
    """True if a route could answer under the folder: its path read segment by segment, a mount as
    everything below its path, and a route with no path (a Host route, say) as anything."""
    path = getattr(route, "path", None)
    if not isinstance(path, str):
        return True
    if hasattr(route, "routes") or getattr(route, "app", None) is not None and not hasattr(route, "endpoint"):
        path = path.rstrip("/") + "/{rest:path}"
    return _may_match_under(path, folder) or _starlette_matches(route, folder + "aiwaf-probe")


def _starlette_matches(route, path) -> bool:
    try:
        from starlette.routing import Match
        match, _ = route.matches({"type": "http", "path": path, "root_path": "", "method": "GET", "headers": []})
        return match != Match.NONE
    except Exception:
        return True  # can't tell: treat it as answering there


def starlette_static_prefixes(app) -> list[str]:
    """Where a StaticFiles app is mounted, at the top level of a FastAPI or Starlette app."""
    state = getattr(app, "state", None)
    cached = getattr(state, "aiwaf_static_prefixes", None) if state is not None else None
    routes = list(getattr(app, "routes", None) or ())
    if cached is not None and cached[0] == len(routes):
        return cached[1]
    try:
        from starlette.staticfiles import StaticFiles
    except ImportError:  # pragma: no cover - Starlette comes with FastAPI
        return []
    prefixes, others = [], []
    for index, route in enumerate(routes):
        path = getattr(route, "path", "") or ""
        if isinstance(getattr(route, "app", None), StaticFiles):
            prefix = _prefix(path)
            # Starlette routes in order: a route listed earlier that matches under the mount (a
            # catch-all page route, say) answers there itself.
            if prefix and not any(_starlette_may_answer(earlier, prefix) for earlier in routes[:index]):
                prefixes.append(prefix)
        else:
            others.append(path.split("{", 1)[0])
    result = _owned(prefixes, others)
    if state is not None:
        # Routes may still be added after the first request; the count says when to read again.
        state.aiwaf_static_prefixes = (len(routes), result)
    return result
