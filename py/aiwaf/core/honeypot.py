"""Shared honeypot policy helpers."""

from dataclasses import dataclass
from urllib.parse import urlsplit
from typing import Optional
from .native_runtime import function as native_function


ACTION_ALLOW = "allow"
ACTION_BLOCK = "block"
ACTION_PAGE_EXPIRED = "page_expired"


@dataclass(frozen=True)
class HoneypotDecision:
    action: str
    reason: Optional[str] = None
    status_code: Optional[int] = None
    message: Optional[str] = None


LOGIN_PATH_PREFIXES = (
    "/admin/login/",
    "/login/",
    "/accounts/login/",
    "/auth/login/",
    "/signin/",
)

OBVIOUS_POST_ONLY_SUFFIXES = (
    "/create/",
    "/submit/",
    "/upload/",
    "/delete/",
    "/process/",
)
DEFAULT_HONEYPOT_TTL_SECONDS = 300


FORM_CONTENT_TYPES = ("application/x-www-form-urlencoded", "multipart/form-data")


def _page_key(page: str) -> str:
    page = str(page or "").split("?", 1)[0].rstrip("/").lower()
    return page or "/"


def honeypot_get_key(ip: str, page: Optional[str] = None) -> str:
    # Keyed by page as PHP, Node.js and Java key it: a GET of one page says nothing about how
    # fast a form on another was filled in.
    return f"honeypot_get:{ip}" if page is None else f"honeypot_get:{ip}|{_page_key(page)}"


def is_form_post(content_type: Optional[str]) -> bool:
    """Only an HTML form post is timed: a JSON or other API call isn't a form someone fills in."""
    return str(content_type or "").split(";", 1)[0].strip().lower() in FORM_CONTENT_TYPES


def form_page(path: str, referer: Optional[str] = None) -> str:
    """The page a form post came from: its Referer's path when sent, else the path posted to."""
    if referer:
        page = urlsplit(str(referer)).path
        if page:
            return page
    return path


def store_honeypot_get_timestamp(setter, ip: str, now: float, ttl_seconds: int = DEFAULT_HONEYPOT_TTL_SECONDS,
                                 page: Optional[str] = None) -> None:
    """
    Persist GET timestamp using adapter-provided setter(key, value, ttl_seconds).
    """
    setter(honeypot_get_key(ip, page), now, ttl_seconds)


def load_honeypot_get_timestamp(getter, ip: str, page: Optional[str] = None):
    """
    Load previously persisted GET timestamp using adapter-provided getter(key).
    """
    return getter(honeypot_get_key(ip, page))


def clear_honeypot_get_timestamp(deleter, ip: str, page: Optional[str] = None) -> None:
    """
    Clear persisted GET timestamp using adapter-provided deleter(key).
    """
    deleter(honeypot_get_key(ip, page))


def is_login_path(path: str) -> bool:
    path_l = (path or "").lower()
    return any(path_l.startswith(prefix) for prefix in LOGIN_PATH_PREFIXES)


def effective_min_form_time(path: str, base_min_form_time: float) -> float:
    if is_login_path(path):
        return 0.1
    return float(base_min_form_time)


def should_block_get_to_post_only_endpoint(path: str, accepts_get: bool) -> bool:
    if accepts_get:
        return False
    path_l = (path or "").lower()
    return any(path_l.endswith(suffix) for suffix in OBVIOUS_POST_ONLY_SUFFIXES)


def evaluate_form_timing(
    *,
    now: float,
    get_time: Optional[float],
    path: str,
    min_form_time: float,
    max_page_time: float,
) -> HoneypotDecision:
    native = native_function('policy_form')
    if native is not None:
        return HoneypotDecision(*native(float(now), None if get_time is None else float(get_time),
                                        path or '', float(min_form_time), float(max_page_time)))
    if get_time is None:
        return HoneypotDecision(action=ACTION_ALLOW)

    time_diff = now - float(get_time)
    if time_diff > float(max_page_time):
        return HoneypotDecision(
            action=ACTION_PAGE_EXPIRED,
            status_code=409,
            message="Page has expired. Please reload and try again.",
        )

    threshold = effective_min_form_time(path, min_form_time)
    if time_diff < threshold:
        return HoneypotDecision(
            action=ACTION_BLOCK,
            reason=f"Form submitted too quickly ({time_diff:.2f}s)",
            status_code=403,
        )

    return HoneypotDecision(action=ACTION_ALLOW)


def is_authenticated_session_context(user=None, session=None) -> bool:
    """
    Best-effort authenticated-session detection shared across adapters.
    """
    if user is not None:
        is_authenticated = getattr(user, "is_authenticated", False)
        if callable(is_authenticated):
            try:
                is_authenticated = is_authenticated()
            except Exception:
                is_authenticated = False
        if bool(is_authenticated):
            return True

    if session is not None:
        try:
            session_key = getattr(session, "session_key", None)
            auth_user_id = session.get("_auth_user_id") if hasattr(session, "get") else None
            if session_key and auth_user_id:
                return True
        except Exception:
            pass

    return False
