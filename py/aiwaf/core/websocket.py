"""WebSocket messages, checked like request bodies.

HTTP checks never see what a WebSocket carries after its handshake, so this checks each message
a client sends with the payload check: SQL injection, remote code execution and their disguises,
and JSON messages by their values. ``WebSocketGuard`` is ASGI middleware, for FastAPI and
Starlette (``app.add_middleware(WebSocketGuard)``) and Django Channels (wrap the application).
``inspect_message`` checks one message, for other servers such as Flask-SocketIO handlers.

``WebSocketGuard`` also checks the handshake, on ``websocket.connect`` before the app sees it:
the Origin (``allowed_origins`` / ``AIWAF_WEBSOCKET_ALLOWED_ORIGINS``), the app's
``authorize(scope)`` hook, and connections per client address (``max_connections_per_ip`` /
``AIWAF_WEBSOCKET_MAX_CONNECTIONS_PER_IP``). Each is off until set; a refusal closes with 1008.
``max_bytes`` caps per-message inspection size (closing with 1009). Message rate is its own
limit: ``max_messages`` (``AIWAF_WEBSOCKET_MAX_MESSAGES``) per connection in any
``message_window`` seconds (``AIWAF_WEBSOCKET_MESSAGE_WINDOW_SECONDS``, default 10), off until
set; a client past it is closed with 1008 (rule ``websocket_message_rate``).

A message with a finding closes the socket with 1008 (policy violation), or 1009 when it's too
large to check, and the application sees a disconnect instead of the message. When ``mode`` and
``AIWAF_SQL_INJECTION_MODE`` are unset, the guard inherits ``AIWAF_PROFILE`` (``monitor`` logs
findings without disconnecting); monitor logs the rule and passes the message, off checks nothing.
Log events carry the rule and path only, never message content.
"""

from __future__ import annotations

from collections.abc import Mapping
import inspect
import json
import logging
import os
import re
import threading
import time
from collections import deque
from typing import Any, Callable, Iterable, Optional

from . import profiles
from .sql_injection import Finding, SQLInjectionPolicy, as_text

LOGGER = logging.getLogger("aiwaf.websocket")


def resolve_websocket_mode(mode: Optional[str] = None, profile: Optional[str] = None,
                           *, app: Any = None) -> Optional[str]:
    """Effective SQL inspection mode for WebSocket guards: explicit override, else app profile."""
    if mode is not None:
        return mode
    # The app's own setting first, then the environment, as the HTTP middleware reads them.
    if app is not None:
        cfg = getattr(app, "config", None)
        if isinstance(cfg, Mapping) and cfg.get("AIWAF_SQL_INJECTION_MODE"):
            return cfg["AIWAF_SQL_INJECTION_MODE"]
        state = getattr(app, "state", None)
        acfg = getattr(state, "aiwaf_config", None)
        if acfg is not None:
            sql_mode = acfg.get("AIWAF_SQL_INJECTION_MODE")
            if sql_mode:
                return sql_mode
    env_mode = os.getenv("AIWAF_SQL_INJECTION_MODE")
    if env_mode is not None and env_mode.strip() != "":
        return env_mode
    chosen = profile
    if chosen in (None, "") and app is not None:
        cfg = getattr(app, "config", None)
        if isinstance(cfg, Mapping) and cfg.get(profiles.PROFILE_SETTING):
            chosen = cfg.get(profiles.PROFILE_SETTING)
        else:
            state = getattr(app, "state", None)
            acfg = getattr(state, "aiwaf_config", None)
            if acfg is not None:
                chosen = acfg.get(profiles.PROFILE_SETTING) or acfg.get("profile")
    if chosen not in (None, ""):
        return "monitor" if profiles.resolve(chosen) == "monitor" else None
    if profiles.monitoring():
        return "monitor"
    return None


ORIGINS_SETTING = "AIWAF_WEBSOCKET_ALLOWED_ORIGINS"
CONNECTIONS_SETTING = "AIWAF_WEBSOCKET_MAX_CONNECTIONS_PER_IP"
MESSAGES_SETTING = "AIWAF_WEBSOCKET_MAX_MESSAGES"
WINDOW_SETTING = "AIWAF_WEBSOCKET_MESSAGE_WINDOW_SECONDS"


class MessageRate:
    """How many messages one connection may send in any window of seconds
    (``AIWAF_WEBSOCKET_MAX_MESSAGES`` in ``AIWAF_WEBSOCKET_MESSAGE_WINDOW_SECONDS``, default 10).
    Off (0) until set. ``counter()`` gives one connection's count."""

    def __init__(self, max_messages: Any = None, window_seconds: Any = None, clock: Callable[[], float] = time.monotonic):
        limit = max_messages if max_messages is not None else os.getenv(MESSAGES_SETTING, "")
        self.limit = int(limit) if str(limit).strip() else 0
        window = window_seconds if window_seconds is not None else os.getenv(WINDOW_SETTING, "")
        self.window = float(window) if str(window).strip() else 10.0
        if self.limit < 0:
            raise ValueError(f"{MESSAGES_SETTING} must be 0 (no limit) or more")
        if self.window <= 0:
            raise ValueError(f"{WINDOW_SETTING} must be more than 0")
        self.clock = clock

    @property
    def active(self) -> bool:
        return self.limit > 0

    def counter(self) -> Callable[[], bool]:
        """One connection's count: call it for each message, False once the client is past the limit."""
        sent: deque = deque()

        def allow() -> bool:
            now = self.clock()
            while sent and now - sent[0] >= self.window:
                sent.popleft()
            if len(sent) >= self.limit:
                return False
            sent.append(now)
            return True

        return allow


def _names(value: Any) -> list:
    items = value if isinstance(value, (list, tuple, set)) else str(value or "").split(",")
    return [str(item).strip().lower().rstrip("/") for item in items if str(item).strip()]


def origin_allowed(origin: Optional[str], allowed: Iterable[str]) -> bool:
    """Whether a handshake's Origin is one the app allows: exact (https://app.example.com), any
    subdomain (https://*.example.com), or * for any. Every origin passes when none are listed,
    and a handshake with no Origin passes too: browsers always send it, and other clients can
    send whatever they like."""
    allowed = list(allowed)
    if not allowed or not origin:
        return True
    origin = origin.strip().lower().rstrip("/")
    for pattern in allowed:
        if pattern == "*" or pattern == origin:
            return True
        if "*" in pattern and re.fullmatch(re.escape(pattern).replace(r"\*", r"[a-z0-9-]+(?:\.[a-z0-9-]+)*"), origin):
            return True
    return False


class HandshakeGate:
    """Checks a WebSocket handshake before the app sees the connection: its Origin
    (``AIWAF_WEBSOCKET_ALLOWED_ORIGINS``), the app's own ``authorize`` hook, and how many
    connections the client's address holds open (``AIWAF_WEBSOCKET_MAX_CONNECTIONS_PER_IP``).
    Each is off until set. In monitor mode a refusal is logged and the connection allowed."""

    def __init__(self, allowed_origins: Any = None, max_connections_per_ip: Any = None,
                 authorize: Optional[Callable[[Any], Any]] = None):
        self.allowed = _names(allowed_origins if allowed_origins is not None else os.getenv(ORIGINS_SETTING, ""))
        limit = max_connections_per_ip if max_connections_per_ip is not None else os.getenv(CONNECTIONS_SETTING, "")
        self.limit = int(limit) if str(limit).strip() else 0
        if self.limit < 0:
            raise ValueError(f"{CONNECTIONS_SETTING} must be 0 (no limit) or more")
        self.authorize = authorize
        self._open: dict = {}
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return bool(self.allowed or self.limit or self.authorize)

    async def refusal(self, origin: Optional[str], subject: Any) -> Optional[str]:
        """The rule a handshake breaks, before counting it, or None."""
        if not origin_allowed(origin, self.allowed):
            return "websocket_origin"
        if self.authorize is not None:
            allowed = self.authorize(subject)
            if inspect.isawaitable(allowed):
                allowed = await allowed
            if not allowed:
                return "websocket_unauthorized"
        return None

    def refusal_sync(self, origin: Optional[str], subject: Any) -> Optional[str]:
        if not origin_allowed(origin, self.allowed):
            return "websocket_origin"
        if self.authorize is not None and not self.authorize(subject):
            return "websocket_unauthorized"
        return None

    def acquire(self, ip: str) -> bool:
        """Counts a connection for ip; False, counting nothing, when ip is at the limit."""
        with self._lock:
            held = self._open.get(ip, 0)
            if self.limit and held >= self.limit:
                return False
            self._open[ip] = held + 1
            return True

    def release(self, ip: str) -> None:
        with self._lock:
            held = self._open.get(ip, 0) - 1
            if held > 0:
                self._open[ip] = held
            else:
                self._open.pop(ip, None)


def report_refusal(mode: str, path: str, rule: str) -> None:
    LOGGER.warning("%s", json.dumps({"event": "aiwaf.websocket", "mode": mode, "path": path, "rule": rule}, sort_keys=True))


def _scope_client_ip(scope: Mapping) -> str:
    from .utils import resolve_client_ip

    headers = {key.decode("latin-1").lower(): value.decode("latin-1") for key, value in scope.get("headers") or ()}
    client = scope.get("client")
    return resolve_client_ip(client[0] if client else "", headers.get("x-forwarded-for"), headers.get("x-real-ip"))


def inspect_message(message: Any, policy: Optional[SQLInjectionPolicy] = None) -> Optional[Finding]:
    """The finding for one WebSocket message (text or bytes), or None. Ignores the policy's mode."""
    policy = policy or SQLInjectionPolicy("block")
    if message is None:
        return None
    data = message.encode("utf-8") if isinstance(message, str) else bytes(message)
    return SQLInjectionPolicy("block", policy.max_bytes).inspect(body=as_text(data))


class WebSocketGuard:
    """ASGI middleware that checks each message a WebSocket client sends."""

    def __init__(self, app, mode: Optional[str] = None, max_bytes: Optional[int] = None,
                 *, profile: Optional[str] = None, allowed_origins: Any = None,
                 max_connections_per_ip: Any = None, authorize: Optional[Callable[[Any], Any]] = None,
                 max_messages: Any = None, message_window: Any = None):
        """allowed_origins, max_connections_per_ip and authorize(scope) (sync or async, true to
        let the connection in) check the handshake: see HandshakeGate. The first two default to
        AIWAF_WEBSOCKET_ALLOWED_ORIGINS and AIWAF_WEBSOCKET_MAX_CONNECTIONS_PER_IP.
        max_messages in message_window seconds limits each connection's message rate: see
        MessageRate."""
        self.app = app
        self._mode = mode
        self._max_bytes = max_bytes
        self._profile = profile
        self.policy = SQLInjectionPolicy(resolve_websocket_mode(mode, profile, app=app), max_bytes)
        self.gate = HandshakeGate(allowed_origins, max_connections_per_ip, authorize)
        self.rate = MessageRate(max_messages, message_window)

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "websocket":
            return await self.app(scope, receive, send)
        policy = self.policy if self._mode is not None else SQLInjectionPolicy(
            resolve_websocket_mode(None, self._profile, app=scope.get("app") or self.app), self._max_bytes
        )
        path = str(scope.get("path", ""))
        if self.gate.active:
            return await self._gated(scope, receive, send, policy, path)
        return await self._checked(scope, receive, send, policy, path)

    async def _gated(self, scope, receive, send, policy, path):
        """The handshake checked before the app runs: a refusal closes the socket before it's
        accepted (the client gets 403), and the app never sees the connection."""
        first = await receive()
        if first.get("type") != "websocket.connect":
            return await self._checked(scope, _replay(first, receive), send, policy, path)
        headers = {key.decode("latin-1").lower(): value.decode("latin-1") for key, value in scope.get("headers") or ()}
        ip = _scope_client_ip(scope)
        rule = await self.gate.refusal(headers.get("origin"), scope)
        counted = rule is None and self.gate.acquire(ip)
        if rule is None and not counted:
            rule = "websocket_connection_limit"
        if rule is not None:
            report_refusal(policy.mode, path, rule)
            if policy.mode != "monitor":
                await send({"type": "websocket.close", "code": 1008})
                return None
        try:
            return await self._checked(scope, _replay(first, receive), send, policy, path)
        finally:
            if counted:
                self.gate.release(ip)

    async def _checked(self, scope, receive, send, policy, path):
        if policy.mode == "off" and not self.rate.active:
            return await self.app(scope, receive, send)
        closed = False
        allow = self.rate.counter() if self.rate.active else None

        async def checked_receive():
            nonlocal closed
            if closed:
                return {"type": "websocket.disconnect", "code": 1008}
            message = await receive()
            if message.get("type") != "websocket.receive":
                return message
            if allow is not None and not allow():
                report_refusal(policy.mode, path, "websocket_message_rate")
                if policy.mode != "monitor":
                    closed = True
                    await send({"type": "websocket.close", "code": 1008})
                    return {"type": "websocket.disconnect", "code": 1008}
            if policy.mode == "off":
                return message
            data = message.get("text")
            if data is None:
                data = message.get("bytes")
            finding = inspect_message(data, policy)
            if finding is None:
                return message
            LOGGER.warning("%s", json.dumps({"event": "aiwaf.websocket", "mode": policy.mode, "path": path,
                                             "rule": finding.rule}, sort_keys=True))
            if policy.mode == "monitor":
                return message
            closed = True
            code = 1009 if finding.status == 413 else 1008
            await send({"type": "websocket.close", "code": code})
            return {"type": "websocket.disconnect", "code": code}

        return await self.app(scope, checked_receive, send)


def _replay(first: Mapping, receive):
    """A receive that gives first again, then what receive gives."""
    pending = [first]

    async def replayed():
        if pending:
            return pending.pop()
        return await receive()

    return replayed
