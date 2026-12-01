"""WebSocket messages, checked like request bodies.

HTTP checks never see what a WebSocket carries after its handshake, so this checks each message
a client sends with the payload check: SQL injection, remote code execution and their disguises,
and JSON messages by their values. ``WebSocketGuard`` is ASGI middleware, for FastAPI and
Starlette (``app.add_middleware(WebSocketGuard)``) and Django Channels (wrap the application).
``inspect_message`` checks one message, for other servers such as Flask-SocketIO handlers.

Message guards do not validate the WebSocket handshake (``Origin`` checks, authentication, or
per-IP connection limits) — enforce those on the ASGI ``websocket.connect`` path before
``accept()`` or at your reverse proxy. ``max_bytes`` caps per-message inspection size (closing
with 1009), not message rate or throughput.

A message with a finding closes the socket with 1008 (policy violation), or 1009 when it's too
large to check, and the application sees a disconnect instead of the message. When ``mode`` and
``AIWAF_SQL_INJECTION_MODE`` are unset, the guard inherits ``AIWAF_PROFILE`` (``monitor`` logs
findings without disconnecting); monitor logs the rule and passes the message, off checks nothing.
Log events carry the rule and path only, never message content.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import logging
import os
from typing import Any, Optional

from . import profiles
from .sql_injection import Finding, SQLInjectionPolicy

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


def inspect_message(message: Any, policy: Optional[SQLInjectionPolicy] = None) -> Optional[Finding]:
    """The finding for one WebSocket message (text or bytes), or None. Ignores the policy's mode."""
    policy = policy or SQLInjectionPolicy("block")
    if message is None:
        return None
    data = message.encode("utf-8") if isinstance(message, str) else bytes(message)
    return SQLInjectionPolicy("block", policy.max_bytes).inspect(body=data)


class WebSocketGuard:
    """ASGI middleware that checks each message a WebSocket client sends."""

    def __init__(self, app, mode: Optional[str] = None, max_bytes: Optional[int] = None,
                 *, profile: Optional[str] = None):
        self.app = app
        self._mode = mode
        self._max_bytes = max_bytes
        self._profile = profile
        self.policy = SQLInjectionPolicy(resolve_websocket_mode(mode, profile, app=app), max_bytes)

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "websocket":
            return await self.app(scope, receive, send)
        policy = self.policy if self._mode is not None else SQLInjectionPolicy(
            resolve_websocket_mode(None, self._profile, app=scope.get("app") or self.app), self._max_bytes
        )
        if policy.mode == "off":
            return await self.app(scope, receive, send)
        path = str(scope.get("path", ""))
        closed = False

        async def checked_receive():
            nonlocal closed
            if closed:
                return {"type": "websocket.disconnect", "code": 1008}
            message = await receive()
            if message.get("type") != "websocket.receive":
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
