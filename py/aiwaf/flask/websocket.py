"""Flask-SocketIO events, checked like request bodies.

Flask isn't ASGI, so ``aiwaf.core.websocket.WebSocketGuard`` can't see Socket.IO events. Here,
each event a client sends is checked with the payload check: its name, and each argument as
text, bytes or JSON. A finding disconnects the client and the handler doesn't run.

- ``guard_socketio(socketio)`` checks every event of a ``SocketIO`` instance.
- ``@aiwaf_message()`` checks one handler's events, under ``@socketio.on(...)``.

These guard event payloads only — use ``cors_allowed_origins``, ``@socketio.on("connect")``,
or Flask ``before_request`` hooks for origin checks, handshake authentication, connection limits,
and event rate limits (``max_bytes`` caps per-event inspection size, not event rate). When
``mode`` and ``AIWAF_SQL_INJECTION_MODE`` are unset, both inherit ``AIWAF_PROFILE`` (``monitor``
logs the rule and runs the handler, ``off`` checks nothing). Log events carry the rule and
namespace only, never event content.
"""

from __future__ import annotations

import functools
import json
import logging
from typing import Any, Iterable, Optional

from aiwaf.core.sql_injection import Finding, SQLInjectionPolicy
from aiwaf.core.websocket import inspect_message, resolve_websocket_mode

LOGGER = logging.getLogger("aiwaf.websocket")
# Socket.IO's own events, which carry no client message.
_LIFECYCLE = {"connect", "disconnect"}


def _flask_app(socketio: Any = None):
    app = getattr(socketio, "app", None) if socketio is not None else None
    if app is not None:
        return app
    try:
        import flask
        if flask.has_app_context():
            return flask.current_app._get_current_object()
    except Exception:
        pass
    return None


def _event_finding(message: Any, args: Iterable[Any], policy: SQLInjectionPolicy) -> Optional[Finding]:
    for value in (message, *args):
        if value is None or callable(value):
            continue
        if not isinstance(value, (str, bytes, bytearray)):
            try:
                value = json.dumps(value, default=str)
            except (TypeError, ValueError, RecursionError):
                return Finding("payload_inspection_limit", 413)
        finding = inspect_message(value, policy)
        if finding is not None:
            return finding
    return None


def _report(policy: SQLInjectionPolicy, namespace: Any, finding: Finding) -> None:
    LOGGER.warning("%s", json.dumps({"event": "aiwaf.websocket", "mode": policy.mode, "path": str(namespace or "/"),
                                     "rule": finding.rule}, sort_keys=True))


def guard_socketio(socketio, mode: Optional[str] = None, max_bytes: Optional[int] = None,
                   *, profile: Optional[str] = None):
    """Checks every event a Flask-SocketIO ``SocketIO`` instance receives. Returns it."""
    policy = SQLInjectionPolicy(resolve_websocket_mode(mode, profile, app=_flask_app(socketio)), max_bytes)
    if mode is not None and policy.mode == "off":
        return socketio
    dispatch = getattr(socketio, "_handle_event", None)
    if dispatch is None:
        raise RuntimeError("This Flask-SocketIO version can't be guarded as a whole; "
                           "decorate handlers with @aiwaf_message() instead")

    def checked(handler, message, namespace, sid, *args):
        active_policy = policy if mode is not None else SQLInjectionPolicy(
            resolve_websocket_mode(None, profile, app=_flask_app(socketio)), max_bytes
        )
        if active_policy.mode != "off" and message not in _LIFECYCLE:
            finding = _event_finding(message, args, active_policy)
            if finding is not None:
                _report(active_policy, namespace, finding)
                if active_policy.mode == "block":
                    socketio.server.disconnect(sid, namespace=namespace)
                    return None
        return dispatch(handler, message, namespace, sid, *args)

    socketio._handle_event = checked
    return socketio


def aiwaf_message(mode: Optional[str] = None, max_bytes: Optional[int] = None,
                  *, profile: Optional[str] = None):
    """A decorator for one Flask-SocketIO handler: checks its arguments before it runs."""
    policy = SQLInjectionPolicy(resolve_websocket_mode(mode, profile), max_bytes)

    def decorate(handler):
        @functools.wraps(handler)
        def checked(*args, **kwargs):
            active_policy = policy if mode is not None else SQLInjectionPolicy(
                resolve_websocket_mode(None, profile, app=_flask_app()), max_bytes
            )
            if active_policy.mode != "off":
                finding = _event_finding(None, [*args, *kwargs.values()], active_policy)
                if finding is not None:
                    import flask
                    import flask_socketio

                    _report(active_policy, getattr(flask.request, "namespace", "/"), finding)
                    if active_policy.mode == "block":
                        flask_socketio.disconnect()
                        return None
            return handler(*args, **kwargs)

        return checked

    return decorate
