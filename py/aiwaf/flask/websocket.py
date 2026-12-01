"""Flask-SocketIO events, checked like request bodies.

Flask isn't ASGI, so ``aiwaf.core.websocket.WebSocketGuard`` can't see Socket.IO events. Here,
each event a client sends is checked with the payload check: its name, and each argument as
text, bytes or JSON. A finding disconnects the client and the handler doesn't run.

- ``guard_socketio(socketio)`` checks every event of a ``SocketIO`` instance.
- ``@aiwaf_message()`` checks one handler's events, under ``@socketio.on(...)``.

``guard_socketio`` also checks each connection as it's made, before the app's connect handler:
its Origin, ``authorize(request)`` and connections per client address (see ``guard_socketio``).
``max_messages`` events per connection in any ``message_window`` seconds limits event rate
(see ``aiwaf.core.websocket.MessageRate``); ``max_bytes`` caps per-event inspection size. When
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
from aiwaf.core.websocket import HandshakeGate, MessageRate, inspect_message, report_refusal, resolve_websocket_mode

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


def _client_ip(environ) -> str:
    from aiwaf.core.utils import resolve_client_ip

    return resolve_client_ip(environ.get("REMOTE_ADDR"), environ.get("HTTP_X_FORWARDED_FOR"), environ.get("HTTP_X_REAL_IP"))


def guard_socketio(socketio, mode: Optional[str] = None, max_bytes: Optional[int] = None,
                   *, profile: Optional[str] = None, allowed_origins: Any = None,
                   max_connections_per_ip: Any = None, authorize=None,
                   max_messages: Any = None, message_window: Any = None):
    """Checks every event a Flask-SocketIO ``SocketIO`` instance receives. Returns it.

    allowed_origins, max_connections_per_ip and authorize(request) (true to let the client in)
    check each connection as it's made, refusing it before your connect handler runs: see
    aiwaf.core.websocket.HandshakeGate. The first two default to AIWAF_WEBSOCKET_ALLOWED_ORIGINS
    and AIWAF_WEBSOCKET_MAX_CONNECTIONS_PER_IP. max_messages events in message_window seconds
    limits each connection's event rate, disconnecting a client past it (see MessageRate)."""
    policy = SQLInjectionPolicy(resolve_websocket_mode(mode, profile, app=_flask_app(socketio)), max_bytes)
    gate = HandshakeGate(allowed_origins, max_connections_per_ip, authorize)
    rate = MessageRate(max_messages, message_window)
    if mode is not None and policy.mode == "off" and not gate.active and not rate.active:
        return socketio
    dispatch = getattr(socketio, "_handle_event", None)
    if dispatch is None:
        raise RuntimeError("This Flask-SocketIO version can't be guarded as a whole; "
                           "decorate handlers with @aiwaf_message() instead")

    # The address each connection was counted under, by session.
    counted = {}
    # Each connection's event count, by session.
    counters = {}

    def checked(handler, message, namespace, sid, *args):
        active_policy = policy if mode is not None else SQLInjectionPolicy(
            resolve_websocket_mode(None, profile, app=_flask_app(socketio)), max_bytes
        )
        if gate.active and message == "connect":
            import flask

            # The handshake's own request: this runs before Flask-SocketIO's request context.
            environ = socketio.server.get_environ(sid, namespace=namespace) or {}
            ip = _client_ip(environ)
            rule = gate.refusal_sync(environ.get("HTTP_ORIGIN"), flask.Request(environ))
            if rule is None and gate.acquire(ip):
                counted[(sid, namespace)] = ip
            elif rule is None:
                rule = "websocket_connection_limit"
            if rule is not None:
                report_refusal(active_policy.mode, str(namespace), rule)
                if active_policy.mode != "monitor":
                    return False  # Flask-SocketIO refuses the connection.
        if message == "disconnect":
            counters.pop((sid, namespace), None)
            if (sid, namespace) in counted:
                gate.release(counted.pop((sid, namespace)))
        if rate.active and message not in _LIFECYCLE:
            allow = counters.setdefault((sid, namespace), rate.counter())
            if not allow():
                report_refusal(active_policy.mode, str(namespace), "websocket_message_rate")
                if active_policy.mode != "monitor":
                    socketio.server.disconnect(sid, namespace=namespace)
                    return None
        if active_policy.mode != "off" and message not in _LIFECYCLE:
            finding = _event_finding(message, args, active_policy)
            if finding is not None:
                _report(active_policy, namespace, finding)
                if active_policy.mode == "block":
                    socketio.server.disconnect(sid, namespace=namespace)
                    return None
        return dispatch(handler, message, namespace, sid, *args)

    socketio._handle_event = checked
    if gate.active or rate.active:
        # Flask-SocketIO only routes a connection through its handler when the app has one for
        # that namespace, so namespaces without one get one that lets clients in, once checked.
        server = getattr(socketio, "server", None)
        known = dict(getattr(server, "handlers", None) or {})
        # Likewise disconnect, so a connection's count is released when it ends.
        for namespace in set(known) | {"/"}:
            if gate.active and "connect" not in known.get(namespace, {}):
                socketio.on_event("connect", _allow_connect, namespace=namespace)
            if "disconnect" not in known.get(namespace, {}):
                socketio.on_event("disconnect", _on_disconnect, namespace=namespace)
    return socketio


def _allow_connect(*_args):
    return True


def _on_disconnect(*_args):
    return None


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
