"""SQL injection checks and body buffering that preserves downstream reads.

The check runs in aiwaf-rust (``policy_sql_inspect``), which is a required dependency: it walks
the query and body, decodes values, parses nested JSON, applies the size limits and runs the SQL
tokenizer in one call per request.
"""
from collections import deque
from dataclasses import dataclass
import io
import json
import logging
import os
from . import rust_backend

LOGGER = logging.getLogger("aiwaf.payload")
_RUST_NEEDED = ("policy_sql_inspect", "policy_sql_inspect_headers", "policy_sql_inspect_path", "policy_sql_tokenizer", "policy_route_rule", "RouteRiskChecker")


def rust():
    """Return aiwaf-rust, which these checks require whatever AIWAF_USE_RUST says."""
    module = rust_backend.aiwaf_rust
    if module is None or not all(hasattr(module, name) for name in _RUST_NEEDED):
        raise RuntimeError("AIWAF's request checks need aiwaf-rust 0.2.8 or newer. Run: pip install -U 'aiwaf-rust>=0.2.8'")
    return module


def _as_bytes(value):
    """Turn a query or body into bytes. Parsed bodies are serialized as JSON first."""
    if value is None:
        return b""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, str):
        return value.encode("utf-8", "surrogatepass")
    return json.dumps(value).encode("utf-8")


@dataclass(frozen=True)
class Finding:
    rule: str
    status: int = 403


class SQLInjectionPolicy:
    def __init__(self, mode=None, max_bytes=None):
        self.mode = str(mode if mode is not None else os.getenv("AIWAF_SQL_INJECTION_MODE", "block")).lower()
        if self.mode not in ("block", "monitor", "off"):
            raise ValueError("Invalid AIWAF_SQL_INJECTION_MODE")
        value = max_bytes if max_bytes is not None else os.getenv("AIWAF_PAYLOAD_MAX_BYTES", "65536")
        if isinstance(value, bool) or str(value) != str(int(value)) or not 1 <= int(value) <= 1048576:
            raise ValueError("AIWAF_PAYLOAD_MAX_BYTES must be 1..1048576")
        self.max_bytes = int(value)
        self._inspect = rust().policy_sql_inspect

    def inspect(self, query=None, body=None):
        if self.mode == "off":
            return None
        try:
            query, body = _as_bytes(query), _as_bytes(body)
        except (ValueError, RecursionError):
            # A body that can't be serialized, such as one that contains itself.
            return Finding("payload_inspection_limit", 413)
        found = self._inspect(query, body, self.max_bytes)
        return Finding(*found) if found else None

    def inspect_headers(self, headers):
        """Check request headers. aiwaf-rust chooses which: cookies, the Referer and any other
        header except those holding credentials, framing or browser-set values."""
        if self.mode == "off":
            return None
        pairs = [(str(name), str(value)) for name, value in list(headers)[:256] if value]
        found = rust().policy_sql_inspect_headers(pairs, self.max_bytes) if pairs else None
        return Finding(*found) if found else None

    def inspect_path(self, path):
        """Check the URL path one segment at a time, as in /post/1 OR 1=1."""
        if self.mode == "off" or not path:
            return None
        if isinstance(path, (bytes, bytearray)):
            path = bytes(path).decode("utf-8", errors="replace")
        found = rust().policy_sql_inspect_path(str(path), self.max_bytes)
        return Finding(*found) if found else None

    def enforce(self, finding):
        if finding and self.mode == "monitor":
            LOGGER.warning("aiwaf.payload rule=%s mode=monitor", finding.rule)
            return None
        return finding


def inspectable_content_type(content_type):
    media = (content_type or "").split(";", 1)[0].strip().lower()
    return (media in ("application/json", "application/x-www-form-urlencoded", "application/xml", "text/xml")
            or media.endswith(("+json", "+xml")))


def _multipart(content_type):
    return (content_type or "").split(";", 1)[0].strip().lower() == "multipart/form-data"


def _read_body(content_type):
    """Bodies read here: JSON, forms, XML, and multipart forms by their first max_bytes."""
    return inspectable_content_type(content_type) or _multipart(content_type)


# aiwaf-rust reads gzip and deflate bodies inflated. Other encodings, as in br, can't be read.
_READABLE_ENCODINGS = ("", "identity", "gzip", "x-gzip", "deflate")


_SNIFFED_METHODS = ("POST", "PUT", "PATCH", "DELETE")


def _sniffed(content_type, encoding, method):
    """A body of another or missing type that is read anyway, as PHP's adapter reads it: many
    apps decode JSON whatever the header says (json.loads(request.body), get_json(force=True)),
    so a text/plain body would otherwise reach them unchecked. Only a body that fits the budget
    and starts with {, [ or < is checked (see _sniffed_body); binary uploads pass as before."""
    return (not _read_body(content_type) and str(method or "").upper() in _SNIFFED_METHODS
            and (encoding or "").strip().lower() in ("", "identity"))


def _sniffed_body(body, policy):
    if not body or len(body) > policy.max_bytes:
        return None
    start = body[:64].lstrip()[:1]
    return body if start in (b"{", b"[", b"<") else None


def _unreadable(content_type, encoding):
    return _read_body(content_type) and (encoding or "").strip().lower() not in _READABLE_ENCODINGS


def _checked_body(body, query, policy, content_type):
    """A multipart body is checked by its start, within the budget, so a large upload isn't
    refused: its text fields and file headers come first."""
    if body is None or not _multipart(content_type):
        return body
    used = len(query.encode() if isinstance(query, str) else (query or b""))
    return body[:max(0, policy.max_bytes - used)]


def _reviewed(observer, query, body, finding, policy):
    """The general check's finding, after the route's saved inputs review it, when there are any."""
    review = getattr(observer, "review", None)
    return review(query, body, finding, policy.max_bytes) if review is not None else finding


def _wsgi_headers(request, django):
    """Every request header. aiwaf-rust decides which ones to check."""
    if django:
        meta = getattr(request, "META", None) or {}
        return [(name[5:], value) for name, value in meta.items() if name.startswith("HTTP_") and isinstance(value, str)]
    headers = getattr(request, "headers", None)
    try:
        return list(headers.items()) if headers is not None else []
    except Exception:  # A header object that can't be listed, as in some test doubles.
        return []


def _check_headers_and_path(policy, headers, path, observer=None):
    # Pipelines that only buffer here run their own header and path checks.
    finding = policy.inspect_headers(headers) if hasattr(policy, "inspect_headers") else None
    if not finding and hasattr(policy, "inspect_path"):
        finding = policy.inspect_path(path)
        # A path's finding, reviewed against the route's parameters: see AIWAF_ROUTE_SCHEMA_MODE.
        review = getattr(observer, "review_path", None)
        if finding is not None and review is not None:
            finding = review(path, finding, policy.max_bytes)
    return finding


class _PrefixStream(io.RawIOBase):
    def __init__(self, prefix, stream):
        super().__init__()
        self.prefix, self.stream = io.BytesIO(prefix), stream

    def readable(self):
        return True

    def readinto(self, target):
        data = self.prefix.read(len(target))
        if not data:
            data = self.stream.read(len(target))
        target[:len(data)] = data
        return len(data)


def inspect_wsgi_request(request, policy, *, django=False, evaluator=None, observer=None):
    """Read at most budget+1 bytes and prepend them for the application's parser.

    The observer runs route-specific checks and may return its own blocking finding.
    """
    if policy.mode == "off":
        if observer is not None:
            finding = observer(request.META.get("QUERY_STRING", "") if django else request.query_string, None)
            if finding:
                return finding
        if evaluator is not None:
            query = request.META.get("QUERY_STRING", "") if django else request.query_string
            return evaluator(query, None)
        return None
    if django:
        query = request.META.get("QUERY_STRING", "")
        content_type = request.META.get("CONTENT_TYPE", "")
        encoding = request.META.get("HTTP_CONTENT_ENCODING", "")
        cached = getattr(request, "_body", None)
    else:
        query, content_type = request.query_string, request.content_type
        encoding = request.headers.get("Content-Encoding", "") if getattr(request, "headers", None) is not None else ""
        cached = getattr(request, "_cached_data", None)
    if _unreadable(content_type, encoding):
        return policy.enforce(Finding("payload_inspection_limit", 413))
    body = None
    method = request.META.get("REQUEST_METHOD", "") if django else getattr(request, "method", "")
    sniffed = _sniffed(content_type, encoding, method)
    if _read_body(content_type) or sniffed:
        if cached is not None:
            body = cached
        elif django:
            body = request.read(policy.max_bytes + 1)
            request._stream = io.BufferedReader(_PrefixStream(body, request._stream))
            request._read_started = False
        else:
            stream = request.stream
            body = stream.read(policy.max_bytes + 1)
            request.stream = io.BufferedReader(_PrefixStream(body, stream))
        if sniffed:
            body = _sniffed_body(body, policy)
    body = _checked_body(body, query, policy, content_type)
    if observer is not None:
        finding = observer(query, body)
        if finding:
            return finding
    finding = _reviewed(observer, query, body, (evaluator or policy.inspect)(query, body), policy)
    if not finding:
        path = (getattr(request, "path_info", None) or getattr(request, "path", "")) if django else getattr(request, "path", "")
        finding = _check_headers_and_path(policy, _wsgi_headers(request, django), path, observer)
    return policy.enforce(finding)


async def inspect_asgi_request(request, policy, *, evaluator=None, observer=None):
    """Replay exact ASGI messages, including an over-budget monitor-mode prefix."""
    if policy.mode == "off":
        if observer is not None:
            finding = observer(request.scope.get("query_string", b""), None)
            if finding:
                return finding
        if evaluator is not None:
            return evaluator(request.scope.get("query_string", b""), None)
        return None
    content_type = request.headers.get("content-type")
    if _unreadable(content_type, request.headers.get("content-encoding")):
        return policy.enforce(Finding("payload_inspection_limit", 413))
    body = None
    sniffed = _sniffed(content_type, request.headers.get("content-encoding"), request.scope.get("method"))
    exhausted = False
    if _read_body(content_type) or sniffed:
        if hasattr(request, "_body"):
            body = request._body
        else:
            original_receive, messages, chunks, size = request.receive, deque(), [], 0
            buffered, exhausted = 0, False
            while True:
                message = await original_receive()
                messages.append(message)
                if message["type"] != "http.request":
                    break
                chunk = message.get("body", b"")
                size += len(chunk)
                prefix = chunk[:max(0, policy.max_bytes + 1 - buffered)]
                chunks.append(prefix)
                buffered += len(prefix)
                if size > policy.max_bytes or not message.get("more_body", False):
                    break
                if len(messages) >= 4096:
                    exhausted = True
                    break

            async def replay():
                return messages.popleft() if messages else await original_receive()

            request._receive = replay
            body = b"".join(chunks)
            if exhausted and not _multipart(content_type) and not sniffed:
                return policy.enforce(Finding("payload_inspection_limit", 413))
        if sniffed:
            body = None if exhausted else _sniffed_body(body, policy)
    query = request.scope.get("query_string", b"")
    body = _checked_body(body, query, policy, content_type)
    if observer is not None:
        finding = observer(query, body)
        if finding:
            return finding
    finding = _reviewed(observer, query, body, (evaluator or policy.inspect)(query, body), policy)
    if not finding:
        finding = _check_headers_and_path(policy, list(request.headers.items()), request.scope.get("path", ""), observer)
    return policy.enforce(finding)
