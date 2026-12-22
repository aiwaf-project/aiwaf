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
import re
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


def _sniffed(content_type, encoding, method, declared=False):
    """A body of another or missing type that is read anyway, as PHP's adapter reads it: many
    apps decode JSON whatever the header says (json.loads(request.body), get_json(force=True)),
    so a text/plain body would otherwise reach them unchecked. Only a body that starts with {, [
    or < is checked, and refused past the budget (see _sniffed_body); binary uploads pass. Other
    methods, such as GET or OPTIONS, are read when they declare a body."""
    return (not _read_body(content_type) and (str(method or "").upper() in _SNIFFED_METHODS or declared)
            and (encoding or "").strip().lower() in ("", "identity"))


def _sniffed_body(body, policy):
    if not body:
        return None
    # Whitespace, a byte-order mark, and the NUL bytes of UTF-16 or UTF-32 come before the first
    # character, however many there are.
    start = body.lstrip(b" \t\n\r\x0b\x0c\x00\xef\xbb\xbf\xff\xfe")[:1]
    if not start and len(body) > policy.max_bytes and re.search(rb"[ \t\n\r]", body):
        return body  # Blank for the whole budget, so what follows can't be told: refused.
    return body if start in (b"{", b"[", b"<") else None


def _unreadable(content_type, encoding):
    return _read_body(content_type) and (encoding or "").strip().lower() not in _READABLE_ENCODINGS


_CHARSET = re.compile(r'[;\s]charset(\*[^=;]*)?\s*=\s*(?:"([^"]*)"?|([^;]*))', re.I)
_READABLE_CHARSET = re.compile(r"(?:utf[-_]?8|(?:us-)?ascii|iso[-_]?8859[-_]\d{1,2}|latin[-_]?1|(?:windows-|cp)125\d|koi8-[ru])?", re.I)


def _unreadable_charset(content_type):
    """True when a Content-Type names a character set in which ASCII isn't itself, as in UTF-7 or
    EBCDIC: Django and Starlette decode a form with it, and an attack looks like ordinary text
    here. aiwaf-rust reads UTF-16 and UTF-32 itself, but not inside a form."""
    media = (content_type or "").split(";", 1)[0].strip().lower()
    form = media in ("multipart/form-data", "application/x-www-form-urlencoded")
    for extended, quoted, plain in _CHARSET.findall(content_type or ""):
        name = (quoted or plain).strip()
        if extended or not (_READABLE_CHARSET.fullmatch(name) or not form and re.fullmatch(r"utf-(?:16|32)(?:le|be)?", name, re.I)):
            return True
    return False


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


_MAX_PART_HEADERS = 16384


def _boundary(content_type):
    """The form's boundary, or None when parsers could disagree on it: more than one, an extended
    one (boundary*=), or one with characters that need quoting but have none."""
    text = content_type or ""
    if len(re.findall(r"boundary[\s*\d]*=", text, re.I)) != 1:
        return None
    found = re.search(r""";\s*boundary=(?:"([!#-:<-\[\]-~]{1,200})"|([\w!#$%&'*+.^`|~-]{1,200}))\s*(?:;|$)""",
                      text, re.I | re.A)
    return (found[1] or found[2]).encode("ascii") if found else None


def _params(line, escapes):
    """The parameter names outside any quoted value. escapes reads \" in quotes as a quote
    character, which only some parsers do."""
    quoted = rb'"(?:\\.|[^"\\])*(?:"|$)' if escapes else rb'"[^"]*(?:"|$)'
    return {part.split(b"=", 1)[0].strip().lower()
            for part in re.sub(quoted, b"", line, flags=re.S).split(b";")[1:] if b"=" in part}


def _is_file(headers):
    """True when every parser takes the part for a file: one Content-Disposition, with a filename."""
    lines = [line for line in re.split(rb"[\r\n]", headers) if line.strip().lower().startswith(b"content-disposition")]
    return len(lines) == 1 and all({b"filename", b"filename*"} & _params(lines[0], escapes) for escapes in (False, True))


class MultipartFields:
    """A multipart form's parts as the body streams past: each part's headers, and a text part's
    value (a part without a filename), each checked as a form of its own. Only the start of the
    body fits the check's budget, and the client chooses the order of the parts, so a text field
    after a large file is checked here, as the application reads it. Nothing is kept but the
    part being read.

    Parsers disagree on a boundary outside its own CRLF-delimited line, on one after the closing
    boundary, and on bare CR or LF in headers. No ordinary client sends these, so limit() refuses
    them. limit() returns the finding, or None in monitor mode, which stops the watch. Without
    check, only this shape is checked."""

    def __init__(self, boundary, check, max_bytes, limit):
        self.mark, self.check, self.max_bytes, self.limit = b"--" + boundary, check, max_bytes, limit
        self.buffer, self.state, self.closed = b"\r\n", "body", False
        self.headers, self.value, self.text, self.finding = None, bytearray(), False, None

    def feed(self, data):
        if self.finding is not None or self.state == "off" or not data:
            return self.finding
        self.buffer += bytes(data)
        while self.finding is None and self.state != "off":
            if self.state == "body":
                at = self.buffer.find(self.mark)
                if at < 0:
                    keep = len(self.mark) + 1
                    if len(self.buffer) > keep:
                        self._take(self.buffer[:-keep])
                        self.buffer = self.buffer[-keep:]
                    break
                if self.closed or self.buffer[max(0, at - 2):at] != b"\r\n":
                    self._refuse()
                    break
                self._take(self.buffer[:at - 2])
                self._end_part()
                self.buffer, self.state = self.buffer[at + len(self.mark):], "delimiter"
            elif self.state == "delimiter":
                if len(self.buffer) < 2:
                    break
                if self.buffer.startswith(b"--"):
                    self.buffer, self.state, self.closed = self.buffer[2:], "body", True
                    continue
                if not self.buffer.startswith(b"\r\n"):
                    self._refuse()
                    break
                self.buffer, self.state = self.buffer[2:], "headers"
            else:
                if self.buffer.startswith(b"\r\n"):
                    end, skip = 0, 2
                else:
                    end, skip = self.buffer.find(b"\r\n\r\n"), 4
                if end < 0 and len(self.buffer) <= _MAX_PART_HEADERS:
                    break
                self.headers, self.buffer = self.buffer[:max(end, 0)], self.buffer[end + skip:]
                if end < 0 or re.search(rb"\r(?!\n)|(?<!\r)\n", self.headers):
                    self._refuse()
                    break
                self.text, self.value, self.state = not _is_file(self.headers), bytearray(), "body"
        return self.finding

    def finish(self):
        """At the end of the body: checks a part whose closing boundary never came, since Django
        gives such a field to the application."""
        if self.finding is None and self.state == "body" and self.headers is not None:
            self._take(self.buffer)
            self._end_part()
        self.buffer, self.state = b"", "off"
        return self.finding

    def _refuse(self):
        self.finding = self.limit()
        self.buffer, self.headers, self.value, self.state = b"", None, bytearray(), "off"

    def _take(self, data):
        if self.headers is None or not self.text or self.check is None:
            return
        self.value += data
        if len(self.value) + len(self.headers) > self.max_bytes:
            self.finding = self.limit()
            self.headers, self.value = None, bytearray()

    def _end_part(self):
        if self.headers is None or self.finding is not None or self.check is None:
            self.headers = None
            return
        body = self.mark + b"\r\n" + self.headers + b"\r\n\r\n" + (bytes(self.value) if self.text else b"") \
            + b"\r\n" + self.mark + b"--\r\n"
        self.headers, self.value = None, bytearray()
        self.finding = self.check(body)


def _form(content_type, body, read, whole, policy, observer):
    """For a multipart body: a finding about its shape, its checked start from the first boundary
    on, and a reader of the parts past that start, or None when it was all checked. The engine
    takes the boundary from the body's first line, so that line must be the header's boundary."""
    if not _multipart(content_type) or not read:
        return None, body, None

    def limit():
        finding = Finding("payload_inspection_limit", 413)
        if getattr(policy, "mode", "block") == "monitor":
            LOGGER.warning("aiwaf.payload rule=%s mode=monitor", finding.rule)
            return None
        return finding

    boundary = _boundary(content_type)
    if boundary is None:
        return limit(), body, None

    inspect = getattr(policy, "inspect", None)
    if inspect is None:
        # Native mode's buffer policy: aiwaf-rust's own check, in the engine's mode.
        def inspect(query, body):
            found = rust().policy_sql_inspect(query, body, policy.max_bytes)
            return Finding(*found) if found else None

    def check(body):
        finding = _reviewed(observer, b"", body, inspect(b"", body), policy)
        if finding and getattr(policy, "mode", "block") == "monitor":
            LOGGER.warning("aiwaf.payload rule=%s mode=monitor", finding.rule)
            return None
        return policy.enforce(finding)

    checked = whole and len(read) <= len(body or b"")
    fields = MultipartFields(boundary, None if checked else check, policy.max_bytes, limit)
    start = (body or b"").find(b"--" + boundary)
    body = body[start:] if start > 0 else body
    if whole:
        return fields.feed(read) or fields.finish(), body, None
    return None, body, fields


def as_text(body):
    """A body or message that isn't a multipart form, so aiwaf-rust doesn't read it as one. It tells
    a form by its first line, and checks a file's content only for code and objects, so text made
    to look like a file would otherwise hide an attack."""
    return b"&" + body if body and body.lstrip(b"\r\n").startswith(b"--") else body


def _refuse(finding, kind):
    """Refuses a request mid-read, while the application parses its form, as its framework does."""
    if kind == "django":
        from django.core.exceptions import PermissionDenied
        raise PermissionDenied(finding.rule)
    if kind == "asgi":
        try:
            # FastAPI turns any other error while it parses a form into a 400.
            from fastapi.exceptions import HTTPException
        except ImportError:
            from starlette.exceptions import HTTPException
        raise HTTPException(finding.status, finding.rule)
    from werkzeug.exceptions import Forbidden, RequestEntityTooLarge
    from werkzeug.wrappers import Response
    response = Response(json.dumps({"error": finding.rule}), finding.status, mimetype="application/json")
    raise (RequestEntityTooLarge if finding.status == 413 else Forbidden)(response=response)


class _PrefixStream(io.RawIOBase):
    def __init__(self, prefix, stream, fields=None, kind="wsgi"):
        super().__init__()
        self.prefix, self.stream, self.fields, self.kind = io.BytesIO(prefix), stream, fields, kind

    def readable(self):
        return True

    def readinto(self, target):
        data = self.prefix.read(len(target))
        if not data:
            data = self.stream.read(len(target))
        if self.fields is not None:
            finding = self.fields.feed(data) if data or not len(target) else self.fields.finish()
            if finding:
                _refuse(finding, self.kind)
        target[:len(data)] = data
        return len(data)


def _read_start(stream, size):
    """Up to size bytes. One read may return less than the server still has, so it reads until the end."""
    chunks = []
    while size > 0:
        chunk = stream.read(size)
        if not chunk:
            break
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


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
    meta = request.META if django else (getattr(request, "environ", None) or {})
    declared = str(meta.get("CONTENT_LENGTH") or "0").strip() not in ("", "0") or bool(meta.get("HTTP_TRANSFER_ENCODING"))
    sniffed = _sniffed(content_type, encoding, method, declared)
    read = None
    if _read_body(content_type) or sniffed:
        if cached is not None:
            body = read = cached
        elif django:
            body = read = _read_start(request, policy.max_bytes + 1)
        else:
            body = read = _read_start(request.stream, policy.max_bytes + 1)
        if sniffed:
            body = _sniffed_body(body, policy)
    body = _checked_body(body, query, policy, content_type)
    finding, body, fields = _form(content_type, body, read, cached is not None or len(read or b"") <= policy.max_bytes,
                                  policy, observer)
    if read is not None and cached is None:
        kind = "django" if django else "wsgi"
        if django:
            request._stream = io.BufferedReader(_PrefixStream(read, request._stream, fields, kind))
            request._read_started = False
        else:
            request.stream = io.BufferedReader(_PrefixStream(read, request.stream, fields, kind))
    # Some clients name a character set on every request, so only one with a body is refused.
    if read and _unreadable_charset(content_type):
        return policy.enforce(Finding("payload_inspection_limit", 413))
    if finding:
        return finding
    if not _multipart(content_type):
        body = as_text(body)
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
    declared = (request.headers.get("content-length") or "0").strip() not in ("", "0") or bool(request.headers.get("transfer-encoding"))
    sniffed = _sniffed(content_type, request.headers.get("content-encoding"), request.scope.get("method"), declared)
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

            late = []

            async def replay():
                message = messages.popleft() if messages else await original_receive()
                if late and message.get("type") == "http.request":
                    finding = late[0].feed(message.get("body", b""))
                    if not finding and not message.get("more_body", False):
                        finding = late[0].finish()
                    if finding:
                        if "aiwaf.late_finding" not in request.scope:
                            _refuse(finding, "asgi")
                        # A middleware that answers once the app returns: the body ends here,
                        # so the field never reaches the app, and the middleware sends the finding.
                        request.scope["aiwaf.late_finding"] = finding
                        late.clear()
                        return {"type": "http.request", "body": b"", "more_body": False}
                elif request.scope.get("aiwaf.late_finding"):
                    return {"type": "http.request", "body": b"", "more_body": False}
                return message

            request._receive = replay
            body = b"".join(chunks)
        # As for WSGI, only a request with a body is refused for its character set.
        if (body or exhausted) and _unreadable_charset(content_type) or exhausted and not _multipart(content_type) and not sniffed:
            return policy.enforce(Finding("payload_inspection_limit", 413))
        if sniffed:
            body = _sniffed_body(body, policy)
            if exhausted and body:
                return policy.enforce(Finding("payload_inspection_limit", 413))
    query = request.scope.get("query_string", b"")
    read = body
    body = _checked_body(body, query, policy, content_type)
    whole = hasattr(request, "_body") or not exhausted and len(read or b"") <= policy.max_bytes
    finding, body, fields = _form(content_type, body, read, whole, policy, observer)
    if finding:
        return finding
    if fields is not None:
        late.append(fields)
    if not _multipart(content_type):
        body = as_text(body)
    if observer is not None:
        finding = observer(query, body)
        if finding:
            return finding
    finding = _reviewed(observer, query, body, (evaluator or policy.inspect)(query, body), policy)
    if not finding:
        finding = _check_headers_and_path(policy, list(request.headers.items()), request.scope.get("path", ""), observer)
    return policy.enforce(finding)
