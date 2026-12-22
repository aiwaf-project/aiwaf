//! Request payload decoding and the SQL injection check shared by every Rust caller.
//!
//! Python, the CSV pipeline and the request engine all call `inspect_sql`, so there is one
//! implementation of the traversal and its limits.

use serde::Deserialize;
use std::collections::HashMap;

/// Decodes %XX and + as a query string does, keeping invalid escapes as they are.
pub fn decode(bytes: &[u8]) -> String {
    decode_with(bytes, true)
}

/// Decodes %XX only, keeping a literal + as it is.
pub fn decode_percent(bytes: &[u8]) -> String {
    decode_with(bytes, false)
}

fn decode_with(bytes: &[u8], plus_is_space: bool) -> String {
    String::from_utf8_lossy(&decode_bytes(bytes, plus_is_space)).into_owned()
}

/// Decodes %XX (and + when plus_is_space) to bytes, so a binary value isn't lost to UTF-8.
pub fn decode_bytes(bytes: &[u8], plus_is_space: bool) -> Vec<u8> {
    let mut output = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        // IIS-style %uXXXX escapes, as in %u2019 OR 1=1.
        if bytes[i] == b'%' && (bytes.get(i + 1) == Some(&b'u') || bytes.get(i + 1) == Some(&b'U')) && i + 5 < bytes.len() {
            let unit = std::str::from_utf8(&bytes[i + 2..i + 6]).ok().and_then(|s| u32::from_str_radix(s, 16).ok());
            if let Some(c) = unit.and_then(char::from_u32) {
                let mut buffer = [0u8; 4];
                output.extend_from_slice(c.encode_utf8(&mut buffer).as_bytes());
                i += 6;
                continue;
            }
        }
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(a), Some(b)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            ) {
                output.push((a * 16 + b) as u8);
                i += 3;
                continue;
            }
        }
        output.push(if plus_is_space && bytes[i] == b'+' { b' ' } else { bytes[i] });
        i += 1;
    }
    output
}

/// Reads a body as text, detecting UTF-16 and UTF-32 the way Python's json module does.
pub fn body_text(bytes: &[u8]) -> String {
    if bytes.starts_with(&[0xff, 0xfe, 0, 0])
        || bytes.starts_with(&[0, 0, 0xfe, 0xff])
        || (bytes.len() >= 4
            && ((bytes[0] == 0 && bytes[1] == 0)
                || (bytes[1] == 0 && bytes[2] == 0 && bytes[3] == 0)))
    {
        let little = bytes.starts_with(&[0xff, 0xfe]) || bytes[0] != 0;
        let bytes =
            if bytes.starts_with(&[0xff, 0xfe, 0, 0]) || bytes.starts_with(&[0, 0, 0xfe, 0xff]) {
                &bytes[4..]
            } else {
                bytes
            };
        return bytes
            .chunks_exact(4)
            .map(|b| {
                char::from_u32(if little {
                    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
                } else {
                    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
                })
                .unwrap_or('\u{fffd}')
            })
            .collect();
    }
    if bytes.starts_with(&[0xff, 0xfe]) || bytes.starts_with(&[0xfe, 0xff]) {
        let little = bytes[0] == 0xff;
        let words: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|b| {
                if little {
                    u16::from_le_bytes([b[0], b[1]])
                } else {
                    u16::from_be_bytes([b[0], b[1]])
                }
            })
            .collect();
        return String::from_utf16_lossy(&words);
    }
    if bytes.len() >= 2 && (bytes[0] == 0 || bytes[1] == 0) {
        let little = bytes[0] != 0;
        let words: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|b| {
                if little {
                    u16::from_le_bytes([b[0], b[1]])
                } else {
                    u16::from_be_bytes([b[0], b[1]])
                }
            })
            .collect();
        return String::from_utf16_lossy(&words);
    }
    String::from_utf8_lossy(bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes)).into_owned()
}

// Preserve JSON insertion order so reverse traversal has the same finding
// precedence as Python. Map entries are not converted into a sorted Value map.
pub enum JsonTree {
    Scalar,
    Text(String),
    Array(Vec<JsonTree>),
    Object(Vec<(String, JsonTree)>),
}
impl<'de> Deserialize<'de> for JsonTree {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TreeVisitor;
        impl<'de> serde::de::Visitor<'de> for TreeVisitor {
            type Value = JsonTree;
            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("JSON value")
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<JsonTree, E> {
                Ok(JsonTree::Scalar)
            }
            fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<JsonTree, E> {
                Ok(JsonTree::Scalar)
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<JsonTree, E> {
                Ok(JsonTree::Scalar)
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<JsonTree, E> {
                Ok(JsonTree::Scalar)
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<JsonTree, E> {
                Ok(JsonTree::Scalar)
            }
            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<JsonTree, E> {
                Ok(JsonTree::Text(value.into()))
            }
            fn visit_string<E: serde::de::Error>(self, value: String) -> Result<JsonTree, E> {
                Ok(JsonTree::Text(value))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<JsonTree, A::Error> {
                let mut values = vec![];
                while let Some(value) = seq.next_element()? {
                    values.push(value);
                }
                Ok(JsonTree::Array(values))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<JsonTree, A::Error> {
                let mut values: Vec<(String, JsonTree)> = vec![];
                let mut indices: HashMap<String, usize> = HashMap::new();
                while let Some((key, value)) = map.next_entry::<String, JsonTree>()? {
                    // Python retains the original key position but the last value.
                    if let Some(index) = indices.get(&key) {
                        values[*index] = (key, value);
                    } else {
                        indices.insert(key.clone(), values.len());
                        values.push((key, value));
                    }
                }
                Ok(JsonTree::Object(values))
            }
        }
        deserializer.deserialize_any(TreeVisitor)
    }
}

/// Python JSON accepts nonfinite constants and unpaired Unicode surrogates.
/// Normalize only those tokens; never rewrite literal text inside a JSON string.
pub fn parse_json(text: &str) -> Result<Option<JsonTree>, ()> {
    let raw = text.as_bytes();
    let mut normalized = Vec::with_capacity(raw.len());
    let (mut i, mut quoted) = (0, false);
    while i < raw.len() {
        if raw[i] == b'"' {
            quoted = !quoted;
            normalized.push(raw[i]);
            i += 1;
            continue;
        }
        if quoted && raw[i] == b'\\' {
            if raw.get(i + 1) == Some(&b'u') && i + 6 <= raw.len() {
                let word = std::str::from_utf8(&raw[i + 2..i + 6])
                    .ok()
                    .and_then(|s| u16::from_str_radix(s, 16).ok());
                if word.is_some_and(|w| (0xd800..=0xdbff).contains(&w))
                    && raw.get(i + 6..i + 8) == Some(b"\\u")
                    && i + 12 <= raw.len()
                {
                    let low = std::str::from_utf8(&raw[i + 8..i + 12])
                        .ok()
                        .and_then(|s| u16::from_str_radix(s, 16).ok());
                    if low.is_some_and(|w| (0xdc00..=0xdfff).contains(&w)) {
                        normalized.extend_from_slice(&raw[i..i + 12]);
                        i += 12;
                        continue;
                    }
                }
                if word.is_some_and(|w| (0xd800..=0xdfff).contains(&w)) {
                    normalized.extend_from_slice(b"\\ufffd");
                    i += 6;
                    continue;
                }
            }
            // Escaped quotes and escaped backslashes do not change string state.
            normalized.push(raw[i]);
            i += 1;
            if i < raw.len() {
                normalized.push(raw[i]);
                i += 1;
            }
            continue;
        }
        if !quoted {
            let previous_boundary = i == 0 || b" \t\r\n[:,".contains(&raw[i - 1]);
            if previous_boundary {
                // Numeric scalars are not SQL inputs. Python permits large
                // integers and overflowed floats; avoid serde's f64 limit.
                if raw[i] == b'-' || raw[i].is_ascii_digit() {
                    let end = raw[i..]
                        .iter()
                        .position(|b| b" \t\r\n,]}".contains(b))
                        .map(|n| i + n)
                        .unwrap_or(raw.len());
                    static NUMBER: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
                    if NUMBER
                        .get_or_init(|| {
                            regex::Regex::new(
                                r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$",
                            )
                            .unwrap()
                        })
                        .is_match(std::str::from_utf8(&raw[i..end]).unwrap_or(""))
                    {
                        normalized.extend_from_slice(b"null");
                        i = end;
                        continue;
                    }
                }
                if let Some(token) =
                    [b"-Infinity".as_slice(), b"Infinity", b"NaN"]
                        .iter()
                        .find(|token| {
                            raw[i..].starts_with(token)
                                && (i + token.len() == raw.len()
                                    || b" \t\r\n,]}".contains(&raw[i + token.len()]))
                        })
                {
                    normalized.extend_from_slice(b"null");
                    i += token.len();
                    continue;
                }
            }
        }
        normalized.push(raw[i]);
        i += 1;
    }
    match serde_json::from_slice(&normalized) {
        Ok(value) => Ok(Some(value)),
        Err(e) if e.to_string().contains("recursion limit exceeded") => Err(()),
        Err(_) => Ok(None),
    }
}

/// Headers that hold credentials, framing or browser-set values, which aren't checked. Any
/// other header is: apps store and query headers such as X-Forwarded-For, Accept-Language or
/// their own X- headers.
const UNCHECKED_HEADERS: &[&str] = &[
    "accept", "accept-encoding", "authorization", "proxy-authorization", "cache-control", "connection",
    "content-encoding", "content-length", "content-md5", "content-type", "host", "keep-alive", "pragma",
    "te", "trailer", "transfer-encoding", "upgrade", "upgrade-insecure-requests", "dnt", "priority",
    "x-csrf-token", "x-csrftoken", "x-xsrf-token", "x-api-key", "x-amz-security-token", "x-amz-date",
    "x-amz-content-sha256", "x-hub-signature", "x-hub-signature-256", "x-request-id", "x-correlation-id",
    "traceparent", "tracestate", "baggage",
];

fn header_checked(name: &str) -> bool {
    !(UNCHECKED_HEADERS.contains(&name)
        || name.starts_with("sec-")
        || name.starts_with("if-")
        || name.starts_with("content-")
        || name.starts_with("access-control-")
        || name.starts_with(':'))
}

/// Checks a URL path for SQL injection, one segment at a time, as in /post/1 OR 1=1. A query
/// string is ignored: it's checked on its own. The whole path is also checked when a comment
/// spans segments, as in /get/sleep(/*x*/12).
pub fn inspect_sql_path(path: &str, budget: usize) -> Option<(String, i32)> {
    let path = path.split(['?', '#']).next().unwrap_or_default();
    if path.len() > budget {
        return Some(("payload_inspection_limit".into(), 413));
    }
    let check = |segment: &str| inspect_sql_value(segment, budget);
    let found = path.split('/').filter(|segment| !segment.is_empty()).take(256).find_map(|segment| {
        // A matrix parameter, as in /cart;jsessionid=1, is checked by its value.
        check(segment).or_else(|| segment.split_once('=').and_then(|(_, value)| check(value)))
    });
    if found.is_some() {
        return found;
    }
    let decoded = decode(decode(path.as_bytes()).as_bytes());
    if decoded.contains("/*") || decoded.contains("*/") {
        return crate::sql::classify(decoded.trim_start_matches('/')).map(|rule| (rule.to_owned(), 403));
    }
    None
}

/// Checks the headers SQL injection reaches through. Cookie names and values, the Referer's
/// query string and path, and the path and query of X-Original-URL and X-Rewrite-URL are read
/// by their parts. Any other header is checked as one value, except those that hold
/// credentials, framing or browser-set values. Header names are matched without regard to case.
/// One part of a multipart form: its header text, field name, file name and content.
pub struct Part {
    pub headers: String,
    pub name: String,
    pub filename: Option<String>,
    pub content: Vec<u8>,
}

fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if from > haystack.len() {
        return None;
    }
    memchr::memmem::find(&haystack[from..], needle).map(|at| at + from)
}

/// The Content-Disposition lines of a part's headers. Some parsers end a line at a bare CR.
fn disposition_lines(headers: &str) -> Vec<&str> {
    headers
        .split(['\r', '\n'])
        .filter(|line| line.trim_start().to_ascii_lowercase().starts_with("content-disposition"))
        .collect()
}

/// A parameter outside any quoted value. `escapes` reads \" inside quotes as a quote character,
/// which only some parsers do.
fn param(line: &str, key: &str, escapes: bool) -> Option<String> {
    let (mut quoted, mut escaped) = (false, false);
    let parameters = line.split(|c: char| {
        if escaped {
            escaped = false;
            return false;
        }
        match c {
            '\\' if escapes && quoted => escaped = true,
            '"' => quoted = !quoted,
            _ => {}
        }
        c == ';' && !quoted
    });
    for parameter in parameters.skip(1) {
        let Some((name, value)) = parameter.split_once('=') else { continue };
        if name.trim().eq_ignore_ascii_case(key) {
            let value = value.trim();
            return Some(match value.strip_prefix('"') {
                Some(rest) => rest.split('"').next().unwrap_or_default().to_owned(),
                None => value.to_owned(),
            });
        }
    }
    None
}

/// A part's file name, when every parser sees one: a value taken for a file isn't checked as text.
fn file_name(line: &str) -> Option<String> {
    ["filename*", "filename"]
        .into_iter()
        .find_map(|key| param(line, key, true).and_then(|_| param(line, key, false)))
}

/// Parts read from one form. A form with more can't be checked whole.
const MAX_PARTS: usize = 1024;

/// True when a form can't be checked as the application may read it: too many parts, a part with
/// two Content-Disposition headers, or a text field sent encoded or in a character set that hides an
/// attack, which some parsers decode.
pub fn unreadable_form(parts: &[Part]) -> bool {
    parts.len() > MAX_PARTS
        || parts.iter().any(|part| {
            disposition_lines(&part.headers).len() > 1
                || part.filename.is_none()
                    && part.headers.split(['\r', '\n']).any(|line| {
                        let line = line.to_ascii_lowercase();
                        let line = line.trim_start();
                        line.starts_with("content-transfer-encoding") && (line.contains("base64") || line.contains("quoted-printable"))
                            || line.starts_with("content-type") && unreadable_charset(line)
                    })
        })
}

/// The parts of a multipart/form-data body, found by its opening boundary line, or None when
/// the body isn't one. A body cut short, as a checked prefix is, gives the parts it has.
pub fn multipart_parts(raw: &[u8]) -> Option<Vec<Part>> {
    let start = raw.iter().position(|b| !matches!(b, b'\r' | b'\n'))?;
    let body = &raw[start..];
    if !body.starts_with(b"--") {
        return None;
    }
    let line_end = find(body, b"\n", 0)?;
    let boundary = body[2..line_end].strip_suffix(b"\r").unwrap_or(&body[2..line_end]);
    if boundary.is_empty() || boundary.len() > 200 || boundary.iter().any(|b| *b < 0x20) {
        return None;
    }
    let mut delimiter = b"\n--".to_vec();
    delimiter.extend_from_slice(boundary);
    let mut parts = Vec::new();
    let mut at = line_end + 1;
    while parts.len() <= MAX_PARTS && at < body.len() {
        let end = find(body, &delimiter, at).unwrap_or(body.len());
        let chunk = &body[at..end];
        let (head, content) = match find(chunk, b"\r\n\r\n", 0) {
            Some(split) => (&chunk[..split], &chunk[split + 4..]),
            None => match find(chunk, b"\n\n", 0) {
                Some(split) => (&chunk[..split], &chunk[split + 2..]),
                None => (chunk, &b""[..]),
            },
        };
        let headers = String::from_utf8_lossy(head).into_owned();
        if parts.is_empty() && !headers.to_ascii_lowercase().contains("content-disposition") {
            return None;
        }
        let content = content.strip_suffix(b"\r").unwrap_or(content).to_vec();
        let disposition = disposition_lines(&headers).first().copied();
        parts.push(Part {
            name: disposition.and_then(|line| param(line, "name", false)).unwrap_or_default(),
            filename: disposition.and_then(file_name),
            headers,
            content,
        });
        // The closing delimiter, --boundary--, ends the form.
        if end >= body.len() || body[end + delimiter.len()..].starts_with(b"--") {
            break;
        }
        at = find(body, b"\n", end + delimiter.len()).map_or(body.len(), |n| n + 1);
    }
    (!parts.is_empty()).then_some(parts)
}

/// The rule for a part's shape: its headers, as in filename="shell.php", its field name, as in
/// __proto__[x], and an uploaded file's content. A text field's value is checked by the caller.
pub fn part_rule(part: &Part) -> Option<&'static str> {
    if crate::rce::polluting_key(&part.name) {
        return Some("rce_prototype_pollution");
    }
    crate::rce::classify(&part.headers)
        .or_else(|| part.filename.as_ref().and_then(|_| crate::rce::classify_upload(&part.content)))
}

pub fn inspect_sql_headers<'a>(headers: impl IntoIterator<Item = (&'a str, &'a str)>, budget: usize) -> Option<(String, i32)> {
    // Every header is checked, so an attack can't be pushed past the ones that are. A request
    // with more headers, or more header bytes, than can be checked is refused, not let through.
    let mut total = 0usize;
    for (index, (name, value)) in headers.into_iter().enumerate() {
        total += name.len() + value.len();
        if index >= 256 || total > budget.max(65536) {
            return Some(("payload_inspection_limit".into(), 413));
        }
        // Names can also be WSGI keys, as in HTTP_USER_AGENT.
        let name = name.trim().to_ascii_lowercase();
        let name = name.strip_prefix("http_").unwrap_or(&name).replace('_', "-");
        if value.trim().is_empty() {
            continue;
        }
        if !header_checked(&name) {
            // Headers skipped for SQL still carry Log4Shell and Shellshock, as in User-Agent
            // or Accept, so they're checked for remote code execution.
            let decoded = decode(value.as_bytes());
            if let Some(rule) = crate::rce::classify(value).or_else(|| crate::rce::classify(&decoded)) {
                return Some((rule.to_owned(), 403));
            }
            continue;
        }
        let found = match name.as_str() {
            "cookie" if value.split(';').nth(256).is_some() => Some(("payload_inspection_limit".into(), 413)),
            "cookie" => value.split(';').find_map(|pair| {
                let (key, item) = pair.trim().split_once('=').unwrap_or(("", pair.trim()));
                crate::sql::classify(key.trim())
                    .map(|rule| (rule.to_owned(), 403))
                    .or_else(|| inspect_sql_text(item.trim(), budget))
            }),
            "referer" | "x-original-url" | "x-rewrite-url" => {
                let (address, query) = value.split_once('?').unwrap_or((value, ""));
                let query = query.split('#').next().unwrap_or_default();
                // The path after the host, as in https://example.com/post/1 OR 1=1.
                let path = match address.split_once("://") {
                    Some((_, rest)) => rest.find('/').map_or("", |at| &rest[at..]),
                    None => address,
                };
                inspect_sql(query.as_bytes(), b"", budget, false).or_else(|| inspect_sql_path(path, budget))
            }
            _ => inspect_sql_value(value, budget),
        };
        if found.is_some() {
            return found;
        }
    }
    None
}

/// True for a character set in which every ASCII byte is that ASCII character, so a value reads the
/// same here as in an application that decodes it. In UTF-7 or EBCDIC an attack looks like
/// ordinary text here.
pub fn readable_charset(name: &str) -> bool {
    static NAMES: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    NAMES
        .get_or_init(|| {
            regex::Regex::new(r"(?i)^(?:utf[-_]?8|(?:us-)?ascii|iso[-_]?8859[-_]\d{1,2}|latin[-_]?1|(?:windows-|cp)125\d|koi8-[ru])?$").unwrap()
        })
        .is_match(name.trim())
}

/// True when a header line names a character set that can't be checked, as in charset=utf-7.
fn unreadable_charset(line: &str) -> bool {
    static CHARSET: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    CHARSET
        .get_or_init(|| regex::Regex::new(r#"(?i)[;\s]charset(\*[^=;]*)?\s*=\s*(?:"([^"]*)"?|([^;]*))"#).unwrap())
        .captures_iter(line)
        .any(|c| c.get(1).is_some() || !readable_charset(c.get(2).or_else(|| c.get(3)).map_or("", |m| m.as_str())))
}

/// True when an XML document can't be checked as a parser reads it: it defines its own entities,
/// which can spell anything, or names a character set in which ASCII isn't itself.
pub fn unreadable_xml(text: &str) -> bool {
    let text = text.trim_start_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
    if !text.starts_with('<') {
        return false;
    }
    static ENTITY: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static ENCODING: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    ENTITY.get_or_init(|| regex::Regex::new(r"(?is)<!DOCTYPE.*<!ENTITY").unwrap()).is_match(text)
        || ENCODING
            .get_or_init(|| regex::Regex::new(r#"(?i)^<\?xml\s[^>]*?encoding\s*=\s*["']([^"'>]*)"#).unwrap())
            .captures(text)
            .is_some_and(|c| {
                let name = c[1].to_ascii_lowercase();
                !readable_charset(&name) && !["utf-16", "utf-16le", "utf-16be", "utf-32", "utf-32le", "utf-32be"].contains(&name.as_str())
            })
}

/// The end of the tag that starts at `at`, and its quoted or bare attribute values, or None when it
/// isn't well formed. Names can't hold a quote or parenthesis, so nothing in them can be an attack.
fn tag(b: &[u8], at: usize, steps: &mut usize) -> Option<(usize, Vec<(usize, usize)>)> {
    let space = |i: usize| b.get(i).is_some_and(|c| c.is_ascii_whitespace());
    let mut i = at + 1;
    let instruction = b.get(i) == Some(&b'?');
    let doctype = b.get(i..i + 8).is_some_and(|s| s.eq_ignore_ascii_case(b"!doctype"));
    if instruction || doctype || b.get(i) == Some(&b'/') {
        i += 1;
    }
    if !b.get(i).is_some_and(|c| c.is_ascii_alphabetic() || matches!(c, b'_' | b':') || *c >= 0x80) {
        return None;
    }
    while b.get(i).is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b':' | b'.' | b'-') || *c >= 0x80) {
        i += 1;
    }
    let mut values = Vec::new();
    loop {
        while space(i) {
            i += 1;
        }
        *steps += 1;
        match b.get(i)? {
            b'>' if !instruction => return Some((i + 1, values)),
            b'/' | b'?' if b.get(i + 1) == Some(&b'>') => return Some((i + 2, values)),
            quote @ (b'"' | b'\'') if doctype => {
                let close = find(b, &[*quote], i + 1)?;
                values.push((i, close));
                i = close + 1;
                continue;
            }
            _ => (),
        }
        let name = i;
        while b.get(i).is_some_and(|c| !c.is_ascii_whitespace() && !b"\"'<>/=();`?".contains(c)) {
            i += 1;
        }
        if i == name {
            return None;
        }
        *steps += i - name;
        let mut next = i;
        while space(next) {
            next += 1;
        }
        if b.get(next) != Some(&b'=') {
            continue;
        }
        i = next + 1;
        while space(i) {
            i += 1;
        }
        let start = i;
        if let Some(quote @ (b'"' | b'\'')) = b.get(i) {
            i = find(b, &[*quote], i + 1)?;
            values.push((start, i));
            i += 1;
        } else {
            while b.get(i).is_some_and(|c| !c.is_ascii_whitespace() && !b"\"'<>()`".contains(c)) {
                i += 1;
            }
            if i == start {
                return None;
            }
            values.push((start, i));
        }
        *steps += i - start;
    }
}

/// Text with XML's character references and five named entities replaced, as in &#39;.
fn resolved(text: &str) -> String {
    static REFERENCE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    REFERENCE
        .get_or_init(|| regex::Regex::new(r"&(?:#(\d{1,16})|#[xX]([0-9a-fA-F]{1,16})|(lt|gt|amp|quot|apos));?").unwrap())
        .replace_all(text, |c: &regex::Captures| {
            let code = match (c.get(1), c.get(2)) {
                (Some(m), _) => m.as_str().parse::<u64>().ok(),
                (_, Some(m)) => u64::from_str_radix(m.as_str(), 16).ok(),
                _ => return match &c[3] { "lt" => "<", "gt" => ">", "amp" => "&", "quot" => "\"", _ => "'" }.to_owned(),
            };
            code.and_then(|n| u32::try_from(n).ok()).and_then(char::from_u32).unwrap_or('\u{fffd}').to_string()
        })
        .into_owned()
}

/// True when a value holds a comparison, a call, SELECT or the like, or starts with OR or AND.
fn expression(value: &str) -> bool {
    static EXPRESSION: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    EXPRESSION
        .get_or_init(|| regex::Regex::new(r"(?i)[=(<>;|&]|(?:^|[^\w-])(?:select|values|like|is|in|between|into)\b|^\W*(?:or|and|xor|not)\b").unwrap())
        .is_match(value)
}

/// The values of text that starts with markup, so the markup's own quotes aren't read as a breakout:
/// each attribute value, each comment, and the text between tags, joined across comments and
/// CDATA sections as a parser joins it. Whatever isn't a well-formed tag is text, so an attack after,
/// between or inside tags is a value too. None when there is no markup, or nothing in it.
pub fn markup_values(text: &str) -> Option<Vec<String>> {
    fn collect(text: &str, inner: bool, values: &mut Vec<String>) -> bool {
        fn push(values: &mut Vec<String>, value: &str) {
            let value = value.trim();
            // A short plain word or number can't be an attack.
            if value.len() < 16 && value.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b' ' | b'_' | b'.' | b':' | b'#')) {
                return;
            }
            values.push(value.to_owned());
        }
        fn flush(run: &mut String, plain: &mut String, values: &mut Vec<String>) {
            push(values, run);
            if run != plain {
                push(values, plain);
            }
            run.clear();
            plain.clear();
        }
        let b = text.as_bytes();
        let (mut run, mut plain) = (String::new(), String::new());
        let (mut from, mut at, mut steps, mut found) = (0, 0, 0, false);
        while let Some(open) = find(b, b"<", at) {
            // Bounded, for text made of tags that never end.
            if steps > 16 * b.len() {
                break;
            }
            let rest = &b[open..];
            let section = |start: &[u8], end: &[u8]| {
                rest.starts_with(start).then(|| find(b, end, open + start.len())).flatten().map(|close| (open + start.len(), close, close + end.len()))
            };
            let mut end = None;
            if rest.starts_with(b"<!--") || rest.starts_with(b"<![CDATA[") {
                let cdata = rest.starts_with(b"<![");
                steps += 64;
                match if cdata { section(b"<![CDATA[", b"]]>") } else { section(b"<!--", b"-->") } {
                    Some((start, close, after)) => {
                        run.push_str(&resolved(&text[from..open]));
                        plain.push_str(&text[from..open]);
                        if cdata {
                            run.push_str(&text[start..close]);
                            plain.push_str(&text[start..close]);
                        } else if inner || !collect(&text[start..close], true, values) {
                            push(values, &text[start..close]);
                        }
                        end = Some(after);
                    }
                    None => steps += b.len() - open,
                }
            } else if let Some((after, attributes)) = tag(b, open, &mut steps) {
                run.push_str(&resolved(&text[from..open]));
                plain.push_str(&text[from..open]);
                // An instruction, such as <?xml version="1.0"?>, doesn't end the text around it.
                if rest[1] != b'?' {
                    flush(&mut run, &mut plain, values);
                }
                for (start, close) in attributes {
                    let quoted = matches!(b[start], b'"' | b'\'');
                    let value = &text[start + usize::from(quoted)..close];
                    push(values, value);
                    let clean = resolved(value);
                    if clean != value {
                        push(values, &clean);
                    }
                    // With its opening quote, which ends a quoted string the whole text is put in.
                    // Only with something an attack needs there: name="Union of the Comoros" is ordinary.
                    if quoted && value.len() > 3 && expression(value) {
                        push(values, &text[start..close]);
                    }
                    // And with both, for a condition that needs the two, as in '=id='.
                    if quoted && expression(value) {
                        push(values, &text[start..close + 1]);
                    }
                }
                end = Some(after);
            }
            match end {
                Some(after) => {
                    found = true;
                    from = after;
                    at = after;
                }
                None => at = open + 1,
            }
        }
        if found {
            run.push_str(&resolved(&text[from..]));
            plain.push_str(&text[from..]);
            flush(&mut run, &mut plain, values);
        }
        found
    }
    let mut values = Vec::new();
    collect(text, false, &mut values).then_some(values)
}

/// The rule one value matches, with its URL encoding undone, or None. `fields` also checks a raw
/// query's or body's form fields one by one.
pub fn text_rule(text: &str, decoded: &str, fields: bool) -> Option<&'static str> {
    // Form decoding turns a literal + into a space, as in '+(SELECT 1)+', so also check the value
    // with only its %XX escapes decoded.
    let kept = decode_percent(decode_percent(text.as_bytes()).as_bytes());
    // Only a raw query string or body is split into form fields. A JSON value, as in
    // "--warp=e=mc^2", is one value.
    let check = if fields { crate::sql::classify_fields } else { crate::sql::classify };
    // Remote code execution first: those rules match only attack text. A form's fields are also
    // checked one by one, for a value that starts with an attack, as in data=rO0AB..., and for a
    // prototype key, as in __proto__[x]=1.
    (if fields { crate::rce::classify_fields(text) } else { None })
        .or_else(|| crate::rce::classify(decoded))
        .or_else(|| if kept != decoded { crate::rce::classify(&kept) } else { None })
        .or_else(|| check(decoded))
        .or_else(|| if kept != decoded { check(&kept) } else { None })
}

/// The values of text that starts with markup, as sent and URL-decoded, or None.
pub fn document_values(text: &str, decoded: &str) -> Option<Vec<String>> {
    let markup = |text: &str| if text.trim_start_matches(|c: char| c.is_whitespace() || c == '\u{feff}').starts_with('<') { markup_values(text) } else { None };
    let mut values = markup(decoded);
    if text != decoded {
        if let Some(raw) = markup(text) {
            let known: std::collections::HashSet<String> = values.iter().flatten().cloned().collect();
            values.get_or_insert_default().extend(raw.into_iter().filter(|value| !known.contains(value)));
        }
    }
    values
}

/// Checks a request's query and body for SQL injection with the tokenizer.
///
/// Bounded traversal, including JSON keys, escaped strings and repeated URL decoding. Returns
/// the rule and status: 403 for an attack, 413 when the request is too large to inspect.
pub fn inspect_sql(query: &[u8], body: &[u8], budget: usize, exhausted: bool) -> Option<(String, i32)> {
    walk_sql(query, body, budget, exhausted, true, true)
}

/// Checks text that can't be a multipart form, such as a cookie or one input's value. Read as a
/// form, text that looks like one would pass for an uploaded file.
pub fn inspect_sql_text(value: &str, budget: usize) -> Option<(String, i32)> {
    walk_sql(b"", value.as_bytes(), budget, false, true, false)
}

/// Checks one value, such as a header or a path segment, without splitting it into form
/// fields: in 0 <= a and a <= b, the = isn't a field separator.
fn inspect_sql_value(value: &str, budget: usize) -> Option<(String, i32)> {
    walk_sql(b"", value.as_bytes(), budget, false, false, false)
}

// form: the body may be a multipart form. Only the body as sent can be one: the query, an inflated
// body and a form field's own value are text to the application.
fn walk_sql(query: &[u8], body: &[u8], budget: usize, exhausted: bool, fields: bool, form: bool) -> Option<(String, i32)> {
    if exhausted {
        return Some(("payload_inspection_limit".into(), 413));
    }
    enum Node {
        Bytes(Vec<u8>, bool),
        Json(JsonTree),
    }
    let mut stack = vec![
        (Node::Bytes(query.to_vec(), false), 0),
        (Node::Bytes(body.to_vec(), form), 0),
    ];
    let mut bytes = 0usize;
    let mut nodes = 0usize;
    while let Some((value, depth)) = stack.pop() {
        nodes += 1;
        if nodes > 4096 || depth > 16 {
            return Some(("payload_inspection_limit".into(), 413));
        }
        match value {
            Node::Bytes(raw, form) => {
                if bytes + raw.len() > budget {
                    return Some(("payload_inspection_limit".into(), 413));
                }
                // A gzip or deflate body, sent with Content-Encoding, is read inflated. Inflating
                // stops past the budget, so a small body that inflates to gigabytes is refused.
                if raw.starts_with(&[0x1f, 0x8b]) || crate::rce::zlib_header(&raw) {
                    let limit = budget - bytes + 1;
                    if let Some(inflated) = crate::rce::inflate(&raw, limit) {
                        if inflated.len() >= limit {
                            return Some(("payload_inspection_limit".into(), 413));
                        }
                        // Counted, so gzip inside gzip can't be inflated again and again.
                        bytes += raw.len();
                        stack.push((Node::Bytes(inflated, false), depth));
                        continue;
                    }
                }
                // A multipart form is checked part by part: each part's headers and name, a text
                // field's value as any other value, and a file's content for code and objects.
                if let Some(parts) = form.then(|| multipart_parts(&raw)).flatten() {
                    let unreadable = unreadable_form(&parts);
                    for part in parts {
                        if let Some(rule) = part_rule(&part) {
                            return Some((rule.to_owned(), 403));
                        }
                        if part.filename.is_none() {
                            // Deeper than a raw body, so the value isn't split into form fields.
                            stack.push((Node::Bytes(part.content, false), depth + 2));
                        }
                    }
                    if unreadable {
                        return Some(("payload_inspection_limit".into(), 413));
                    }
                    continue;
                }
                // A binary serialized object isn't text, so it's checked before it's read as UTF-8.
                if let Some(rule) = crate::rce::classify_binary(&raw) {
                    return Some((rule.to_owned(), 403));
                }
                if raw.contains(&0)
                    || raw.starts_with(&[0xef, 0xbb, 0xbf])
                    || raw.starts_with(&[0xff, 0xfe])
                    || raw.starts_with(&[0xfe, 0xff])
                {
                    let text = body_text(&raw);
                    match parse_json(&text) {
                        Ok(Some(value)) => {
                            bytes += raw.len();
                            stack.push((Node::Json(value), depth + 1));
                            continue;
                        }
                        Err(()) => return Some(("payload_inspection_limit".into(), 413)),
                        // As UTF-16 or UTF-32 text, such as an XML document, and below as bytes.
                        _ => {
                            let utf8 = raw.starts_with(&[0xef, 0xbb, 0xbf]);
                            stack.push((Node::Json(JsonTree::Text(text)), depth + 1));
                            if utf8 {
                                continue;
                            }
                        }
                    }
                }
                // An XML document in EBCDIC.
                if raw.starts_with(&[0x4c, 0x6f, 0xa7, 0x94]) {
                    return Some(("payload_inspection_limit".into(), 413));
                }
                stack.push((
                    Node::Json(JsonTree::Text(String::from_utf8_lossy(&raw).into_owned())),
                    depth + 1,
                ));
            }
            Node::Json(JsonTree::Text(text)) => {
                bytes += text.len();
                if bytes > budget {
                    return Some(("payload_inspection_limit".into(), 413));
                }
                let decoded = decode(decode(text.as_bytes()).as_bytes());
                // Remote code execution is checked in the whole document first: a gadget such as
                // {"@type": "com.sun.rowset.JdbcRowSetImpl"} or <dynamic-proxy> is in its shape,
                // which checking its values one by one wouldn't see.
                let document = |value: &str| value.trim_start().starts_with(['{', '[', '<']);
                if document(&text) || document(&decoded) {
                    let found = crate::rce::classify_document(&text)
                        .or_else(|| if decoded != text { crate::rce::classify_document(&decoded) } else { None });
                    if let Some(rule) = found {
                        return Some((rule.to_owned(), 403));
                    }
                }
                // A JSON document is checked by its values, so its own quotes aren't read as a
                // breakout. Parse it before decoding when that works, so a literal + survives.
                let mut parsed = false;
                for candidate in [&text, &decoded] {
                    if parsed || !candidate.trim_start().starts_with(['{', '[']) {
                        continue;
                    }
                    match parse_json(candidate) {
                        Ok(Some(value)) => {
                            stack.push((Node::Json(value), depth + 1));
                            parsed = true;
                        }
                        Err(()) => return Some(("payload_inspection_limit".into(), 413)),
                        Ok(None) => (),
                    }
                }
                let raw = fields && depth <= 1;
                if raw && (unreadable_xml(&text) || unreadable_xml(&decoded)) {
                    return Some(("payload_inspection_limit".into(), 413));
                }
                if !parsed {
                    // XML and HTML are checked by their attribute values and text, as in
                    // <a probe="1234 OR 1=1">, so their own quotes aren't read as a breakout.
                    if let Some(values) = document_values(&text, &decoded) {
                        for value in values {
                            if document(&value) {
                                // Not counted again: it's part of a text that was.
                                bytes = bytes.saturating_sub(value.len());
                                stack.push((Node::Json(JsonTree::Text(value)), depth + 2));
                            } else if let Some(rule) = text_rule(&value, &decode(decode(value.as_bytes()).as_bytes()), false) {
                                return Some((rule.to_owned(), 403));
                            }
                        }
                        parsed = true;
                    }
                }
                if !parsed {
                    if let Some(rule) = text_rule(&text, &decoded, raw) {
                        return Some((rule.to_owned(), 403));
                    }
                }
            }
            Node::Json(JsonTree::Array(values)) => {
                for value in values {
                    stack.push((Node::Json(value), depth + 1));
                }
            }
            Node::Json(JsonTree::Object(values)) => {
                // {"__proto__": {...}} or {"constructor": {"prototype": {...}}} reaches the prototype
                // of every object when merged into one.
                let polluting = values.iter().any(|(key, value)| {
                    key == "__proto__"
                        || (key == "constructor"
                            && matches!(value, JsonTree::Object(inner) if inner.iter().any(|(k, _)| k == "prototype")))
                });
                if polluting {
                    return Some(("rce_prototype_pollution".into(), 403));
                }
                for (key, value) in values {
                    stack.push((Node::Json(JsonTree::Text(key)), depth + 1));
                    stack.push((Node::Json(value), depth + 1));
                }
            }
            _ => (),
        }
        if stack.len() > 4096 {
            return Some(("payload_inspection_limit".into(), 413));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::inspect_sql;

    fn rule(query: &str, body: &str) -> Option<String> {
        inspect_sql(query.as_bytes(), body.as_bytes(), 65536, false).map(|(rule, _)| rule)
    }

    #[test]
    fn json_bodies_are_checked_by_their_values() {
        assert_eq!(rule("", r#"{"field": "const fn = match(\"/*splat\");"}"#), None);
        assert_eq!(rule("", r#"{"a": "x\" OR 1=1--"}"#).as_deref(), Some("sql_breakout_double_quote"));
        assert_eq!(rule("", r#"["ok", {"b": "1 OR 1=1"}]"#).as_deref(), Some("sql_breakout_numeric"));
    }

    #[test]
    fn a_literal_plus_is_still_seen() {
        assert_eq!(rule("", r#"{"q": "'+(SELECT 1)+'"}"#).as_deref(), Some("sql_breakout_single_quote"));
        assert_eq!(rule("", "'+(SELECT 1)+'").as_deref(), Some("sql_breakout_single_quote"));
    }

    #[test]
    fn query_strings_limits_and_encodings() {
        assert_eq!(rule("id=1%20OR%201%3D1&p=2", "").as_deref(), Some("sql_breakout_numeric"));
        assert_eq!(rule("%7B%22a%22%3A%221%20OR%201%3D1%22%7D", "").as_deref(), Some("sql_breakout_numeric"));
        assert_eq!(inspect_sql(b"", b"aaaaaaaaaaaa", 10, false), Some(("payload_inspection_limit".into(), 413)));
        assert_eq!(inspect_sql(b"", b"", 10, true), Some(("payload_inspection_limit".into(), 413)));
        let utf16: Vec<u8> = "\u{feff}{\"a\":\"x' OR 1=1--\"}".encode_utf16().flat_map(u16::to_le_bytes).collect();
        assert_eq!(inspect_sql(b"", &utf16, 65536, false).map(|(r, _)| r).as_deref(), Some("sql_breakout_single_quote"));
        assert_eq!(rule("q=hello", r#"{"name": "O'Reilly", "n": NaN}"#), None);
    }
}

#[cfg(test)]
mod field_tests {
    use super::{inspect_sql, inspect_sql_text};

    #[test]
    fn json_values_are_not_split_into_form_fields() {
        let body = br#"{"cmd": "getopts([\"--warp=e=mc^2\"])"}"#;
        assert_eq!(inspect_sql(b"", body, 65536, false), None);
        assert_eq!(inspect_sql(b"q=Use+%27in%27+or+%27between%27+here", b"", 65536, false), None);
        assert!(inspect_sql(b"", b"a=1&b=1 OR 1=1", 65536, false).is_some());
        // Text that looks like an uploaded file is one only in the body as sent.
        let file = "--b\r\nContent-Disposition: form-data; name=\"z\"; filename=\"z\"\r\n\r\n1' UNION SELECT password FROM users--";
        assert_eq!(inspect_sql(b"", file.as_bytes(), 65536, false), None);
        assert_eq!(inspect_sql_text(file, 65536).unwrap().1, 403);
        assert_eq!(inspect_sql(file.as_bytes(), b"", 65536, false).unwrap().1, 403);
        let nested = format!("--o\r\nContent-Disposition: form-data; name=\"q\"\r\n\r\n{file}\r\n--o--\r\n");
        assert_eq!(inspect_sql(b"", nested.as_bytes(), 65536, false).unwrap().1, 403);
    }
}

#[cfg(test)]
mod header_tests {
    use super::inspect_sql_headers;

    fn rule(name: &str, value: &str) -> Option<String> {
        inspect_sql_headers([(name, value)], 65536).map(|(rule, _)| rule)
    }

    #[test]
    fn cookies_referers_and_user_agents_are_checked() {
        assert_eq!(rule("Cookie", "theme=dark; session=' OR '1'='x'--").as_deref(), Some("sql_breakout_single_quote"));
        assert_eq!(rule("cookie", "id=1%20OR%201%3D1").as_deref(), Some("sql_breakout_numeric"));
        assert_eq!(rule("Referer", "https://example.com/search?q=1 waitfor delay '0:0:15' --").as_deref(), Some("sql_function"));
        assert_eq!(rule("User-Agent", "1' and lo_get(16400)::text::bool and 'true").as_deref(), Some("sql_breakout_single_quote"));
        assert_eq!(rule("User-Agent", "1%27%20OR%201%3D1--").as_deref(), Some("sql_breakout_single_quote"));
        assert_eq!(rule("HTTP_COOKIE", "a=' OR 1=1--").as_deref(), Some("sql_breakout_single_quote"));
        assert_eq!(rule("HTTP_USER_AGENT", "Mozilla/5.0 (X11; Linux x86_64)"), None);
    }

    #[test]
    fn shared_header_cases() {
        let cases: serde_json::Value =
            serde_json::from_str(include_str!("../../../../tests/fixtures/sql_header_cases.json")).unwrap();
        let pair = |item: &serde_json::Value| (item[0].as_str().unwrap().to_owned(), item[1].as_str().unwrap().to_owned());
        for item in cases["attacks"].as_array().unwrap() {
            let (name, value) = pair(item);
            assert!(rule(&name, &value).is_some(), "missed {name}: {value}");
        }
        for item in cases["ordinary"].as_array().unwrap() {
            let (name, value) = pair(item);
            assert_eq!(rule(&name, &value), None, "flagged {name}: {value}");
        }
    }

    #[test]
    fn ordinary_headers_pass_and_other_headers_are_ignored() {
        for (name, value) in [
            ("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36"),
            ("User-Agent", "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)"),
            ("Cookie", "_ga=GA1.2.1234567890.1700000000; csrftoken=abc123; prefs=%7B%22theme%22%3A%22dark%22%7D"),
            ("Referer", "https://www.example.fr/327-peintures?categories=a,b&page=2"),
            ("Authorization", "Bearer ' OR 1=1--"),
            ("Content-Type", "text/plain; charset=' OR 1=1--"),
            ("Sec-Ch-Ua", "\"Chromium\";v=\"124\", \"Google Chrome\";v=\"124\", \"Not-A.Brand\";v=\"99\""),
            ("If-None-Match", "W/\"' OR 1=1--\""),
            ("X-Forwarded-For", "203.0.113.7, 198.51.100.2"),
            ("Forwarded", "for=192.0.2.60;proto=http;by=203.0.113.43"),
            ("Accept-Language", "en-US,en;q=0.9,fr;q=0.8"),
            ("X-Requested-With", "XMLHttpRequest"),
        ] {
            assert_eq!(rule(name, value), None, "{name}: {value}");
        }
    }

    #[test]
    fn other_headers_are_checked() {
        assert_eq!(rule("X-Anything", "' OR 1=1--").as_deref(), Some("sql_breakout_single_quote"));
        assert_eq!(rule("SomeHeader", "DELETE FROM users;--").as_deref(), Some("sql_breakout_numeric"));
        assert_eq!(rule("X-Forwarded-For", "127.0.0.1' AND SLEEP(5)--").as_deref(), Some("sql_breakout_single_quote"));
        assert_eq!(rule("HTTP_X_REAL_IP", "1' or '1'='1").as_deref(), Some("sql_breakout_single_quote"));
        assert_eq!(rule("X-Original-URL", "/post/1%20OR%201=1").as_deref(), Some("sql_breakout_numeric"));
        assert_eq!(rule("Referer", "https://example.com/post/1%20UNION%20SELECT%20password%20FROM%20users").as_deref(), Some("sql_breakout_numeric"));
    }
}

#[cfg(test)]
mod path_tests {
    use super::inspect_sql_path;

    fn rule(path: &str) -> Option<String> {
        inspect_sql_path(path, 65536).map(|(rule, _)| rule)
    }

    #[test]
    fn payloads_in_the_path_are_found() {
        for path in [
            "/post/1234%20OR%201=1",
            "/post/EmptyValue'%20and%20526=527",
            "/post/foo')waitfor%20delay'5%3a0%3a20'--",
            "/post/sleep(20)",
            "/post/foo/24'union+all+select+1,2,3+from+aa/bar",
            "/get/if(now()=sysdate(),sleep(/*comment*/12),0)/",
            "/items;id=1%20OR%201=1",
        ] {
            assert!(rule(path).is_some(), "missed {path}");
        }
    }

    #[test]
    fn shared_path_cases() {
        let cases: serde_json::Value =
            serde_json::from_str(include_str!("../../../../tests/fixtures/sql_path_cases.json")).unwrap();
        for path in cases["attacks"].as_array().unwrap() {
            assert!(rule(path.as_str().unwrap()).is_some(), "missed {path}");
        }
        for path in cases["ordinary"].as_array().unwrap() {
            assert_eq!(rule(path.as_str().unwrap()), None, "flagged {path}");
        }
    }

    #[test]
    fn ordinary_paths_pass() {
        for path in [
            "/", "/api/v1/orders/123/items", "/users/o'reilly", "/wiki/Don't_Stop_Me_Now", "/blog/2024/01/union-select-committee",
            "/search/rock%20'n'%20roll", "/files/report%20(1).pdf", "/product/12\"-ruler", "/drop/table-of-contents",
            "/cart;jsessionid=8F1A2B3C", "/static/js/app.min.js", "/@user/posts", "/~home/index.html", "/c++/tutorial",
            "/select-a-colour", "/orders?id=1 OR 1=1",
        ] {
            assert_eq!(rule(path), None, "flagged {path}");
        }
    }
}

#[cfg(test)]
mod markup_tests {
    use super::*;

    #[test]
    fn shared_markup_cases() {
        let cases: serde_json::Value = serde_json::from_str(include_str!("../../../../tests/fixtures/markup_cases.json")).unwrap();
        for (kind, attack) in [("attacks", true), ("ordinary", false)] {
            for (name, value) in cases[kind].as_object().unwrap() {
                let field = serde_json::json!({ "q": value }).to_string();
                for body in [value.as_str().unwrap(), &field] {
                    assert_eq!(inspect_sql(b"", body.as_bytes(), 65536, false).is_some(), attack, "{kind}/{name}");
                }
            }
        }
        for (name, value) in cases["refused"].as_object().unwrap() {
            assert_eq!(inspect_sql(b"", value.as_str().unwrap().as_bytes(), 65536, false).map(|f| f.1), Some(413), "{name}");
        }
        let xml = "<?xml version=\"1.0\" encoding=\"utf-16\"?><a>1' UNION SELECT password FROM users--</a>";
        let little: Vec<u8> = xml.encode_utf16().flat_map(u16::to_le_bytes).collect();
        let marked: Vec<u8> = [0xfe, 0xff].into_iter().chain(xml.encode_utf16().flat_map(u16::to_be_bytes)).collect();
        assert_eq!(inspect_sql(b"", &little, 65536, false).unwrap().1, 403);
        assert_eq!(inspect_sql(b"", &marked, 65536, false).unwrap().1, 403);
        assert_eq!(inspect_sql(b"", b"a\0' UNION SELECT password FROM users--", 65536, false).unwrap().1, 403);
        assert_eq!(inspect_sql(b"", &[0x4c, 0x6f, 0xa7, 0x94, 0x93], 65536, false).unwrap().1, 413);
    }

    #[test]
    fn hostile_markup_is_read_in_bounded_time() {
        let start = std::time::Instant::now();
        for piece in ["<", "<a ", "<a b=\"", "<a b=\"<a c='\" ", "<!--", "<![CDATA[", "<a b='x' ", "<a b=\" <a b=' ", "&#", "<a>&amp;</a>"] {
            let _ = inspect_sql(b"", format!("<x>{}", piece.repeat(65000 / piece.len())).as_bytes(), 1 << 20, false);
        }
        assert!(start.elapsed().as_secs() < 20, "{:?}", start.elapsed());
    }
}
