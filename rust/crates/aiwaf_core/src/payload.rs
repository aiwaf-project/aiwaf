//! Request payload decoding and the SQL injection check shared by every Rust caller.
//!
//! Python, the CSV pipeline and the request engine all call `inspect_sql`, so there is one
//! implementation of the traversal and its limits.

use serde::Deserialize;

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
                // A repeated name is kept each time: some applications take the first value and
                // others the last.
                let mut values: Vec<(String, JsonTree)> = vec![];
                while let Some(pair) = map.next_entry::<String, JsonTree>()? {
                    values.push(pair);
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
                    // Only the number's own characters are read, so text without the characters
                    // that end a value isn't read to its end again at every digit.
                    let end = raw[i..]
                        .iter()
                        .position(|b| !b"+-.eE0123456789".contains(b))
                        .map(|n| i + n)
                        .unwrap_or(raw.len());
                    let ends = raw.get(end).map_or(true, |b| b" \t\r\n,]}".contains(b));
                    static NUMBER: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
                    if ends && NUMBER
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
    let found = path.split('/').filter(|segment| !segment.is_empty()).find_map(|segment| {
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
    /// Whether every parser takes it for a file. Any other part's content is checked as text too.
    pub file: bool,
    pub content: Vec<u8>,
}

pub(crate) fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if from > haystack.len() {
        return None;
    }
    memchr::memmem::find(&haystack[from..], needle).map(|at| at + from)
}

/// The Content-Disposition lines of a part's headers. Some parsers end a line at a bare CR.
pub(crate) fn disposition_lines(headers: &str) -> Vec<&str> {
    headers
        .split(['\r', '\n'])
        .filter(|line| line.trim_start().to_ascii_lowercase().starts_with("content-disposition"))
        .collect()
}

/// A parameter outside any quoted value. `escapes` reads \" inside quotes as a quote character,
/// which only some parsers do.
fn param(line: &str, key: &str, escapes: bool) -> Option<String> {
    params(line, escapes).into_iter().find(|(name, _)| name.trim().eq_ignore_ascii_case(key)).map(|(_, value)| value)
}

/// Every parameter outside any quoted value, with its name as sent.
fn params(line: &str, escapes: bool) -> Vec<(&str, String)> {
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
    parameters
        .skip(1)
        .filter_map(|parameter| parameter.split_once('='))
        .map(|(name, value)| {
            let value = value.trim();
            (name, match value.strip_prefix('"') {
                Some(rest) => rest.split('"').next().unwrap_or_default().to_owned(),
                None => value.to_owned(),
            })
        })
        .collect()
}

/// True when every parser takes a part for a file. Some give the application a text field when the
/// file name is empty, has a space before its =, needs quotes it doesn't have, or is only there in the
/// extended form, filename*=. They also differ on \\" in quotes, and on a quote that isn't closed.
pub(crate) fn is_file(line: &str) -> bool {
    static PATTERNS: std::sync::OnceLock<[regex::Regex; 4]> = std::sync::OnceLock::new();
    let [plain, escaped, token, extended] = PATTERNS.get_or_init(|| {
        [r#""([^"]*)(?:"|$)"#, r#"(?s)"((?:\\.|[^"\\])*)(?:"|$)"#, r"^[A-Za-z0-9_!#$%&'*+.^`|~-]+$", r#"(?i)^(?:utf-8|iso-8859-1)'[^'"]*'[^'"\s]+$"#]
            .map(|pattern| regex::Regex::new(pattern).unwrap())
    });
    if line.contains(r#"\\""#) || line.replace(r#"\""#, "").matches('"').count() % 2 == 1 {
        return false;
    }
    [plain, escaped].into_iter().all(|quoted| {
        // A quoted value is left as one quote, or as nothing when it's blank.
        let line = quoted.replace_all(line, |found: &regex::Captures| if found[1].trim().is_empty() { "" } else { "\"" });
        let mut named = false;
        line.split(';').skip(1).filter_map(|parameter| parameter.split_once('=')).all(|(name, value)| {
            let (known, value) = (name.trim().to_ascii_lowercase(), value.trim());
            if known == "filename" {
                named = true;
                return !name.ends_with(char::is_whitespace) && (value.starts_with('"') || token.is_match(value));
            }
            !known.starts_with("filename") || known == "filename*" && extended.is_match(value)
        }) && named
    })
}

/// A part's file name, when every parser sees one.
fn file_name(line: &str) -> Option<String> {
    ["filename*", "filename"]
        .into_iter()
        .find_map(|key| param(line, key, true).and_then(|_| param(line, key, false)))
}

/// Every file name a parser can give a part, with quotes and the extended form, filename*=, undone. None
/// when one can't be read: split into filename*0= and so on, or in an unusual character set. Also when
/// there are more than 16, or one is over 4096 bytes, which would take long to check.
fn file_names(line: &str) -> Option<Vec<String>> {
    static PATTERNS: std::sync::OnceLock<[regex::Regex; 3]> = std::sync::OnceLock::new();
    let patterns = PATTERNS.get_or_init(|| {
        [r#"(?is)[^\w]filename([\s\p{C}\p{Z}*\d]*)=\s*(?:"([^"]*)|([^;]*))"#, r#"(?is)[^\w]filename([\s\p{C}\p{Z}*\d]*)=\s*(?:"((?:\\.|[^"\\])*)|([^;]*))"#,
            // formidable reads on to a quote with a semicolon and a space, or nothing, after it.
            r#"(?i)[^\w]filename()="(.*?)"(?:$|;\s)"#]
            .map(|pattern| regex::Regex::new(pattern).unwrap())
    });
    let mut names = Vec::new();
    for (n, found) in patterns.iter().enumerate().flat_map(|(n, pattern)| pattern.captures_iter(line).map(move |found| (n, found))) {
        let value = found.get(2).or_else(|| found.get(3)).map_or("", |value| value.as_str());
        if n == 2 && !value.contains('"') {
            continue; // Read already.
        }
        if names.len() >= 32 || value.len() > 4096 {
            return None; // Each is read twice, once by each of the first two patterns.
        }
        let form: String = found[1].chars().filter(|c| *c == '*' || c.is_ascii_digit()).collect();
        if form.is_empty() {
            names.push(value.replace(r#"\""#, "\"").replace(r"\\", r"\"));
        } else if form == "*" {
            let pieces: Vec<&str> = value.splitn(3, '\'').collect();
            let [charset, _, encoded] = pieces[..] else {
                names.push(decode_percent(value.as_bytes()));
                continue;
            };
            let bytes = decode_bytes(encoded.trim().as_bytes(), false);
            names.push(match charset.trim().to_ascii_lowercase().as_str() {
                "iso-8859-1" => bytes.iter().map(|byte| char::from(*byte)).collect(),
                "" | "utf-8" | "utf8" | "us-ascii" => String::from_utf8_lossy(&bytes).into_owned(),
                _ => return None,
            });
        } else {
            return None;
        }
    }
    Some(names)
}

/// True when a quote doesn't open a parameter's value, or the one that closes it has more after it than
/// a semicolon, as in filename="a"b.php". Some parsers read on to a later quote.
fn stray_quote(line: &str) -> bool {
    let mut at = 0;
    while let Some(open) = line[at..].find('"').map(|found| found + at) {
        if !line[at..open].trim_end().ends_with('=') {
            return true;
        }
        let mut escaped = false;
        let Some(close) = line[open + 1..].find(|c| {
            let ends = c == '"' && !escaped;
            escaped = c == '\\' && !escaped;
            ends
        }) else {
            return false; // The body may be cut off here.
        };
        at = open + close + 2;
        let rest = line[at..].trim_start();
        if !rest.is_empty() && !rest.starts_with(';') {
            return true;
        }
    }
    false
}

/// True when parsers can read different field names: from \" inside quotes, from the extended form,
/// name*=, which only some know, from a second name, which most take, or, as formidable does, from the first name= anywhere, also inside
/// another parameter's value.
fn unclear_name(line: &str) -> bool {
    static NAME: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let pattern = NAME.get_or_init(|| regex::Regex::new(r#"(?i)(?-u:\b)name=(?:"[^"]*"|[^()<>@,;:\\"/\[\]?={}\s])"#).unwrap());
    let several = |escapes| {
        let mut names = 0;
        params(line, escapes).iter().any(|(name, value)| match name.trim().to_ascii_lowercase().strip_prefix("name") {
            // A stray quote, as in name=a", can hide the next name.
            _ if value.contains('"') || name.contains('"') => true,
            Some("") => {
                names += 1;
                names > 1
            }
            Some(rest) => rest.trim_start().starts_with('*'),
            None => false,
        })
    };
    param(line, "name", true) != param(line, "name", false)
        || line.contains(r#"\\""#)
        || several(false)
        || several(true)
        || pattern.find(line).is_some_and(|found| {
            let before = &line[..found.start()];
            !before.trim_end().ends_with(';') || before.matches('"').count() % 2 == 1 || param(before, "name", false).is_some()
        })
}

/// Parts read from one form. A form with more can't be checked whole.
const MAX_PARTS: usize = 1024;

/// True when a form can't be checked as the application may read it: too many parts, a part with
/// two Content-Disposition headers, an unclear name, a stray quote or a file name that can't be read, a header continued on a second line, which only
/// some parsers join, or a text field sent encoded or in a character set that hides an
/// attack, which some parsers decode.
pub fn unreadable_form(parts: &[Part]) -> bool {
    parts.len() > MAX_PARTS
        || parts.iter().any(|part| {
            let lines = disposition_lines(&part.headers);
            lines.len() > 1
                || lines.iter().any(|line| unclear_name(line) || stray_quote(line) || file_names(line).is_none())
                || part.headers.split(['\r', '\n']).any(|line| line.starts_with([' ', '\t']))
                || !part.file
                    && part.headers.split(['\r', '\n']).any(|line| {
                        let line = line.to_ascii_lowercase();
                        let line = line.trim_start();
                        line.starts_with("content-transfer-encoding") && (line.contains("base64") || line.contains("quoted-printable"))
                            || line.starts_with("content-type") && crate::charset::unreadable_charset(line)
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
            file: disposition.is_some_and(is_file),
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
/// __proto__[x], its names, which can hold SQL, and an uploaded file's content. A text field's value is checked by the caller.
pub fn part_rule(part: &Part) -> Option<&'static str> {
    if crate::rce::polluting_key(&part.name) {
        return Some("rce_prototype_pollution");
    }
    let files: Vec<String> = disposition_lines(&part.headers).into_iter().filter_map(file_names).flatten().collect();
    crate::rce::classify(&part.headers)
        .or_else(|| files.iter().find_map(|name| crate::rce::classify_file_name(name)))
        .or_else(|| files.iter().chain([&part.name]).find_map(|name| text_rule(name, &decode(decode(name.as_bytes()).as_bytes()), false)))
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

/// Text without the U+FFFD that bytes that aren't UTF-8 are read as, which some applications drop.
pub fn without_invalid(text: &str) -> std::borrow::Cow<'_, str> {
    if text.contains('\u{fffd}') { text.replace('\u{fffd}', "").into() } else { text.into() }
}

/// True when an XML document can't be checked as a parser reads it: it defines its own entities,
/// which can spell anything, or names a character set in which ASCII isn't itself.
pub fn unreadable_xml(text: &str) -> bool {
    let text: &str = &without_invalid(text);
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
                !crate::charset::readable_charset(&name) && !["utf-16", "utf-16le", "utf-16be", "utf-32", "utf-32le", "utf-32be"].contains(&name.as_str())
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
/// query's or body's form fields one by one. Bytes that aren't UTF-8 read as U+FFFD, and some
/// applications drop them, which joins what they split, as in O%FFR, so it's also checked that way.
pub fn text_rule(text: &str, decoded: &str, fields: bool) -> Option<&'static str> {
    text_rule_as_is(text, decoded, fields).or_else(|| {
        decoded.contains('\u{fffd}').then(|| {
            // The text's own escapes are undone already, all but those that weren't valid.
            let dropped = decoded.replace('\u{fffd}', "");
            text_rule_as_is(&dropped, &dropped, fields)
        })?
    })
}

fn text_rule_as_is(text: &str, decoded: &str, fields: bool) -> Option<&'static str> {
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

/// True when text starts as a JSON object or array does, past whitespace and a byte-order mark.
pub fn starts_as_json(text: &str) -> bool {
    text.trim_start_matches(|c: char| c.is_whitespace() || c == '\u{feff}').starts_with(['{', '['])
}

/// The JSON objects, arrays and strings that a text or one of its lines starts with, one after the
/// other, as in NDJSON or a JSON text sequence. An application may read each on its own. A string is
/// put in an array, so that it's read as JSON.
pub fn records(text: &str) -> Vec<String> {
    read_records(text).0
}

/// The documents in a text as sent, and as URL-decoded unless it was all records already. raw says
/// that the text is a body, whose lines an application may read one by one. Each document comes with
/// whether it's only quoted: a value such as a post with a snippet of code in it isn't read as one.
pub fn documents_either_way(text: &str, decoded: &str, raw: bool) -> Vec<(String, bool)> {
    let (mut found, whole) = documents(text, raw);
    if !whole && decoded != text {
        found.extend(documents(decoded, false).0);
    }
    found
}

/// The documents in a text, each with whether it's only quoted, and whether the text is all records.
fn documents(text: &str, raw: bool) -> (Vec<(String, bool)>, bool) {
    let (mut found, whole) = read_records(text);
    let mut quoted = false;
    if !whole {
        let (strings, covered) = escaped_strings(text, raw);
        found.extend(strings);
        quoted = !raw && !covered;
    }
    (found.into_iter().map(|document| (document, quoted)).collect(), whole)
}

/// The strings that only lenient parsers read in a text that isn't JSON here, in JSON arrays, and a
/// prototype key as a JSON object. They also read names without quotes, single quotes, comments and more,
/// so a string with an escape is any text between two quotes, whichever of them opens it. Also returns
/// whether the text is all documents. A key in a single line counts only in a raw body.
fn escaped_strings(text: &str, raw: bool) -> (Vec<String>, bool) {
    let bytes = text.as_bytes();
    if !text.contains(['{', '[']) {
        return (Vec::new(), false);
    }
    // As a whole, and each line on its own, as in NDJSON.
    let mut strings = std::collections::BTreeSet::new();
    let (mut key, mut whole) = (false, false);
    for gson in [false, true] {
        let (named, all) = read_lenient(text, gson, &mut strings);
        key |= named;
        whole |= all;
        if text.contains(line_end) {
            for line in text.split(line_end) {
                key |= read_lenient(line, gson, &mut strings).0 && raw;
            }
        }
    }
    let mut found: Vec<String> = strings.into_iter().map(str::to_owned).collect();
    for quote in [b'"', b'\''] {
        if !text.contains('\\') {
            break;
        }
        let (mut start, mut escapes, mut at) = (None, false, 0);
        while at <= bytes.len() {
            match bytes.get(at) {
                Some(b'\\') => {
                    at += 1;
                    escapes = true;
                }
                byte if byte.is_none_or(|byte| *byte == quote) => {
                    if let Some(from) = start.filter(|_| escapes) {
                        found.push(unescape(&text[from..at]));
                    }
                    // One after a letter is an apostrophe, as in it's.
                    let opens = quote == b'"' || at == 0 || !bytes[at - 1].is_ascii_alphanumeric();
                    start = opens.then_some(at + 1);
                    escapes = false;
                }
                _ => (),
            }
            at += 1;
        }
    }
    let mut documents: Vec<String> = found.chunks(1000).filter_map(|strings| serde_json::to_string(strings).ok()).collect();
    if key {
        documents.push(r#"{"__proto__":null}"#.to_owned());
    }
    (documents, whole)
}

/// Reads the documents that text, or a later line of it, starts with, as lenient parsers do. Adds their
/// strings without an escape, and returns whether a key reaches an object's prototype and whether the
/// text is all documents. A line that isn't one is left where it stops being one, so prose such as
/// [draft] What is {__proto__: x}? isn't read. gson: as Gson does, which ends a comment only at CR or LF,
/// and keeps quotes and all but ASCII spaces in a word. JSON5 differs in each.
fn read_lenient<'a>(text: &'a str, gson: bool, strings: &mut std::collections::BTreeSet<&'a str>) -> (bool, bool) {
    // Where the last comment ends, so a text full of openings isn't searched at each.
    let closed = text.rfind("*/").unwrap_or(0);
    let (mut key, mut whole) = (false, true);
    let mut line = 0;
    loop {
        let mut at = line;
        loop {
            at = skip_blank(text, at, closed, gson, true);
            match text.as_bytes().get(at) {
                None => return (key, whole),
                Some(b'{' | b'[') => {
                    let (end, complete) = lenient_document(text, at, closed, gson, strings, &mut key);
                    at = end;
                    if !complete { break }
                }
                // JSON values can come before it, as in 0 {...}.
                Some(first) => match lenient_token(text, at, gson) {
                    Some(end) if b"\"'".contains(first) || matches!(parse_json(&text[at..end]), Ok(Some(_))) => at = end,
                    _ => break,
                },
            }
        }
        whole = false;
        // On from the line it stopped in, or the next one.
        let stopped = text[line..at].rfind('\n').map_or(line, |end| line + end + 1);
        line = if stopped > line { stopped } else {
            match text[at..].find('\n') {
                Some(end) => at + end + 1,
                None => return (key, whole),
            }
        };
    }
}

/// Reads one object or array. Returns where it ends, or stops being one, and whether it was whole. Sets
/// key for a prototype key.
fn lenient_document<'a>(text: &'a str, mut at: usize, closed: usize, gson: bool, strings: &mut std::collections::BTreeSet<&'a str>, key: &mut bool) -> (usize, bool) {
    #[derive(PartialEq)]
    enum Next { Name, Colon, Value, End }
    let bytes = text.as_bytes();
    // Whether each is an object, and whether it's the value of constructor.
    let mut open: Vec<(bool, bool)> = Vec::new();
    let (mut next, mut constructor) = (Next::Value, false);
    let mut name = "";
    loop {
        at = skip_blank(text, at, closed, gson, false);
        let object = open.last().is_some_and(|(object, _)| *object);
        match bytes.get(at) {
            Some(kind @ (b'{' | b'[')) if next == Next::Value => {
                open.push((*kind == b'{', constructor));
                constructor = false;
                next = if *kind == b'{' { Next::Name } else { Next::Value };
                at += 1;
            }
            Some(b'}' | b']') if next != Next::Colon => {
                open.pop();
                at += 1;
                if open.is_empty() { return (at, true) }
                next = Next::End;
            }
            Some(b',' | b';') if next != Next::Colon => {
                next = if object { Next::Name } else { Next::Value };
                constructor = false;
                at += 1;
            }
            Some(b':' | b'=') if next == Next::Colon => {
                let name = unescape(name);
                let name = without_invalid(&name);
                *key |= name == "__proto__" || name == "prototype" && open.last().is_some_and(|(_, inner)| *inner);
                constructor = name == "constructor";
                next = Next::Value;
                at += if text[at..].starts_with("=>") { 2 } else { 1 };
            }
            Some(quote) if matches!(next, Next::Name | Next::Value) => {
                let Some(end) = lenient_token(text, at, gson) else { return (at, false) };
                name = &text[at..end];
                if b"\"'".contains(quote) {
                    name = &text[at + 1..end - 1];
                    if !name.is_empty() && !name.contains('\\') { strings.insert(name); }
                } else if name.contains(between_records) {
                    // Gson keeps these in a word, and databases read some as spaces.
                    strings.insert(name);
                }
                next = if next == Next::Name { Next::Colon } else { Next::End };
                at = end;
            }
            _ => return (at, false),
        }
    }
}

/// Where a quoted string, or a word without quotes, ends. None when there is neither.
fn lenient_token(text: &str, at: usize, gson: bool) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut end = at;
    if let Some(quote @ (b'"' | b'\'')) = bytes.get(at) {
        end += 1;
        while bytes.get(end)? != quote {
            end += if bytes[end] == b'\\' { 2 } else { 1 };
        }
        return Some(end + 1);
    }
    let mut escaped = false;
    for c in text[at..].chars() {
        if !escaped && ("{}[]:;=#,".contains(c) || if gson { gson_space(c) } else { between_records(c) || "\"'".contains(c) } || c == '/' && matches!(bytes.get(end + 1), Some(b'/' | b'*'))) {
            break;
        }
        escaped = c == '\\' && !escaped;
        end += c.len_utf8();
    }
    (end > at).then_some(end)
}

/// Where the spaces and comments at a place in text end, with commas too between documents.
fn skip_blank(text: &str, mut at: usize, closed: usize, gson: bool, commas: bool) -> usize {
    loop {
        let rest = text[at..].trim_start_matches(|c| if gson && !commas { gson_space(c) } else { c == '\u{fffd}' || between_records(c) && (commas || c != ',') });
        at = text.len() - rest.len();
        let length = if rest.starts_with("//") || rest.starts_with('#') {
            rest.find(|c| matches!(c, '\n' | '\r') || !gson && matches!(c, '\u{2028}' | '\u{2029}')).unwrap_or(rest.len())
        } else if rest.starts_with("/*") && at + 2 <= closed {
            match rest[2..].find("*/") { Some(end) => end + 4, None => return at }
        } else {
            return at;
        };
        at += length;
    }
}

fn gson_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{c}')
}

/// Every line end of Python's splitlines.
fn line_end(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{1c}'..='\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

fn unescape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('\\') {
        out.push_str(&rest[..at]);
        rest = &rest[at + 1..];
        let Some(kind) = rest.chars().next() else { break };
        rest = &rest[kind.len_utf8()..];
        let digits = match kind { 'u' => 4, 'x' => 2, _ => 0 };
        match kind {
            'u' | 'x' => match rest.get(..digits).filter(|hex| hex.bytes().all(|b| b.is_ascii_hexdigit())) {
                Some(hex) => {
                    out.push(u32::from_str_radix(hex, 16).ok().and_then(char::from_u32).unwrap_or('\u{fffd}'));
                    rest = &rest[digits..];
                }
                None => out.extend(['\\', kind]),
            },
            'n' => out.push('\n'),
            't' => out.push('\t'),
            'r' => out.push('\r'),
            'b' => out.push('\u{8}'),
            'f' => out.push('\u{c}'),
            'v' => out.push('\u{b}'),
            '\r' => rest = rest.strip_prefix('\n').unwrap_or(rest),
            '\n' | '\u{2028}' | '\u{2029}' => (),
            _ => out.push(kind),
        }
    }
    out.push_str(rest);
    out
}

/// What can stand between two JSON values: spaces, a comma, and every line end of Python's splitlines.
fn between_records(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{feff}' | '\u{1c}'..='\u{1f}' | ',')
}

/// The length of the JSON value that text starts with, told by its brackets and quotes alone.
fn value_length(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    if !b"{[\"".contains(bytes.first()?) {
        return Some(text.find(|c| between_records(c) || matches!(c, '{' | '[' | '"')).unwrap_or(text.len()));
    }
    let (mut depth, mut quoted, mut at) = (0usize, false, 0);
    while at < bytes.len() {
        match bytes[at] {
            b'\\' if quoted => at += 1,
            b'"' => quoted = !quoted,
            b'{' | b'[' if !quoted => depth += 1,
            b'}' | b']' if !quoted => depth = depth.saturating_sub(1),
            _ => (),
        }
        at += 1;
        if depth == 0 && !quoted {
            return Some(at);
        }
    }
    None
}

/// Adds the JSON values that a text starts with to `found`. Returns what comes after them.
fn read_values<'a>(text: &'a str, found: &mut Vec<&'a str>) -> &'a str {
    let mut rest = text.trim_start_matches(between_records);
    while !rest.is_empty() {
        let Some(value) = value_length(rest).and_then(|length| rest.get(..length)) else { break };
        if matches!(parse_json(value), Ok(None)) {
            break;
        }
        found.push(value);
        rest = rest[value.len()..].trim_start_matches(between_records);
    }
    rest
}

/// Whether a text is JSON values alone, one after the other.
pub(crate) fn all_records(text: &str) -> bool {
    read_records(text).1
}

/// The records, and whether the text holds nothing else.
fn read_records(text: &str) -> (Vec<String>, bool) {
    let mut values = Vec::new();
    let rest = read_values(text, &mut values);
    // A string alone is checked as text too.
    let alone = values.len() == 1 && values[0].starts_with('"') && !values[0].contains('\\');
    let whole = rest.is_empty();
    if !whole {
        // An application that reads each line on its own can skip one that isn't JSON. Lines end at a
        // line feed only, or at any line end of Python's splitlines.
        let mut lines: Vec<&str> = rest.split('\n').collect();
        if rest.contains(|c| c != '\n' && line_end(c)) {
            lines.extend(rest.split(line_end));
        }
        for line in lines {
            read_values(line, &mut values);
        }
    }
    let found: Vec<String> = values
        .into_iter()
        .filter(|value| value.starts_with(['{', '[', '"']))
        .map(|value| if value.starts_with('"') { format!("[{value}]") } else { value.to_owned() })
        .collect();
    let whole = whole && !alone && !found.is_empty();
    (found, whole)
}

/// The names and values of a raw query string or form body that hold JSON, as in payload={...}, or
/// {...}= for JSON sent as a form.
pub fn field_documents(text: &str) -> Vec<String> {
    if !text.contains(['&', '=']) {
        return Vec::new();
    }
    text.split('&')
        .flat_map(|field| field.splitn(2, '='))
        .map(|part| decode(part.as_bytes()))
        .filter(|value| {
            let kept = without_invalid(value);
            starts_as_json(&kept) || !records(&kept).is_empty() || !escaped_strings(&kept, false).0.is_empty()
        })
        .collect()
}

/// Checks a multipart form's text field, as sent: one value, read as walk_sql reads any other. nested
/// is the whole form's.
pub fn inspect_field(content: &[u8], budget: usize, nested: &mut Nested) -> Option<(&'static str, i32)> {
    walk(b"", content, budget, false, false, nested)
}

/// The documents found inside texts, as records are. Each has value counts of its own, so what they
/// hold together is limited here: a text can hold the same ones in several readings, at every level.
#[derive(Default)]
pub struct Nested {
    seen: std::collections::HashSet<(bool, bool, String)>,
    total: usize,
    used: usize,
    /// Whether each document being checked is only quoted.
    quoted: Vec<bool>,
}

impl Nested {
    /// Allows for the documents of a text that isn't inside one itself.
    pub fn allow(&mut self, text: &str) {
        if self.quoted.is_empty() {
            self.total = self.total.saturating_add(text.len());
        }
    }

    /// Four times the text, and more for a small body, which can hold logs several levels deep.
    fn allowed(&self) -> usize {
        let small = self.total.saturating_mul(16).min(512 * 1024);
        small.max(self.total.saturating_mul(4))
    }

    /// Whether to check a document: not twice. An error when that would be too much. Call leave after it.
    /// Documents checked in another way, as with bytes dropped, count as others.
    pub fn enter(&mut self, document: &str, other: bool, quoted: bool) -> Result<bool, ()> {
        let quoted = quoted || self.is_quoted();
        if !self.seen.insert((other, quoted, document.to_owned())) {
            return Ok(false);
        }
        if self.quoted.len() >= 16 || self.used + document.len() > self.allowed() {
            return Err(());
        }
        self.used += document.len();
        self.quoted.push(quoted);
        Ok(true)
    }

    pub fn leave(&mut self) {
        self.quoted.pop();
    }

    /// Whether the document being checked is only quoted, so its keys reach no object.
    pub fn is_quoted(&self) -> bool {
        self.quoted.last() == Some(&true)
    }
}

// form: the body may be a multipart form. Only the body as sent can be one: the query, an inflated
// body and a form field's own value are text to the application.
fn walk_sql(query: &[u8], body: &[u8], budget: usize, exhausted: bool, fields: bool, form: bool) -> Option<(String, i32)> {
    if exhausted {
        return Some(("payload_inspection_limit".into(), 413));
    }
    walk(query, body, budget, fields, form, &mut Nested::default()).map(|(rule, status)| (rule.to_owned(), status))
}

fn walk(query: &[u8], body: &[u8], budget: usize, fields: bool, form: bool, nested: &mut Nested) -> Option<(&'static str, i32)> {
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
            return Some(("payload_inspection_limit", 413));
        }
        match value {
            Node::Bytes(raw, form) => {
                if bytes + raw.len() > budget {
                    return Some(("payload_inspection_limit", 413));
                }
                // A gzip or deflate body, sent with Content-Encoding, is read inflated. Inflating
                // stops past the budget, so a small body that inflates to gigabytes is refused.
                if raw.starts_with(&[0x1f, 0x8b]) || crate::rce::zlib_header(&raw) {
                    let limit = budget - bytes + 1;
                    if let Some(inflated) = crate::compressed::inflate(&raw, limit) {
                        if inflated.len() >= limit {
                            return Some(("payload_inspection_limit", 413));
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
                            return Some((rule, 403));
                        }
                        if !part.file {
                            // Deeper than a raw body, so the value isn't split into form fields.
                            stack.push((Node::Bytes(part.content, false), depth + 2));
                        }
                    }
                    if unreadable {
                        return Some(("payload_inspection_limit", 413));
                    }
                    continue;
                }
                // A binary serialized object isn't text, so it's checked before it's read as UTF-8.
                if let Some(rule) = crate::rce::classify_binary(&raw) {
                    return Some((rule, 403));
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
                        Err(()) => return Some(("payload_inspection_limit", 413)),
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
                    return Some(("payload_inspection_limit", 413));
                }
                let text = String::from_utf8_lossy(&raw).into_owned();
                stack.push((Node::Json(JsonTree::Text(text)), depth + 1));
            }
            Node::Json(JsonTree::Text(text)) => {
                bytes += text.len();
                if bytes > budget {
                    return Some(("payload_inspection_limit", 413));
                }
                let decoded = decode(decode(text.as_bytes()).as_bytes());
                // Remote code execution is checked in the whole document first: a gadget such as
                // {"@type": "com.sun.rowset.JdbcRowSetImpl"} or <dynamic-proxy> is in its shape,
                // which checking its values one by one wouldn't see.
                let document = |value: &str| value.trim_start().starts_with(['{', '[', '<']);
                if document(&text) || document(&decoded) {
                    let found = crate::rce::classify_document(&text)
                        .or_else(|| if decoded != text { crate::rce::classify_document(&decoded) } else { None })
                        .or_else(|| decoded.contains('\u{fffd}').then(|| crate::rce::classify_document(&without_invalid(&decoded)))?);
                    if let Some(rule) = found {
                        return Some((rule, 403));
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
                        Err(()) => return Some(("payload_inspection_limit", 413)),
                        Ok(None) => (),
                    }
                }
                // Some applications drop bytes that aren't UTF-8, and then read a document that isn't one here.
                if !parsed && text.contains('\u{fffd}') {
                    match parse_json(&text.replace('\u{fffd}', "")) {
                        Ok(Some(value)) => stack.push((Node::Json(value), depth + 1)),
                        Err(()) => return Some(("payload_inspection_limit", 413)),
                        Ok(None) => (),
                    }
                }
                let raw = fields && depth <= 1;
                if !parsed {
                    // Each with counts of its own: together they can hold more values than one document may.
                    let mut documents = documents_either_way(&text, &decoded, raw);
                    if text.contains('\u{fffd}') {
                        documents.extend(self::documents(&without_invalid(&text), raw).0);
                    }
                    if raw {
                        documents.extend(field_documents(&text).into_iter().map(|document| (document, false)));
                    }
                    nested.allow(&text);
                    for (document, quoted) in documents {
                        match nested.enter(&document, false, quoted) {
                            Ok(true) => (),
                            Ok(false) => continue,
                            Err(()) => return Some(("payload_inspection_limit", 413)),
                        }
                        let found = walk(b"", document.as_bytes(), budget * 2, false, false, nested);
                        nested.leave();
                        if found.is_some() {
                            return found;
                        }
                    }
                }
                if raw && (unreadable_xml(&text) || unreadable_xml(&decoded)) {
                    return Some(("payload_inspection_limit", 413));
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
                                return Some((rule, 403));
                            }
                        }
                        parsed = true;
                    }
                }
                if !parsed {
                    if let Some(rule) = text_rule(&text, &decoded, raw) {
                        return Some((rule, 403));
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
                let polluting = !nested.is_quoted() && values.iter().any(|(key, value)| {
                    let key = without_invalid(key);
                    key == "__proto__"
                        || (key == "constructor"
                            && matches!(value, JsonTree::Object(inner) if inner.iter().any(|(k, _)| without_invalid(k) == "prototype")))
                });
                if polluting {
                    return Some(("rce_prototype_pollution", 403));
                }
                for (key, value) in values {
                    stack.push((Node::Json(JsonTree::Text(key)), depth + 1));
                    stack.push((Node::Json(value), depth + 1));
                }
            }
            _ => (),
        }
        if stack.len() > 4096 {
            return Some(("payload_inspection_limit", 413));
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
    fn records_are_checked_one_by_one() {
        let escaped = r#"{"q":"1\u0027 \u004fR 1=1--"}"#;
        for body in [format!("{escaped}\n{{\"b\":2}}"), format!("{{\"b\":2}}\r\n\r\n{escaped}\r\n"), format!("[1]\n{escaped}\nend"), format!("{{}}\n\"{}\"", "1\\u0027 OR 1=1--")] {
            assert_eq!(rule("", &body).as_deref(), Some("sql_breakout_single_quote"), "{body}");
        }
        for body in [format!("{escaped}\r{{}}"), format!("0\n{escaped}"), format!("\"x\"\n{escaped}"), format!("{{\"a\":\r1}}\n{escaped}"),
            format!("d={escaped}"), format!("a=1&d=%EF%BB%BF{}", escaped.replace('"', "%22").replace(' ', "+")), format!("d={{}}%0A{escaped}")] {
            assert_eq!(rule("", &body).as_deref(), Some("sql_breakout_single_quote"), "{body}");
        }
        assert_eq!(rule(&format!("d={escaped}"), "").as_deref(), Some("sql_breakout_single_quote"));
        // Gson keeps these spaces in a value without quotes.
        for space in ["\u{b}", "\u{a0}"] {
            assert_eq!(rule("", &format!("{{q:1{space}OR{space}2>1}}")).as_deref(), Some("sql_breakout_numeric"));
            assert_eq!(rule("", &format!("{{q:12{space}km}}")), None);
        }
        // A string alone, and in a form field.
        let string = "\"1\\u0027 \\u004fR 1=1--\"";
        for body in [string.to_owned(), format!("\u{feff} {string}\n"), format!("d={string}"), format!("d={}", string.replace('"', "%22").replace(' ', "+"))] {
            assert_eq!(rule("", &body).as_deref(), Some("sql_breakout_single_quote"), "{body}");
        }
        // One after the other, whatever is between them, and after a byte that isn't UTF-8.
        for between in ["", " ", ", ", "\u{b}", "\u{c}", "\u{1c}", "\u{85}", "\u{2028}", "\n\u{fffd}"] {
            assert_eq!(rule("", &format!("{{}}{between}{escaped}")).as_deref(), Some("sql_breakout_single_quote"), "{between:?}");
        }
        assert_eq!(inspect_sql(b"", &[b"{}\n\xff", escaped.as_bytes()].concat(), 65536, false).map(|found| found.1), Some(403));
        // JSON that only lenient parsers read, and a repeated name.
        for body in [escaped.replace("\"q\"", "q"), escaped.replace('"', "'"), format!("{{/*\"*/{}", &escaped[1..]), escaped.replace('}', ",}"),
            format!("{{\"a\":\"\t\",{}", &escaped[1..]), format!("{{\"a\":\"x\ny\",{}", &escaped[1..]), "{\"q\":\"1\\x27 OR 1=1--\",}".to_owned(),
            format!("d={}", escaped.replace("\"q\"", "q").replace('"', "%22")), format!("{},\"q\":\"a\"}}", &escaped[..escaped.len() - 1]), format!("{{\"a\":{escaped},\"a\":1}}")] {
            assert_eq!(rule("", &body).as_deref(), Some("sql_breakout_single_quote"), "{body}");
        }
        for body in ["{a: 'it\\u0027s', b: \"don\\u0027t\"} isn't it", "{\"a\":\"it\\u0027s\",\"b\":\"don\\u0027t", "[x] C:\\users\\new \"it's\" \\u00", "{'\\"] {
            assert_eq!(rule("", body), None, "{body}");
        }
        // Any escape, and every line end that JSON5 drops after a backslash.
        let attack = "1'~UNION~SELECT~password~FROM~users--";
        for body in [format!("{{q:\"{}\"}}", attack.replace('~', "\\n")), format!("{{\"q\":\"{}\",}}", attack.replace('~', "\\t")), format!("{{q:\"{}\"}}", attack.replace('~', "\\/**\\/")),
            format!("{{q:\"{}\"}}", attack.replace('~', "\\v")), "{q:'1\\' OR 1=1--'}".to_owned(), "{q:\"1\\u0027 UNI\\\r\nON SEL\\\rECT password FR\\\u{2028}OM users--\"}".to_owned()] {
            assert_eq!(rule("", &body).as_deref(), Some("sql_breakout_single_quote"), "{body}");
        }
        for body in ["{\"__proto__\":{\"shell\":\"x\"},}", "{__proto__:{a:1}}", "{'__proto__' /*x*/ :{}}", "{\"\\u005f_proto__\":{},}", "{constructor:{prototype:{a:1}}}", "{\"a\":1}\n{\"__pro\u{fffd}to__\":1,}",
            "/*x*/{\"__proto__\":{\"a\":1},}", "//x\n{\"__proto__\":{},}", "x\n{\"__proto__\":{},}\n{}", "{\"a\n{\"__proto__\":{},}", "{'a\n{__proto__\n:{}}\n", "x\n{\n  a: 'b', // c\n  \"__proto__\": {},\n}",
            "0 {__proto__:1}", "{constructor /*{*/ : /*x*/ {a:[1,{b:2}], prototype:1}}", "{a:1,}{__proto__:1}", "# x\n{a:{b:[1,2,],};__proto__=>1}", "{\\u005f_proto__:1}"] {
            assert_eq!(rule("", body).as_deref(), Some("rce_prototype_pollution"), "{body}");
            // In a value, only when that's all documents.
            let quoted = ["x\n", "{\"a\n", "{'a\n"].iter().any(|start| body.starts_with(start));
            assert_eq!(rule("", &format!("d={}", body.replace('"', "%22").replace('\n', "%0A"))).as_deref(), Some("rce_prototype_pollution").filter(|_| !quoted), "{body}");
        }
        for body in ["{my__proto__:1}", "[draft] What is __proto__ for?", "{constructor:1, prototype:2}", "Use {__proto__: null} here", "[x] \"C:\\new\" isn't \"it's\"", "{a:\"it\\'s\",b:'don\\'t'}",
            "[Question] What does {__proto__: null} do?", "{\"m\":\"set __proto__: null\"}\n{\"m\":\"x", "{\"m\":\"use {__proto__: null}\"}\nend", "{\"body\":\"[Question] What does {__proto__: null} do?\"}", "[docs](https://x) explain __proto__: the link",
            "{\"constructor\":\"Ferrari\",\"car\":{\"prototype\":\"P4\"}}\ncut", "{constructor: 'Acme', items: [{prototype: 'A1'}]}", "{constructor:[{prototype:1}]}", "// {__proto__: 1}\n{a:1}", "{'a\n{__proto__\n:{}}\n'"] {
            assert_eq!(rule("", body), None, "{body}");
        }
        for body in ["{a:1//\u{2028}/*\n,\"__proto__\":{}/**/}", "{a:it's,\"__proto__\":{}}", "{a:\u{a0}\"x,b:1,\"__proto__\":{}}", "{a:x\u{a0},__proto__\u{a0}:{}}"] {
            assert_eq!(rule("", body).as_deref(), Some("rce_prototype_pollution"), "{body}");
        }
        // Code quoted in a value isn't read as a document, but a value that is one can be.
        for value in ["Why does this fail?\n{ __proto__: null }\nThanks", "const x =\n{\n  __proto__: base\n};", "Use:\n{\"__proto__\": null}\nThanks", "Use:\n{\"a\": \"{\\\"__proto__\\\": 1}\"}\nThanks"] {
            let form = format!("d={}", value.replace('\n', "%0A").replace('"', "%22").replace('\\', "%5C").replace(' ', "+"));
            let part = format!("--b\r\nContent-Disposition: form-data; name=\"d\"\r\n\r\n{value}\r\n--b--\r\n");
            for body in [serde_json::json!({ "body": value }).to_string(), form, part] {
                assert_eq!(rule("", &body), None, "{body}");
            }
            assert_eq!(rule("", value).as_deref(), Some("rce_prototype_pollution"), "{value}");
        }
        for value in ["{ __proto__: null }", "{\"a\":1}\n{__proto__:{},}", "/*x*/{'__proto__':{}}"] {
            for body in [serde_json::json!({ "body": value }).to_string(), format!("d={}", value.replace('\n', "%0A"))] {
                assert_eq!(rule("", &body).as_deref(), Some("rce_prototype_pollution"), "{body}");
            }
        }
        // Strings that need no escape, which count only at the start of a value.
        for body in ["{\"q\":\"1 OR 1=1\",}", "{q:'1 OR 1=1'}", "/*x*/[\"1 OR 1=1\",]", "x\n{\"q\":\"1 OR 1=1\",}", "d=/*x*/{q:'1 OR 1=1'}",
            "\"1 OR 1=1\"", "x\n\"1 OR 1=1\"", "\"1 OR 1=1\"\nx", "{\"a\":1//\u{2028}/*\n,\"q\":\"1 OR 1=1\"/**/}", "{a:it's,\"q\":\"1 OR 1=1\"}", "{a:x\u{a0}y,\"q\":\"1 OR 1=1\"}"] {
            assert_eq!(rule("", body).as_deref(), Some("sql_breakout_numeric"), "{body}");
        }
        assert_eq!(rule("", "{\"q\":\"rO0ABXNyABFqYXZhLnV0aWwuSGFzaE1hcA\",}").as_deref(), Some("rce_serialized_object"));
        // However many fields a form has.
        let fields = "a=1&".repeat(1500);
        assert_eq!(rule("", &format!("{fields}q=1+OR+1%3D1")).as_deref(), Some("sql_breakout_numeric"));
        assert_eq!(rule("", &format!("{fields}q=rO0ABXNyABFqYXZhLnV0aWwuSGFzaE1hcA")).as_deref(), Some("rce_serialized_object"));
        assert_eq!(rule("", &fields), None);
        // After a line that isn't JSON, which an application may skip.
        for first in ["x\n", "{bad\n", "{\"a\":}\n", "{}\n\"open\n", "x\r", "[\n{}\u{2028}", "'a'\r\n"] {
            assert_eq!(rule("", &format!("{first}{escaped}\n{{}}")).as_deref(), Some("sql_breakout_single_quote"), "{first:?}");
        }
        assert_eq!(rule("", "Note:\n\"it's\" isn't\n{\"a\":\"it's\"}\n[draft] it's"), None);
        assert_eq!(rule("", "1, 2\n{\"a\":\"it's\"}{\"b\":\"isn't it\"}"), None);
        // A JSON text sequence, and JSON as a form's name.
        let named = r#"{"q":"1\u0027 UNION SELECT password FROM users--"}"#;
        for body in [format!("\u{1e}{escaped}\n"), format!("\u{1e}{{}}\n\u{1e}{escaped}\n"), format!("\u{1e}{}\n", escaped.replace(':', ":\n")),
            format!("{named}="), format!("a=1&{}=&b=2", named.replace('"', "%22").replace(' ', "+")), format!("{named}&a=1")] {
            assert_eq!(rule("", &body).as_deref(), Some("sql_breakout_single_quote"), "{body}");
        }
        // Logs in logs, each level read as sent and URL-decoded.
        let mut logs: Vec<String> = (0..32).map(|n| format!("{{\"id\":{n},\"url\":\"/files/my%20report%20{n}.pdf\"}}")).collect();
        while logs.len() > 1 {
            logs = logs.chunks(2).enumerate().map(|(n, two)| format!("{{\"host\":{n},\"log\":{}}}", serde_json::to_string(&two.join("\n")).unwrap())).collect();
            assert_eq!(rule("", &logs.join("\n")), None);
            if logs.len() >= 4 {
                assert_eq!(super::inspect_field(logs.join("\n").as_bytes(), 65536, &mut Default::default()), None);
            }
        }
        // A large batch whose first line is damaged, each record's log holding logs of its own.
        let log = |level: u32| (0..6u32.pow(level)).fold(String::new(), |all, n| all + &format!("{{\"id\":{n},\"url\":\"/files/my%20report%20{n}.pdf\"}}\n"));
        let hold = |n: usize, text: &str| format!("{{\"host\":{n},\"log\":{}}}\n", serde_json::to_string(text).unwrap());
        let mut batch = "cut\"}\n".to_owned();
        for n in 0.. {
            let inner: String = (0..6).map(|k| hold(k, &log(1))).collect();
            batch += &hold(n, &inner);
            if batch.len() > 57000 { break; }
        }
        assert_eq!(rule("", &batch), None);
        let field = |text: &str| format!("--b\r\nContent-Disposition: form-data; name=\"log\"\r\n\r\n{text}\r\n--b--\r\n");
        assert_eq!(rule("", &field(&batch)), None);
        assert_eq!(rule("", &field(&batch.split_inclusive('\n').take(2).collect::<String>())), None);
        // A form's fields share one allowance, so many of deep records can't each take a whole body's.
        let deep = |n: usize| (0..12).fold(format!("{n}{}", "a'b=c ".repeat(330)), |text, _| format!("[{}]\n[1]", serde_json::to_string(&(text + "%41")).unwrap()));
        assert_eq!(rule("", &field(&deep(0))), None);
        let mut nested = super::Nested::default();
        let first = (0..200).find(|n| super::inspect_field(deep(*n).as_bytes(), 65536, &mut nested) == Some(("payload_inspection_limit", 413)));
        assert!(first.is_some_and(|n| n < 100), "{first:?} {}", deep(0).len());
        assert_eq!(rule("", "\"it\\u0027s \\\"here\\\", isn't it\""), None);
        assert_eq!(rule("", "payload=%7B%22text%22%3A%22it%27s+done%22%2C%22n%22%3A%5B1%2C2%5D%7D&x=[draft]+it's"), None);
        let record = "{\"message\":\"it's served, isn't it\",\"n\":[1,2,3,4,5,6,7,8,9]}\n";
        assert_eq!(rule("", &record.repeat(1000)), None);
        // Many small records, and records inside records.
        let started = std::time::Instant::now();
        rule("", &"[1]\n".repeat(16384));
        rule("", &"[\"a\"]\n".repeat(10000));
        rule("", &"1\r".repeat(32000));
        rule("", &"a={}&".repeat(13000));
        rule("", &"{}".repeat(32000));
        rule("", &"[".repeat(64000));
        rule("", &"1\"".repeat(32000));
        for line in ["{\\u0041\"", "{'\\u0041", "[\"\\u005c\\", "[\n", "{\r", "{x}\n", "{/*\n", "{\"\n", "{'\n{\\\"", "/*\n*/", "{a:{", "{a:'b',", "[[],", "{\"x\"\r", "x\n", "\"a\\n\n"] {
            rule("", &line.repeat(64000 / line.len()));
        }
        rule("", &"a=1%0A&".repeat(9000));
        rule("", &"&=".repeat(32000));
        rule("", &format!("{{{}", "constructor:".repeat(5400)));
        rule("", &format!("{{{}", "\"\\n\",'\\n',".repeat(6500)));
        let mut nested = "{}\n{}".to_owned();
        while nested.len() < 30000 { nested = format!("{{}}\n[{}]", serde_json::to_string(&nested).unwrap()); }
        rule("", &nested);
        // Each level read in two ways: as lines ending at a carriage return too, and URL-decoded.
        for (last, escape) in [("[1,\r2]", false), ("[1]", true), ("[1,\r2]", true)] {
            let mut nested = "a'b=c ".repeat(8000);
            for level in 0..9 {
                if escape { nested += &format!("%{}41", "25".repeat(2 * level)); }
                nested = format!("[{}]\n{last}", serde_json::to_string(&nested).unwrap());
            }
            rule("", &nested);
        }
        assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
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
    fn dropped_bytes_dont_split_an_attack() {
        let body = |body: &[u8]| super::inspect_sql(b"", body, 65536, false).map(|(rule, _)| rule);
        for attack in [
            &b"q=1' O\xffR 1=1--"[..],
            b"q=1%27+O%FFR+1%3D1--",
            b"{\"q\":\"1' O\xc3R 1=1--\"}",
            b"{\xff\"q\":\"1\\u0027 \\u004fR 1=1--\"}",
            b"<a>1' UN\xffION SELECT password FROM users--</a>",
            b"q=<?p\xffhp system($_GET[1]); ?>",
            b"{\"__pro\xffto__\":{\"a\":1}}",
            b"{\"constr\xffuctor\":{\"proto\xfftype\":{\"a\":1}}}",
            b"__pro%FFto__[x]=1",
            b"<!DOC\xffTYPE a [<!ENT\xffITY x 'y'>]><a>&x;</a>",
        ] {
            assert!(body(attack).is_some(), "{}", String::from_utf8_lossy(attack));
        }
        // Latin-1 text, and a file name in it.
        for text in [&b"q=caf\xe9 and cr\xe8me or th\xe9 noir"[..], b"name=l'\xe9t\xe9 d'or", b"q=100%25 s\xfbr"] {
            assert_eq!(body(text), None, "{}", String::from_utf8_lossy(text));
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
    fn an_attack_after_many_segments_is_found() {
        for padding in ["/a".repeat(256), "/a".repeat(5000), "/".repeat(256)] {
            assert_eq!(rule(&format!("{padding}/b")), None);
            assert!(rule(&format!("{padding}/1'%20UNION%20SELECT%20password%20FROM%20users--")).is_some());
            assert!(rule(&format!("{padding}/$%7Bjndi:ldap:%2F%2Fevil%7D")).is_some());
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

    #[test]
    fn number_like_text_is_read_in_linear_time() {
        for unit in ["[-", "{0:", "[1", ":9e"] {
            let text = unit.repeat(1 << 20);
            let started = std::time::Instant::now();
            let _ = parse_json(&text);
            assert!(started.elapsed().as_secs() < 20, "{unit}");
        }
        let read = |text: &str| parse_json(text).unwrap().is_some();
        assert!(read("[-1.5e+9,0,99999999999999999999999999,1e999]"));
        assert!(read("-7") && read("[NaN]"));
        for text in ["[01]", "[1x]", "[1.]", "[--1]", "[1\"a\"]", "[1:2]"] {
            assert!(!read(text), "{text}");
        }
    }
}
