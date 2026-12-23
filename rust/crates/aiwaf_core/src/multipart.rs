//! A multipart form's parts, read as the body streams past. Python and Node.js share it.

use crate::payload::{disposition_lines, find, inspect_sql, is_file};
use std::sync::OnceLock;

/// A part's headers may be this long.
const MAX_HEADERS: usize = 16384;
/// How much of the files without a type is checked as text: formidable refuses more field data than
/// this by default (maxFieldsSize).
const MAX_UNTYPED: usize = 20 * 1024 * 1024;
/// The checks refuse a longer text that starts with <, as many binary pieces do.
const MAX_PIECE: usize = 32000;

/// The form's boundary, or None when parsers could disagree on it: more than one, an extended one
/// (boundary*=), or one with characters that need quoting but have none.
pub fn boundary(content_type: &str) -> Option<Vec<u8>> {
    static PATTERNS: OnceLock<[regex::Regex; 2]> = OnceLock::new();
    let [named, value] = PATTERNS.get_or_init(|| {
        [
            r"(?i)boundary[\s*\d]*=",
            r##"(?i);[ \t\r\n\x0b\x0c]*boundary=(?:"([!#-:<-\[\]-~]{1,200})"|([A-Za-z0-9_!#$%&'*+.^`|~-]{1,200}))[ \t\r\n\x0b\x0c]*(?:;|$)"##,
        ]
        .map(|pattern| regex::Regex::new(pattern).unwrap())
    });
    if named.find_iter(content_type).count() != 1 {
        return None;
    }
    let found = value.captures(content_type)?;
    let text = found.get(1).or_else(|| found.get(2))?.as_str();
    text.is_ascii().then(|| text.as_bytes().to_vec())
}

/// What the caller has to act on, in the order the application reads it.
#[derive(Debug, PartialEq)]
pub enum Event {
    /// A part to check, as a form of its own.
    Form(Vec<u8>),
    /// Something that can't be checked.
    Limit,
}

/// Which parts of the form a scanner gives.
#[derive(Clone, Copy, Default)]
pub struct Options {
    /// Each part's headers, and the value of a part without a filename. Without this and
    /// `untyped`, only the form's shape is checked.
    pub fields: bool,
    /// The content of a part with a filename but no Content-Type. formidable gives the app such a
    /// part as a text field. Other parsers save it as a file of any size, so it's read in
    /// overlapping pieces.
    pub untyped: bool,
    /// Leaves out the parts in which the SQL and code checks find nothing.
    pub inspect: bool,
}

#[derive(PartialEq)]
enum State {
    Body,
    Delimiter,
    Headers,
    Off,
}

struct Current {
    headers: Vec<u8>,
    text: bool,
    untyped: bool,
    value: Vec<u8>,
}

/// Only the start of a body fits the check's budget, and the client chooses the order of the parts,
/// so a text field after a large file is checked here, as the application reads it. Nothing is kept
/// but the part being read.
///
/// Parsers disagree on a boundary outside its own CRLF-delimited line, on one after the closing
/// boundary, and on bare CR or LF in headers. No ordinary client sends these, so they give a limit
/// and end the scan. A text field over the budget gives a limit too, and the scan goes on after it.
pub struct Scanner {
    mark: Vec<u8>,
    max_bytes: usize,
    options: Options,
    buffer: Vec<u8>,
    state: State,
    closed: bool,
    part: Option<Current>,
    untyped_bytes: usize,
    events: Vec<Event>,
}

impl Scanner {
    pub fn new(boundary: &[u8], max_bytes: usize, options: Options) -> Self {
        Self {
            mark: [b"--", boundary].concat(),
            max_bytes,
            options,
            buffer: b"\r\n".to_vec(),
            state: State::Body,
            closed: false,
            part: None,
            untyped_bytes: 0,
            events: Vec::new(),
        }
    }

    /// Reads the next bytes of the body.
    pub fn feed(&mut self, data: &[u8]) -> Vec<Event> {
        if self.state == State::Off || data.is_empty() {
            return Vec::new();
        }
        let mut buffer = std::mem::take(&mut self.buffer);
        buffer.extend_from_slice(data);
        let mut at = 0;
        loop {
            let rest = &buffer[at..];
            match self.state {
                State::Body => {
                    let Some(end) = find(rest, &self.mark, 0) else {
                        // The mark, and the line break before it, may be cut in two.
                        let ready = rest.len().saturating_sub(self.mark.len() + 1);
                        self.take(&rest[..ready]);
                        at += ready;
                        break;
                    };
                    if self.closed || !rest[..end].ends_with(b"\r\n") {
                        self.refuse();
                        break;
                    }
                    self.take(&rest[..end - 2]);
                    self.end_part();
                    at += end + self.mark.len();
                    self.state = State::Delimiter;
                }
                State::Delimiter => {
                    if rest.len() < 2 {
                        break;
                    }
                    self.state = match &rest[..2] {
                        b"--" => {
                            self.closed = true;
                            State::Body
                        }
                        b"\r\n" => State::Headers,
                        _ => {
                            self.refuse();
                            break;
                        }
                    };
                    at += 2;
                }
                State::Headers => {
                    let (end, skip) = if rest.starts_with(b"\r\n") { (Some(0), 2) } else { (find(rest, b"\r\n\r\n", 0), 4) };
                    let Some(end) = end else {
                        if rest.len() > MAX_HEADERS {
                            self.refuse();
                        }
                        break;
                    };
                    let headers = &rest[..end];
                    if bare_line_end(headers) {
                        self.refuse();
                        break;
                    }
                    let file = names_file(headers);
                    self.part = Some(Current {
                        headers: headers.to_vec(),
                        text: self.options.fields && !file,
                        untyped: self.options.untyped && file && !has_type(headers),
                        value: Vec::new(),
                    });
                    at += end + skip;
                    self.state = State::Body;
                }
                State::Off => break,
            }
        }
        if self.state != State::Off {
            buffer.drain(..at);
            self.buffer = buffer;
        }
        std::mem::take(&mut self.events)
    }

    /// At the end of the body: gives a part whose closing boundary never came, since Django gives
    /// such a field to the application.
    pub fn finish(&mut self) -> Vec<Event> {
        let rest = std::mem::take(&mut self.buffer);
        if self.state == State::Body {
            self.take(&rest);
            self.end_part();
        }
        self.state = State::Off;
        std::mem::take(&mut self.events)
    }

    fn refuse(&mut self) {
        self.events.push(Event::Limit);
        self.part = None;
        self.state = State::Off;
    }

    fn give(&mut self, form: Vec<u8>) {
        if !self.options.inspect || inspect_sql(b"", &form, self.max_bytes, false).is_some() {
            self.events.push(Event::Form(form));
        }
    }

    fn form(&self, headers: &[u8], value: &[u8]) -> Vec<u8> {
        [&self.mark, &b"\r\n"[..], headers, b"\r\n\r\n", value, b"\r\n", &self.mark, b"--\r\n"].concat()
    }

    /// A piece of a file as text. Bytes outside ASCII become spaces, so a binary file is read as the
    /// text in it.
    fn give_text(&mut self, piece: &[u8]) {
        let text: Vec<u8> = piece.iter().map(|byte| if matches!(byte, 1..=0x7f) { *byte } else { b' ' }).collect();
        self.give(self.form(TEXT_HEADERS, &text));
    }

    fn take(&mut self, data: &[u8]) {
        let Some(part) = self.part.as_mut().filter(|part| !data.is_empty() && (part.text || part.untyped)) else {
            return;
        };
        if part.text {
            if part.value.len() + data.len() + part.headers.len() > self.max_bytes {
                self.events.push(Event::Limit);
                self.part = None;
            } else {
                part.value.extend_from_slice(data);
            }
            return;
        }
        self.untyped_bytes += data.len();
        if self.untyped_bytes > MAX_UNTYPED {
            return;
        }
        part.value.extend_from_slice(data);
        let around = self.form(TEXT_HEADERS, b"").len();
        let size = MAX_PIECE.min(self.max_bytes.saturating_sub(around));
        if size < 2 {
            self.events.push(Event::Limit);
            self.part = None;
            return;
        }
        let Some(part) = self.part.as_mut().filter(|part| part.value.len() > size) else {
            return;
        };
        let value = std::mem::take(&mut part.value);
        let mut rest = &value[..];
        while rest.len() > size {
            self.give_text(&rest[..size]);
            rest = &rest[size / 2..];
        }
        if let Some(part) = self.part.as_mut() {
            part.value = rest.to_vec();
        }
    }

    fn end_part(&mut self) {
        let Some(part) = self.part.take() else {
            return;
        };
        if part.untyped && !part.value.is_empty() {
            self.give_text(&part.value);
        }
        // take() counts the headers too, but only when there is a value.
        if part.text && part.headers.len() > self.max_bytes {
            self.events.push(Event::Limit);
        } else if self.options.fields {
            self.give(self.form(&part.headers, if part.text { &part.value } else { b"" }));
        }
    }
}

const TEXT_HEADERS: &[u8] = b"Content-Disposition: form-data; name=\"file\"";

/// True when a header line ends in a CR or LF alone.
fn bare_line_end(headers: &[u8]) -> bool {
    headers.iter().enumerate().any(|(n, byte)| match byte {
        b'\r' => headers.get(n + 1) != Some(&b'\n'),
        b'\n' => n == 0 || headers[n - 1] != b'\r',
        _ => false,
    })
}

fn latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| char::from(*byte)).collect()
}

/// True when every parser takes the part for a file: one Content-Disposition, with a filename.
/// Headers that aren't UTF-8 are read byte by byte too. In UTF-8, that would only find spaces inside
/// letters: the second byte of some, such as an accented a, is a no-break space in Latin-1.
fn names_file(headers: &[u8]) -> bool {
    let named = |text: &str| matches!(disposition_lines(text)[..], [line] if is_file(line));
    match std::str::from_utf8(headers) {
        Ok(text) => named(text),
        Err(_) => named(&latin1(headers)) && named(&String::from_utf8_lossy(headers)),
    }
}

/// True when a part names its type. The last Content-Type wins in formidable, so none may be empty.
fn has_type(headers: &[u8]) -> bool {
    let text = latin1(headers).to_ascii_lowercase();
    let mut lines = text.split("\r\n").filter(|line| line.trim_start().starts_with("content-type")).peekable();
    lines.peek().is_some()
        && lines.all(|line| line.strip_prefix("content-type:").is_some_and(|value| !value.trim_matches([' ', '\t']).is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIELDS: Options = Options { fields: true, untyped: false, inspect: false };
    const SHAPE: Options = Options { fields: false, untyped: false, inspect: false };

    fn scan(body: &[u8], size: usize, max_bytes: usize, options: Options) -> Vec<Event> {
        let mut scanner = Scanner::new(b"b", max_bytes, options);
        let mut events: Vec<Event> = body.chunks(size).flat_map(|chunk| scanner.feed(chunk)).collect();
        events.extend(scanner.finish());
        events
    }

    fn part(headers: &str, value: &str) -> String {
        format!("--b\r\n{headers}\r\n\r\n{value}\r\n")
    }

    fn form(headers: &str, value: &str) -> Event {
        Event::Form(format!("{}--b--\r\n", part(headers, value)).into_bytes())
    }

    const TEXT: &str = "Content-Disposition: form-data; name=\"a\"";
    const FILE: &str = "Content-Disposition: form-data; name=\"f\"; filename=\"a.png\"";

    #[test]
    fn the_boundary_is_read_only_when_every_parser_agrees_on_it() {
        for (given, expected) in [
            ("multipart/form-data; boundary=abc", Some("abc")),
            ("multipart/form-data; Boundary=\"a b\"", None),
            ("multipart/form-data; boundary=\"a:b\"; charset=utf-8", Some("a:b")),
            ("multipart/form-data; boundary=a:b", None),
            ("multipart/form-data; boundary=a; boundary=b", None),
            ("multipart/form-data; boundary*=a", None),
            ("multipart/form-data; boundary*0=a; boundary=b", None),
            ("multipart/form-data; boundary=", None),
            ("multipart/form-data", None),
        ] {
            assert_eq!(boundary(given).as_deref(), expected.map(str::as_bytes), "{given}");
        }
    }

    #[test]
    fn each_part_is_given_however_the_body_is_split() {
        let body = part(TEXT, "one") + &part(FILE, "file bytes") + &part(TEXT, "two") + "--b--\r\n";
        for size in 1..=body.len() {
            assert_eq!(scan(body.as_bytes(), size, 1000, FIELDS), [form(TEXT, "one"), form(FILE, ""), form(TEXT, "two")], "{size}");
            assert_eq!(scan(body.as_bytes(), size, 1000, SHAPE), [], "{size}");
        }
    }

    #[test]
    fn a_shape_parsers_disagree_on_is_a_limit_and_ends_the_scan() {
        let ordinary = part(TEXT, "one");
        for body in [
            format!("x--b\r\n{ordinary}"),
            format!("{ordinary}--b--\r\n{ordinary}"),
            format!("{ordinary}--b \r\n{TEXT}\r\n\r\ntwo\r\n--b--\r\n"),
            format!("--b\r\n{TEXT}\nX: y\r\n\r\ntwo\r\n--b--\r\n"),
            format!("--b\r\n{TEXT}\rX: y\r\n\r\ntwo\r\n--b--\r\n"),
            format!("--b\r\nX: {}", "y".repeat(MAX_HEADERS + 1)),
        ] {
            for size in [1, 7, body.len()] {
                let events = scan(body.as_bytes(), size, 1000, SHAPE);
                assert_eq!(events, [Event::Limit], "{size} {}", &body[..body.len().min(80)]);
            }
        }
    }

    #[test]
    fn a_field_over_the_budget_is_a_limit_and_the_next_one_is_still_read() {
        let body = part(TEXT, &"x".repeat(500)) + &part(TEXT, "two") + "--b--\r\n";
        for size in [1, 64, body.len()] {
            assert_eq!(scan(body.as_bytes(), size, 200, FIELDS), [Event::Limit, form(TEXT, "two")], "{size}");
        }
        assert_eq!(scan((part(TEXT, "") + "--b--\r\n").as_bytes(), 9, 20, FIELDS), [Event::Limit]);
    }

    #[test]
    fn a_part_without_its_closing_boundary_is_given_at_the_end() {
        assert_eq!(scan(format!("--b\r\n{TEXT}\r\n\r\nleft open").as_bytes(), 9, 1000, FIELDS), [form(TEXT, "left open")]);
    }

    #[test]
    fn a_file_is_one_only_when_every_parser_says_so() {
        for (headers, file) in [
            (FILE.to_owned(), true),
            (format!("{FILE}\r\n{FILE}"), false),
            (TEXT.to_owned(), false),
            (format!("{TEXT}; filename=\"\""), false),
            (format!("{TEXT}; filename=\"\u{a0}\""), false),
            (format!("{TEXT}; filename=\"\u{e9}.png\""), true),
            (format!("{TEXT}; filename*=utf-8''a.png"), false),
            (format!("{FILE}; filename*=UTF-8''\u{c5}\u{e0}\u{5831}.pdf"), true),
            ("X: y".to_owned(), false),
        ] {
            assert_eq!(names_file(headers.as_bytes()), file, "{headers}");
        }
        assert!(!names_file(&[TEXT.as_bytes(), b"; filename=\"\xa0\""].concat()));
    }

    #[test]
    fn a_file_without_a_type_is_read_as_text_in_overlapping_pieces() {
        let untyped = Options { fields: false, untyped: true, inspect: false };
        let around = Scanner::new(b"b", 0, untyped).form(TEXT_HEADERS, b"").len();
        let value = |event: &Event| match event {
            Event::Form(form) => String::from_utf8(form[around - 9..form.len() - 9].to_vec()).unwrap(),
            Event::Limit => "limit".to_owned(),
        };
        let given = |headers: &str, content: &str, room| {
            scan((part(headers, content) + "--b--\r\n").as_bytes(), 1000, around + room, untyped).iter().map(value).collect::<Vec<_>>()
        };
        assert_eq!(given(FILE, "abcdefgh", 4), ["abcd", "cdef", "efgh"]);
        assert_eq!(given(FILE, "a\0\u{e9}b", 40), ["a   b"]);
        assert_eq!(given(FILE, "abc", 1), ["limit"]);
        assert!(given(&format!("{FILE}\r\nContent-Type: image/png"), "abc", 40).is_empty());
        assert_eq!(given(&format!("{FILE}\r\nContent-Type: image/png\r\nContent-Type: "), "abc", 40), ["abc"]);
        assert!(given(TEXT, "abc", 40).is_empty());
    }

    #[test]
    fn with_inspect_only_parts_with_a_finding_are_given() {
        let attack = "1' OR '1'='1";
        let body = part(TEXT, "one") + &part(TEXT, attack) + &part(TEXT, "two") + "--b--\r\n";
        assert_eq!(scan(body.as_bytes(), 1000, 1000, Options { inspect: true, ..FIELDS }), [form(TEXT, attack)]);
    }
}
