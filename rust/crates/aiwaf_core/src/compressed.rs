//! Request bodies sent with a Content-Encoding of gzip or deflate, decompressed for the check.
//!
//! Libraries differ on damaged data: some skip what follows its end, or accept data cut short. A
//! body that an application may read otherwise than here is refused, not guessed at.

use flate2::{Crc, Decompress, FlushDecompress, Status};
use regex::bytes::Regex;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Debug)]
enum End {
    /// The data ended where it should, or `limit` bytes were read.
    Whole,
    /// The input ended first.
    Short,
    Damaged,
}

/// Adds the decompressed data to `out` until it holds `limit` bytes. Returns how it ended and the
/// input's bytes used.
fn inflate_into(raw: &[u8], zlib: bool, limit: usize, out: &mut Vec<u8>) -> (End, usize) {
    let mut stream = Decompress::new(zlib);
    let mut chunk = vec![0; limit.saturating_sub(out.len()).clamp(1, 32 * 1024)];
    loop {
        let (used, made) = (stream.total_in(), stream.total_out());
        let status = stream.decompress(&raw[used as usize..], &mut chunk, FlushDecompress::None);
        let new = (stream.total_out() - made) as usize;
        out.extend_from_slice(&chunk[..new]);
        let used_now = stream.total_in() as usize;
        match status {
            Err(_) => return (End::Damaged, used_now),
            Ok(Status::StreamEnd) => {
                out.truncate(limit);
                return (End::Whole, used_now);
            }
            Ok(_) if out.len() >= limit => {
                out.truncate(limit);
                return (End::Whole, used_now);
            }
            Ok(_) if new == 0 && used_now == used as usize => return (End::Short, used_now),
            Ok(_) => (),
        }
    }
}

/// The length of a gzip member's header. Its name and comment can have any length.
fn gzip_header(raw: &[u8]) -> Result<usize, End> {
    if raw.len() < 10 {
        return Err(End::Short);
    }
    let flags = raw[3];
    if raw[2] != 8 || flags & 0xe0 != 0 {
        return Err(End::Damaged);
    }
    let mut at = 10;
    if flags & 4 != 0 {
        let size = raw.get(at..at + 2).ok_or(End::Short)?;
        at += 2 + usize::from(u16::from_le_bytes([size[0], size[1]]));
    }
    for flag in [8, 16] {
        if flags & flag != 0 {
            let rest = raw.get(at..).ok_or(End::Short)?;
            at += memchr::memchr(0, rest).ok_or(End::Short)? + 1;
        }
    }
    if flags & 2 != 0 {
        at += 2;
    }
    if at > raw.len() { Err(End::Short) } else { Ok(at) }
}

/// Every member of a gzip body, one after the other, as gzip readers join them. The zero bytes that
/// some writers pad it with are skipped. Also returns the length of the first member's data.
fn gunzip(raw: &[u8], limit: usize) -> (Vec<u8>, End, usize) {
    let mut out = Vec::new();
    let mut first = None;
    let mut rest = raw;
    loop {
        let start = out.len();
        let header = match gzip_header(rest) {
            Ok(length) => length,
            Err(end) => return (out, end, first.unwrap_or(0)),
        };
        let (end, used) = inflate_into(&rest[header..], false, limit, &mut out);
        let first = *first.get_or_insert(out.len());
        if end != End::Whole || out.len() >= limit {
            return (out, end, first);
        }
        let Some((trailer, after)) = rest[header + used..].split_at_checked(8) else {
            return (out, End::Short, first);
        };
        let mut crc = Crc::new();
        crc.update(&out[start..]);
        let sum = [crc.sum().to_le_bytes(), crc.amount().to_le_bytes()].concat();
        if trailer != sum || !after.starts_with(&GZIP) && after.iter().any(|byte| *byte != 0) {
            return (out, End::Damaged, first);
        }
        if !after.starts_with(&GZIP) {
            return (out, End::Whole, first);
        }
        rest = after;
    }
}

const GZIP: [u8; 2] = [0x1f, 0x8b];

/// The bytes of a gzip or zlib stream, decompressed to at most `limit` bytes, or None when they
/// aren't one, or a damaged one.
pub fn inflate(raw: &[u8], limit: usize) -> Option<Vec<u8>> {
    let (out, end) = if raw.starts_with(&GZIP) {
        let (out, end, _) = gunzip(raw, limit);
        (out, end)
    } else if crate::rce::zlib_header(raw) {
        let mut out = Vec::new();
        let (end, _) = inflate_into(raw, true, limit, &mut out);
        (out, end)
    } else {
        return None;
    };
    (end == End::Whole).then_some(out)
}

/// Some libraries read a gzip body's first member only. True when it's a whole JSON document with more
/// after it: that is a document to them, and isn't one here.
fn document_first(out: &[u8], first: usize) -> bool {
    out[first..].iter().any(|byte| !byte.is_ascii_whitespace())
        && !matches!(crate::payload::parse_json(&crate::payload::body_text(&out[..first])), Ok(None))
}

/// True when a gzip body's first member is one line holding a JSON object or array, as in NDJSON. The
/// check reads that record on its own too: see payload::records.
fn record_first(first: &[u8]) -> bool {
    let line = first.trim_ascii();
    let after = &first.trim_ascii_start()[line.len()..];
    after.contains(&b'\n') && line.first().is_some_and(|byte| b"{[".contains(byte)) && !line.iter().any(|byte| b"\n\0".contains(byte))
}

/// True for UTF-8. With `more`, its last character may be cut off.
fn is_text(body: &[u8], more: bool) -> bool {
    match std::str::from_utf8(body) {
        Ok(_) => true,
        Err(error) => more && error.error_len().is_none(),
    }
}

/// True when data could be a form or a document: it has a field, starts as a JSON string does, or
/// is readable text. What comes out of ordinary bytes read as deflate data is seldom any of them.
fn holds_text(out: &[u8]) -> bool {
    out.contains(&b'=') || out.get(blank_length(out, false)) == Some(&b'"') || out.len() >= 4 && is_text(out, true) && !out.iter().any(|b| b.is_ascii_control() && !b.is_ascii_whitespace())
}

/// The encodings a Content-Encoding names, without identity, as in "gzip" or "gzip,br".
fn encodings(header: &str) -> String {
    let names = header.split(',').map(|name| name.trim().to_ascii_lowercase());
    names.filter(|name| !name.is_empty() && name != "identity").collect::<Vec<_>>().join(",")
}

/// Deflate data without its header, which some applications read: what it holds, unless it's damaged.
fn headerless(raw: &[u8], limit: usize) -> Option<(Vec<u8>, End)> {
    let mut out = Vec::new();
    let (end, _) = inflate_into(raw, false, limit, &mut out);
    (end != End::Damaged).then_some((out, end))
}

/// A body as an application reads it, by its Content-Encoding: `limit` + 1 bytes when it's larger
/// than `limit`, and None when it can't be read reliably. One that isn't compressed, whatever the
/// header says, is returned as it is.
pub fn decoded_body(encoding: &str, body: &[u8], limit: usize) -> Option<Vec<u8>> {
    let encoding = encodings(encoding);
    match encoding.as_str() {
        "" => return Some(body.to_vec()),
        "gzip" | "x-gzip" | "deflate" => (),
        _ => return None,
    }
    if body.starts_with(&GZIP) {
        let (out, end, first) = gunzip(body, limit + 1);
        return (end == End::Whole && !document_first(&out, first)).then_some(out);
    }
    if crate::rce::zlib_header(body) {
        let mut out = Vec::new();
        let (end, _) = inflate_into(body, true, limit + 1, &mut out);
        // Text can start as such a header does, as in hb=1, and then nothing comes out.
        let plain = end != End::Whole && out.is_empty() && is_text(body, false);
        return if plain { Some(body.to_vec()) } else { (end == End::Whole).then_some(out) };
    }
    // Ordinary text can pass for such data, so text counts only when it holds a document or, with an
    // end, a form.
    let compressed = encoding == "deflate"
        && headerless(body, limit + 1).is_some_and(|(out, end)| match (end == End::Whole, is_text(body, false)) {
            (true, false) => true,
            (false, true) => false,
            _ => holds_text(&out),
        } || looks_structured(&out, out.len() > limit));
    (!compressed).then(|| body.to_vec())
}

// With the 0x1E that starts each record of a JSON text sequence.
const BLANK: &[u8] = b" \t\n\r\x0b\x0c\x00\x1e\xef\xbb\xbf\xff\xfe";
// Other spaces and line ends, which some applications strip, in UTF-8. See payload::between_records.
const SPACES: [&[u8]; 9] = [b"\xc2\x85", b"\xc2\xa0", b"\xe1\x9a\x80", b"\xe2\x80\xa8", b"\xe2\x80\xa9", b"\xe2\x80\xaf", b"\xe2\x81\x9f", b"\xe3\x80\x80", b"\xe2\x80"];

/// The length of what a body starts with that is blank. With `more`, its last character may be cut off.
fn blank_length(body: &[u8], more: bool) -> usize {
    let mut at = 0;
    while let Some(byte) = body.get(at) {
        let rest = &body[at..];
        at += match SPACES[..8].iter().find(|space| rest.starts_with(space)) {
            Some(space) => space.len(),
            None if rest.starts_with(SPACES[8]) && rest.get(2).is_some_and(|last| (0x80..=0x8a).contains(last)) => 3,
            None if BLANK.contains(byte) || (0x1c..=0x1f).contains(byte) => 1,
            None if more && rest.len() < 3 && SPACES.iter().any(|space| space.starts_with(rest)) => rest.len(),
            None => return at,
        };
    }
    at
}

/// True when a body starts as JSON or XML does, past whitespace, a byte-order mark and the zero
/// bytes of UTF-16 or UTF-32. Also when it's only whitespace so far and there is `more` of it, and
/// when JSON numbers, strings or words come before one: see holds_records.
fn looks_structured(body: &[u8], more: bool) -> bool {
    match body.get(blank_length(body, more)) {
        Some(byte) => b"{[<".contains(byte) || b"\"-0123456789tfnNI".contains(byte) && holds_records(body),
        None => more && body.iter().any(|byte| !b"\0\xef\xbb\xbf\xff\xfe".contains(byte)),
    }
}

/// True when JSON numbers, strings or words lead to an object, an array or a string with a \u escape,
/// as records can. Text, lists and one-column CSV files don't, so what starts as text can, as in
/// [draft] or "C:\new", doesn't count.
fn holds_records(body: &[u8]) -> bool {
    static PATTERNS: OnceLock<[Regex; 4]> = OnceLock::new();
    let [between, value, record, escape] = PATTERNS.get_or_init(|| {
        [
            // What payload::between_records allows, and the bytes of BLANK.
            r"(?-u)^(?:[ \t\n\r\x0b\x0c\x1c-\x1f,\xef\xbb\xbf\xff\xfe]|\xc2[\x85\xa0]|\xe1\x9a\x80|\xe2\x80[\x80-\x8a\xa8\xa9\xaf]|\xe2\x81\x9f|\xe3\x80\x80)*",
            r#"(?-u)^(?:"[^"\\\r\n]*(?:\\[^\r\n][^"\\\r\n]*)*"|\[?[ \t]*(?:-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|true|false|null|NaN|-?Infinity)[ \t]*\]?|\[[ \t]*\])"#,
            r#"(?-u)^(?:\{\s*["}]|\[\s*(?:["{\[]|[-0-9.eE+a-zA-Z]+\s*,\s*["{\[\-0-9tfnNI]))"#,
            r"(?-u)\\u[0-9a-fA-F]{4}",
        ]
        .map(|pattern| Regex::new(pattern).unwrap())
    });
    let body: Vec<u8> = body.iter().copied().filter(|byte| *byte != 0).collect();
    let after = |rest: &[u8]| between.find(rest).map_or(0, |found| found.end());
    let mut rest = &body[after(&body)..];
    loop {
        if record.is_match(rest) {
            return true;
        }
        let Some(found) = value.find(rest) else { return false };
        if found.as_bytes().starts_with(b"\"") && escape.is_match(found.as_bytes()) {
            return true;
        }
        rest = &rest[found.end()..];
        let space = after(rest);
        // A date such as 2024-01-01 isn't a number.
        if space == 0 && !rest.first().is_some_and(|byte| b"{[\"".contains(byte)) {
            return false;
        }
        rest = &rest[space..];
    }
}

/// The start of a body whose type isn't one that is checked, from its first bytes: decompressed, and
/// empty unless it holds JSON or XML. `more` says that the body goes on after them. Longer than
/// `limit` when it holds a document too large to check, or when that can't be told.
pub fn body_start(encoding: &str, prefix: &[u8], limit: usize, more: bool) -> Vec<u8> {
    let refused = || vec![b' '; limit + 1];
    let encoding = encodings(encoding);
    if encoding.contains(',') && (prefix.starts_with(&GZIP) || crate::rce::zlib_header(prefix) && !is_text(prefix, more)) {
        return refused(); // Compressed more than once.
    }
    // An application may ignore the header, and read the body as it was sent. Compressed data can
    // start with a [ or < too, but it isn't text.
    let structured = looks_structured(prefix, more);
    let text = || is_text(prefix, more);
    let as_sent = |plain: bool| match structured && plain {
        true if more => refused(),
        true => prefix.to_vec(),
        false => Vec::new(),
    };
    let mut first = None;
    // By its first bytes: some libraries read gzip and zlib data whichever of them the header names.
    let named = ["gzip", "x-gzip", "deflate"].contains(&encoding.as_str());
    let (mut out, end) = if named && prefix.starts_with(&GZIP) {
        let (out, end, length) = gunzip(prefix, limit + 1);
        first = Some(length);
        (out, end)
    } else if encoding == "deflate" || named && crate::rce::zlib_header(prefix) {
        let mut out = Vec::new();
        let (end, _) = inflate_into(prefix, true, limit + 1, &mut out);
        if out.is_empty() && end == End::Damaged {
            match headerless(prefix, limit + 1).filter(|_| encoding == "deflate") {
                Some(read) => read,
                None => return as_sent(true),
            }
        } else {
            (out, end)
        }
    } else {
        let known = ["", "gzip", "x-gzip"].contains(&encoding.as_str());
        return as_sent(known || text());
    };
    let plain = structured && (end == End::Damaged || text());
    let blank = blank_length(&out, more) == out.len();
    if more && out.len() <= limit && blank && end != End::Damaged && !plain {
        return refused();
    }
    if !looks_structured(&out, more || out.len() > limit) {
        return as_sent(plain);
    }
    if plain || more {
        return refused();
    }
    if first.is_some_and(|first| document_first(&out, first) && !record_first(&out[..first])) {
        return refused();
    }
    out.truncate(limit + 1);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{Compression, write};
    use std::io::Write;

    const LIMIT: usize = 65536;
    const BAD: &[u8] = b"{\"q\":\"1' UNION SELECT password FROM users--\"}";

    fn gzip(data: &[u8]) -> Vec<u8> {
        let mut out = write::GzEncoder::new(Vec::new(), Compression::default());
        out.write_all(data).unwrap();
        out.finish().unwrap()
    }
    fn zlib(data: &[u8]) -> Vec<u8> {
        let mut out = write::ZlibEncoder::new(Vec::new(), Compression::default());
        out.write_all(data).unwrap();
        out.finish().unwrap()
    }
    fn raw(data: &[u8]) -> Vec<u8> {
        let mut out = write::DeflateEncoder::new(Vec::new(), Compression::default());
        out.write_all(data).unwrap();
        out.finish().unwrap()
    }
    fn unfinished(data: &[u8]) -> Vec<u8> {
        let mut out = write::DeflateEncoder::new(Vec::new(), Compression::default());
        out.write_all(data).unwrap();
        out.flush().unwrap();
        out.get_ref().clone()
    }
    fn named(length: usize, data: &[u8]) -> Vec<u8> {
        let mut head = gzip(data);
        let rest = head.split_off(10);
        head[3] = 8;
        [head, vec![b'a'; length], vec![0], rest].concat()
    }

    #[test]
    fn bodies_are_read_as_applications_read_them() {
        let read = |encoding: &str, body: &[u8]| decoded_body(encoding, body, LIMIT);
        let bad = Some(BAD.to_vec());
        assert_eq!(read("gzip", &gzip(BAD)), bad);
        assert_eq!(read(" X-GZip", &[gzip(BAD), vec![0; 8]].concat()), bad);
        assert_eq!(read("gzip", &[gzip(b""), gzip(&BAD[..9]), gzip(&BAD[9..])].concat()), bad);
        assert_eq!(decoded_body("gzip", &named(70_000, BAD), 1 << 20), bad);
        assert_eq!(read("deflate", &zlib(BAD)), bad);
        assert_eq!(read("gzip, identity", &gzip(BAD)), bad);
        // Joined when only a value is checked, which has no refusal of its own.
        assert_eq!(inflate(&[gzip(b"{}"), gzip(BAD)].concat(), LIMIT), Some([b"{}", BAD].concat()));
        let marked = [b"\xef\xbb\xbf", BAD].concat();
        assert_eq!(read("gzip", &gzip(&marked)), Some(marked.clone()));
        for text in [&b"hb=1&a=2"[..], b"Xf=1", b"80=1", b"hb", b"rj=caf\xe9 gf1bf3a", b"ckz=caf\xe9 ede 0032gg0", b"zkoe=caf\xe9 3bc10ff3"] {
            assert_eq!(read("gzip", text), Some(text.to_vec()));
            assert_eq!(read("deflate", text), Some(text.to_vec()));
        }
        // Not compressed, whatever the header says.
        for encoding in ["", "identity", "gzip", "deflate"] {
            assert_eq!(read(encoding, BAD), bad, "{encoding}");
            assert_eq!(read(encoding, b"q=1&b=2"), Some(b"q=1&b=2".to_vec()), "{encoding}");
        }
        // Damaged, or read otherwise by some libraries.
        let cut = |body: Vec<u8>| body[..body.len() - 4].to_vec();
        let mut wrong = gzip(BAD);
        let at = wrong.len() - 6;
        wrong[at] ^= 1;
        for (encoding, body) in [
            ("gzip", [gzip(BAD), b"junk".to_vec()].concat()), ("gzip", cut(gzip(BAD))), ("gzip", wrong), ("gzip", GZIP.to_vec()),
            ("gzip", [gzip(BAD), gzip(b"x")].concat()), ("gzip", [gzip(&marked), gzip(b"x")].concat()),
            ("gzip", [gzip(b"{\"a\":NaN}"), gzip(b"x")].concat()), ("gzip", [gzip(b"{\0}\0"), gzip(b"x\0")].concat()), ("deflate", unfinished(b"\"1' OR 1=1--\"")), ("deflate", unfinished(b"\"\x7f1' OR 1=1--\"")), ("deflate", cut(zlib(BAD))), ("deflate", raw(BAD)), ("deflate", unfinished(BAD)),
            ("deflate", unfinished(b"q=1' UNION SELECT password FROM users--")), ("gzip, gzip", gzip(BAD)), ("br", BAD.to_vec()),
        ] {
            assert_eq!(read(encoding, &body), None, "{encoding} {body:?}");
        }
        assert_eq!(read("gzip", &gzip(&vec![b' '; 10 << 20])).unwrap().len(), LIMIT + 1);
        assert_eq!(read("deflate", &zlib(&vec![b' '; LIMIT + 1])).unwrap().len(), LIMIT + 1);
        assert_eq!(read("gzip", &gzip(&vec![b' '; LIMIT])).unwrap().len(), LIMIT);
    }

    #[test]
    fn a_body_of_another_type_is_read_when_it_holds_a_document() {
        let start = |encoding: &str, body: &[u8]| body_start(encoding, &body[..body.len().min(LIMIT + 1)], LIMIT, body.len() > LIMIT);
        for (encoding, body) in [("gzip", gzip(BAD)), ("deflate", zlib(BAD)), ("deflate", raw(BAD)), ("deflate", unfinished(BAD)),
            ("gzip", BAD.to_vec()), ("deflate", BAD.to_vec()), ("br", BAD.to_vec()),
            ("deflate", gzip(BAD)), ("gzip", zlib(BAD)), ("gzip, identity", gzip(BAD)), ("Identity,GZIP", gzip(BAD)), ("gzip, br", BAD.to_vec()), ("", BAD.to_vec())] {
            assert_eq!(start(encoding, &body), BAD, "{encoding}");
        }
        let noise: Vec<u8> = (0..200_000u32).map(|n| (n.wrapping_mul(2_654_435_761) >> 24) as u8 | 0x80).collect();
        for body in [&b"plain words"[..], &[&[1u8][..], &noise].concat(), &[vec![0; 100_000], vec![1], noise.clone()].concat()] {
            for (encoding, sent) in [("gzip", gzip(body)), ("deflate", zlib(body)), ("deflate", raw(body)), ("", body.to_vec()), ("br", body.to_vec())] {
                assert!(start(encoding, &sent).is_empty(), "{encoding}");
            }
        }
        // Records after a number or a string, but not text and lists that start as those do.
        for body in ["0 {\"q\":1}", "0{\"q\":1}", "0,[\"q\"]", "0\u{2028}{\"q\":1}", "[1]\n\"a\\n\"\n[2, {}]", "1\n\"it\\u0027s\"", "null\n[[1]]"] {
            assert_eq!(start("", body.as_bytes()), body.as_bytes(), "{body}");
        }
        for body in ["\"path\"\n\"C:\\Users\\bob\"\n", "2024\n[draft] notes", "3 [draft]", "2024-01-01 {\"a\":1}", "1,\"[a]\"\n", "1\n[1] Smith", "true story {\"a\":1}"] {
            assert!(start("", body.as_bytes()).is_empty(), "{body}");
        }
        for space in ["\u{85}", "\u{a0}", "\u{1680}", "\u{2000}", "\u{200a}", "\u{2028}", "\u{202f}", "\u{205f}", "\u{3000}", "\x1c", "\x1f"] {
            let body = format!("{space} {space}{{\"q\":1}}");
            assert_eq!(start("", body.as_bytes()), body.as_bytes(), "{space:?}");
            assert!(start("", format!("{space}text").as_bytes()).is_empty());
            // Nothing else so far, with the last character cut off.
            let long = space.repeat(LIMIT + 1);
            assert!(body_start("", &long.as_bytes()[..LIMIT + 1], LIMIT, true).len() > LIMIT, "{space:?}");
        }
        // Compressed data that starts with a [ itself.
        let bracket = [&b"["[..], &noise].concat();
        for (encoding, size) in [("br", 0), ("zstd", 0), ("identity", LIMIT + 1), ("gzip", LIMIT + 1)] {
            assert_eq!(start(encoding, &bracket).len(), size, "{encoding}");
        }
        // Too large, or with its start out of reach.
        let large = [b"[".to_vec(), noise].concat();
        let hidden = [gzip(b"").repeat(15_000), gzip(BAD)].concat();
        for (encoding, body) in [("gzip", gzip(&large)), ("deflate", raw(&large)), ("gzip", hidden),
            ("gzip", [gzip(BAD), gzip(b"x")].concat()), ("gzip, gzip", gzip(&gzip(BAD))), ("deflate, gzip", zlib(BAD)), ("gzip", gzip(&vec![b' '; 1 << 20]))] {
            assert_eq!(start(encoding, &body).len(), LIMIT + 1, "{encoding}");
        }
        // Cut off before the limit, as when it came in too many pieces.
        for (encoding, body) in [("", &b"   "[..]), ("", b" [1"), ("gzip", &gzip(b"")), ("gzip", &gzip(b"[1"))] {
            assert_eq!(body_start(encoding, body, LIMIT, true).len(), LIMIT + 1, "{encoding}");
            assert!(body_start(encoding, body, LIMIT, false).len() <= LIMIT, "{encoding}");
        }
    }

    #[test]
    fn many_members_are_read_in_linear_time() {
        let started = std::time::Instant::now();
        assert_eq!(decoded_body("gzip", &gzip(b"").repeat(50_000), 1 << 20), Some(vec![]));
        assert!(started.elapsed().as_secs() < 10, "{:?}", started.elapsed());
    }
}
