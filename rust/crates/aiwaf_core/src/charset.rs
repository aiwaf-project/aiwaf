//! Reads bodies in the East Asian character sets: Shift_JIS, EUC-JP, GBK, Big5 and EUC-KR.
//!
//! In these a character's second byte can look like an ASCII letter or backslash. An application
//! that decodes the body doesn't see that letter and one that reads its bytes does, so a body is
//! checked each way. Java's and PHP's BodyCharset do the same, with the same tables.

use encoding_rs::{BIG5, EUC_JP, EUC_KR, Encoding, GB18030, SHIFT_JIS};
use regex::Regex;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq)]
enum Family {
    ShiftJis,
    EucJp,
    Gbk,
    Big5,
    EucKr,
}

use Family::*;

impl Family {
    fn named(name: &str) -> Option<Family> {
        static NAMES: OnceLock<Vec<(Family, Regex)>> = OnceLock::new();
        NAMES
            .get_or_init(|| {
                [
                    (ShiftJis, r"(?:x[-_])?(?:s(?:hift)?[-_]?jis|ms[-_]?kanji|csshiftjis|(?:cs)?windows[-_]?31j|(?:cp|ms|(?:x[-_])?windows)[-_]?932)"),
                    (EucJp, r"(?:x[-_])?euc[-_]?jp(?:[-_]?(?:ms|win))?|ujis|cseucpkdfmtjapanese"),
                    (Gbk, r"(?:cs)?gb[-_]?2312(?:[-_]?80)?|(?:x[-_])?gbk|gb[-_]?18030(?:[-_]20[0-9]{2})?|euc[-_]?cn|(?:cp|ms|(?:x[-_])?windows)[-_]?936"),
                    (Big5, r"(?:cn[-_]|cs|x[-_]x[-_])?big[-_]?5(?:[-_]?(?:hkscs|eten|tw))?|(?:cp|ms|(?:x[-_])?windows)[-_]?950"),
                    (EucKr, r"(?:cs)?euc[-_]?kr|(?:cs)?ks[-_]?c[-_]?5601(?:[-_]?19(?:87|89))?|uhc|(?:cp|ms|(?:x[-_])?windows)[-_]?949"),
                ]
                .map(|(family, names)| (family, Regex::new(&format!("(?i)^(?:{names})$")).unwrap()))
                .into()
            })
            .iter()
            .find(|(_, names)| names.is_match(name.trim()))
            .map(|(family, _)| *family)
    }

    /// The widest decoder for it, and a character to stand for one that only some decoders know.
    fn decoder(self) -> (&'static Encoding, &'static [u8]) {
        match self {
            ShiftJis => (SHIFT_JIS, b"\x88\x9f"),
            EucJp => (EUC_JP, b""),
            Gbk => (GB18030, b"\xb0\xa1"),
            Big5 => (BIG5, b"\xa4\xa4"),
            EucKr => (EUC_KR, b"\xb0\xa1"),
        }
    }

    /// The length of the character past ASCII that `b` starts with, or None for a stray byte.
    fn length(self, b: &[u8]) -> Option<usize> {
        let at = |n: usize| b.get(n).copied().unwrap_or(0);
        let two = |valid: bool| valid.then_some(2);
        match (self, b[0]) {
            (ShiftJis, 0xa1..=0xdf) => Some(1),
            (ShiftJis, 0x81..=0x9f | 0xe0..=0xfc) => two(matches!(at(1), 0x40..=0x7e | 0x80..=0xfc)),
            (EucJp, 0x8f) => (matches!(at(1), 0xa1..=0xfe) && matches!(at(2), 0xa1..=0xfe)).then_some(3),
            (EucJp, 0x8e) => two(matches!(at(1), 0xa1..=0xdf)),
            (EucJp, 0xa1..=0xfe) => two(matches!(at(1), 0xa1..=0xfe)),
            (Gbk, 0x80) => Some(1),
            (Gbk, 0x81..=0xfe) => match at(1) {
                0x40..=0x7e | 0x80..=0xfe => Some(2),
                0x30..=0x39 => (matches!(at(2), 0x81..=0xfe) && at(3).is_ascii_digit()).then_some(4),
                _ => None,
            },
            (Big5, 0x81..=0xfe) => two(matches!(at(1), 0x40..=0x7e | 0xa1..=0xfe)),
            (EucKr, 0x81..=0xfe) => two(matches!(at(1), 0x41..=0x5a | 0x61..=0x7a | 0x81..=0xfe)),
            _ => None,
        }
    }

    /// True for a character with an ASCII second byte that every decoder knows.
    fn common(self, lead: u8, trail: u8) -> bool {
        match self {
            ShiftJis => match lead {
                0x81 | 0x83 | 0x89..=0x97 | 0x99..=0x9f | 0xe0..=0xea => true,
                0x82 => matches!(trail, 0x4f..=0x58 | 0x60..=0x79),
                0x84 => matches!(trail, 0x40..=0x60 | 0x70..=0x7e),
                0x98 => trail <= 0x72,
                _ => false,
            },
            EucJp => false,
            Gbk => match lead {
                0x81..=0xa0 | 0xa8 | 0xaa..=0xfd => true,
                0xa9 => matches!(trail, 0x40..=0x57 | 0x59 | 0x5a | 0x5c | 0x60..=0x7e),
                0xfe => trail <= 0x4f,
                _ => false,
            },
            Big5 => matches!(lead, 0xa1..=0xc7 | 0xc9..=0xf9),
            EucKr => lead <= 0xc5 || lead == 0xc6 && trail <= 0x52,
        }
    }

    /// Adds `raw` to each of three texts: decoded with every character known, with only the common
    /// ones, and with none, as some applications drop those they don't know. False when it isn't valid: decoders differ on whether a stray byte takes the next
    /// one with it.
    fn read(self, raw: &[u8], form: bool, [whole, narrow, bare]: &mut [String; 3]) -> bool {
        if raw.is_ascii() {
            for out in [whole, narrow, bare] {
                push(&String::from_utf8_lossy(raw), form, out);
            }
            return true;
        }
        let (encoding, mark) = self.decoder();
        let mut known: Vec<u8> = Vec::with_capacity(raw.len());
        let mut least: Vec<u8> = Vec::with_capacity(raw.len());
        let mut at = 0;
        while at < raw.len() {
            if raw[at] < 0x80 {
                known.push(raw[at]);
                least.push(raw[at]);
                at += 1;
                continue;
            }
            let Some(length) = self.length(&raw[at..]) else { return false };
            let character = &raw[at..at + length];
            at += length;
            if character[1..].iter().any(u8::is_ascii) && !(length == 2 && self.common(character[0], character[1])) {
                known.extend_from_slice(mark);
                for byte in character[1..].iter().filter(|b| b.is_ascii()) {
                    least.extend_from_slice(&[0xff, *byte]); // 0xFF is in none of them, so it reads as U+FFFD.
                }
            } else {
                known.extend_from_slice(character);
                least.extend_from_slice(character);
            }
        }
        // A character this decoder doesn't know may be a letter to another one.
        let (text, _) = encoding.decode_without_bom_handling(&known);
        let unknown = |c| matches!(c, '\u{fffd}' | '\u{e000}'..='\u{f8ff}');
        push(&text.replace(unknown, "\u{4e2d}"), form, whole);
        push(&encoding.decode_without_bom_handling(&least).0.replace(unknown, "\u{fffd}"), form, narrow);
        push(&raw.iter().filter(|b| b.is_ascii()).map(|b| *b as char).collect::<String>(), form, bare);
        true
    }
}

/// Adds text, with its ASCII characters escaped again when it's a form's name or value.
fn push(text: &str, form: bool, out: &mut String) {
    use std::fmt::Write;
    if !form {
        return out.push_str(text);
    }
    for c in text.chars() {
        if c.is_ascii_alphanumeric() || !c.is_ascii() {
            out.push(c);
        } else {
            let _ = write!(out, "%{:02X}", c as u32);
        }
    }
}

/// The character sets a header line names, each with whether it's an extended parameter.
fn charsets(line: &str) -> impl Iterator<Item = (bool, &str)> {
    static CHARSET: OnceLock<Regex> = OnceLock::new();
    CHARSET
        .get_or_init(|| Regex::new(r#"(?i)[;\s]charset(\*[^=;]*)?\s*=\s*(?:"([^"]*)"?|([^;]*))"#).unwrap())
        .captures_iter(line)
        .map(|c| (c.get(1).is_some(), c.get(2).or_else(|| c.get(3)).map_or("", |m| m.as_str())))
}

/// True for a character set in which every ASCII byte is that ASCII character, so a value reads the
/// same here as in an application that decodes it. In UTF-7 or EBCDIC an attack looks like
/// ordinary text here.
pub fn readable_charset(name: &str) -> bool {
    static NAMES: OnceLock<Regex> = OnceLock::new();
    NAMES
        .get_or_init(|| {
            Regex::new(concat!(
                r"(?i)^(?:utf[-_]?8|(?:us-)?ascii|iso[-_]?8859[-_]\d{1,2}|latin[-_]?1|(?:windows-|cp)125\d|koi8-[ru]",
                r"|(?:x[-_])?tis[-_]?620(?:[-_.]?25\d\d)?|(?:x[-_])?(?:windows|cp|ms|ibm)[-_]?874|macintosh",
                r"|(?:x[-_]?)?mac[-_]?(?:roman|cyrillic|ukrain(?:e|ian)|ce|centraleurope|latin2|greek|turkish|iceland(?:ic)?|croatian|romania(?:n)?|thai))?$"
            ))
            .unwrap()
        })
        .is_match(name.trim())
}

/// True when a form part's header line names a character set that can't be checked, as in
/// charset=utf-7.
pub fn unreadable_charset(line: &str) -> bool {
    charsets(line).any(|(extended, name)| extended || !readable_charset(name))
}

fn media(content_type: &str) -> String {
    content_type.split(';').next().unwrap_or_default().trim().to_ascii_lowercase()
}

/// True when a request's Content-Type names a character set its body can't be checked in. The
/// engine reads UTF-16 and UTF-32 itself, but not inside a form, and `readings` reads the East Asian
/// ones, but not inside a multipart form, whose files aren't text.
pub fn unreadable_content_type(content_type: &str) -> bool {
    let media = media(content_type);
    let multipart = media == "multipart/form-data";
    let form = multipart || media == "application/x-www-form-urlencoded";
    charsets(content_type).any(|(extended, name)| {
        let lower = name.trim().to_ascii_lowercase();
        let wide = ["utf-16", "utf-16le", "utf-16be", "utf-32", "utf-32le", "utf-32be"].contains(&lower.as_str());
        extended || !(readable_charset(name) || !form && wide || !multipart && Family::named(name).is_some())
    })
}

/// The ways an application may read a body whose Content-Type or XML declaration names one of these
/// character sets, as UTF-8. The body as it is comes first, then the decoded one. Only the body when
/// neither names one, and None when it can't be read reliably, as when it's still compressed.
pub fn readings(content_type: &str, body: &[u8], compressed: bool) -> Option<Vec<Vec<u8>>> {
    static XML: OnceLock<regex::bytes::Regex> = OnceLock::new();
    let mut named: Vec<Family> = charsets(content_type).filter_map(|(_, name)| Family::named(name)).collect();
    if compressed {
        return named.is_empty().then(|| vec![body.to_vec()]);
    }
    let xml = XML.get_or_init(|| {
        regex::bytes::Regex::new(r#"(?i-u)^((?:\s|\xef\xbb\xbf)*<\?xml\s[^>]*?encoding\s*=\s*["'])([^"'>]*)"#).unwrap()
    });
    let mut renamed = Vec::new();
    if let Some(declared) = xml.captures(&body[..body.len().min(1024)]) {
        if let Some(family) = Family::named(&String::from_utf8_lossy(&declared[2])) {
            named.push(family);
            renamed = [&declared[1], b"utf-8", &body[declared[0].len()..]].concat();
        }
    }
    let body = if renamed.is_empty() { body } else { &renamed };
    let Some(family) = named.first().copied() else { return Some(vec![body.to_vec()]) };
    if named.iter().any(|other| *other != family) {
        return None;
    }
    if body.is_ascii() && !body.contains(&b'%') {
        return Some(vec![body.to_vec()]);
    }
    let mut texts = [(); 3].map(|_| String::with_capacity(body.len() * 2));
    if media(content_type) == "application/x-www-form-urlencoded" {
        // A form's names and values are decoded one at a time, after their percent signs.
        for piece in body.split_inclusive(|b| matches!(b, b'&' | b'=')) {
            let (piece, end) = match piece.split_last() {
                Some((end @ (b'&' | b'='), piece)) => (piece, Some(*end as char)),
                _ => (piece, None),
            };
            if !family.read(&unquoted(piece), true, &mut texts) {
                return None;
            }
            texts.iter_mut().for_each(|text| text.extend(end));
        }
    } else if !family.read(body, false, &mut texts) {
        return None;
    }
    let mut views = vec![body.to_vec()];
    for (n, text) in texts.into_iter().enumerate() {
        if n == 0 || views.iter().all(|view| view != text.as_bytes()) {
            views.push(text.into_bytes());
        }
    }
    Some(views)
}

fn unquoted(piece: &[u8]) -> Vec<u8> {
    let digit = |at: usize| piece.get(at).and_then(|b| (*b as char).to_digit(16));
    let mut out = Vec::with_capacity(piece.len());
    let mut at = 0;
    while at < piece.len() {
        match (piece[at], digit(at + 1), digit(at + 2)) {
            (b'%', Some(high), Some(low)) => {
                out.push((high * 16 + low) as u8);
                at += 2;
            }
            (b'+', ..) => out.push(b' '),
            (byte, ..) => out.push(byte),
        }
        at += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(content_type: &str, body: &[u8]) -> Option<Vec<String>> {
        readings(content_type, body, false).map(|views| views.iter().map(|v| String::from_utf8_lossy(v).into_owned()).collect())
    }

    #[test]
    fn bodies_are_read_each_way() {
        // The second byte of the first character is a backslash; some decoders don't know the last one.
        assert_eq!(read("text/plain; charset=Shift_JIS", b"\x95\x5c'"), Some(vec!["\u{fffd}\\'".into(), "\u{8868}'".into(), "\\'".into()]));
        assert_eq!(read("text/plain; charset=sjis", b"\x87\x5c'").unwrap()[1..], ["\u{4e9c}'".to_owned(), "\u{fffd}\\'".into(), "\\'".into()]);
        assert_eq!(read("application/x-www-form-urlencoded; charset=gbk", b"a=%D5%5C%27+x&b").unwrap()[1], "a=\u{8aa0}%27%20x&b");
        assert_eq!(read("application/xml", b"<?xml version='1.0' encoding='big5'?>\xb3\x5c").unwrap()[1], "<?xml version='1.0' encoding='utf-8'?>\u{8a31}");
        assert_eq!(read("application/json; charset=utf-8", b"\xb3\x5c").unwrap().len(), 1);
        for (content_type, body) in [("a/b; charset=gbk", &b"\xb5'"[..]), ("a/b; charset=gbk; charset=big5", b"\xa4\xa4"), ("a/b; charset=euc-kr", b"\xff")] {
            assert_eq!(read(content_type, body), None, "{content_type}");
        }
        assert_eq!(readings("a/b; charset=gbk", b"\x1f\x8b", true), None);
    }

    #[test]
    fn content_types_that_cant_be_checked() {
        for (content_type, unreadable) in [
            ("application/json; charset=gbk", false),
            ("multipart/form-data; boundary=b; charset=gbk", true),
            ("application/json; charset=utf-16le", false),
            ("application/x-www-form-urlencoded; charset=utf-16le", true),
            ("application/json; charset=x-mac-cyrillic", false),
            ("application/json; charset=x-mac-symbol", true),
            ("application/json; charset*=utf-8''utf-8", true),
        ] {
            assert_eq!(unreadable_content_type(content_type), unreadable, "{content_type}");
        }
    }
}
