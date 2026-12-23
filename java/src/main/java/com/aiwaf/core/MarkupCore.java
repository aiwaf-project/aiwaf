package com.aiwaf.core;

import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Reads XML and HTML for the payload check, as aiwaf-rust's payload::markup_values does. */
final class MarkupCore {
    private static final Pattern READABLE = Pattern.compile(
            "(?:utf[-_]?8|(?:us-)?ascii|iso[-_]?8859[-_]\\d{1,2}|latin[-_]?1|(?:windows-|cp)125\\d|koi8-[ru]"
            + "|(?:x[-_])?tis[-_]?620(?:[-_.]?25\\d\\d)?|(?:x[-_])?(?:windows|cp|ms|ibm)[-_]?874|macintosh|(?:x[-_]?)?mac[-_]?(?:roman|cyrillic|ukrain(?:e|ian)|ce|centraleurope|latin2|greek|turkish|iceland(?:ic)?|croatian|romania(?:n)?|thai))?", Pattern.CASE_INSENSITIVE);
    private static final Pattern CHARSET = Pattern.compile("[;\\s]charset(\\*[^=;]*)?\\s*=\\s*(?:\"([^\"]*)\"?|([^;]*))", Pattern.CASE_INSENSITIVE);
    private static final Pattern DOCTYPE = Pattern.compile("<!DOCTYPE", Pattern.CASE_INSENSITIVE);
    private static final Pattern ENTITY = Pattern.compile("<!ENTITY", Pattern.CASE_INSENSITIVE);
    private static final Pattern ENCODING = Pattern.compile("^<\\?xml\\s[^>]*?encoding\\s*=\\s*[\"']([^\"'>]*)", Pattern.CASE_INSENSITIVE);
    private static final Pattern REFERENCE = Pattern.compile("&(?:#(\\d{1,16})|#[xX]([0-9a-fA-F]{1,16})|(lt|gt|amp|quot|apos));?");
    private static final Pattern EXPRESSION = Pattern.compile(
            "[=(<>;|&]|(?:^|[^\\w-])(?:select|values|like|is|in|between|into)\\b|^\\W*(?:or|and|xor|not)\\b", Pattern.CASE_INSENSITIVE);
    private static final Set<String> UNICODE = Set.of("utf-16", "utf-16le", "utf-16be", "utf-32", "utf-32le", "utf-32be");

    private MarkupCore() {}

    /**
     * True when a Content-Type names a character set in which ASCII isn't itself, as in UTF-7 or
     * EBCDIC, so an attack looks like ordinary text. JSON and XML may also be UTF-16 or UTF-32.
     */
    static boolean unreadableCharset(String contentType, boolean unicode) {
        Matcher matcher = CHARSET.matcher(contentType == null ? "" : contentType);
        while (matcher.find()) {
            String name = (matcher.group(2) != null ? matcher.group(2) : matcher.group(3)).trim();
            // BodyCharset reads these, but not in a multipart form's text part.
            if (unicode && matcher.group(1) == null && BodyCharset.known(name)) continue;
            if (matcher.group(1) != null || !READABLE.matcher(name).matches() && !(unicode && UNICODE.contains(name.toLowerCase(java.util.Locale.ROOT)))) return true;
        }
        return false;
    }

    /** The character sets a Content-Type names. */
    static java.util.List<String> charsets(String contentType) {
        return CHARSET.matcher(contentType == null ? "" : contentType).results()
                .map(match -> (match.group(2) != null ? match.group(2) : match.group(3)).trim()).toList();
    }

    /** True for an XML document that defines its own entities, or names such a character set. */
    static boolean unreadableXml(String text) {
        String start = start(text.replace("\ufffd", "")); // Some applications drop bytes that aren't UTF-8.
        if (!start.startsWith("<")) return false;
        // Two searches, not one pattern with .* between them, which takes quadratic time on repeated DOCTYPEs.
        Matcher doctype = DOCTYPE.matcher(start);
        if (doctype.find() && ENTITY.matcher(start).find(doctype.end())) return true;
        Matcher matcher = ENCODING.matcher(start);
        return matcher.find() && !READABLE.matcher(matcher.group(1).trim()).matches()
                && !UNICODE.contains(matcher.group(1).trim().toLowerCase(java.util.Locale.ROOT));
    }

    /** Text without its leading whitespace and byte-order mark. */
    static String start(String text) {
        int at = 0;
        while (at < text.length() && (Character.isWhitespace(text.charAt(at)) || text.charAt(at) == '\ufeff')) at++;
        return text.substring(at);
    }

    /** The character set of UTF-16 or UTF-32 bytes, told by their mark or zero bytes as JSON parsers do, or null. */
    static Charset unicode(byte[] b) {
        if (b.length < 2) return null;
        int first = b[0] & 0xff;
        int second = b[1] & 0xff;
        if (b.length >= 4) {
            if (first == 0xff && second == 0xfe && b[2] == 0 && b[3] == 0 || first != 0 && second == 0 && b[2] == 0 && b[3] == 0) return Charset.forName("UTF-32LE");
            if (first == 0 && second == 0) return Charset.forName("UTF-32BE");
        }
        if (first == 0xff && second == 0xfe || first != 0 && second == 0) return StandardCharsets.UTF_16LE;
        if (first == 0xfe && second == 0xff || first == 0) return StandardCharsets.UTF_16BE;
        return null;
    }

    static String resolved(String text) {
        if (text.indexOf('&') < 0) return text;
        return REFERENCE.matcher(text).replaceAll(match -> {
            String value;
            if (match.group(3) != null) {
                value = switch (match.group(3)) { case "lt" -> "<"; case "gt" -> ">"; case "amp" -> "&"; case "quot" -> "\""; default -> "'"; };
            } else {
                long code = match.group(1) != null ? Long.parseLong(match.group(1)) : Long.parseLong(match.group(2), 16);
                value = code >= 0 && code <= Character.MAX_CODE_POINT ? Character.toString((int) code) : "\ufffd";
            }
            return Matcher.quoteReplacement(value);
        });
    }

    /**
     * The values of text that starts with markup: each attribute value, each comment, and the text
     * between tags, joined across comments and CDATA sections. Whatever isn't a well-formed tag is
     * text, so an attack after or inside tags is a value too. Null when there is no markup.
     */
    static List<String> values(String text) {
        List<String> values = new ArrayList<>();
        return collect(text, false, values) ? values : null;
    }

    private static void push(List<String> values, String value) {
        value = value.trim();
        // A short plain word or number can't be an attack.
        if (value.length() < 16 && value.chars().allMatch(c -> c < 128 && (Character.isLetterOrDigit(c) || " _.:#".indexOf(c) >= 0))) return;
        values.add(value);
    }

    private static void flush(StringBuilder run, StringBuilder plain, List<String> values) {
        push(values, run.toString());
        if (!run.toString().contentEquals(plain)) push(values, plain.toString());
        run.setLength(0);
        plain.setLength(0);
    }

    private static boolean collect(String text, boolean inner, List<String> values) {
        StringBuilder run = new StringBuilder();
        StringBuilder plain = new StringBuilder();
        long[] steps = {0};
        int from = 0;
        int at = 0;
        boolean found = false;
        while (true) {
            int open = text.indexOf('<', at);
            // Bounded, for text made of tags that never end.
            if (open < 0 || steps[0] > 16L * text.length()) break;
            int end = -1;
            boolean cdata = text.startsWith("<![CDATA[", open);
            if (cdata || text.startsWith("<!--", open)) {
                int start = open + (cdata ? 9 : 4);
                int close = text.indexOf(cdata ? "]]>" : "-->", start);
                steps[0] += close < 0 ? text.length() - open : 64;
                if (close >= 0) {
                    run.append(resolved(text.substring(from, open)));
                    plain.append(text, from, open);
                    String content = text.substring(start, close);
                    if (cdata) {
                        run.append(content);
                        plain.append(content);
                    } else if (inner || !collect(content, true, values)) {
                        push(values, content);
                    }
                    end = close + 3;
                }
            } else {
                List<int[]> attributes = new ArrayList<>();
                end = tag(text, open, steps, attributes);
                if (end >= 0) {
                    run.append(resolved(text.substring(from, open)));
                    plain.append(text, from, open);
                    // An instruction, such as <?xml version="1.0"?>, doesn't end the text around it.
                    if (text.charAt(open + 1) != '?') flush(run, plain, values);
                    for (int[] range : attributes) {
                        boolean quoted = "\"'".indexOf(text.charAt(range[0])) >= 0;
                        String value = text.substring(range[0] + (quoted ? 1 : 0), range[1]);
                        push(values, value);
                        String clean = resolved(value);
                        if (!clean.equals(value)) push(values, clean);
                        // With its opening quote, which ends a quoted string the whole text is put in.
                        // Only with something an attack needs there: name="Union of the Comoros" is ordinary.
                        if (quoted && value.length() > 3 && EXPRESSION.matcher(value).find()) push(values, text.substring(range[0], range[1]));
                        // And with both, for a condition that needs the two, as in '=id='.
                        if (quoted && EXPRESSION.matcher(value).find()) push(values, text.substring(range[0], range[1] + 1));
                    }
                }
            }
            if (end >= 0) {
                found = true;
                from = end;
                at = end;
            } else {
                at = open + 1;
            }
        }
        if (found) {
            run.append(resolved(text.substring(from)));
            plain.append(text, from, text.length());
            flush(run, plain, values);
        }
        return found;
    }

    private static boolean space(String text, int i) {
        return i < text.length() && " \t\n\r\f".indexOf(text.charAt(i)) >= 0;
    }

    /** The end of the well-formed tag at {@code at}, or -1; adds the ranges of its attribute values. */
    private static int tag(String text, int at, long[] steps, List<int[]> values) {
        int length = text.length();
        int i = at + 1;
        boolean instruction = i < length && text.charAt(i) == '?';
        boolean doctype = text.regionMatches(true, i, "!doctype", 0, 8);
        if (instruction || doctype || i < length && text.charAt(i) == '/') i++;
        if (i >= length || !(letter(text.charAt(i)) || "_:".indexOf(text.charAt(i)) >= 0)) return -1;
        while (i < length && (letter(text.charAt(i)) || "_:.-0123456789".indexOf(text.charAt(i)) >= 0)) i++;
        while (true) {
            while (space(text, i)) i++;
            steps[0]++;
            if (i >= length) return -1;
            char c = text.charAt(i);
            if (c == '>' && !instruction) return i + 1;
            if ((c == '/' || c == '?') && i + 1 < length && text.charAt(i + 1) == '>') return i + 2;
            if (doctype && (c == '"' || c == '\'')) {
                int close = text.indexOf(c, i + 1);
                if (close < 0) return -1;
                values.add(new int[]{i, close});
                i = close + 1;
                continue;
            }
            int name = i;
            while (i < length && !space(text, i) && "\"'<>/=();`?".indexOf(text.charAt(i)) < 0) i++;
            if (i == name) return -1;
            steps[0] += i - name;
            int next = i;
            while (space(text, next)) next++;
            if (next >= length || text.charAt(next) != '=') continue;
            i = next + 1;
            while (space(text, i)) i++;
            if (i >= length) return -1;
            int start = i;
            char quote = text.charAt(i);
            if (quote == '"' || quote == '\'') {
                i = text.indexOf(quote, i + 1);
                if (i < 0) return -1;
                values.add(new int[]{start, i++});
            } else {
                while (i < length && !space(text, i) && "\"'<>()`".indexOf(text.charAt(i)) < 0) i++;
                if (i == start) return -1;
                values.add(new int[]{start, i});
            }
            steps[0] += i - start;
        }
    }

    private static boolean letter(char c) {
        return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= 0x80;
    }
}
