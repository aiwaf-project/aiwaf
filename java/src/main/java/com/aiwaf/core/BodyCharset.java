package com.aiwaf.core;

import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Reads bodies in the East Asian character sets: Shift_JIS, EUC-JP, GBK, Big5 and EUC-KR.
 *
 * <p>In these a character's second byte can look like an ASCII letter or backslash. An application
 * that decodes the body doesn't see that letter and one that reads its bytes does, so a body is
 * checked each way. aiwaf-rust's charset.rs does the same, with the same tables. A form is read here
 * only when the container doesn't parse it into parameters.
 */
final class BodyCharset {
    /** Its names; the widest decoder; a whole character past ASCII; those with an ASCII byte in them that every decoder knows; a character to stand for one only some know. */
    private record Family(Pattern names, String charset, Pattern chars, Pattern common, String mark) {
        Family(String names, String charset, String chars, String common, String mark) {
            this(Pattern.compile(names, Pattern.CASE_INSENSITIVE), charset, Pattern.compile("(" + chars + ")|[\\x80-\\xff]"), Pattern.compile(common), mark);
        }
    }

    private static final List<Family> FAMILIES = List.of(
            new Family("(?:x[-_])?(?:s(?:hift)?[-_]?jis|ms[-_]?kanji|csshiftjis|(?:cs)?windows[-_]?31j|(?:cp|ms|(?:x[-_])?windows)[-_]?932)", "windows-31j",
                    "[\\x81-\\x9f\\xe0-\\xfc][\\x40-\\x7e\\x80-\\xfc]|[\\xa1-\\xdf]",
                    "[\\x81\\x83\\x89-\\x97\\x99-\\x9f\\xe0-\\xea][\\x40-\\x7e]|\\x82[\\x4f-\\x58\\x60-\\x79]|\\x84[\\x40-\\x60\\x70-\\x7e]|\\x98[\\x40-\\x72]", "\u0088\u009f"),
            new Family("(?:x[-_])?euc[-_]?jp(?:[-_]?(?:ms|win))?|ujis|cseucpkdfmtjapanese", "EUC-JP",
                    "\\x8f[\\xa1-\\xfe]{2}|\\x8e[\\xa1-\\xdf]|[\\xa1-\\xfe]{2}", "(?!)", ""),
            new Family("(?:cs)?gb[-_]?2312(?:[-_]?80)?|(?:x[-_])?gbk|gb[-_]?18030(?:[-_]20\\d\\d)?|euc[-_]?cn|(?:cp|ms|(?:x[-_])?windows)[-_]?936", "GB18030",
                    "[\\x81-\\xfe](?:[\\x40-\\x7e\\x80-\\xfe]|[\\x30-\\x39][\\x81-\\xfe][\\x30-\\x39])|\\x80",
                    "[\\x81-\\xa0\\xa8\\xaa-\\xfd][\\x40-\\x7e]|\\xa9[\\x40-\\x57\\x59\\x5a\\x5c\\x60-\\x7e]|\\xfe[\\x40-\\x4f]", "\u00b0\u00a1"),
            new Family("(?:cn[-_]|cs|x[-_]x[-_])?big[-_]?5(?:[-_]?(?:hkscs|eten|tw))?|(?:cp|ms|(?:x[-_])?windows)[-_]?950", "Big5-HKSCS",
                    "[\\x81-\\xfe][\\x40-\\x7e\\xa1-\\xfe]", "[\\xa1-\\xc7\\xc9-\\xf9][\\x40-\\x7e]", "\u00a4\u00a4"),
            new Family("(?:cs)?euc[-_]?kr|(?:cs)?ks[-_]?c[-_]?5601(?:[-_]?19(?:87|89))?|uhc|(?:cp|ms|(?:x[-_])?windows)[-_]?949", "x-windows-949",
                    "[\\x81-\\xfe][\\x41-\\x5a\\x61-\\x7a\\x81-\\xfe]", "[\\x81-\\xc5][\\x41-\\x5a\\x61-\\x7a]|\\xc6[\\x41-\\x52]", "\u00b0\u00a1"));

    private static final Pattern XML = Pattern.compile("^((?:\\s|\\xef\\xbb\\xbf)*<\\?xml\\s[^>]*?encoding\\s*=\\s*[\"'])([^\"'>]*)", Pattern.CASE_INSENSITIVE);

    private BodyCharset() {}

    private static Family family(String name) {
        return FAMILIES.stream().filter(family -> family.names.matcher(name.trim()).matches()).findFirst().orElse(null);
    }

    /** True for the name of one of these character sets. */
    static boolean known(String name) {
        return family(name) != null;
    }

    /**
     * The size limit for a reading of a body: at most three times the bytes sent, which the filters
     * hold to the limit itself. A reading of XML names UTF-8, whatever the body named.
     */
    static int budget(String contentType, String text, int budget) {
        boolean read = text != null && !MultipartPreview.is(text)
                && (MarkupCore.charsets(contentType).stream().anyMatch(BodyCharset::known) || MarkupCore.start(text).startsWith("<?xml"));
        return read ? (int) Math.min(Integer.MAX_VALUE, 3L * budget) : budget;
    }

    /**
     * The readings of a URL-encoded form. Its names and values are decoded after their percent signs, and
     * encoded again, so a decoded character can't pass for an & or =.
     */
    static List<String> formReadings(String contentType, byte[] body) {
        String raw = new String(body, StandardCharsets.ISO_8859_1);
        StringBuilder pieces = new StringBuilder(raw.length());
        int at = 0;
        for (int i = 0; i <= raw.length(); i++) {
            if (i < raw.length() && raw.charAt(i) != '&' && raw.charAt(i) != '=') continue;
            // 0x01 and 0x02 stand for the & and = between them.
            pieces.append(new String(RceCore.decodeBytes(java.util.Arrays.copyOfRange(body, at, i)), StandardCharsets.ISO_8859_1).replace('\u0001', ' ').replace('\u0002', ' '));
            if (i < raw.length()) pieces.append(raw.charAt(i) == '&' ? '\u0001' : '\u0002');
            at = i + 1;
        }
        List<String> readings = readings(contentType, pieces.toString().getBytes(StandardCharsets.ISO_8859_1));
        if (readings == null || readings.isEmpty()) return null;
        List<String> forms = new ArrayList<>();
        for (String text : readings) {
            StringBuilder form = new StringBuilder(text.length() * 2);
            for (int i = 0; i < text.length(); i++) {
                char c = text.charAt(i);
                if (c == '\u0001') form.append('&');
                else if (c == '\u0002') form.append('=');
                else if (c == ' ') form.append('+');
                else if (c >= 0x80 || Character.isLetterOrDigit(c) || "-_.*".indexOf(c) >= 0) form.append(c);
                else form.append(String.format("%%%02X", (int) c));
            }
            forms.add(form.toString());
        }
        return forms;
    }

    /**
     * The ways an application may read a body whose Content-Type or XML declaration names one of
     * these character sets: decoded first, then the others. Empty when neither names one, and null
     * when the body can't be read reliably.
     */
    static List<String> readings(String contentType, byte[] body) {
        Set<Family> named = new LinkedHashSet<>();
        for (String name : MarkupCore.charsets(contentType)) named.add(family(name));
        String raw = new String(body, StandardCharsets.ISO_8859_1);
        Matcher declared = XML.matcher(raw.substring(0, Math.min(raw.length(), 1024)));
        if (declared.find() && known(declared.group(2))) {
            named.add(family(declared.group(2)));
            raw = declared.group(1) + "utf-8" + raw.substring(declared.end());
        }
        named.remove(null);
        if (named.isEmpty()) return List.of();
        if (named.size() > 1) return null;
        Family family = named.iterator().next();
        Charset charset;
        try {
            charset = Charset.forName(family.charset);
        } catch (IllegalArgumentException missing) {
            return null; // A runtime built without the jdk.charsets module.
        }
        StringBuilder whole = new StringBuilder();
        StringBuilder narrow = new StringBuilder();
        int last = 0;
        Matcher matcher = family.chars.matcher(raw);
        while (matcher.find()) {
            // Decoders differ on whether a stray byte takes the next one with it.
            String found = matcher.group(1);
            if (found == null) return null;
            if (found.chars().skip(1).allMatch(c -> c >= 0x80) || family.common.matcher(found).matches()) continue;
            whole.append(raw, last, matcher.start()).append(family.mark);
            narrow.append(raw, last, matcher.start());
            found.chars().skip(1).filter(c -> c < 0x80).forEach(c -> narrow.append('\u00ff').append((char) c));
            last = matcher.end();
        }
        whole.append(raw, last, raw.length());
        narrow.append(raw, last, raw.length());
        // A character this decoder doesn't know may be a letter to another one.
        String decoded = new String(whole.toString().getBytes(StandardCharsets.ISO_8859_1), charset).replaceAll("[\ufffd\ue000-\uf8ff]", "\u4e2d");
        Set<String> read = new LinkedHashSet<>(List.of(decoded));
        // 0xFF is in none of them, so it reads as U+FFFD.
        read.add(new String(narrow.toString().getBytes(StandardCharsets.ISO_8859_1), charset).replaceAll("[\ue000-\uf8ff]", "\ufffd"));
        // Some applications drop the characters they don't know.
        read.add(raw.replaceAll("[\\x80-\\xff]", ""));
        // Bytes that aren't UTF-8 count once in a row, or they'd take more of the budget than the text.
        read.add(new String(raw.getBytes(StandardCharsets.ISO_8859_1), StandardCharsets.UTF_8).replaceAll("\ufffd{2,}", "\ufffd"));
        return new ArrayList<>(read);
    }
}
