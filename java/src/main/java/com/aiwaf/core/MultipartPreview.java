package com.aiwaf.core;

import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.Part;

import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * A multipart form's parts, as the container parsed them, in a text form the payload check
 * reads: each part's headers, then its first bytes, one char per byte (ISO-8859-1), so a
 * binary file keeps its bytes. Only the payload check reads it; the application gets its parts
 * from the container as usual.
 */
public final class MultipartPreview {
    // Random, so a raw body or a WebSocket message can't pass for a preview, which would hide an
    // attack in what looks like a file.
    static final String BOUNDARY = "aiwaf-parts-" + java.util.UUID.randomUUID();
    static final String START = "--" + BOUNDARY + "\r\n";

    /** A form with more parts can't be checked whole. */
    static final int MAX_PARTS = 1024;

    private MultipartPreview() {}

    /**
     * The preview, or "" when the container can't give parts. The parameters are read first:
     * that parses the form only when the servlet has a multipart config, and otherwise leaves the
     * upload stream unread and records that there are no parts. getParts then returns what was
     * parsed. Calling getParts first would fail on a servlet with no config, and Tomcat would
     * keep that failure and throw it again when the application reads its parameters.
     */
    static String of(HttpServletRequest request, int budget) {
        Collection<Part> parts;
        try {
            request.getParameterMap();
            parts = request.getParts();
        } catch (Exception ex) {
            return "";
        }
        StringBuilder out = new StringBuilder();
        int count = 0;
        int room = budget; // For content alone: a script's name counts wherever it is.
        for (Part part : parts) {
            if (++count > MAX_PARTS + 1) break;
            out.append(START);
            for (String name : part.getHeaderNames()) {
                for (String value : part.getHeaders(name)) out.append(name).append(": ").append(value).append("\r\n");
            }
            out.append("\r\n");
            try (InputStream in = part.getInputStream()) {
                byte[] content = in.readNBytes(Math.max(0, room));
                room -= content.length;
                out.append(new String(content, StandardCharsets.ISO_8859_1));
            } catch (Exception ex) {
                // A part that can't be read is checked by its headers.
            }
            out.append("\r\n");
        }
        if (count == 0) return "";
        return out.append("--").append(BOUNDARY).append("--\r\n").toString();
    }

    private static final Pattern QUOTED_BOUNDARY = Pattern.compile("boundary[\\s*\\d]*=", Pattern.CASE_INSENSITIVE);
    private static final Pattern BOUNDARY_VALUE = Pattern.compile(
            ";\\s*boundary=(?:\"([!#-:<-\\[\\]-~]{1,200})\"|([\\w!#$%&'*+.^`|~=/:?@-]{1,200}))\\s*(?:;|$)", Pattern.CASE_INSENSITIVE);

    /**
     * The preview of a form the container left unread, from its bytes, or null when parsers could read
     * it differently: they disagree on a boundary outside its own line, on text around the parts, and on
     * bare CR or LF in headers. No ordinary client sends these. Also null when its text fields are larger
     * than the budget, unless partial is set. They come first, and files get the room that's left, as do
     * the fields that don't fit.
     */
    static String read(String contentType, byte[] body, int budget, boolean partial) {
        Matcher named = BOUNDARY_VALUE.matcher(contentType);
        if (QUOTED_BOUNDARY.matcher(contentType).results().count() != 1 || !named.find()) return null;
        String mark = "--" + (named.group(1) != null ? named.group(1) : named.group(2));
        String text = "\r\n" + new String(body, StandardCharsets.ISO_8859_1);
        StringBuilder out = new StringBuilder();
        List<int[]> files = new ArrayList<>();
        int at = text.indexOf(mark);
        if (at < 0 || !text.substring(0, at).isBlank()) return null;
        while (true) {
            if (!text.startsWith("\r\n", at - 2)) return null;
            at += mark.length();
            if (text.startsWith("--", at)) {
                if (!text.substring(at + 2).isBlank()) return null;
                int room = Math.max(0, budget - out.length()); // For content alone.
                for (int[] file : files) {
                    int length = Math.min(file[2] - file[1], room);
                    room -= length;
                    out.append(START).append(text, file[0], file[1] + length).append("\r\n");
                }
                return out.isEmpty() ? "" : out.append("--").append(BOUNDARY).append("--\r\n").toString();
            }
            int end = text.indexOf(mark, at);
            int split = text.indexOf("\r\n\r\n", at);
            if (!text.startsWith("\r\n", at) || split < at + 2 || end < split + 4) return null;
            String headers = text.substring(at + 2, split);
            if (headers.replace("\r\n", "").matches("(?s).*[\r\n].*")) return null;
            int stop = Math.max(split + 4, end - 2);
            if (file(headers)) {
                files.add(new int[]{at + 2, split + 4, stop});
            } else {
                int before = out.length();
                out.append(START).append(text, at + 2, stop).append("\r\n");
                if (out.length() > budget) {
                    if (!partial) return null;
                    out.setLength(before);
                    files.add(new int[]{at + 2, split + 4, stop});
                }
            }
            at = end;
        }
    }

    /** True when every parser takes the part for a file: one Content-Disposition, with a file name outside any quotes. */
    static boolean file(String headers) {
        List<String> lines = headers.lines().filter(line -> line.stripLeading().toLowerCase(Locale.ROOT).startsWith("content-disposition")).toList();
        // Only some parsers read \" in quotes as a quote character.
        return lines.size() == 1 && java.util.stream.Stream.of("\"[^\"]*+(?:\"|$)", "\"(?:\\\\.|[^\"\\\\])*+(?:\"|$)").allMatch(quoted ->
                java.util.Arrays.stream(lines.get(0).replaceAll(quoted, "").split(";")).skip(1).filter(part -> part.contains("="))
                        .map(part -> part.split("=", 2)[0].trim().toLowerCase(Locale.ROOT)).anyMatch(name -> name.equals("filename") || name.equals("filename*")));
    }

    record PartView(String headers, String name, boolean file, byte[] content) {}

    static boolean is(String preview) {
        return preview != null && preview.startsWith(START);
    }

    /** The parts of a preview. */
    static List<PartView> parts(String preview) {
        List<PartView> parts = new ArrayList<>();
        String delimiter = "\r\n--" + BOUNDARY;
        int at = START.length();
        while (at < preview.length()) {
            int end = preview.indexOf(delimiter, at);
            if (end < 0) end = preview.length();
            String chunk = preview.substring(at, end);
            int split = chunk.indexOf("\r\n\r\n");
            String headers = split < 0 ? chunk : chunk.substring(0, split);
            String content = split < 0 ? "" : chunk.substring(split + 4);
            parts.add(new PartView(headers, param(headers, "name"), file(headers),
                    content.getBytes(StandardCharsets.ISO_8859_1)));
            if (end + delimiter.length() >= preview.length() || preview.startsWith("--", end + delimiter.length())) break;
            at = end + delimiter.length() + 2;
        }
        return parts;
    }

    /**
     * True when a quote doesn't open a parameter's value, or the one that closes it has more after it than
     * a semicolon, as in filename="a"b.jsp". Some parsers read on to a later quote.
     */
    private static boolean strayQuote(String line) {
        int at = 0;
        for (int open; (open = line.indexOf('"', at)) >= 0; ) {
            if (!line.substring(at, open).stripTrailing().endsWith("=")) return true;
            int close = open + 1;
            while (close < line.length() && line.charAt(close) != '"') close += line.charAt(close) == '\\' ? 2 : 1;
            if (close >= line.length()) return false; // The preview may be cut off here.
            at = close + 1;
            int next = at;
            while (next < line.length() && Character.isWhitespace(line.charAt(next))) next++;
            if (next < line.length() && line.charAt(next) != ';') return true;
        }
        return false;
    }

    /** True when parsers can read different field names: from a second Content-Disposition or name, from \" in
     *  quotes, from the extended form, name*=, which only some know, or from a header continued on a second line. */
    static boolean unclearName(String headers) {
        List<String> lines = headers.lines().filter(line -> line.stripLeading().toLowerCase(Locale.ROOT).startsWith("content-disposition")).toList();
        return lines.size() > 1 || lines.stream().anyMatch(MultipartPreview::strayQuote) || headers.lines().anyMatch(line -> line.startsWith(" ") || line.startsWith("\t"))
                || !java.util.Objects.equals(param(headers, "name"), param(headers, "name", true))
                || java.util.stream.Stream.of("\"[^\"]*+(?:\"|$)", "\"(?:\\\\.|[^\"\\\\])*+(?:\"|$)").anyMatch(quoted -> {
                    // Each quoted value is left as one quote. A stray one, as in name=a", can hide the next name.
                    List<String[]> parameters = lines.stream().flatMap(line -> java.util.Arrays.stream(line.replaceAll(quoted, "\"").split(";")).skip(1))
                            .filter(part -> part.contains("=")).map(part -> part.split("=", 2)).toList();
                    List<String> names = parameters.stream().map(parameter -> parameter[0].trim().toLowerCase(Locale.ROOT)).toList();
                    return names.stream().filter("name"::equals).count() > 1
                            || names.stream().anyMatch(name -> name.contains("\"") || name.matches("(?s)name\\s*\\*.*"))
                            || parameters.stream().anyMatch(parameter -> parameter[1].trim().indexOf('"') > 0 && !parameter[1].trim().startsWith("\""));
                });
    }

    private static final List<Pattern> FILE_NAMES = java.util.stream.Stream.of("[^\"]*+", "(?:\\\\.|[^\"\\\\])*+").map(quoted -> Pattern.compile(
            "[^\\w]filename([\\s\\p{C}\\p{Z}*\\d]*+)=\\s*+(?:\"(" + quoted + ")|([^;]*+))", Pattern.CASE_INSENSITIVE | Pattern.DOTALL)).toList();
    private static final Pattern ENCODED_WORD = Pattern.compile("=\\?([^?]*+)\\?([bBqQ])\\?([^?]*+)\\?=(?:\\s++(?==\\?))?+");
    private static final Pattern ENCODED_START = Pattern.compile("=\\?[^?]*+\\?[bBqQ]\\?");

    /**
     * Every file name a parser can give a part, with quotes, the extended form, filename*=, and encoded
     * words, =?utf-8?B?...?=, undone. Null when one can't be read: split into filename*0= and so on, or in
     * an unusual character set, or when the field's name has an encoded word, which only some parsers decode.
     * Also when there are more than 16, or one is over 4096 characters, which would take long to check.
     */
    static List<String> fileNames(String headers) {
        List<String> names = new ArrayList<>();
        String field = param(headers, "name");
        if (field != null && ENCODED_START.matcher(field).find()) return null;
        for (String line : headers.lines().filter(line -> line.stripLeading().toLowerCase(Locale.ROOT).startsWith("content-disposition")).toList()) {
            for (Pattern pattern : FILE_NAMES) {
                for (Matcher found = pattern.matcher(line); found.find(); ) {
                    String value = found.group(2) != null ? found.group(2) : found.group(3);
                    if (names.size() >= 32 || value.length() > 4096) return null; // Each is read twice, once by each pattern.
                    String form = found.group(1).replaceAll("[^*0-9]", "");
                    if (form.isEmpty()) {
                        String name = words(value.replace("\\\"", "\"").replace("\\\\", "\\"));
                        if (name == null) return null;
                        names.add(name);
                    } else if (form.equals("*")) {
                        String[] pieces = value.split("'", 3);
                        String charset = pieces.length < 3 ? "" : pieces[0].trim().toLowerCase(Locale.ROOT);
                        if (!List.of("", "utf-8", "utf8", "us-ascii", "iso-8859-1").contains(charset)) return null;
                        names.add(new String(RceCore.decodeBytes(pieces[pieces.length < 3 ? 0 : 2].trim().replace("+", "%2B")),
                                charset.equals("iso-8859-1") ? StandardCharsets.ISO_8859_1 : StandardCharsets.UTF_8));
                        if (pieces.length < 3) names.add(value);
                    } else return null;
                }
            }
        }
        // A form read from its bytes has one character for each.
        for (String name : List.copyOf(names)) names.add(utf8(name));
        return new ArrayList<>(new java.util.LinkedHashSet<>(names));
    }

    /** Text with one character for each byte, read as UTF-8, or the text itself. */
    static String utf8(String text) {
        return text.chars().allMatch(c -> c < 256) ? new String(text.getBytes(StandardCharsets.ISO_8859_1), StandardCharsets.UTF_8) : text;
    }

    /** Text with its encoded words decoded, as Tomcat and Spring do, or null when one can't be. */
    private static String words(String text) {
        try {
            String decoded = ENCODED_WORD.matcher(text).replaceAll(word -> Matcher.quoteReplacement(new String(
                    word.group(2).equalsIgnoreCase("B") ? java.util.Base64.getMimeDecoder().decode(word.group(3))
                            : RceCore.decodeBytes(word.group(3).replace("%", "%25").replace('_', ' ').replace('=', '%').replace("+", "%2B")),
                    java.nio.charset.Charset.forName(word.group(1)))));
            return ENCODED_START.matcher(decoded).find() ? null : decoded;
        } catch (IllegalArgumentException unreadable) {
            return null;
        }
    }

    /** A Content-Disposition parameter outside any quoted value, as in name="a" or filename=x.txt, or null. */
    static String param(String headers, String key) {
        return param(headers, key, false);
    }

    /** escapes reads \" in quotes as a quote character, which only some parsers do. */
    static String param(String headers, String key, boolean escapes) {
        for (String line : headers.split("\r\n")) {
            if (!line.toLowerCase(Locale.ROOT).startsWith("content-disposition")) continue;
            boolean quoted = false;
            int from = -1; // Where the parameter starts, after the first semicolon.
            for (int at = 0; at <= line.length(); at++) {
                char c = at < line.length() ? line.charAt(at) : ';';
                if (escapes && quoted && c == '\\') at++;
                else if (c == '"') quoted = !quoted;
                if (at < line.length() && (c != ';' || quoted)) continue;
                String[] parameter = from < 0 ? new String[0] : line.substring(from, Math.min(at, line.length())).split("=", 2);
                from = at + 1;
                if (parameter.length < 2 || !parameter[0].trim().equalsIgnoreCase(key)) continue;
                String value = parameter[1].trim();
                return value.startsWith("\"") ? value.substring(1).split("\"", 2)[0] : value;
            }
        }
        return null;
    }
}
