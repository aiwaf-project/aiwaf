package com.aiwaf.core;

import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.core.JsonToken;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Bounded SQL injection checks with the SQL tokenizer. Findings never contain request values.
 *
 * <p>This mirrors the Rust request walker ({@code aiwaf_core::payload}): values are decoded twice,
 * including IIS {@code %uXXXX} escapes, JSON and XML documents are checked by their values, and
 * cookies, the Referer's query string and the User-Agent are checked as well.
 */
public final class SqlInjectionCore {
    // NaN is in JSON that Python writes, and other parsers read it.
    private static final ObjectMapper JSON = new ObjectMapper().enable(JsonParser.Feature.ALLOW_NON_NUMERIC_NUMBERS);
    private static final Pattern SCALAR = Pattern.compile("-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|true|false|null|NaN|-?Infinity");
    private static final Pattern LINE_END = Pattern.compile("[\n\r\u000b\f\u001c-\u001e\u0085\u2028\u2029]");
    private static final Pattern PERCENT_U = Pattern.compile("%[uU]([0-9a-fA-F]{4})");
    // Headers that hold credentials, framing or browser-set values. Any other header is checked.
    private static final Set<String> UNCHECKED_HEADERS = Set.of(
            "accept", "accept-encoding", "authorization", "proxy-authorization", "cache-control", "connection",
            "content-encoding", "content-length", "content-md5", "content-type", "host", "keep-alive", "pragma",
            "te", "trailer", "transfer-encoding", "upgrade", "upgrade-insecure-requests", "dnt", "priority",
            "x-csrf-token", "x-csrftoken", "x-xsrf-token", "x-api-key", "x-amz-security-token", "x-amz-date",
            "x-amz-content-sha256", "x-hub-signature", "x-hub-signature-256", "x-request-id", "x-correlation-id",
            "traceparent", "tracestate", "baggage");
    private record Item(Object value, int depth) {}
    private SqlInjectionCore() {}

    public static String inspect(AiwafRequest request, AiwafConfig config) {
        Found found = find(request, config);
        return found == null ? null : found.rule();
    }

    /** A finding and where it came from: "payload" (the query or body), "headers" or "path". */
    public record Found(String rule, String source) {}

    /** The check's finding, with where it came from, or null. */
    public static Found find(AiwafRequest request, AiwafConfig config) {
        String body = config.requestBodyInspectionEnabled ? request.bodyPreview() : null;
        String type = request.headers() == null ? "" : request.headers().entrySet().stream()
                .filter(header -> "content-type".equalsIgnoreCase(header.getKey()) && header.getValue() != null)
                .map(Map.Entry::getValue).findFirst().orElse("");
        String rule = inspectQueryAndBody(request.parameterValues(), body, BodyCharset.budget(type, body, config.requestBodyInspectionBytes));
        if (rule != null) return new Found(rule, "payload");
        rule = inspectHeaders(request.headers(), config.requestBodyInspectionBytes);
        for (var entry : request.repeatedHeaders().entrySet()) {
            for (String line : entry.getValue()) {
                if (rule == null) rule = inspectHeaders(Map.of(entry.getKey(), line), config.requestBodyInspectionBytes);
            }
        }
        if (rule != null) return new Found(rule, "headers");
        rule = inspectPath(request.path(), config.requestBodyInspectionBytes);
        return rule == null ? null : new Found(rule, "path");
    }

    /** The check of a request's query and body alone, without its headers and path. */
    static String inspectQueryAndBody(Map<String, ?> query, String body, int budget) {
        List<Item> items = new ArrayList<>();
        int bytes = 0;
        if (query != null) {
            for (var entry : query.entrySet()) {
                // A prototype key, as in __proto__[shell]=/bin/sh.
                if (RceCore.pollutingKey(entry.getKey())) return "rce_prototype_pollution";
                List<String> values = new ArrayList<>();
                values.add(entry.getKey());
                if (entry.getValue() instanceof java.util.Collection<?> list) list.forEach(value -> values.add(String.valueOf(value)));
                else values.add((String) entry.getValue());
                for (String value : values) {
                    if (value == null) continue;
                    bytes += value.getBytes(StandardCharsets.UTF_8).length;
                    items.add(new Item(value, 0));
                }
            }
        }
        if (MultipartPreview.is(body)) {
            // A multipart form, part by part: its parts' shape here, and each text field's value
            // below, as any other value. The preview's content is within the budget already.
            String rule = null;
            List<MultipartPreview.PartView> parts = MultipartPreview.parts(body);
            // More, or longer headers in all, would take seconds to check.
            if (parts.size() > MultipartPreview.MAX_PARTS || parts.stream().mapToLong(part -> part.headers().length()).sum() > 2L * Math.max(budget, 65_536)) {
                return "payload_inspection_limit";
            }
            for (MultipartPreview.PartView part : parts) {
                if (RceCore.pollutingKey(part.name())) return "rce_prototype_pollution";
                if (MultipartPreview.unclearName(part.headers())) return "payload_inspection_limit";
                List<String> names = MultipartPreview.fileNames(part.headers());
                if (names == null) return "payload_inspection_limit";
                rule = RceCore.classify(part.headers());
                for (String name : names) if (rule == null) rule = RceCore.classifyFileName(name);
                if (part.name() != null) names.addAll(List.of(part.name(), MultipartPreview.utf8(part.name())));
                for (String name : names) if (rule == null) rule = textRule(name, decodeOnce(decodeOnce(name, true), true), false, false);
                if (rule == null && part.file()) rule = RceCore.classifyUpload(part.content());
                if (rule != null) return rule;
                if (!part.file() && unreadableText(part.headers())) return "payload_inspection_limit";
                if (!part.file()) items.add(new Item(new String(part.content(), StandardCharsets.UTF_8), 1));
            }
            body = null;
        } else if (body != null) {
            bytes += body.getBytes(StandardCharsets.UTF_8).length;
            items.add(new Item(body, 0));
        }
        if (bytes > budget) return "payload_inspection_limit";
        return scan(items, body);
    }

    /** True when a text part is sent encoded, or in a character set, that some readers of it decode, which hides an attack here. */
    private static boolean unreadableText(String headers) {
        return headers.lines().map(line -> line.stripLeading().toLowerCase(Locale.ROOT)).anyMatch(line ->
                line.startsWith("content-transfer-encoding") && (line.contains("base64") || line.contains("quoted-printable"))
                || line.startsWith("content-type") && MarkupCore.unreadableCharset(line, false));
    }

    /**
     * Checks a URL path one segment at a time, as in /post/1 OR 1=1. A query string is ignored.
     * The whole path is also checked when a comment spans segments, as in /get/sleep(/*x*&#47;12).
     */
    static String inspectPath(String path, int budget) {
        if (path == null || path.isEmpty()) return null;
        String bare = path.split("[?#]", 2)[0];
        if (bare.getBytes(StandardCharsets.UTF_8).length > budget) return "payload_inspection_limit";
        String[] segments = bare.split("/");
        for (String segment : segments) {
            if (segment.isEmpty()) continue;
            String rule = checkValue(segment, budget);
            int equals = segment.indexOf('=');
            // A matrix parameter, as in /cart;jsessionid=1, is checked by its value.
            if (rule == null && equals >= 0) rule = checkValue(segment.substring(equals + 1), budget);
            if (rule != null) return rule;
        }
        String decoded = decodeOnce(decodeOnce(bare, true), true);
        if (decoded.contains("/*") || decoded.contains("*/")) {
            return SqlTokenizerCore.classify(decoded.replaceFirst("^/+", ""));
        }
        return null;
    }

    private static boolean headerChecked(String name) {
        return !(UNCHECKED_HEADERS.contains(name) || name.startsWith("sec-") || name.startsWith("if-")
                || name.startsWith("content-") || name.startsWith("access-control-") || name.startsWith(":"));
    }

    /**
     * Checks request headers, as aiwaf-rust does: cookie names and values, the query string and
     * path of the Referer, X-Original-URL and X-Rewrite-URL, and any other header as one value,
     * except those holding credentials, framing or browser-set values. Names match in any case.
     */
    static String inspectHeaders(Map<String, String> headers, int budget) {
        if (headers == null) return null;
        // Every header is checked, so an attack can't be pushed past the ones that are. A request
        // with more headers, or more header bytes, than can be checked is refused, as in aiwaf-rust.
        int seen = 0;
        long total = 0;
        for (var entry : headers.entrySet()) {
            total += (entry.getKey() == null ? 0 : entry.getKey().length()) + (entry.getValue() == null ? 0 : entry.getValue().length());
            if (++seen > 256 || total > Math.max(budget, 65536)) return "payload_inspection_limit";
            if (entry.getKey() == null || entry.getValue() == null || entry.getValue().isBlank()) continue;
            String name = entry.getKey().trim().toLowerCase(Locale.ROOT);
            if (name.startsWith("http_")) name = name.substring(5);
            name = name.replace('_', '-');
            if (!headerChecked(name)) {
                // Headers skipped for SQL still carry Log4Shell and Shellshock, as in User-Agent.
                String rce = RceCore.classify(entry.getValue());
                if (rce == null) rce = RceCore.classify(decodeOnce(entry.getValue(), true));
                if (rce != null) return rce;
                continue;
            }
            String value = entry.getValue();
            String rule = switch (name) {
                case "cookie" -> inspectCookies(value, budget);
                case "referer", "x-original-url", "x-rewrite-url" -> {
                    int start = value.indexOf('?');
                    String address = start < 0 ? value : value.substring(0, start);
                    String query = start < 0 ? "" : value.substring(start + 1);
                    int fragment = query.indexOf('#');
                    String found = checkText(fragment < 0 ? query : query.substring(0, fragment), budget);
                    // The path after the host, as in https://example.com/post/1 OR 1=1.
                    int scheme = address.indexOf("://");
                    String path = address;
                    if (scheme >= 0) {
                        int slash = address.indexOf('/', scheme + 3);
                        path = slash < 0 ? "" : address.substring(slash);
                    }
                    yield found != null ? found : inspectPath(path, budget);
                }
                default -> checkValue(value, budget);
            };
            if (rule != null) return rule;
        }
        return null;
    }

    private static String inspectCookies(String header, int budget) {
        String[] pairs = header.split(";", 258);
        if (pairs.length > 256) return "payload_inspection_limit";
        for (int i = 0; i < pairs.length; i++) {
            String pair = pairs[i].trim();
            int equals = pair.indexOf('=');
            String name = equals < 0 ? "" : pair.substring(0, equals).trim();
            String value = equals < 0 ? pair : pair.substring(equals + 1).trim();
            String rule = SqlTokenizerCore.classify(name);
            if (rule == null) rule = checkText(value, budget);
            if (rule != null) return rule;
        }
        return null;
    }

    // Checks a cookie value or query string the way a raw body is checked, split into form fields.
    private static String checkText(String value, int budget) {
        if (value.isEmpty()) return null;
        if (value.getBytes(StandardCharsets.UTF_8).length > budget) return "payload_inspection_limit";
        return scan(List.of(new Item(value, 0)), value);
    }

    // Checks one value, such as a header or a path segment, without splitting it into form
    // fields: in 0 <= a and a <= b, the = isn't a field separator.
    private static String checkValue(String value, int budget) {
        if (value.isEmpty()) return null;
        if (value.getBytes(StandardCharsets.UTF_8).length > budget) return "payload_inspection_limit";
        return scan(List.of(new Item(value, 0)), null);
    }

    private static String decodeOnce(String value, boolean plusIsSpace) {
        // IIS-style %uXXXX escapes, as in %u2019 OR 1=1.
        Matcher matcher = PERCENT_U.matcher(value);
        StringBuilder unicode = new StringBuilder();
        while (matcher.find()) {
            matcher.appendReplacement(unicode, Matcher.quoteReplacement(
                    new String(Character.toChars(Integer.parseInt(matcher.group(1), 16)))));
        }
        matcher.appendTail(unicode);
        String text = plusIsSpace ? unicode.toString() : unicode.toString().replace("+", "%2B");
        try {
            return URLDecoder.decode(text, StandardCharsets.UTF_8);
        } catch (IllegalArgumentException ignored) {
            return unicode.toString();
        }
    }

    /** What a text is as JSON: one object or array, several values, something else, a value
     *  that only quotes some, as a post with a snippet of code does, or more than can be read. */
    private enum Kind { DOCUMENT, RECORDS, TEXT, QUOTED, LIMIT }

    /** What can stand between two JSON values: spaces, a comma, and every line end of Python's splitlines. */
    private static boolean betweenRecords(char c) {
        return Character.isWhitespace(c) || Character.isSpaceChar(c) || c == '\u0085' || c == '\ufeff' || c == ',';
    }

    /** Where the JSON value at a place in text ends, told by its brackets and quotes alone, or -1. */
    private static int valueEnd(String text, int at) {
        if ("{[\"".indexOf(text.charAt(at)) < 0) {
            while (at < text.length() && !betweenRecords(text.charAt(at)) && "{[\"".indexOf(text.charAt(at)) < 0) at++;
            return at;
        }
        int depth = 0;
        boolean quoted = false;
        while (at < text.length()) {
            char c = text.charAt(at++);
            if (quoted && c == '\\') at++;
            else if (c == '"') quoted = !quoted;
            else if (!quoted && (c == '{' || c == '[')) depth++;
            else if (!quoted && (c == '}' || c == ']')) depth--;
            if (depth <= 0 && !quoted) return at;
        }
        return -1;
    }

    /**
     * The value a parser is at, with null for numbers and words, which aren't checked. A name that an
     * object has again goes into another object, kept under U+FFFD: some applications take the first
     * value and others the last.
     */
    private static JsonNode read(JsonParser parser) throws java.io.IOException {
        JsonToken token = parser.currentToken();
        if (token == JsonToken.VALUE_STRING) return JSON.getNodeFactory().textNode(parser.getText());
        if (token == JsonToken.START_ARRAY) {
            var array = JSON.createArrayNode();
            while (parser.nextToken() != JsonToken.END_ARRAY) array.add(read(parser));
            return array;
        }
        if (token != JsonToken.START_OBJECT) return JSON.getNodeFactory().nullNode();
        List<ObjectNode> objects = new ArrayList<>(List.of(JSON.createObjectNode()));
        Map<String, Integer> seen = new java.util.HashMap<>();
        while (parser.nextToken() != JsonToken.END_OBJECT) {
            String name = parser.currentName();
            int count = seen.merge(name, 1, Integer::sum);
            if (count > objects.size()) objects.add(JSON.createObjectNode());
            parser.nextToken();
            objects.get(count - 1).set(name, read(parser));
        }
        ObjectNode object = objects.remove(0);
        if (!objects.isEmpty()) {
            String name = "\ufffd";
            while (object.has(name)) name += "\ufffd";
            object.putArray(name).addAll(objects);
        }
        return object;
    }

    /**
     * The strings that only lenient parsers read in a text that isn't JSON here, and a prototype key as
     * an object. They also read names without quotes, single quotes, comments and more, so a string with
     * an escape is any text between two quotes, whichever of them opens it. Returns whether the text is
     * all documents. A key in a single line counts only in a raw body.
     */
    private static boolean escapedStrings(String text, boolean raw, List<JsonNode> documents) {
        if (text.indexOf('{') < 0 && text.indexOf('[') < 0) return false;
        List<JsonNode> found = new ArrayList<>();
        // As a whole, and each line on its own, as in NDJSON.
        Set<String> strings = new java.util.LinkedHashSet<>();
        String[] lines = LINE_END.split(text);
        boolean key = false;
        boolean whole = false;
        for (boolean gson : new boolean[]{false, true}) {
            Lenient all = new Lenient(text, gson, strings);
            whole |= all.read();
            key |= all.key;
            for (String line : lines.length > 1 ? lines : new String[0]) {
                Lenient one = new Lenient(line, gson, strings);
                one.read();
                key |= one.key && raw;
            }
        }
        if (key) documents.add(JSON.createObjectNode().putNull("__proto__"));
        for (String string : strings) {
            if (found.isEmpty() || found.get(found.size() - 1).size() >= 1000) found.add(JSON.createArrayNode());
            ((com.fasterxml.jackson.databind.node.ArrayNode) found.get(found.size() - 1)).add(string);
        }
        for (char quote : text.indexOf('\\') < 0 ? new char[0] : new char[]{'"', '\''}) {
            int start = -1;
            boolean escapes = false;
            for (int at = 0; at <= text.length(); at++) {
                char c = at < text.length() ? text.charAt(at) : quote;
                if (c == '\\') {
                    at++;
                    escapes = true;
                } else if (c == quote) {
                    if (start >= 0 && escapes) {
                        if (found.isEmpty() || found.get(found.size() - 1).size() >= 1000) found.add(JSON.createArrayNode());
                        ((com.fasterxml.jackson.databind.node.ArrayNode) found.get(found.size() - 1)).add(unescape(text.substring(start, at)));
                    }
                    // One after a letter is an apostrophe, as in it's.
                    boolean opens = quote == '"' || at == 0 || at > text.length() || !(text.charAt(at - 1) < 128 && Character.isLetterOrDigit(text.charAt(at - 1)));
                    start = opens ? at + 1 : -1;
                    escapes = false;
                }
            }
        }
        documents.addAll(found);
        return whole;
    }

    /**
     * Reads the documents that a text, or a later line of it, starts with, as lenient parsers do, and adds
     * their strings without an escape. A line that isn't one is left where it stops being one, so prose such
     * as [draft] What is {__proto__: x}? isn't read. gson: as Gson does, which ends a comment only at CR or
     * LF, and keeps quotes and all but ASCII spaces in a word. JSON5 differs in each. aiwaf-rust's
     * read_lenient does the same.
     */
    private static final class Lenient {
        private enum Next { NAME, COLON, VALUE, END }
        private static final String GSON_SPACE = " \t\n\r\f";
        private final String text;
        private final boolean gson;
        private final Set<String> strings;
        boolean key; // Whether one reaches an object's prototype.
        private int at;
        private int commentEnd; // Where the next */ is, so a text full of openings isn't searched at each.

        Lenient(String text, boolean gson, Set<String> strings) {
            this.text = text;
            this.gson = gson;
            this.strings = strings;
        }

        /** Returns whether the text is all documents. */
        boolean read() {
            boolean all = true;
            int line = 0;
            while (true) {
                at = line;
                while (true) {
                    skipBlank(true);
                    if (at >= text.length()) return all;
                    char first = text.charAt(at);
                    if (first == '{' || first == '[') {
                        if (!document()) break;
                        continue;
                    }
                    // JSON values can come before it, as in 0 {...}.
                    int end = token();
                    if (end < 0 || first != '"' && first != '\'' && !SCALAR.matcher(text.substring(at, end)).matches()) break;
                    at = end;
                }
                all = false;
                // On from the line it stopped in, or the next one.
                int start = text.lastIndexOf('\n', at - 1) + 1;
                if (start <= line) start = text.indexOf('\n', at) + 1;
                if (start == 0) return false;
                line = start;
            }
        }

        /** Reads one object or array, and says whether it was whole. */
        private boolean document() {
            ArrayDeque<boolean[]> open = new ArrayDeque<>(); // Whether each is an object, and the value of constructor.
            Next next = Next.VALUE;
            boolean constructor = false;
            String name = "";
            while (true) {
                skipBlank(false);
                if (at >= text.length()) return false;
                char c = text.charAt(at);
                if ((c == '{' || c == '[') && next == Next.VALUE) {
                    open.push(new boolean[]{c == '{', constructor});
                    constructor = false;
                    next = c == '{' ? Next.NAME : Next.VALUE;
                    at++;
                } else if ((c == '}' || c == ']') && next != Next.COLON) {
                    open.pop();
                    at++;
                    if (open.isEmpty()) return true;
                    next = Next.END;
                } else if ((c == ',' || c == ';') && next != Next.COLON) {
                    next = open.peek()[0] ? Next.NAME : Next.VALUE;
                    constructor = false;
                    at++;
                } else if ((c == ':' || c == '=') && next == Next.COLON) {
                    String plain = unescape(name).replace("\ufffd", "");
                    key |= plain.equals("__proto__") || plain.equals("prototype") && open.peek()[1];
                    constructor = plain.equals("constructor");
                    next = Next.VALUE;
                    at += text.startsWith("=>", at) ? 2 : 1;
                } else if (next == Next.NAME || next == Next.VALUE) {
                    int end = token();
                    if (end < 0) return false;
                    name = text.substring(at, end);
                    if (c == '"' || c == '\'') {
                        name = text.substring(at + 1, end - 1);
                        if (!name.isEmpty() && name.indexOf('\\') < 0) strings.add(name);
                    } else if (name.chars().anyMatch(space -> betweenRecords((char) space))) {
                        // Gson keeps these in a word, and databases read some as spaces.
                        strings.add(name);
                    }
                    next = next == Next.NAME ? Next.COLON : Next.END;
                    at = end;
                } else return false;
            }
        }

        /** Where the quoted string, or the word without quotes, at this place ends, or -1. */
        private int token() {
            int end = at;
            char quote = text.charAt(at);
            if (quote == '"' || quote == '\'') {
                for (end++; end < text.length() && text.charAt(end) != quote; end++) if (text.charAt(end) == '\\') end++;
                return end < text.length() ? end + 1 : -1;
            }
            boolean escaped = false;
            for (; end < text.length(); end++) {
                char c = text.charAt(end);
                if (!escaped && ("{}[]:;=#,".indexOf(c) >= 0 || (gson ? GSON_SPACE.indexOf(c) >= 0 : betweenRecords(c) || c == '"' || c == '\'') || c == '/' && (text.startsWith("/", end + 1) || text.startsWith("*", end + 1)))) break;
                escaped = c == '\\' && !escaped;
            }
            return end > at ? end : -1;
        }

        /** Skips spaces and comments, and commas too between documents. */
        private void skipBlank(boolean commas) {
            while (at < text.length()) {
                char c = text.charAt(at);
                if (gson && !commas ? GSON_SPACE.indexOf(c) >= 0 : c == '\ufffd' || betweenRecords(c) && (commas || c != ',')) {
                    at++;
                } else if (c == '#' || text.startsWith("//", at)) {
                    while (at < text.length() && (gson ? "\n\r" : "\n\r\u2028\u2029").indexOf(text.charAt(at)) < 0) at++;
                } else if (text.startsWith("/*", at)) {
                    if (commentEnd >= 0 && commentEnd < at + 2) commentEnd = text.indexOf("*/", at + 2);
                    if (commentEnd < 0) return;
                    at = commentEnd + 2;
                } else return;
            }
        }
    }

    private static String unescape(String text) {
        StringBuilder out = new StringBuilder(text.length());
        for (int at = 0; at < text.length(); at++) {
            char c = text.charAt(at);
            if (c != '\\' || ++at == text.length()) {
                out.append(c);
                continue;
            }
            char kind = text.charAt(at);
            int digits = kind == 'u' ? 4 : kind == 'x' ? 2 : 0;
            if (digits > 0) {
                String hex = text.substring(at + 1, Math.min(text.length(), at + 1 + digits));
                if (hex.length() == digits && hex.chars().allMatch(h -> h < 128 && Character.digit(h, 16) >= 0)) {
                    out.append((char) Integer.parseInt(hex, 16));
                    at += digits;
                } else out.append('\\').append(kind);
            } else if (kind == '\r' && text.startsWith("\n", at + 1)) {
                at++;
            } else if ("\n\r\u2028\u2029".indexOf(kind) < 0) {
                int plain = "ntrbfv".indexOf(kind);
                out.append(plain < 0 ? kind : "\n\t\r\b\f\u000b".charAt(plain));
            }
        }
        return out.toString();
    }

    /** Adds the JSON values that text starts with. Returns where they end, or -1 when one is past Jackson's limits. */
    private static int values(String text, List<JsonNode> found) {
        int at = 0;
        while (true) {
            while (at < text.length() && betweenRecords(text.charAt(at))) at++;
            int end = at == text.length() ? -1 : valueEnd(text, at);
            if (end < 0) return at;
            String value = text.substring(at, end);
            if ("{[\"".indexOf(value.charAt(0)) < 0) {
                if (!SCALAR.matcher(value).matches()) return at;
                found.add(JSON.getNodeFactory().nullNode());
            } else {
                try {
                    try (JsonParser parser = JSON.createParser(value)) {
                        parser.nextToken();
                        found.add(read(parser));
                    }
                } catch (Exception notJson) {
                    // By its name: older versions of Jackson have neither the limits nor this class.
                    return notJson.getClass().getSimpleName().equals("StreamConstraintsException") ? -1 : at;
                }
            }
            at = end;
        }
    }

    /** Adds the JSON objects, arrays and strings that text, or one of its lines, starts with, one after the other. raw: text is a body. */
    private static Kind documents(String text, boolean raw, List<JsonNode> found) {
        Kind kind = readRecords(text, found);
        if (kind != null) return kind;
        return escapedStrings(text, raw, found) || raw ? Kind.TEXT : Kind.QUOTED;
    }

    /** The same without those inside other text, or null when that isn't all there is. */
    private static Kind readRecords(String text, List<JsonNode> found) {
        List<JsonNode> first = new ArrayList<>();
        int at = values(text, first);
        if (at < 0) return Kind.LIMIT;
        boolean whole = at == text.length();
        first.stream().filter(value -> value.isContainerNode() || value.isTextual()).forEach(found::add);
        // A string alone is checked as text too.
        boolean alone = first.size() == 1 && first.get(0).isTextual() && text.indexOf('\\') < 0;
        if (whole) return found.isEmpty() || alone ? Kind.TEXT : first.size() == 1 && first.get(0).isContainerNode() ? Kind.DOCUMENT : Kind.RECORDS;
        // An application that reads each line on its own can skip one that isn't JSON. Lines end at a
        // line feed only, or at any line end of Python's splitlines.
        String rest = text.substring(at);
        String[] lines = rest.split("\n");
        String[] shorter = LINE_END.split(rest);
        for (String[] split : java.util.Arrays.equals(lines, shorter) ? List.<String[]>of(lines) : List.of(lines, shorter)) {
            for (String line : split) {
                List<JsonNode> later = new ArrayList<>();
                if (values(line, later) < 0) return Kind.LIMIT;
                later.stream().filter(value -> value.isContainerNode() || value.isTextual()).forEach(found::add);
            }
        }
        return null;
    }

    /** The JSON objects, arrays and strings that a body or one of its lines starts with. */
    static List<JsonNode> records(String text) {
        List<JsonNode> found = new ArrayList<>();
        readRecords(text, found);
        return found;
    }

    /** Whether a text is JSON values alone, one after the other. */
    static boolean allRecords(String text) {
        return documents(text, true, new ArrayList<>()) == Kind.RECORDS;
    }

    /** What the documents found inside texts may hold together: each has value counts of its own. */
    private static final class Nested {
        private final java.util.Set<String> seen = new java.util.HashSet<>();
        private long total;
        private long used;
        private int level;
        private boolean quoted; // Whether the document being checked is only quoted, so its keys reach no object.

        /** Checks the documents found in text, none of them twice. */
        String scanAll(List<JsonNode> documents, String text, Kind kind) {
            boolean outer = quoted;
            quoted |= kind == Kind.QUOTED;
            String rule = scanEach(documents, text);
            quoted = outer;
            return rule;
        }

        private String scanEach(List<JsonNode> documents, String text) {
            // More for each character of a small text, which can hold logs several levels deep.
            if (level == 0) total += text.length();
            long allowed = Math.max(4 * total, Math.min(16 * total, 512 * 1024));
            for (JsonNode document : documents) {
                String key = document.toString();
                if (!seen.add(quoted + key)) continue;
                if (level >= 16 || used + key.length() > allowed) return "payload_inspection_limit";
                used += key.length();
                level++;
                String rule = scan(List.of(new Item(document, 1)), null, this);
                level--;
                if (rule != null) return rule;
            }
            return null;
        }
    }

    // `raw` is the one value split into form fields: a raw body or header. Everything else is one value.
    private static String scan(List<Item> items, String raw) {
        return scan(items, raw, new Nested());
    }

    private static String scan(List<Item> items, String raw, Nested nested) {
        ArrayDeque<Item> pending = new ArrayDeque<>(items);
        int nodes = 0;
        while (!pending.isEmpty()) {
            Item item = pending.removeLast();
            if (++nodes > 4096 || item.depth() > 16) return "payload_inspection_limit";
            if (item.value() instanceof JsonNode node) {
                if (node.isObject()) {
                    // {"__proto__": {...}} or {"constructor": {"prototype": {...}}}.
                    for (var entry : nested.quoted ? java.util.Set.<Map.Entry<String, JsonNode>>of() : node.properties()) {
                        String key = entry.getKey().replace("\ufffd", "");
                        if (key.equals("__proto__") || key.equals("constructor") && entry.getValue().properties().stream()
                                .anyMatch(inner -> inner.getKey().replace("\ufffd", "").equals("prototype"))) return "rce_prototype_pollution";
                    }
                    var fields = node.fields();
                    while (fields.hasNext()) {
                        var entry = fields.next();
                        pending.add(new Item(entry.getKey(), item.depth() + 1));
                        pending.add(new Item(entry.getValue(), item.depth() + 1));
                        if (pending.size() > 4096) return "payload_inspection_limit";
                    }
                } else if (node.isArray()) {
                    for (JsonNode child : node) {
                        pending.add(new Item(child, item.depth() + 1));
                        if (pending.size() > 4096) return "payload_inspection_limit";
                    }
                } else if (node.isTextual()) pending.add(new Item(node.textValue(), item.depth() + 1));
                continue;
            }
            String original = String.valueOf(item.value());
            String value = decodeOnce(decodeOnce(original, true), true);
            // Remote code execution is checked in the whole document first: a gadget such as
            // {"@type": "com.sun.rowset.JdbcRowSetImpl"} is in its shape, not in any one value.
            String rce = RceCore.classifyDocument(original);
            if (rce == null && !value.equals(original)) rce = RceCore.classifyDocument(value);
            if (rce == null && value.indexOf('\ufffd') >= 0) rce = RceCore.classifyDocument(value.replace("\ufffd", ""));
            if (rce != null) return rce;
            // A JSON document is checked by its values, so its own quotes aren't read as a
            // breakout. Parse it before decoding when that works, so a literal + survives.
            boolean parsed = false;
            boolean records = false; // Read as sent, so they aren't read again decoded.
            boolean strings = false;
            for (String candidate : value.equals(original) ? new String[]{original} : new String[]{original, value}) {
                if (parsed || records) continue;
                List<JsonNode> documents = new ArrayList<>();
                Kind kind = documents(candidate, item.value() == raw && candidate.equals(original), documents);
                if (kind == Kind.LIMIT) return "payload_inspection_limit";
                parsed = kind == Kind.DOCUMENT;
                records = kind == Kind.RECORDS;
                strings = records && documents.stream().anyMatch(JsonNode::isTextual);
                if (parsed) pending.add(new Item(documents.get(0), item.depth() + 1));
                else {
                    // With more after the first, as in NDJSON or {}' OR 1=1--, it's checked as text too. Each has
                    // counts of its own: together they can hold more values than one document may.
                    String rule = nested.scanAll(documents, candidate, kind);
                    if (rule != null) return rule;
                }
            }
            // A raw form's names and values that hold JSON, as in payload={...}.
            if (!parsed && !records && item.value() == raw && (original.indexOf('=') >= 0 || original.indexOf('&') >= 0)) {
                for (String field : original.split("&")) {
                    for (String part : field.split("=", 2)) {
                        List<JsonNode> documents = new ArrayList<>();
                        Kind kind = documents(decodeOnce(decodeOnce(part, true), true), false, documents);
                        if (kind == Kind.LIMIT) return "payload_inspection_limit";
                        String rule = nested.scanAll(documents, "", kind);
                        if (rule != null) return rule;
                    }
                }
            }
            // Some applications drop bytes that aren't UTF-8, and then read a document that isn't one here.
            if (!parsed && original.indexOf('\ufffd') >= 0) {
                List<JsonNode> documents = new ArrayList<>();
                Kind kind = documents(original.replace("\ufffd", ""), item.value() == raw, documents);
                if (kind == Kind.LIMIT) return "payload_inspection_limit";
                String rule = nested.scanAll(documents, original, kind);
                if (rule != null) return rule;
            }
            if (item.value() == raw && (MarkupCore.unreadableXml(original) || MarkupCore.unreadableXml(value))) return "payload_inspection_limit";
            if (!parsed) {
                // XML and HTML are checked by their attribute values and text, as in
                // <a probe="1234 OR 1=1">, so their own quotes aren't read as a breakout. As sent
                // too: decoding could make a comment or tag of what the application gets as text.
                java.util.Set<String> values = new java.util.LinkedHashSet<>();
                for (String candidate : value.equals(original) ? new String[]{value} : new String[]{value, original}) {
                    List<String> found = MarkupCore.start(candidate).startsWith("<") ? MarkupCore.values(candidate) : null;
                    if (found == null) continue;
                    parsed = true;
                    values.addAll(found);
                }
                for (String part : values) {
                    if (part.startsWith("<") || part.startsWith("{") || part.startsWith("[")) {
                        pending.add(new Item(part, item.depth() + 2));
                        if (pending.size() > 4096) return "payload_inspection_limit";
                        continue;
                    }
                    String rule = textRule(part, decodeOnce(decodeOnce(part, true), true), false, false);
                    if (rule != null) return rule;
                }
            }
            // A text that is all records is checked by them, as a document is by its values. Strings can be
            // a breakout from a double-quoted one too, as in " OR 1=1 OR " "".
            if (parsed || records && !strings) continue;
            String rule = textRule(original, value, item.value() == raw, records || RceCore.marked(value));
            if (rule != null) return rule;
        }
        return null;
    }

    /**
     * The rule one value matches, with its URL encoding undone, or null. Bytes that aren't UTF-8 read
     * as U+FFFD, and some applications drop them, which joins what they split, as in O%FFR, so it's
     * also checked that way. checked says that value was already checked for remote code execution.
     */
    private static String textRule(String original, String value, boolean fields, boolean checked) {
        String rule = textRuleAsIs(original, value, fields, checked);
        if (rule != null || value.indexOf('\ufffd') < 0) return rule;
        String dropped = value.replace("\ufffd", "");
        return textRuleAsIs(dropped, dropped, fields, false);
    }

    private static String textRuleAsIs(String original, String value, boolean fields, boolean checked) {
        // Form decoding turns a literal + into a space, as in '+(SELECT 1)+', so also check the
        // value with only its %XX escapes decoded.
        String kept = decodeOnce(decodeOnce(original, false), false);
        // Only the raw body is split into form fields. A query value or JSON value, as in
        // "--warp=e=mc^2", is one value.
        java.util.function.UnaryOperator<String> check = fields ? SqlTokenizerCore::classifyFields : SqlTokenizerCore::classify;
        // Remote code execution first: those rules match only attack text.
        // The raw body's form fields are also checked one by one, as in data=rO0AB....
        String rule = fields ? RceCore.classifyFields(original) : null;
        if (rule == null && !checked) rule = RceCore.classify(value);
        if (rule == null && !kept.equals(value)) rule = RceCore.classify(kept);
        if (rule == null) rule = check.apply(value);
        if (rule == null && !kept.equals(value)) rule = check.apply(kept);
        return rule;
    }
}
