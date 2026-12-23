package com.aiwaf.core;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Instant;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.concurrent.ConcurrentHashMap;
import java.util.logging.Logger;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Uses audit findings on live requests, in log-only mode.
 *
 * <p>{@code audit --manifest} saves which operation each route's input reaches. When the injection
 * risk mode is {@code log}, requests to those routes are checked for patterns that matter to that
 * operation, and matches are logged. This never blocks or changes a request, and log events carry
 * names from the manifest and rule names only, never request values.
 */
public final class RouteRiskCore {
    private static final Logger LOGGER = Logger.getLogger("com.aiwaf.injection_risk");
    private static final ObjectMapper JSON = new ObjectMapper();
    private static final ObjectMapper WHOLE = new ObjectMapper().enable(com.fasterxml.jackson.databind.DeserializationFeature.FAIL_ON_TRAILING_TOKENS);
    /** The payload check refuses JSON nested deeper. */
    private static final int MAX_DEPTH = 16;
    private static final String NOSQL = "where|ne|eq|gt|gte|lt|lte|in|nin|regex|exists|or|and|nor|not|expr";

    private record Rule(String name, Pattern pattern) {}

    private static Rule rule(String name, String pattern) {
        return new Rule(name, Pattern.compile(pattern, Pattern.CASE_INSENSITIVE));
    }

    // Keep these in step with route_risks.py and routeRisks.js. The shared cases in
    // tests/fixtures/route_risk_cases.json run against all three.
    private static final Map<String, List<Rule>> SINK_RULES = sinkRules();

    private static Map<String, List<Rule>> sinkRules() {
        Map<String, List<Rule>> rules = new LinkedHashMap<>();
        rules.put("sql", List.of());
        // Shell commands are lower-case. A chained command needs an argument that looks like one, so
        // "cat food" passes, and Markdown's spaced backticks, as in "The `id` field", aren't commands.
        rules.put("command", List.of(
                new Rule("command_chain", Pattern.compile("[;&|]\\s*(?:cat|curl|wget|nc|ncat|bash|sh|zsh|cmd|powershell|rm|id|whoami|uname|ping|ls|echo|sleep|nslookup|python|perl)(?=\\s*$|\\s*[;&|`)]|\\s+\\S*[-/.$~'\\\"0-9:\\\\])")),
                new Rule("command_substitution", Pattern.compile("\\$\\(\\s*(?:cat|curl|wget|nc|ncat|bash|sh|zsh|cmd|powershell|rm|id|whoami|uname|ping|ls|echo|sleep|nslookup|python|perl)\\b[^)]{0,200}\\)|(?:^|(?<=\\S))`\\s*(?:cat|curl|wget|nc|ncat|bash|sh|zsh|cmd|powershell|rm|id|whoami|uname|ping|ls|echo|sleep|nslookup|python|perl)\\b[^`]{0,200}`"))));
        rules.put("path", List.of(
                rule("path_traversal", "(?:^|[/\\\\])\\.\\.(?:[/\\\\]|$)"),
                rule("path_sensitive_location", "^(?:/etc/|/proc/|/root/|/var/log/|[a-z]:[/\\\\]|\\\\\\\\)"),
                rule("path_null_byte", "\\x00")));
        rules.put("ssrf", List.of(
                rule("ssrf_scheme", "^\\s*(?:file|gopher|dict|ftp|ldap|tftp|netdoc)://"),
                rule("ssrf_internal_host", "^\\s*(?:https?:)?//(?:[^/@?#\\s]{0,128}@)?(?:localhost|127\\.\\d|0\\.0\\.0\\.0|10\\.\\d|192\\.168\\.|169\\.254\\.|172\\.(?:1[6-9]|2\\d|3[01])\\.|\\[::1\\]|metadata\\.google\\.internal)")));
        rules.put("nosql", List.of(
                rule("nosql_operator", "^\\$(?:" + NOSQL + ")$|\\[\\$(?:" + NOSQL + ")\\]|\\{\\s*\"?\\$(?:" + NOSQL + ")\\b")));
        rules.put("code", List.of(
                rule("code_expression", "__import__|\\b(?:eval|exec|compile)\\s*\\(|\\brequire\\s*\\(|\\bprocess\\.(?:env|exit|mainModule)|java\\.lang\\.|Runtime\\.getRuntime|\\bT\\s*\\(\\s*java")));
        rules.put("template", List.of(
                rule("template_expression", "\\{\\{.{0,200}\\}\\}|\\{%.{0,200}%\\}|\\$\\{.{0,200}\\}|<%.{0,200}%>|#\\{.{0,200}\\}")));
        rules.put("deserialization", List.of(new Rule("deserialization_marker", Pattern.compile(
                "^rO0AB|^aced0005|^gASV|!!python/|!!javax\\.|^O:\\d+:\"|__reduce__|_\\$\\$ND_FUNC\\$\\$_"))));
        rules.put("xss", List.of(
                rule("xss_markup", "<\\s*+(?:/\\s*+)?(?:script|iframe|object|embed|svg|math|img|body|link|meta|style|base|form|input|video|audio|details)\\b"),
                rule("xss_event_handler", "[\\s\"'/]on[a-z]{3,}\\s*="),
                rule("xss_script_url", "(?:java|vb)script\\s*:|data\\s*:\\s*text/html")));
        rules.put("redirect", List.of(
                rule("redirect_external", "^\\s*(?:[/\\\\]{2}|/\\s*\\\\|(?:java|vb)script\\s*:|data\\s*:|https?:(?:[^/\\\\]|[/\\\\][^/\\\\])|https?:[/\\\\]{2}[^/?#\\s]*@)")));
        rules.put("ldap", List.of(
                rule("ldap_filter", "\\)\\(|\\(\\s*[|&!]\\s*\\(|^\\s*\\*\\s*\\)|\\x00")));
        rules.put("xpath", List.of(
                rule("xpath_quote_break", "['\"]\\s*(?:or|and)\\s+['\"]?\\w+['\"]?\\s*!?=|['\"]\\s*\\]|['\"]\\s*\\|\\s*/"),
                rule("xpath_tautology", "\\bor\\s+['\"]?1['\"]?\\s*=\\s*['\"]?1")));
        rules.put("xxe", List.of(
                rule("xxe_entity", "<!\\s*(?:DOCTYPE|ENTITY)")));
        rules.put("redos", List.of(
                rule("redos_nested_quantifier", "\\([^()+*]*+[+*][^()]*+\\)\\s*(?:[+*]|\\{\\d)")));
        rules.put("prototype", List.of(
                rule("prototype_key", "__proto__|\\bconstructor\\s*[.\\]\"'][.\\]\"'\\s]*+\\[?\\s*[\"']?prototype|^\\s*(?:constructor|prototype)\\s*$")));
        return Map.copyOf(rules);
    }

    private static final Pattern ROUTE_SEGMENT = Pattern.compile("^(?:<(?:[^:>]+:)?([^>]+)>|\\{\\*?([^:}]+)(?::[^}]*)?\\}|:([^/?*]+)[?*]?)$");
    private static final Pattern WILDCARD_SEGMENT = Pattern.compile("^(?:<path:[^>]+>|\\{\\*?[^:}]+:(?:path|\\.\\*|\\.\\+)\\}|\\{\\*[^}]+\\}|:[^/?*]+\\*|\\*\\*)$");

    private static final Map<String, Risks> CACHE = new ConcurrentHashMap<>();

    // A servlet's handler methods, by the HTTP method each serves.
    private static final Map<String, String> SERVLET_HANDLERS = Map.of(
            "doGet", "GET", "doPost", "POST", "doPut", "PUT", "doPatch", "PATCH", "doDelete", "DELETE", "doHead", "HEAD", "doOptions", "OPTIONS");

    private RouteRiskCore() {}

    public record Input(String name, String value) {}

    public record CompiledRoute(Pattern pattern, List<String> names) {}

    public record Counts(int routes, int linked, int unlinked, int inputs) {
        public Counts(int routes, int linked, int unlinked) {
            this(routes, linked, unlinked, 0);
        }
    }

    public static String ruleFor(String sink, String value) {
        String text = value == null ? "" : value;
        List<Rule> rules = SINK_RULES.getOrDefault(sink, List.of());
        String found = check(sink, rules, text);
        if (found == null && text.indexOf('%') >= 0) {
            try {
                found = check(sink, rules, URLDecoder.decode(text, StandardCharsets.UTF_8));
            } catch (IllegalArgumentException ignored) {
                return null;
            }
        }
        return found;
    }

    private static String check(String sink, List<Rule> rules, String text) {
        String found = firstRule(rules, text);
        return found == null && sink.equals("sql") ? SqlTokenizerCore.classifyFields(text) : found;
    }

    private static String firstRule(List<Rule> rules, String text) {
        for (Rule rule : rules) {
            if (rule.pattern().matcher(text).find()) return rule.name();
        }
        return null;
    }

    /** Compiles a manifest route from any supported framework's syntax. */
    public static CompiledRoute compileRoute(String path) {
        StringBuilder pattern = new StringBuilder("^");
        List<String> names = new ArrayList<>();
        for (String segment : String.valueOf(path).split("/")) {
            if (segment.isEmpty()) continue;
            Matcher match = ROUTE_SEGMENT.matcher(segment);
            boolean named = match.matches();
            String name = "";
            if (named) {
                for (int group = 1; group <= match.groupCount(); group++) {
                    if (match.group(group) != null) name = match.group(group);
                }
            }
            if (WILDCARD_SEGMENT.matcher(segment).matches()) {
                names.add(name);
                pattern.append("/(.*)");
            } else if (segment.equals("*")) {
                names.add("");
                pattern.append("/([^/]+)");
            } else if (named) {
                names.add(name);
                pattern.append("/([^/]+)");
            } else {
                pattern.append('/').append(Pattern.quote(segment));
            }
        }
        return new CompiledRoute(Pattern.compile(pattern.append("/?$").toString()), List.copyOf(names));
    }

    private static String inputName(String name) {
        int bracket = name.indexOf('[');
        return bracket >= 0 ? name.substring(0, bracket) : name;
    }

    /** Text without a byte order mark and the spaces before its first character. */
    static String start(String body) {
        String text = body.stripLeading();
        return text.startsWith("\ufeff") ? text.substring(1).stripLeading() : text;
    }

    /** Whether a text is one JSON value and nothing more, as {"a":1}&b=2 isn't. */
    static boolean wholeJson(String text) {
        try {
            WHOLE.readTree(text);
            return true;
        } catch (IOException ex) {
            return false;
        }
    }

    /**
     * A body marked with a leading & was sent as a form: see RouteSchemaCore.sentAs.
     * Query values are strings, or lists of them for a parameter sent more than once.
     */
    public static List<Input> requestInputs(Map<String, ?> query, String body) {
        List<Input> items = new ArrayList<>();
        if (query != null) {
            for (Map.Entry<String, ?> entry : query.entrySet()) {
                if (entry.getKey() == null) continue;
                String name = inputName(entry.getKey());
                items.add(new Input(name, entry.getKey()));
                for (Object value : entry.getValue() instanceof java.util.Collection<?> list ? list : java.util.Collections.singletonList(entry.getValue())) {
                    if (value != null) items.add(new Input(name, String.valueOf(value)));
                }
            }
        }
        boolean form = body != null && body.startsWith("&");
        if (form) body = body.substring(1);
        if (body != null && !body.isEmpty()) {
            String stripped = start(body);
            boolean document = stripped.startsWith("{") || stripped.startsWith("[");
            if (document) {
                try {
                    walk(JSON.readTree(stripped), "", "", items, 0);
                    if (wholeJson(stripped)) {
                        if (form) for (String pair : laterPairs(body)) addPair(pair, items);
                        return items;
                    }
                } catch (IOException ex) {
                    // Not JSON after all: a form can start with a { too, as in {=1&id=2.
                }
                items.add(new Input("", body));
            }
            // Several records, as in NDJSON: each one's fields.
            if (document || SqlInjectionCore.allRecords(stripped)) {
                for (JsonNode record : SqlInjectionCore.records(stripped)) walk(record, "", "", items, 0);
            }
            if (body.contains("=")) {
                for (String pair : body.split("&")) addPair(pair, items);
            } else if (!document) {
                items.add(new Input("", body));
            }
        }
        return items;
    }

    private static void addPair(String pair, List<Input> items) {
        int equals = pair.indexOf('=');
        String key = decode(equals >= 0 ? pair.substring(0, equals) : pair);
        items.add(new Input(inputName(key), key));
        items.add(new Input(inputName(key), decode(equals >= 0 ? pair.substring(equals + 1) : "")));
    }

    /**
     * The name=value pairs after the first & in JSON. Sent with a form's type, as {"q":"&id=1&"}, it's
     * a form with an id to a form parser.
     */
    static List<String> laterPairs(String text) {
        return java.util.Arrays.stream(text.split("&")).skip(1).filter(pair -> pair.contains("=")).toList();
    }

    private static final Pattern ESCAPES = Pattern.compile("(?:%[0-9a-fA-F]{2})+");
    // Kept as sent: decoding these would add a segment, or change the text when a value is decoded later.
    private static final String KEPT = "/%+\\\u007f";

    /**
     * The path the container picks a route by, for one as sent: without ";" parameters, with single
     * slashes and its "." and ".." segments resolved, and with encoded letters decoded.
     */
    static String servedPath(String sent) {
        String plain = sent.indexOf(';') < 0 ? sent : sent.replaceAll(";[^/]*", "");
        String path = ExemptionsCore.canonicalPath(plain.replaceAll("/{2,}", "/"));
        return ESCAPES.matcher(path).replaceAll(run -> Matcher.quoteReplacement(unescape(run.group())));
    }

    private static String unescape(String run) {
        java.io.ByteArrayOutputStream bytes = new java.io.ByteArrayOutputStream();
        for (int at = 0; at < run.length(); at += 3) {
            int value = Integer.parseInt(run.substring(at + 1, at + 3), 16);
            if (value < 0x20 || KEPT.indexOf(value) >= 0) bytes.writeBytes(run.substring(at, at + 3).getBytes(StandardCharsets.US_ASCII));
            else bytes.write(value);
        }
        String text = bytes.toString(StandardCharsets.UTF_8);
        return text.indexOf('\ufffd') >= 0 ? run : text;
    }

    private static String decode(String text) {
        try {
            return URLDecoder.decode(text, StandardCharsets.UTF_8);
        } catch (IllegalArgumentException ex) {
            return text;
        }
    }

    // Nested values also count as the top-level field that holds them, as in {"user": {"$ne": 1}}.
    private static void walk(JsonNode value, String name, String root, List<Input> items, int depth) {
        if (depth > MAX_DEPTH || value == null || value.isNull()) return;
        if (value.isObject()) {
            for (Map.Entry<String, JsonNode> field : value.properties()) {
                String key = field.getKey();
                String top = root.isEmpty() ? key : root;
                items.add(new Input(key, key));
                if (!top.equals(key)) items.add(new Input(top, key));
                walk(field.getValue(), key, top, items, depth + 1);
            }
        } else if (value.isArray()) {
            for (JsonNode item : value) walk(item, name, root, items, depth + 1);
        } else {
            items.add(new Input(name, value.asText()));
            if (!root.isEmpty() && !root.equals(name)) items.add(new Input(root, value.asText()));
        }
    }

    private record RiskRoute(String path, CompiledRoute compiled, List<Map<?, ?>> risks) {}

    /** Saved risks for one manifest, compiled for lookup by request path. */
    public static final class Risks {
        private final List<RiskRoute> routes = new ArrayList<>();

        public Risks(Map<String, Object> manifest) {
            if (manifest != null && manifest.get("routes") instanceof Map<?, ?> all) {
                for (Map.Entry<?, ?> route : all.entrySet()) {
                    if (route.getValue() instanceof Map<?, ?> entry && entry.get("injection_risks") instanceof List<?> saved && !saved.isEmpty()) {
                        List<Map<?, ?>> risks = new ArrayList<>();
                        for (Object item : saved) {
                            if (item instanceof Map<?, ?> risk) risks.add(risk);
                        }
                        String path = String.valueOf(route.getKey());
                        routes.add(new RiskRoute(path, compileRoute(path), risks));
                    }
                }
            }
            // Exact routes win over routes with parameters.
            routes.sort(Comparator.<RiskRoute>comparingInt(route -> route.compiled().names().size())
                    .thenComparingInt(route -> -route.path().length()));
        }

        public boolean isEmpty() {
            return routes.isEmpty();
        }

        public List<Map<String, String>> inspect(String path, Map<String, ?> query, String body) {
            for (RiskRoute route : routes) {
                Matcher match = route.compiled().pattern().matcher(path == null ? "/" : path);
                if (match.matches()) return inspectRoute(route, match, query, body);
            }
            return List.of();
        }

        private static String text(Map<?, ?> risk, String key) {
            Object value = risk.get(key);
            return value == null ? "" : String.valueOf(value);
        }

        private static List<Map<String, String>> inspectRoute(RiskRoute route, Matcher match, Map<String, ?> query, String body) {
            List<Input> items = new ArrayList<>(requestInputs(query, body));
            List<String> names = route.compiled().names();
            for (int index = 0; index < names.size(); index++) {
                String value = match.group(index + 1);
                if (value != null && !value.isEmpty()) items.add(new Input(names.get(index), value));
            }
            List<Map<String, String>> events = new ArrayList<>();
            Set<String> seen = new HashSet<>();
            for (Map<?, ?> risk : route.risks()) {
                String sink = text(risk, "sink");
                String wanted = text(risk, "input");
                for (Input item : items) {
                    if (!wanted.isEmpty() && !wanted.equals(item.name())) continue;
                    String rule = ruleFor(sink, item.value());
                    if (rule != null && seen.add(sink + '\0' + wanted + '\0' + rule)) {
                        // The input name comes from the manifest, because request names are untrusted.
                        Map<String, String> event = new LinkedHashMap<>();
                        event.put("route", route.path());
                        event.put("sink", sink);
                        event.put("input", wanted);
                        event.put("rule", rule);
                        event.put("confidence", text(risk, "confidence"));
                        events.add(event);
                    }
                }
            }
            return events;
        }
    }

    static void clearCache() {
        CACHE.clear();
    }

    /**
     * Checks this request against its route's saved risks and logs matches. Returns the rule to
     * block with in block mode, and null otherwise. A failing check returns null.
     */
    public static String observe(AiwafRequest request, AiwafConfig config) {
        try {
            Risks risks = risks(config);
            if (risks == null) return null;
            String mode = mode(config);
            String body = RouteSchemaCore.sentBody(request);
            List<Map<String, String>> events = risks.inspect(request.routePath(), request.parameterValues(), body);
            // What the lookup left out, as a value's ;a=b.
            if (events.isEmpty()) events = risks.inspect(request.pathInContext(), request.parameterValues(), body);
            for (Map<String, String> event : events) {
                Map<String, String> line = new LinkedHashMap<>();
                line.put("event", "aiwaf.injection_risk");
                line.put("mode", mode);
                line.put("method", String.valueOf(request.method()));
                line.putAll(event);
                LOGGER.warning(JSON.writeValueAsString(line));
            }
            return mode.equals("block") && !events.isEmpty() ? events.get(0).get("rule") : null;
        } catch (IOException | RuntimeException ignored) {
            // A failing check must not break the request. Other protections still apply.
            return null;
        }
    }

    private static String mode(AiwafConfig config) {
        return config == null ? "off" : String.valueOf(config.injectionRiskMode).trim().toLowerCase(Locale.ROOT);
    }

    /** The saved risks to check requests against, or null when there are none or the checks are off. */
    private static Risks risks(AiwafConfig config) {
        String mode = mode(config);
        if (!(mode.equals("block") || mode.equals("log")) || !config.pathManifestEnabled) return null;
        String location = config.pathManifestPath == null || config.pathManifestPath.isBlank()
                ? PathManifestCore.DEFAULT_MANIFEST_PATH : config.pathManifestPath;
        Risks risks = CACHE.computeIfAbsent(location, key -> new Risks(PathManifestCore.loadManifest(Path.of(key))));
        return risks.isEmpty() ? null : risks;
    }

    /** Whether requests are checked against saved risks, whatever the general check's mode is. */
    static boolean active(AiwafConfig config) {
        try {
            return risks(config) != null;
        } catch (RuntimeException unreadable) {
            return false;
        }
    }

    public static String inputFromSource(String source) {
        String text = source == null ? "" : source;
        Matcher annotated = Pattern.compile("^@\\w+ (.+)$").matcher(text);
        if (annotated.matches()) return annotated.group(1);
        Matcher literal = Pattern.compile("\\(\"(.+?)\"\\)$").matcher(text);
        return literal.find() ? literal.group(1) : "";
    }

    static boolean viewMatches(String rawView, String entry, String file) {
        String view = rawView == null ? "" : rawView.replace('$', '.');
        if (view.isEmpty() || entry == null || entry.isEmpty()) return false;
        int dot = entry.indexOf('.');
        String owner = dot >= 0 ? entry.substring(0, dot) : entry;
        boolean named = view.equals(entry) || view.endsWith("." + entry) || view.equals(owner) || view.endsWith("." + owner);
        if (!named) return false;
        // Reflection gives package names. Same-named classes elsewhere are different routes.
        StringBuilder packagePath = new StringBuilder();
        for (String part : view.split("\\.")) {
            if (part.isEmpty() || !Character.isLowerCase(part.charAt(0)) || view.endsWith("." + part)) break;
            packagePath.append(part).append('/');
        }
        String normalized = "/" + String.valueOf(file).replace('\\', '/');
        return packagePath.isEmpty() || normalized.contains("/" + packagePath);
    }

    /** Replaces saved risks in a manifest with this report's findings, and counts the results. */
    @SuppressWarnings("unchecked")
    public static Counts applyReport(JavaSourceAnalysisCore.Report report, Map<String, Object> manifest) {
        return applyReport(report, manifest, InputSourcesCore.Sources.none());
    }

    /** As applyReport, adding the framework's, declared, OpenAPI and recorded inputs from sources. */
    @SuppressWarnings("unchecked")
    public static Counts applyReport(JavaSourceAnalysisCore.Report report, Map<String, Object> manifest, InputSourcesCore.Sources sources) {
        if (!(manifest.get("routes") instanceof Map<?, ?> rawRoutes)) {
            throw new IllegalArgumentException("The manifest has no routes");
        }
        Map<String, Object> routes = (Map<String, Object>) rawRoutes;
        for (Object entry : routes.values()) {
            if (entry instanceof Map<?, ?> data) {
                for (String key : List.of("injection_risks", "inputs", "inputs_complete", "inputs_incomplete", "inputs_by_method", "inputs_nested",
                        "inputs_types_by_method", "inputs_types_by_location", "inputs_unknown", "inputs_proven", "inputs_untyped",
                        "inputs_location_hints")) {
                    ((Map<String, Object>) data).remove(key);
                }
            }
        }
        int linked = 0;
        int unlinked = 0;
        Map<String, Map<String, Map<String, String>>> collected = new TreeMap<>();
        for (JavaSourceAnalysisCore.Finding finding : report.findings()) {
            String entry = finding.function().split(" -> ")[0];
            boolean matched = false;
            for (Map.Entry<String, Object> route : routes.entrySet()) {
                if (route.getValue() instanceof Map<?, ?> data
                        && PathManifestCore.views(data).stream().anyMatch(view -> viewMatches(view, entry,
                                finding.entryFile() == null || finding.entryFile().isEmpty() ? finding.file() : finding.entryFile()))) {
                    matched = true;
                    String input = inputFromSource(finding.source());
                    Map<String, String> risk = new LinkedHashMap<>();
                    risk.put("sink", finding.sink());
                    risk.put("input", input);
                    risk.put("confidence", finding.confidence());
                    collected.computeIfAbsent(route.getKey(), key -> new TreeMap<>()).put(finding.sink() + '\0' + input, risk);
                }
            }
            if (matched) linked++;
            else unlinked++;
        }
        collected.forEach((path, risks) ->
                ((Map<String, Object>) routes.get(path)).put("injection_risks", List.copyOf(risks.values())));
        // What each route reads, with types. A route whose handlers weren't all found gets none.
        Map<String, Set<String>> read = new HashMap<>();
        for (JavaInputSchemaCore.Inputs entry : report.inputs()) {
            for (Map.Entry<String, Object> route : routes.entrySet()) {
                if (!(route.getValue() instanceof Map<?, ?> data)) continue;
                List<String> matched = PathManifestCore.views(data).stream().filter(view -> viewMatches(view, entry.function(), entry.file())).toList();
                if (!matched.isEmpty()) {
                    read.computeIfAbsent(route.getKey(), key -> new HashSet<>()).addAll(matched);
                    Map<String, Object> target = (Map<String, Object>) data;
                    // The names each method's handlers read, so strict inputs can check each method's own.
                    Map<String, Object> viewMethods = target.get("view_methods") instanceof Map<?, ?> saved
                            ? (Map<String, Object>) saved : Map.of();
                    Map<String, Object> claims = target.get("_input_methods") instanceof Map<?, ?> saved
                            ? (Map<String, Object>) saved : new TreeMap<>();
                    Map<String, Object> codeTypes = target.get("_input_types") instanceof Map<?, ?> saved
                            ? (Map<String, Object>) saved : new TreeMap<>();
                    Map<String, Object> codeLocations = target.get("_input_locations") instanceof Map<?, ?> saved
                            ? (Map<String, Object>) saved : new TreeMap<>();
                    Map<String, Object> codeUnlocated = target.get("_input_unlocated") instanceof Map<?, ?> saved
                            ? (Map<String, Object>) saved : new TreeMap<>();
                    Map<String, Object> codeUnlocatedTypes = target.get("_input_unlocated_types") instanceof Map<?, ?> saved
                            ? (Map<String, Object>) saved : new TreeMap<>();
                    Map<String, Object> codeParameterReads = target.get("_input_parameter_reads") instanceof Map<?, ?> saved
                            ? (Map<String, Object>) saved : new TreeMap<>();
                    for (String view : matched) {
                        Object methods = viewMethods.getOrDefault(view, target.getOrDefault("methods", List.of()));
                        List<String> serves = new ArrayList<>();
                        for (Object method : methods instanceof List<?> list ? list : List.of()) serves.add(String.valueOf(method).toUpperCase(Locale.ROOT));
                        // A servlet's doGet, doPost or doPatch serves its own method, not the servlet's others.
                        String handler = entry.function().substring(entry.function().lastIndexOf('.') + 1);
                        String own = SERVLET_HANDLERS.get(handler);
                        if (own != null && serves.contains(own)) serves = own.equals("GET") && serves.contains("HEAD") ? List.of("GET", "HEAD") : List.of(own);
                        for (String upper : serves) {
                            Set<String> names = new TreeSet<>((java.util.Collection<String>) claims.getOrDefault(upper, List.of()));
                            names.addAll(entry.inputs().keySet());
                            claims.put(upper, List.copyOf(names));
                            // This method's own types and locations, apart from the other methods' reads.
                            Map<String, String> types = (Map<String, String>) codeTypes.computeIfAbsent(upper, key -> new TreeMap<String, String>());
                            entry.inputs().forEach((name, kind) -> types.merge(name, kind, (old, now) -> old.equals(now) ? old : "text"));
                            Map<String, Object> where = (Map<String, Object>) codeLocations.computeIfAbsent(upper, key -> new TreeMap<String, Object>());
                            entry.locations().forEach((place, located) -> {
                                Map<String, String> into = (Map<String, String>) where.computeIfAbsent(place, key -> new TreeMap<String, String>());
                                located.forEach((name, kind) -> into.merge(name, kind, (old, now) -> old.equals(now) ? old : "text"));
                            });
                            Set<String> unlocated = new TreeSet<>((java.util.Collection<String>) codeUnlocated.getOrDefault(upper, List.of()));
                            unlocated.addAll(entry.unlocated());
                            codeUnlocated.put(upper, List.copyOf(unlocated));
                            Map<String, String> unlocatedTyped = (Map<String, String>) codeUnlocatedTypes.computeIfAbsent(upper, key -> new TreeMap<String, String>());
                            entry.unlocatedTypes().forEach((name, kind) -> unlocatedTyped.merge(name, kind, (old, now) -> old.equals(now) ? old : "text"));
                            Set<String> paramReads = new TreeSet<>((java.util.Collection<String>) codeParameterReads.getOrDefault(upper, List.of()));
                            paramReads.addAll(entry.parameterReads());
                            codeParameterReads.put(upper, List.copyOf(paramReads));
                        }
                    }
                    target.put("_input_methods", claims);
                    target.put("_input_types", codeTypes);
                    target.put("_input_locations", codeLocations);
                    target.put("_input_unlocated", codeUnlocated);
                    target.put("_input_unlocated_types", codeUnlocatedTypes);
                    target.put("_input_parameter_reads", codeParameterReads);
                    if (!entry.unproven().isEmpty()) {
                        Set<String> unproven = target.get("_input_unproven") instanceof java.util.Collection<?> saved
                                ? new TreeSet<>((java.util.Collection<String>) saved) : new TreeSet<>();
                        unproven.addAll(entry.unproven());
                        target.put("_input_unproven", unproven);
                    }
                    // An input's inner keys are only known when every handler reading it has them.
                    Map<String, Object> nested = target.get("_nested") instanceof Map<?, ?> saved ? (Map<String, Object>) saved : new TreeMap<>();
                    Set<String> flat = target.get("_flat") instanceof Set<?> saved ? (Set<String>) saved : new TreeSet<>();
                    for (String name : entry.inputs().keySet()) {
                        // Its own keys (customer) or its elements' (lines[]), and deeper paths.
                        List<String> paths = entry.nested().keySet().stream().filter(path -> InputSourcesCore.topOf(path).equals(name)).toList();
                        if (paths.isEmpty()) {
                            flat.add(name);
                            continue;
                        }
                        for (String path : paths) {
                            Set<String> merged = new TreeSet<>((java.util.Collection<String>) nested.getOrDefault(path, List.of()));
                            merged.addAll(entry.nested().get(path));
                            nested.put(path, List.copyOf(merged));
                        }
                    }
                    target.put("_nested", nested);
                    target.put("_flat", flat);
                    Map<String, Object> inputs = target.get("inputs") instanceof Map<?, ?> saved
                            ? (Map<String, Object>) saved : new TreeMap<>();
                    entry.inputs().forEach((name, kind) -> inputs.merge(name, kind, (old, now) -> old.equals(now) ? old : "text"));
                    if (!entry.unknown().isEmpty()) {
                        List<Map<String, Object>> unknown = target.get("inputs_unknown") instanceof List<?> saved
                                ? new ArrayList<>((List<Map<String, Object>>) saved) : new ArrayList<>();
                        for (Map<String, Object> gap : entry.unknown()) {
                            Map<String, Object> diagnostic = new LinkedHashMap<>(gap);
                            diagnostic.put("route", route.getKey());
                            diagnostic.put("file", entry.file());
                            diagnostic.put("function", entry.function());
                            String handler = entry.function().substring(entry.function().lastIndexOf('.') + 1);
                            if (SERVLET_HANDLERS.containsKey(handler)) diagnostic.put("method", SERVLET_HANDLERS.get(handler));
                            if (!unknown.contains(diagnostic)) unknown.add(diagnostic);
                        }
                        target.put("inputs_unknown", unknown);
                    }
                    target.put("inputs", inputs);
                    target.put("inputs_complete", !Boolean.FALSE.equals(target.get("inputs_complete")) && entry.complete());
                    List<Map<String, Object>> reasons = target.get("inputs_incomplete") instanceof List<?> saved
                            ? new ArrayList<>((List<Map<String, Object>>) saved) : new ArrayList<>();
                    for (JavaInputSchemaCore.Reason reason : entry.reasons()) {
                        Map<String, Object> item = JavaInputSchemaCore.asMap(reason);
                        item.put("function", entry.function());
                        if (reasons.size() < 20 && !reasons.contains(item)) reasons.add(item);
                    }
                    if (reasons.isEmpty()) target.remove("inputs_incomplete");
                    else target.put("inputs_incomplete", reasons);
                }
            }
        }
        // A path several handlers serve is only complete when every one's code was read.
        read.forEach((path, seen) -> {
            Map<String, Object> target = (Map<String, Object>) routes.get(path);
            for (String view : new TreeSet<>(PathManifestCore.views(target))) {
                if (seen.contains(view)) continue;
                target.put("inputs_complete", false);
                List<Map<String, Object>> reasons = target.get("inputs_incomplete") instanceof List<?> saved
                        ? new ArrayList<>((List<Map<String, Object>>) saved) : new ArrayList<>();
                Map<String, Object> reason = new LinkedHashMap<>();
                reason.put("code", "unread_view");
                reason.put("detail", view + " also serves this path, and its code wasn't found");
                if (!reasons.contains(reason)) reasons.add(reason);
                target.put("inputs_incomplete", reasons);
            }
        });
        InputSourcesCore.Sources given = sources == null ? InputSourcesCore.Sources.none() : sources;
        // A framework list for a handler the audit didn't read still goes in, as incomplete
        // (finalize skips a route it can't tell was read otherwise).
        for (Map.Entry<String, Object> route : routes.entrySet()) {
            Map<String, Object> framework = given.framework().get(route.getKey());
            if (read.containsKey(route.getKey()) || framework == null || Boolean.TRUE.equals(framework.get("standalone"))
                    || !(route.getValue() instanceof Map<?, ?> raw)) continue;
            ((Map<String, Object>) raw).put("inputs_complete", false);
            ((Map<String, Object>) raw).put("inputs_incomplete", List.of(unreadReason((Map<String, Object>) raw)));
        }
        InputSourcesCore.Counts finalized = InputSourcesCore.finalize(routes, given);
        // A route none of whose handlers the audit read has inputs only from the framework or a
        // declaration: complete as a list, but its risks weren't looked for. So it isn't complete.
        int unread = 0;
        for (Map.Entry<String, Object> route : routes.entrySet()) {
            if (read.containsKey(route.getKey()) || !(route.getValue() instanceof Map<?, ?> raw)
                    || !raw.containsKey("inputs") || !Boolean.TRUE.equals(raw.get("inputs_complete"))) continue;
            Map<String, Object> data = (Map<String, Object>) raw;
            data.put("inputs_complete", false);
            data.put("inputs_incomplete", List.of(unreadReason(data)));
            data.remove("inputs_by_method");
            data.remove("inputs_nested");
            unread++;
        }
        Map<String, Integer> reasonCounts = new java.util.TreeMap<>(finalized.reasons());
        if (unread > 0) reasonCounts.merge("unread_view", unread, Integer::sum);
        InputSourcesCore.Counts completeness = new InputSourcesCore.Counts(
                finalized.complete() - unread, finalized.incomplete() + unread, reasonCounts);
        int typed = (int) routes.values().stream().filter(data -> data instanceof Map<?, ?> map && map.containsKey("inputs")).count();
        Map<String, Object> audit = new LinkedHashMap<>();
        audit.put("generated_at", Instant.now().truncatedTo(ChronoUnit.SECONDS).toString());
        audit.put("files_scanned", report.filesScanned());
        audit.put("linked_findings", linked);
        audit.put("unlinked_findings", unlinked);
        audit.put("routes_with_inputs", typed);
        audit.put("routes_with_complete_inputs", completeness.complete());
        if (!completeness.reasons().isEmpty()) audit.put("incomplete_input_reasons", completeness.reasons());
        manifest.put("injection_audit", audit);
        manifest.put("policy_hash", PathManifestCore.computePolicyHash(manifest));
        return new Counts(collected.size(), linked, unlinked, typed);
    }

    private static Map<String, Object> unreadReason(Map<String, Object> data) {
        List<String> views = new ArrayList<>(new TreeSet<>(PathManifestCore.views(data)));
        Map<String, Object> reason = new LinkedHashMap<>();
        reason.put("code", "unread_view");
        reason.put("detail", "the audit didn't read " + (views.isEmpty() ? "its handler" : String.join(", ", views)));
        return reason;
    }

    /** Saves a report's findings into an existing manifest file. */
    public static Counts updateManifest(JavaSourceAnalysisCore.Report report, Path manifestPath) {
        return updateManifest(report, manifestPath, InputSourcesCore.Sources.none());
    }

    /** As updateManifest, adding the framework's, declared, OpenAPI and recorded inputs from sources. */
    @SuppressWarnings("unchecked")
    public static Counts updateManifest(JavaSourceAnalysisCore.Report report, Path manifestPath, InputSourcesCore.Sources sources) {
        Map<String, Object> loaded = PathManifestCore.loadManifest(manifestPath);
        if (loaded.isEmpty()) {
            throw new IllegalArgumentException("Manifest not found or unreadable: " + manifestPath + ". Generate it first with init.");
        }
        Map<String, Object> manifest = JSON.convertValue(loaded, LinkedHashMap.class);
        Counts counts = applyReport(report, manifest, sources);
        PathManifestCore.writeManifest(manifest, manifestPath);
        return counts;
    }

    public static String formatCounts(Counts counts, String manifestPath) {
        String text = String.format(Locale.ROOT, "Saved %d possible injection paths to %d routes in %s.",
                counts.linked(), counts.routes(), manifestPath);
        return counts.unlinked() == 0 ? text
                : text + " " + counts.unlinked() + " couldn't be tied to a route, so they get no route-specific checks.";
    }

    private static String formatRouteList(List<String> items, int limit) {
        if (items.size() <= limit) return String.join(", ", items);
        return String.join(", ", items.subList(0, limit)) + " (+" + (items.size() - limit) + " more)";
    }

    /** Pre-strict-mode readiness summary across known names, open shapes/types, and routes needing declarations. */
    @SuppressWarnings("unchecked")
    public static String describeReview(Map<String, Object> manifest) {
        Object rawRoutes = manifest == null ? null : manifest.get("routes");
        if (!(rawRoutes instanceof Map<?, ?> map) || map.isEmpty()) return "";
        List<Map.Entry<String, Map<?, ?>>> routes = new ArrayList<>();
        for (Map.Entry<?, ?> entry : map.entrySet()) {
            if (entry.getKey() != null && entry.getValue() instanceof Map<?, ?> routeMap) {
                routes.add(Map.entry(String.valueOf(entry.getKey()), routeMap));
            }
        }
        if (routes.isEmpty()) return "";
        routes.sort(Map.Entry.comparingByKey());
        int knownNames = 0;
        int strictReady = 0;
        List<String> openTypeOrShape = new ArrayList<>();
        List<String> openNamedOnly = new ArrayList<>();
        List<String> needDeclaration = new ArrayList<>();
        List<String> declaredOpenRoutes = new ArrayList<>();
        for (Map.Entry<String, Map<?, ?>> item : routes) {
            String path = item.getKey();
            Map<?, ?> entry = item.getValue();
            boolean complete = Boolean.TRUE.equals(entry.get("inputs_complete"));
            boolean declaredOpen = Boolean.TRUE.equals(entry.get("inputs_declared_open")) && !complete;
            List<?> untyped = entry.get("inputs_untyped") instanceof List<?> list ? list : List.of();
            List<?> unknown = entry.get("inputs_unknown") instanceof List<?> list ? list : List.of();
            List<?> hints = entry.get("inputs_location_hints") instanceof List<?> list ? list : List.of();
            List<?> reasons = entry.get("inputs_incomplete") instanceof List<?> list ? list : List.of();
            boolean hasUnknown = !untyped.isEmpty() || !unknown.isEmpty() || !complete;
            if (complete) knownNames++;
            if (complete && !hasUnknown && hints.isEmpty()) strictReady++;
            if (hasUnknown) {
                Set<String> fields = new java.util.LinkedHashSet<>();
                for (Object u : untyped) if (u != null) fields.add(String.valueOf(u));
                if (fields.isEmpty()) {
                    for (Object rawUnknown : unknown) {
                        if (rawUnknown instanceof Map<?, ?> uMap && uMap.get("field") != null) {
                            fields.add(String.valueOf(uMap.get("field")));
                        }
                    }
                }
                if (complete && !fields.isEmpty()) {
                    String label = path + " (" + String.join(", ", fields) + ")";
                    openTypeOrShape.add(label);
                    openNamedOnly.add(label);
                } else {
                    openTypeOrShape.add(path);
                }
            }
            if (declaredOpen) declaredOpenRoutes.add(path);
            if ((!complete && !declaredOpen) || !hints.isEmpty()) {
                List<String> tags = new ArrayList<>();
                if (!declaredOpen) {
                    for (Object rawReason : reasons) {
                        if (rawReason instanceof Map<?, ?> rMap && rMap.get("code") != null) {
                            String code = String.valueOf(rMap.get("code"));
                            if (!tags.contains(code)) tags.add(code);
                        }
                    }
                }
                for (Object rawHint : hints) {
                    if (rawHint instanceof Map<?, ?> hMap && hMap.get("field") != null) {
                        Object method = hMap.get("method");
                        tags.add((method != null && !String.valueOf(method).isEmpty() ? method + "." : "")
                                + hMap.get("field") + " location");
                    }
                }
                needDeclaration.add(tags.isEmpty() ? path : path + " (" + String.join(", ", tags) + ")");
            }
        }
        List<String> lines = new ArrayList<>();
        lines.add(String.format(Locale.ROOT,
                "Strict-mode review: %d of %d routes have complete names and types; %d with known input names, %d with unknown types or nested shapes, %d need an explicit declaration",
                strictReady, routes.size(), knownNames, openTypeOrShape.size(), needDeclaration.size()));
        if (!openNamedOnly.isEmpty()) {
            lines.add("Routes with known input names but unknown types or nested shapes: " + formatRouteList(openNamedOnly, 6));
        }
        if (!declaredOpenRoutes.isEmpty()) {
            lines.add("Routes declared intentionally open: " + formatRouteList(declaredOpenRoutes, 6));
        }
        if (!needDeclaration.isEmpty()) {
            lines.add("Routes needing an explicit declaration before strict mode: " + formatRouteList(needDeclaration, 6));
        }
        return String.join(System.lineSeparator(), lines);
    }
}
