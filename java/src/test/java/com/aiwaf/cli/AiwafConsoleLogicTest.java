package com.aiwaf.cli;

import org.junit.jupiter.api.Test;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AiwafConsoleLogicTest {

    private static final String VULNERABLE = """
            @RestController
            class App {
                @PostMapping("/login")
                String view(@RequestParam String value) throws Exception {
                    Runtime.getRuntime().exec(value);
                    return "ok";
                }
            }
            """;

    @Test
    void audit_returns_exit_codes_and_writes_reports(@org.junit.jupiter.api.io.TempDir java.nio.file.Path directory) throws Exception {
        java.nio.file.Files.writeString(directory.resolve("App.java"), VULNERABLE);
        String root = directory.toString();
        java.nio.file.Path report = directory.resolve("report.json");

        assertEquals(0, AiwafConsole.handleAudit(new String[]{"audit", root, "--output", report.toString()}));
        assertTrue(java.nio.file.Files.readString(report).contains("found 1 possible"));
        assertEquals(1, AiwafConsole.handleAudit(new String[]{"audit", root, "--fail-on-findings", "--output", report.toString()}));
        assertEquals(0, AiwafConsole.handleAudit(new String[]{"audit", root, "--format", "json", "--output", report.toString()}));
        assertTrue(java.nio.file.Files.readString(report).contains("\"language\" : \"java\""));
        assertEquals(2, AiwafConsole.handleAudit(new String[]{"audit", root, "--format", "xml"}));
        assertEquals(2, AiwafConsole.handleAudit(new String[]{"audit", root, "--output"}));
        assertEquals(2, AiwafConsole.handleAudit(new String[]{"audit", directory.resolve("missing").toString()}));
    }

    @Test
    void audit_saves_findings_to_a_manifest(@org.junit.jupiter.api.io.TempDir java.nio.file.Path directory) throws Exception {
        java.nio.file.Files.writeString(directory.resolve("App.java"), VULNERABLE);
        java.nio.file.Path manifest = directory.resolve("paths.json");
        String root = directory.toString();
        java.nio.file.Path report = directory.resolve("report.txt");
        assertEquals(2, AiwafConsole.handleAudit(new String[]{"audit", root, "--output", report.toString(), "--manifest", manifest.toString()}));
        assertEquals(2, AiwafConsole.handleAudit(new String[]{"audit", root, "--manifest"}));
        AiwafConsole.main(new String[]{"init", "--source", root, "--output", manifest.toString()});
        assertEquals(0, AiwafConsole.handleAudit(new String[]{"audit", root, "--output", report.toString(), "--manifest", manifest.toString()}));
        assertTrue(java.nio.file.Files.readString(manifest).contains("injection_risks"));
    }

    @Test
    void init_can_read_routes_from_source(@org.junit.jupiter.api.io.TempDir java.nio.file.Path directory) throws Exception {
        java.nio.file.Files.writeString(directory.resolve("App.java"), VULNERABLE);
        java.nio.file.Path manifest = directory.resolve("out").resolve("paths.json");
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        PrintStream oldOut = System.out;
        System.setOut(new PrintStream(out));
        try {
            AiwafConsole.main(new String[]{"init", "--source", directory.toString(), "--output", manifest.toString()});
        } finally {
            System.setOut(oldOut);
        }
        String content = java.nio.file.Files.readString(manifest);
        assertTrue(content.contains("/login"));
        assertTrue(content.contains("java-source"));
        // init saves the audit's findings for the route's checks.
        assertTrue(content.contains("injection_risks"));

        java.nio.file.Path plain = directory.resolve("plain.json");
        System.setOut(new PrintStream(new ByteArrayOutputStream()));
        try {
            AiwafConsole.main(new String[]{"init", "--source", directory.toString(), "--output", plain.toString(), "--no-audit"});
        } finally {
            System.setOut(oldOut);
        }
        assertTrue(!java.nio.file.Files.readString(plain).contains("injection_risks"));
    }

    @Test
    void geo_and_exempt_path_commands_are_supported() {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        PrintStream oldOut = System.out;
        System.setOut(new PrintStream(out));
        try {
            AiwafConsole.main(new String[]{"geo", "add", "US"});
            AiwafConsole.main(new String[]{"geo", "list"});
            AiwafConsole.main(new String[]{"exempt-path", "add", "/health", "--reason", "Health check"});
            AiwafConsole.main(new String[]{"exempt-path", "list"});
        } finally {
            System.setOut(oldOut);
        }
        String output = out.toString();
        assertTrue(output.contains("US"));
        assertTrue(output.contains("/health"));
    }

    @Test
    void export_import_and_reset_commands_are_supported() {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        PrintStream oldOut = System.out;
        System.setOut(new PrintStream(out));
        try {
            AiwafConsole.main(new String[]{"add", "blocklist", "198.51.100.99", "--reason", "test"});
            AiwafConsole.main(new String[]{"export", "aiwaf-console-export.bin"});
            AiwafConsole.main(new String[]{"reset"});
            AiwafConsole.main(new String[]{"import", "aiwaf-console-export.bin"});
            AiwafConsole.main(new String[]{"list", "blocklist"});
        } finally {
            System.setOut(oldOut);
        }
        String output = out.toString();
        assertTrue(output.contains("198.51.100.99"));
    }

    @Test
    void reset_flags_support_python_style_selective_behavior() {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        PrintStream oldOut = System.out;
        System.setOut(new PrintStream(out));
        try {
            AiwafConsole.main(new String[]{"add", "blocklist", "198.51.100.130", "--reason", "test"});
            AiwafConsole.main(new String[]{"add", "allowlist", "203.0.113.130"});
            AiwafConsole.main(new String[]{"add", "keyword", "login"});

            AiwafConsole.main(new String[]{"reset", "--blocklist"});
            AiwafConsole.main(new String[]{"list", "blocklist"});
            AiwafConsole.main(new String[]{"list", "allowlist"});
            AiwafConsole.main(new String[]{"list", "keywords"});

            AiwafConsole.main(new String[]{"reset", "--exemptions-only"});
            AiwafConsole.main(new String[]{"list", "allowlist"});
            AiwafConsole.main(new String[]{"list", "keywords"});

            AiwafConsole.main(new String[]{"reset", "--keywords"});
            AiwafConsole.main(new String[]{"list", "keywords"});
        } finally {
            System.setOut(oldOut);
        }
        String output = out.toString();
        assertTrue(output.contains("203.0.113.130"));
        assertTrue(output.contains("login"));
    }

    @Test
    void import_command_returns_noop_for_invalid_file() {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        PrintStream oldOut = System.out;
        System.setOut(new PrintStream(out));
        try {
            AiwafConsole.main(new String[]{"import", "missing-file.bin"});
        } finally {
            System.setOut(oldOut);
        }
        assertTrue(out.toString().contains("noop"));
    }

    @Test
    void list_all_and_path_exemptions_alias_are_supported() {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        PrintStream oldOut = System.out;
        System.setOut(new PrintStream(out));
        try {
            AiwafConsole.main(new String[]{"add", "geo", "FR"});
            AiwafConsole.main(new String[]{"add", "path-exemptions", "/status", "--reason", "Status endpoint"});
            AiwafConsole.main(new String[]{"list", "all"});
            AiwafConsole.main(new String[]{"list", "path-exemptions"});
        } finally {
            System.setOut(oldOut);
        }
        String output = out.toString();
        assertTrue(output.contains("geo="));
        assertTrue(output.contains("path_exemptions="));
        assertTrue(output.contains("FR"));
        assertTrue(output.contains("/status"));
    }

    @Test
    void invalid_console_commands_print_usage() {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        PrintStream oldOut = System.out;
        System.setOut(new PrintStream(out));
        try {
            AiwafConsole.main(new String[]{"list", "unknown-target"});
            AiwafConsole.main(new String[]{"geo", "unknown-action"});
        } finally {
            System.setOut(oldOut);
        }
        assertTrue(out.toString().contains("Usage:"));
    }

    @Test
    void invalid_add_remove_targets_return_noop() {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        PrintStream oldOut = System.out;
        System.setOut(new PrintStream(out));
        try {
            AiwafConsole.main(new String[]{"add", "unknown", "value"});
            AiwafConsole.main(new String[]{"remove", "unknown", "value"});
        } finally {
            System.setOut(oldOut);
        }
        String output = out.toString();
        assertTrue(output.contains("noop"));
    }

    @org.springframework.web.bind.annotation.RestController
    public static class OrdersController {
        @org.springframework.web.bind.annotation.GetMapping("/orders")
        public String list() { return "[]"; }
    }

    private static String stderrOf(Runnable action) {
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        PrintStream oldErr = System.err;
        PrintStream oldOut = System.out;
        System.setErr(new PrintStream(err));
        System.setOut(new PrintStream(new ByteArrayOutputStream()));
        try {
            action.run();
        } finally {
            System.setErr(oldErr);
            System.setOut(oldOut);
        }
        return err.toString();
    }

    @Test
    void init_writes_nothing_when_it_finds_no_routes(@org.junit.jupiter.api.io.TempDir java.nio.file.Path directory) throws Exception {
        java.nio.file.Path manifest = directory.resolve("paths.json");
        java.nio.file.Files.writeString(manifest, "{\"routes\": {\"/kept\": {}}}");
        java.nio.file.Path empty = java.nio.file.Files.createDirectory(directory.resolve("empty"));
        int[] status = new int[1];
        String err = stderrOf(() -> status[0] = AiwafConsole.handleGenerateManifest(
                new String[]{"init", "--source", empty.toString(), "--output", manifest.toString()}));
        assertEquals(1, status[0]);
        assertTrue(err.contains("No routes found in " + empty + " (java-source), so " + manifest + " was not written"), err);
        assertEquals("{\"routes\": {\"/kept\": {}}}", java.nio.file.Files.readString(manifest));
    }

    @Test
    void init_fails_with_a_status_and_a_reason(@org.junit.jupiter.api.io.TempDir java.nio.file.Path directory) {
        String output = directory.resolve("paths.json").toString();
        int[] status = new int[1];
        assertTrue(stderrOf(() -> status[0] = AiwafConsole.handleGenerateManifest(new String[]{"init"})).contains("Usage: aiwaf-cli init"));
        assertEquals(2, status[0]);
        assertTrue(stderrOf(() -> status[0] = AiwafConsole.handleGenerateManifest(new String[]{"init", "--class", "demo.Missing", "--output", output}))
                .contains("Controller class not found: demo.Missing"));
        assertEquals(1, status[0]);
        assertTrue(stderrOf(() -> status[0] = AiwafConsole.handleGenerateManifest(new String[]{"init", "--app", "demo.MissingApp", "--output", output}))
                .contains("Spring application class not found: demo.MissingApp"));
        assertEquals(1, status[0]);
        assertTrue(stderrOf(() -> status[0] = AiwafConsole.handleGenerateManifest(new String[]{"init", "--source", directory.resolve("nowhere").toString(), "--output", output}))
                .contains("Error generating manifest"));
        assertEquals(1, status[0]);
        assertTrue(!java.nio.file.Files.exists(java.nio.file.Path.of(output)));
    }

    @Test
    void init_reads_one_controller_class(@org.junit.jupiter.api.io.TempDir java.nio.file.Path directory) throws Exception {
        java.nio.file.Path manifest = directory.resolve("paths.json");
        int[] status = new int[1];
        stderrOf(() -> status[0] = AiwafConsole.handleGenerateManifest(new String[]{
                "init", "--class", OrdersController.class.getName(), "--output", manifest.toString(), "--no-audit"}));
        assertEquals(0, status[0]);
        assertTrue(java.nio.file.Files.readString(manifest).contains("/orders"));
    }

    @org.springframework.web.bind.annotation.RestController
    public static class PagedController {
        @org.springframework.web.bind.annotation.GetMapping("/paged")
        public String list(@org.springframework.web.bind.annotation.RequestParam("page") int page) { return "[]"; }
    }

    @Test
    void init_without_the_audit_keeps_typed_inputs_but_not_as_complete(@org.junit.jupiter.api.io.TempDir java.nio.file.Path directory) throws Exception {
        java.nio.file.Path manifest = directory.resolve("paths.json");
        int[] status = new int[1];
        stderrOf(() -> status[0] = AiwafConsole.handleGenerateManifest(new String[]{
                "init", "--class", PagedController.class.getName(), "--output", manifest.toString(), "--no-audit"}));
        assertEquals(0, status[0]);
        String text = java.nio.file.Files.readString(manifest);
        assertTrue(text.contains("\"page\" : \"int\"") || text.contains("\"page\":\"int\""), text);
        assertTrue(text.contains("not_audited"), text);
        assertTrue(!text.contains("injection_audit"), text);

        java.nio.file.Files.writeString(directory.resolve("App.java"), VULNERABLE);
        java.nio.file.Path source = directory.resolve("source.json");
        stderrOf(() -> status[0] = AiwafConsole.handleGenerateManifest(new String[]{
                "init", "--source", directory.toString(), "--output", source.toString(), "--no-audit"}));
        assertEquals(0, status[0]);
        String parsed = java.nio.file.Files.readString(source);
        assertTrue(parsed.contains("not_audited") && !parsed.contains("injection_risks") && !parsed.contains("injection_audit"), parsed);
    }

    @Test
    void init_keeps_the_old_manifest_when_the_audit_source_is_missing(@org.junit.jupiter.api.io.TempDir java.nio.file.Path directory) throws Exception {
        java.nio.file.Path manifest = directory.resolve("paths.json");
        java.nio.file.Files.writeString(manifest, "{\"routes\": {\"/kept\": {}}}");
        int[] status = new int[1];
        String err = stderrOf(() -> status[0] = AiwafConsole.handleGenerateManifest(new String[]{
                "init", "--class", PagedController.class.getName(), "--output", manifest.toString(),
                "--audit-source", directory.resolve("nowhere").toString()}));
        assertEquals(1, status[0]);
        assertTrue(err.contains("doesn't exist, so " + manifest + " was not written"), err);
        assertEquals("{\"routes\": {\"/kept\": {}}}", java.nio.file.Files.readString(manifest));
    }

    @Test
    void an_audit_that_reads_no_files_counts_as_no_audit(@org.junit.jupiter.api.io.TempDir java.nio.file.Path directory) throws Exception {
        java.nio.file.Path manifest = directory.resolve("paths.json");
        java.nio.file.Path empty = java.nio.file.Files.createDirectory(directory.resolve("empty"));
        int[] status = new int[1];
        String err = stderrOf(() -> status[0] = AiwafConsole.handleGenerateManifest(new String[]{
                "init", "--class", PagedController.class.getName(), "--output", manifest.toString(), "--audit-source", empty.toString()}));
        assertEquals(0, status[0]);
        assertTrue(err.contains("found no Java files"), err);
        String text = java.nio.file.Files.readString(manifest);
        assertTrue(text.contains("not_audited") && !text.contains("injection_audit"), text);
    }

    @Test
    void a_route_whose_handler_the_audit_never_read_is_not_complete(@org.junit.jupiter.api.io.TempDir java.nio.file.Path directory) throws Exception {
        java.nio.file.Path manifest = directory.resolve("paths.json");
        java.nio.file.Path unrelated = java.nio.file.Files.createDirectory(directory.resolve("unrelated"));
        java.nio.file.Files.writeString(unrelated.resolve("Other.java"), "class Other { int x() { return 1; } }\n");
        int[] status = new int[1];
        stderrOf(() -> status[0] = AiwafConsole.handleGenerateManifest(new String[]{
                "init", "--class", PagedController.class.getName(), "--output", manifest.toString(), "--audit-source", unrelated.toString()}));
        assertEquals(0, status[0]);
        String text = java.nio.file.Files.readString(manifest);
        assertTrue(text.contains("unread_view") && text.contains("\"inputs_complete\" : false"), text);
    }

    @Test
    void init_fails_clearly_and_preserves_manifest_when_configured_policy_inputs_fail(@org.junit.jupiter.api.io.TempDir java.nio.file.Path directory) throws Exception {
        java.nio.file.Files.writeString(directory.resolve("App.java"), VULNERABLE);
        java.nio.file.Path badJson = java.nio.file.Files.writeString(directory.resolve("bad.json"), "{bad json");
        java.nio.file.Path badJsonl = java.nio.file.Files.writeString(directory.resolve("bad.jsonl"), "not json\n");
        java.nio.file.Path arrayJson = java.nio.file.Files.writeString(directory.resolve("array.json"), "[]");
        java.nio.file.Path badRouteJson = java.nio.file.Files.writeString(directory.resolve("bad-route.json"), "{\"/orders\": \"bad\"}");
        java.nio.file.Path badTypeJson = java.nio.file.Files.writeString(directory.resolve("bad-type.json"), "{\"/orders\": {\"inputs\": {\"q\": 123}}}");
        java.nio.file.Path typoKeyJson = java.nio.file.Files.writeString(directory.resolve("typo-inputs.json"), "{\"/orders\": {\"complet\": false}}");
        java.nio.file.Path manifest = directory.resolve("paths.json");
        String previous = "{\"routes\": {\"/kept\": {\"methods\": [\"GET\"]}}}";

        // Missing optional defaults still succeed.
        int[] status = new int[1];
        stderrOf(() -> status[0] = AiwafConsole.handleGenerateManifest(
                new String[]{"init", "--source", directory.toString(), "--output", manifest.toString()}, java.util.Map.of()));
        assertEquals(0, status[0]);

        for (java.util.List<String> pair : java.util.List.of(
                java.util.List.of("AIWAF_INPUTS_FILE", directory.resolve("missing.json").toString()),
                java.util.List.of("AIWAF_INPUTS_FILE", badJson.toString()),
                java.util.List.of("AIWAF_INPUTS_FILE", arrayJson.toString()),
                java.util.List.of("AIWAF_INPUTS_FILE", badRouteJson.toString()),
                java.util.List.of("AIWAF_INPUTS_FILE", badTypeJson.toString()),
                java.util.List.of("AIWAF_INPUTS_FILE", typoKeyJson.toString(), "typo-inputs.json", "/orders", "complet"),
                java.util.List.of("AIWAF_OPENAPI_SPEC", directory.resolve("missing-spec.json").toString()),
                java.util.List.of("AIWAF_OPENAPI_SPEC", badJson.toString()),
                java.util.List.of("AIWAF_OBSERVED_INPUTS", directory.resolve("missing.jsonl").toString()),
                java.util.List.of("AIWAF_OBSERVED_INPUTS", badJsonl.toString())
        )) {
            java.nio.file.Files.writeString(manifest, previous);
            String envVar = pair.get(0);
            String value = pair.get(1);
            String err = stderrOf(() -> status[0] = AiwafConsole.handleGenerateManifest(
                    new String[]{"init", "--source", directory.toString(), "--output", manifest.toString()},
                    java.util.Map.of(envVar, value)));
            assertEquals(1, status[0], envVar + "=" + value);
            assertTrue(err.contains(envVar), err);
            for (int i = 2; i < pair.size(); i++) {
                assertTrue(err.contains(pair.get(i)), err);
            }
            assertEquals(previous, java.nio.file.Files.readString(manifest));
        }

        // Default .aiwaf/inputs.json must also fail fast on misspelled route keys and support valid complete: false.
        java.nio.file.Path openDir = java.nio.file.Files.createDirectories(directory.resolve("open-app"));
        java.nio.file.Files.writeString(openDir.resolve("OpenServlet.java"), """
                @WebServlet("/open")
                class OpenServlet extends HttpServlet {
                    protected void doPost(HttpServletRequest req, HttpServletResponse res) throws Exception {
                        res.getWriter().write(req.getParameterMap().toString());
                    }
                }
                """);
        java.nio.file.Path defaultAiwaf = java.nio.file.Files.createDirectories(openDir.resolve(".aiwaf"));
        java.nio.file.Files.writeString(defaultAiwaf.resolve("inputs.json"), "{\"/open\": {\"complet\": false}}");
        java.nio.file.Path openManifest = openDir.resolve("paths.json");
        java.nio.file.Files.writeString(openManifest, previous);
        String defaultErr = stderrOf(() -> status[0] = AiwafConsole.handleGenerateManifest(
                new String[]{"init", "--source", openDir.toString(), "--output", openManifest.toString()}, java.util.Map.of()));
        assertEquals(1, status[0]);
        assertTrue(defaultErr.contains("inputs.json") && defaultErr.contains("/open") && defaultErr.contains("complet"), defaultErr);
        assertEquals(previous, java.nio.file.Files.readString(openManifest));

        java.nio.file.Files.writeString(defaultAiwaf.resolve("inputs.json"), "{\"/open\": {\"inputs\": {\"note\": \"text\"}, \"complete\": false}}");
        ByteArrayOutputStream openOut = new ByteArrayOutputStream();
        PrintStream savedOut = System.out;
        System.setOut(new PrintStream(openOut));
        try {
            assertEquals(0, AiwafConsole.handleGenerateManifest(
                    new String[]{"init", "--source", openDir.toString(), "--output", openManifest.toString()}, java.util.Map.of()));
        } finally {
            System.setOut(savedOut);
        }
        String openStdout = openOut.toString();
        assertTrue(openStdout.contains("0 need an explicit declaration"), openStdout);
        assertTrue(openStdout.contains("Routes declared intentionally open: /open"), openStdout);
        assertTrue(!openStdout.contains("Routes needing an explicit declaration"), openStdout);
        var openJson = new com.fasterxml.jackson.databind.ObjectMapper().readTree(java.nio.file.Files.readString(openManifest));
        assertEquals(false, openJson.at("/routes/~1open/inputs_complete").asBoolean());
        assertEquals(true, openJson.at("/routes/~1open/inputs_declared_open").asBoolean());
        assertEquals("text", openJson.at("/routes/~1open/inputs/note").asText());
    }

    @Test
    void init_prints_advisory_location_hint_and_suppresses_it_once_declared(@org.junit.jupiter.api.io.TempDir java.nio.file.Path directory) throws Exception {
        java.nio.file.Files.writeString(directory.resolve("Orders.java"), """
                import com.fasterxml.jackson.databind.*;
                import jakarta.servlet.annotation.WebServlet;
                import jakarta.servlet.http.*;
                @WebServlet("/orders")
                class Orders extends HttpServlet {
                    private final ObjectMapper mapper = new ObjectMapper();
                    protected void doPost(HttpServletRequest req, HttpServletResponse res) throws Exception {
                        int limit = Integer.parseInt(req.getParameter("limit"));
                        JsonNode body = mapper.readTree(req.getInputStream());
                        res.getWriter().write(limit + ":" + body.get("limit"));
                    }
                }
                """);
        java.nio.file.Path manifest = directory.resolve("paths.json");
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        PrintStream oldOut = System.out;
        int code;
        System.setOut(new PrintStream(out));
        try {
            code = AiwafConsole.handleGenerateManifest(
                    new String[]{"init", "--source", directory.toString(), "--output", manifest.toString()}, java.util.Map.of());
        } finally {
            System.setOut(oldOut);
        }
        assertEquals(0, code);
        String stdout = out.toString();
        assertTrue(stdout.contains("/orders") && stdout.contains("POST") && stdout.contains("limit"), stdout);
        assertTrue(stdout.contains("\"locations\": {\"POST\": {\"query\": [\"limit\"]}}"), stdout);
        assertTrue(stdout.contains("Strict-mode review: 0 of 1 routes have complete names and types; 1 with known input names, 1 with unknown types or nested shapes, 1 need an explicit declaration"), stdout);
        assertTrue(stdout.contains("Routes with known input names but unknown types or nested shapes: /orders (limit)"), stdout);
        assertTrue(stdout.contains("Routes needing an explicit declaration before strict mode: /orders (POST.limit location)"), stdout);

        // Once declared in .aiwaf/inputs.json, the advisory hint is suppressed and location type is resolved.
        java.nio.file.Files.createDirectories(directory.resolve(".aiwaf"));
        java.nio.file.Files.writeString(directory.resolve(".aiwaf/inputs.json"), """
                {"routes": {"/orders": {"locations": {"POST": {"query": ["limit"]}}, "complete": false}}}
                """);
        ByteArrayOutputStream afterOut = new ByteArrayOutputStream();
        System.setOut(new PrintStream(afterOut));
        try {
            code = AiwafConsole.handleGenerateManifest(
                    new String[]{"init", "--source", directory.toString(), "--output", manifest.toString()}, java.util.Map.of());
        } finally {
            System.setOut(oldOut);
        }
        assertEquals(0, code);
        String afterStdout = afterOut.toString();
        assertTrue(!afterStdout.contains("Location hint:"), afterStdout);
        assertTrue(afterStdout.contains("0 need an explicit declaration"), afterStdout);
        var json = new com.fasterxml.jackson.databind.ObjectMapper().readTree(java.nio.file.Files.readString(manifest));
        assertEquals("int", json.at("/routes/~1orders/inputs_types_by_location/POST/query/limit").asText());
        assertTrue(json.at("/routes/~1orders/inputs_location_hints").isMissingNode());
    }
}
