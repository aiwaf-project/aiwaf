package com.aiwaf.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.io.StringReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class InitTelemetryTest {
    @TempDir
    Path directory;

    /** Stands in for com.aiwaf.telemetry.AiwafTelemetry: the same static methods. */
    public static final class FakeClient {
        static final List<List<Object>> CALLS = new ArrayList<>();
        static boolean consent = true;
        static boolean broken;

        public static boolean askConsent(BufferedReader in, PrintStream out, boolean interactive) {
            CALLS.add(List.of("askConsent", interactive));
            return consent;
        }

        public static void configure(String aiwafVersion, String framework, String frameworkVersion) {
            CALLS.add(java.util.Arrays.asList("configure", aiwafVersion, framework));
        }

        public static void reportException(Throwable error) {
            CALLS.add(List.of("reportException", error.getClass().getSimpleName()));
        }

        public static void reportInit(String command, String outcome, String failure, long routes, long incomplete, Map<String, ? extends Number> reasons) {
            if (broken) throw new IllegalStateException("boom");
            CALLS.add(java.util.Arrays.asList("reportInit", command, outcome, failure, routes, incomplete, new LinkedHashMap<>(reasons)));
        }

        public static void flush() {
            CALLS.add(List.of("flush"));
        }

        static List<List<Object>> named(String name) {
            return CALLS.stream().filter(call -> call.get(0).equals(name)).toList();
        }
    }

    @BeforeEach
    void reset() {
        FakeClient.CALLS.clear();
        FakeClient.consent = true;
        FakeClient.broken = false;
    }

    static void finish(InitTelemetry.Run run, int status) {
        InitTelemetry.finish(run, status, FakeClient.class, new BufferedReader(new StringReader("")),
                new PrintStream(new ByteArrayOutputStream()), true);
    }

    static final Map<String, Object> MANIFEST = Map.of("routes", Map.of(
            "/a", Map.of("inputs_complete", true),
            "/b", Map.of("inputs_complete", false, "inputs_incomplete", List.of(
                    Map.of("code", "unread_view", "detail", "src/A.java"), Map.of("code", "unread_view"), Map.of("code", "helper_not_followed"))),
            "/c", Map.of("inputs_complete", false, "inputs_incomplete", List.of(Map.of("code", "unread_view"), "x", Map.of("detail", "no code"))),
            "/d", "not a route"));

    @Test
    void manifestCountsCountsEachReasonCodeOncePerRoute() {
        Map<String, Long> reasons = new LinkedHashMap<>();
        long[] counts = InitTelemetry.manifestCounts(MANIFEST, reasons);
        assertEquals(4, counts[0]);
        assertEquals(2, counts[1]);
        assertEquals(Map.of("unread_view", 2L, "helper_not_followed", 1L), reasons);
        assertEquals(0, InitTelemetry.manifestCounts(null, new LinkedHashMap<>())[0]);
    }

    @Test
    void theTelemetryClientIsOptional() {
        // The real client is a test dependency, so a missing one is a class name that doesn't exist.
        assertNull(InitTelemetry.loadClient("com.aiwaf.telemetry.NotInstalled"));
        InitTelemetry.finish(new InitTelemetry.Run("init"), 0, null, null, null, false);
    }

    @Test
    void aSuccessfulRunSendsOneReport() {
        InitTelemetry.Run run = new InitTelemetry.Run("init");
        run.framework = "spring";
        run.manifest = MANIFEST;
        finish(run, 0);
        assertEquals("spring", FakeClient.named("configure").get(0).get(2));
        assertEquals(List.of(java.util.Arrays.asList("reportInit", "init", "ok", null, 4L, 2L, Map.of("unread_view", 2L, "helper_not_followed", 1L))),
                FakeClient.named("reportInit"));
        assertEquals(List.of("flush"), FakeClient.CALLS.get(FakeClient.CALLS.size() - 1));
    }

    @Test
    void aFailedRunReportsItsStepAndError() {
        InitTelemetry.Run run = new InitTelemetry.Run("init");
        run.stage = "build_failed";
        run.error = new IllegalStateException("secret");
        finish(run, 1);
        assertEquals(List.of(List.of("reportException", "IllegalStateException")), FakeClient.named("reportException"));
        assertEquals("build_failed", FakeClient.named("reportInit").get(0).get(3));
    }

    @Test
    void nothingIsSentWithoutConsentAndABrokenClientIsIgnored() {
        FakeClient.consent = false;
        finish(new InitTelemetry.Run("init"), 0);
        assertEquals(1, FakeClient.CALLS.size());
        FakeClient.consent = true;
        FakeClient.broken = true;
        finish(new InitTelemetry.Run("init"), 0);
    }

    @Test
    void initFromSourceFillsTheRunIn() throws Exception {
        Files.writeString(directory.resolve("Orders.java"), """
            @WebServlet("/orders") class Orders extends HttpServlet {
              void doGet(HttpServletRequest req, HttpServletResponse res) throws Exception {
                save(req.getParameter("id"));
              }
            }
            """);
        InitTelemetry.Run run = new InitTelemetry.Run("init");
        assertEquals(0, AiwafConsole.handleGenerateManifest(new String[]{"init", "--source", directory.toString(), "--output",
                directory.resolve("paths.json").toString()}, Map.of(), run));
        assertEquals("java-source", run.framework);
        assertEquals("error", run.stage);
        assertTrue(((Map<?, ?>) run.manifest.get("routes")).containsKey("/orders"));
    }

    @Test
    void usageAndMissingClassesAreRecorded() {
        PrintStream err = System.err;
        System.setErr(new PrintStream(new ByteArrayOutputStream()));
        try {
            InitTelemetry.Run usage = new InitTelemetry.Run("init");
            assertEquals(2, AiwafConsole.handleGenerateManifest(new String[]{"init"}, Map.of(), usage));
            assertEquals("usage", usage.stage);
            InitTelemetry.Run missing = new InitTelemetry.Run("init");
            assertEquals(1, AiwafConsole.handleGenerateManifest(new String[]{"init", "--class", "com.example.Missing"}, Map.of(), missing));
            assertEquals("app_load_failed", missing.stage);
            assertNull(missing.error);
        } finally {
            System.setErr(err);
        }
    }
}
