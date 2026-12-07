package com.aiwaf.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * {@code aiwaf init} with the real aiwaf-telemetry client, sending to a local endpoint.
 *
 * <p>Each run is a separate JVM, as it is for users, so the client reads its settings from the
 * environment the way it does in the field. Nothing leaves the machine: the endpoint is a server
 * on 127.0.0.1 that records what it receives.
 */
class InitTelemetryRealClientTest {
    private static final String INSTALL_ID = "6f1c2a3e-4b5d-4c6e-8f70-123456789abc";

    @TempDir
    Path directory;

    private HttpServer server;
    private final List<String> bodies = Collections.synchronizedList(new ArrayList<>());

    @BeforeEach
    void start() throws IOException {
        // The real client is on the test classpath, so the hook finds it the way it does for users.
        assertEquals("com.aiwaf.telemetry.AiwafTelemetry", InitTelemetry.loadClient().getName());
        Files.writeString(directory.resolve("SecretOrders.java"), """
            @WebServlet("/secret-orders") class SecretOrders extends HttpServlet {
              void doGet(HttpServletRequest req, HttpServletResponse res) throws Exception {
                save(req.getParameter("accountNumber"));
              }
            }
            """);
        server = HttpServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0);
        server.createContext("/", exchange -> {
            bodies.add(new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            exchange.sendResponseHeaders(202, -1);
            exchange.close();
        });
        server.start();
    }

    @AfterEach
    void stop() {
        server.stop(0);
    }

    private int init(Map<String, String> env, String... args) throws Exception {
        List<String> command = new ArrayList<>(List.of(
                Path.of(System.getProperty("java.home"), "bin", "java").toString(),
                "-cp", System.getProperty("surefire.test.class.path", System.getProperty("java.class.path")),
                AiwafConsole.class.getName(), "init"));
        command.addAll(List.of(args));
        command.addAll(List.of("--output", directory.resolve("paths.json").toString()));
        ProcessBuilder builder = new ProcessBuilder(command).directory(directory.toFile())
                .redirectErrorStream(true).redirectOutput(directory.resolve("out.txt").toFile())
                .redirectInput(ProcessBuilder.Redirect.from(Path.of(System.getProperty("os.name").startsWith("Windows") ? "NUL" : "/dev/null").toFile()));
        Map<String, String> environment = builder.environment();
        environment.keySet().removeIf(key -> key.startsWith("AIWAF_TELEMETRY")
                || List.of("DO_NOT_TRACK", "CI", "GITHUB_ACTIONS").contains(key));
        environment.put("AIWAF_TELEMETRY_CONFIG", directory.resolve("telemetry.json").toString());
        environment.put("AIWAF_TELEMETRY_ENDPOINT", "http://127.0.0.1:" + server.getAddress().getPort() + "/api/telemetry/v1/events");
        environment.putAll(env);
        Process process = builder.start();
        assertTrue(process.waitFor(120, TimeUnit.SECONDS), "init did not finish");
        return process.exitValue();
    }

    private List<JSONObject> events() {
        List<JSONObject> events = new ArrayList<>();
        for (String body : bodies) {
            JSONArray array = new JSONObject(body).getJSONArray("events");
            for (int i = 0; i < array.length(); i++) events.add(array.getJSONObject(i));
        }
        return events;
    }

    private void assertNothingPrivateWasSent() {
        String sent = String.join("", bodies);
        for (String value : List.of("secret-orders", "SecretOrders", "accountNumber", directory.toString())) {
            assertFalse(sent.contains(value), value);
        }
    }

    private String output() throws IOException {
        return Files.readString(directory.resolve("out.txt"));
    }

    @Test
    void aSuccessfulInitSendsOneInitEvent() throws Exception {
        assertEquals(0, init(Map.of("AIWAF_TELEMETRY", "on"), "--source", directory.toString()), this::outputOrEmpty);
        assertTrue(Files.exists(directory.resolve("paths.json")));
        assertEquals(1, bodies.size());
        JSONObject event = events().get(0);
        assertEquals("init", event.getString("type"));
        assertEquals("init", event.getString("command"));
        assertEquals("ok", event.getString("outcome"));
        assertTrue(event.isNull("failure") || !event.has("failure"));
        assertEquals(1, event.getLong("route_count"));
        assertEquals("java", event.getJSONObject("runtime").getString("language"));
        assertNothingPrivateWasSent();
    }

    @Test
    void aMissingClassIsReportedAsAppLoadFailedWithoutACrash() throws Exception {
        assertNotEquals(0, init(Map.of("AIWAF_TELEMETRY", "on"), "--class", "com.example.Missing"));
        List<JSONObject> events = events();
        assertEquals(1, events.size(), bodies::toString);
        assertEquals("init", events.get(0).getString("type"));
        assertEquals("failed", events.get(0).getString("outcome"));
        assertEquals("app_load_failed", events.get(0).getString("failure"));
        assertNothingPrivateWasSent();
    }

    @Test
    void withoutConsentNothingIsSentAndNothingIsSaved() throws Exception {
        // No AIWAF_TELEMETRY, no saved answer, and no terminal to ask in.
        assertEquals(0, init(Map.of(), "--source", directory.toString()), this::outputOrEmpty);
        assertEquals(List.of(), bodies);
        assertFalse(Files.exists(directory.resolve("telemetry.json")));
    }

    @Test
    void anExplicitNoSendsNothing() throws Exception {
        assertEquals(0, init(Map.of("AIWAF_TELEMETRY", "off"), "--source", directory.toString()), this::outputOrEmpty);
        assertEquals(0, init(Map.of("AIWAF_TELEMETRY", "on", "DO_NOT_TRACK", "1"), "--source", directory.toString()), this::outputOrEmpty);
        assertEquals(List.of(), bodies);
    }

    @Test
    void aSavedYesSendsWithTheSavedInstallId() throws Exception {
        Files.writeString(directory.resolve("telemetry.json"), "{\"enabled\": true, \"install_id\": \"" + INSTALL_ID + "\"}");
        assertEquals(0, init(Map.of(), "--source", directory.toString()), this::outputOrEmpty);
        assertEquals(INSTALL_ID, events().get(0).getString("install_id"));
    }

    private String outputOrEmpty() {
        try {
            return output();
        } catch (IOException ex) {
            return "";
        }
    }
}
