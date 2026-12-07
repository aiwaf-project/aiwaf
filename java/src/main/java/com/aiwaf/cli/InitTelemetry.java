package com.aiwaf.cli;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.Set;

/**
 * Reports each {@code aiwaf init} run to the optional aiwaf-telemetry package.
 *
 * <p>Nothing happens unless aiwaf-telemetry is on the classpath; it is found by reflection, so
 * aiwaf-java doesn't depend on it. When it is, the first run in a terminal asks whether to send
 * reports (never in CI, and never again once answered), and every run after that sends one
 * report when the operator said yes: the outcome, the step that failed, the number of routes,
 * and how many have incomplete inputs with their reason codes. The manifest's paths, files and
 * reason details are never sent. A failure here never affects init.
 */
public final class InitTelemetry {
    static final String CLIENT = "com.aiwaf.telemetry.AiwafTelemetry";

    /** One init run: set {@code stage} as it goes, {@code framework} and {@code manifest} once known. */
    public static final class Run {
        final String command;
        String stage = "usage";
        String framework;
        Map<String, Object> manifest;
        Throwable error;

        public Run(String command) {
            this.command = command;
        }
    }

    private InitTelemetry() {
    }

    /** [routes, routes whose inputs list is incomplete], and reason code to routes in {@code reasons}. */
    static long[] manifestCounts(Map<String, Object> manifest, Map<String, Long> reasons) {
        Object routes = manifest == null ? null : manifest.get("routes");
        if (!(routes instanceof Map<?, ?> map)) return new long[] {0, 0};
        long incomplete = 0;
        for (Object value : map.values()) {
            if (!(value instanceof Map<?, ?> entry)) continue;
            if (Boolean.FALSE.equals(entry.get("inputs_complete"))) incomplete++;
            Set<String> codes = new HashSet<>();
            if (entry.get("inputs_incomplete") instanceof List<?> list) {
                for (Object reason : list) {
                    if (reason instanceof Map<?, ?> r && r.get("code") instanceof String code) codes.add(code);
                }
            }
            for (String code : codes) reasons.merge(code, 1L, Long::sum);
        }
        return new long[] {map.size(), incomplete};
    }

    static String aiwafVersion() {
        try (InputStream in = InitTelemetry.class.getResourceAsStream(
                "/META-INF/maven/io.github.aiwaf-project/aiwaf-java/pom.properties")) {
            if (in == null) return null;
            Properties properties = new Properties();
            properties.load(in);
            return properties.getProperty("version");
        } catch (Exception ex) {
            return null;
        }
    }

    static Class<?> loadClient() {
        return loadClient(CLIENT);
    }

    static Class<?> loadClient(String name) {
        try {
            return Class.forName(name);
        } catch (ClassNotFoundException | LinkageError ex) {
            return null;
        }
    }

    public static void finish(Run run, int status) {
        finish(run, status, loadClient(), new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8)),
                System.out, System.console() != null);
    }

    /** Asks for consent if needed, then sends this run's report. Never throws. */
    static void finish(Run run, int status, Class<?> client, BufferedReader in, PrintStream out, boolean interactive) {
        if (client == null) return;
        try {
            Method ask = client.getMethod("askConsent", BufferedReader.class, PrintStream.class, boolean.class);
            if (!Boolean.TRUE.equals(ask.invoke(null, in, out, interactive))) return;
            client.getMethod("configure", String.class, String.class, String.class).invoke(null, aiwafVersion(), run.framework, null);
            if (run.error != null) client.getMethod("reportException", Throwable.class).invoke(null, run.error);
            Map<String, Long> reasons = new LinkedHashMap<>();
            long[] counts = manifestCounts(run.manifest, reasons);
            boolean ok = status == 0;
            client.getMethod("reportInit", String.class, String.class, String.class, long.class, long.class, Map.class)
                    .invoke(null, run.command, ok ? "ok" : "failed", ok ? null : run.stage, counts[0], counts[1], reasons);
            client.getMethod("flush").invoke(null);
        } catch (Exception | LinkageError ignored) {
            // never affects init
        }
    }
}
