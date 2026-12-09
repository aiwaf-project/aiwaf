package com.aiwaf.core;

import java.lang.reflect.Method;
import java.io.InputStream;
import java.util.Properties;
import java.util.Set;

/** Optional runtime telemetry. Only fixed stage names cross this boundary. */
public final class RuntimeTelemetry {
    private static final Set<String> RULES = Set.of(
            "request_shape", "compressed_request_body", "java_deserialization_payload",
            "blocklist", "method_validation", "injection_risk", "sql_injection",
            "ip_keyword_block", "ip_keyword_learned_block", "rate_limit", "rate_limit_flood",
            "rate_limit_capacity", "ai_anomaly", "uuid_tamper", "header_validation",
            "geo_block", "geo_allowlist", "honeypot", "honeypot_timing",
            "honeypot_page_expired", "request_inspection");
    private static final Class<?> CLIENT = load();
    private static volatile String activeMode = "block";

    private RuntimeTelemetry() { }

    private static Class<?> load() {
        try {
            return Class.forName("com.aiwaf.telemetry.AiwafTelemetry");
        } catch (ClassNotFoundException | LinkageError ignored) {
            return null;
        }
    }

    static void configure(String mode, String storageBackend) {
        configure(null, null, mode, storageBackend);
    }

    public static void configure(String framework, String frameworkVersion, String mode, String storageBackend) {
        if (CLIENT == null) return;
        if ("block".equals(mode) || "monitor".equals(mode)) activeMode = mode;
        String version = aiwafVersion();
        try {
            CLIENT.getMethod("configure", String.class, String.class, String.class, String.class, String.class)
                    .invoke(null, version, framework, frameworkVersion, mode, storageBackend);
        } catch (NoSuchMethodException oldClient) {
            invoke("configure", new Class<?>[]{String.class, String.class, String.class},
                    version, framework, frameworkVersion);
        } catch (ReflectiveOperationException | LinkageError ignored) {
            // Telemetry must never affect startup.
        }
    }

    private static String aiwafVersion() {
        String packaged = AiwafEngine.class.getPackage().getImplementationVersion();
        if (packaged != null) return packaged;
        try (InputStream in = AiwafEngine.class.getResourceAsStream(
                "/META-INF/maven/io.github.aiwaf-project/aiwaf-java/pom.properties")) {
            if (in == null) return null;
            Properties properties = new Properties();
            properties.load(in);
            return properties.getProperty("version");
        } catch (Exception ignored) {
            return null;
        }
    }

    static String normalize(String rule) {
        String normalized = "ip_blocklisted".equals(rule) ? "blocklist" : rule;
        return RULES.contains(normalized) ? normalized : null;
    }

    static void count(String rule, String mode) {
        String normalized = normalize(rule);
        if (normalized != null) {
            invoke("countRule", new Class<?>[]{String.class, String.class}, normalized, mode);
        }
    }

    static void exception(Throwable error) {
        invoke("reportException", new Class<?>[]{Throwable.class}, error);
    }

    public static void recordExemption() {
        invoke("addExemptions", new Class<?>[]{long.class, String.class}, 1L, activeMode);
    }

    private static void invoke(String name, Class<?>[] arguments, Object... values) {
        if (CLIENT == null) return;
        try {
            Method method = CLIENT.getMethod(name, arguments);
            method.invoke(null, values);
        } catch (ReflectiveOperationException | LinkageError ignored) {
            // Telemetry must never affect enforcement.
        }
    }
}
