package com.aiwaf.core;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ExemptionsCoreParityTest {

    @Test
    void defaults_hold_no_extension_patterns() {
        // A pattern like *.js also matched /users/a.js, whose route runs the app, so every check was skipped.
        AiwafConfig config = new AiwafConfig();
        assertFalse(config.exemptPaths.stream().anyMatch(p -> p.contains("*")));
        assertFalse(ExemptionsCore.isPathExempt("/users/a.js", config.exemptPaths, true, true));
    }

    @Test
    void normalize_path_behaves_like_python() {
        assertEquals("/", ExemptionsCore.normalizePath("", null));
        assertEquals("/a/b", ExemptionsCore.normalizePath("a//b", false));
        assertEquals("/a/b/", ExemptionsCore.normalizePath("a//b", true));
    }

    @Test
    void path_exempt_wildcard_and_prefix() {
        Set<String> exempt = Set.of("/health", "/static/", "*.css");
        assertTrue(ExemptionsCore.isPathExempt("/health", exempt, true, true));
        assertTrue(ExemptionsCore.isPathExempt("/static/js/app.js", exempt, true, true));
        assertTrue(ExemptionsCore.isPathExempt("/styles/main.css", exempt, true, true));
        assertFalse(ExemptionsCore.isPathExempt("/api/users", exempt, true, true));
    }

    @Test
    void best_matching_path_rule_is_selected() {
        AiwafConfig.PathRule broad = new AiwafConfig.PathRule("/api/", false, 10);
        AiwafConfig.PathRule narrow = new AiwafConfig.PathRule("/api/private/", false, 1);
        AiwafConfig.PathRule selected = ExemptionsCore.getPathRuleForPath("/api/private/data", List.of(broad, narrow));
        assertNotNull(selected);
        assertEquals(1, selected.rateLimitMaxOverride);
    }

    @Test
    void path_rule_disables_named_middleware() {
        AiwafConfig.PathRule rule = new AiwafConfig.PathRule(
                "/api/",
                false,
                null,
                null,
                null,
                Set.of("rate_limit", "HeaderValidationMiddleware")
        );
        assertTrue(rule.disables("rate_limit"));
        assertTrue(rule.disables("headervalidationmiddleware"));
        assertFalse(rule.disables("geo_block"));
        assertEquals("ai_anomaly", ExemptionsCore.normalizeMiddlewareName("AIAnomalyMiddleware"));
        assertEquals("logging", ExemptionsCore.normalizeMiddlewareName("AIWAFLoggingMiddleware"));
    }

    @Test
    void normalize_path_handles_edge_cases() {
        assertEquals("/", ExemptionsCore.normalizePath(null, null));
        assertEquals("/", ExemptionsCore.normalizePath("   ", null));

        assertEquals("/api/users",
                ExemptionsCore.normalizePath("API///Users", false));

        assertEquals("/api/users/",
                ExemptionsCore.normalizePath("  //API///Users//  ", true));

        assertEquals("/api/users",
                ExemptionsCore.normalizePath("/api/users/", false));

        assertEquals("/api/users/",
                ExemptionsCore.normalizePath("/api/users", true));

        assertEquals("/",
                ExemptionsCore.normalizePath("////", false));
    }

    @Test
    void normalization_handles_all_characters_removed_by_trim() {
        for (int code = 0; code <= 0x20; code++) {
            String control = Character.toString((char) code);
            for (String path : new String[]{control, " " + control + "\t", control + "API///Users" + control}) {
                for (Boolean mode : new Boolean[]{null, true, false}) {
                    assertEquals(originalNormalizePath(path, mode), ExemptionsCore.normalizePath(path, mode),
                            "Control character " + code + ", mode: " + mode);
                }
            }
        }
    }

    @Test
    void control_only_prefixes_preserve_root_rule_and_exemption_behavior() {
        String control = Character.toString((char) 0);
        AiwafConfig.PathRule root = new AiwafConfig.PathRule(control, false, 10);
        AiwafConfig.PathRule api = new AiwafConfig.PathRule("/api", false, 1);

        assertSame(root, ExemptionsCore.getPathRuleForPath("/other", List.of(root, api)));
        assertSame(api, ExemptionsCore.getPathRuleForPath("/api/users", List.of(root, api)));
        assertTrue(ExemptionsCore.isPathExempt("/", List.of(control), false, true));
        assertFalse(ExemptionsCore.isPathExempt("/api", List.of(control), false, true));
    }

    @Test
    void optimized_normalization_matches_original() {
        String[] paths = {
            "",
            "/",
            "////",
            "api/users",
            "/api//users",
            "///API///Users///",
            "  /api/users  ",
            "/Admin/Login",
            "index.html",
            "/api/v1/users/123",
            "/a///b///c",
            " / ",
            "\t/api//test\n"
        };

        Boolean[] modes = {null, true, false};

        for (String path : paths) {
            for (Boolean mode : modes) {
                String expected = originalNormalizePath(path, mode);
                String actual = ExemptionsCore.normalizePath(path, mode);

                assertEquals(expected, actual,
                        "Mismatch for path: " + path + ", mode: " + mode);
            }
        }
    }

    private static String originalNormalizePath(
            String path, Boolean trailingSlash) {

        if (path == null || path.isBlank()) {
            return "/";
        }

        String cleaned = path.trim().replaceAll("/+", "/");

        if (!cleaned.startsWith("/")) {
            cleaned = "/" + cleaned;
        }

        if (Boolean.TRUE.equals(trailingSlash)
                && !cleaned.endsWith("/")) {
            cleaned = cleaned + "/";
        }

        if (Boolean.FALSE.equals(trailingSlash)
                && cleaned.length() > 1
                && cleaned.endsWith("/")) {
            cleaned = cleaned.substring(0, cleaned.length() - 1);
        }

        return cleaned.toLowerCase(java.util.Locale.ROOT);
    }

    @Test
    void paths_are_judged_as_the_container_serves_them() {
        // Tomcat serves /admin for each of these while getRequestURI() keeps them as sent.
        Set<String> defaults = new AiwafConfig().exemptPaths;
        for (String path : List.of("/admin;.js", "/static/../admin", "/health/..;/admin", "/health/%2e%2e/admin", "/css/.%2E/admin")) {
            assertFalse(ExemptionsCore.isPathExempt(path, defaults, true, true), path);
            assertEquals("/admin", ExemptionsCore.canonicalPath(path), path);
        }
        assertEquals("/health/", ExemptionsCore.canonicalPath("/health/x/.."));
        assertEquals("/health", ExemptionsCore.canonicalPath("/../health"));
        assertEquals("/a.b/c..d", ExemptionsCore.canonicalPath("/a.b/c..d"));
        assertEquals("/plain", ExemptionsCore.canonicalPath("/plain"));
        // No folder names by default: Spring's static resource folders are found instead.
        assertFalse(ExemptionsCore.isPathExempt("/static/app.js", defaults, true, true));
        assertTrue(ExemptionsCore.isPathExempt("/health/./x", defaults, true, true));
    }

    @Test
    void ipv6_rate_limits_count_by_network() {
        assertEquals("2001:db8:1:2:0:0:0:0/64", AiwafEngine.rateLimitAddress("2001:db8:1:2:aaaa:bbbb:cccc:dddd"));
        assertEquals(AiwafEngine.rateLimitAddress("2001:db8:1:2::1"), AiwafEngine.rateLimitAddress("2001:db8:1:2::ffff"));
        assertEquals("203.0.113.5", AiwafEngine.rateLimitAddress("203.0.113.5"));
        assertEquals("::ffff:203.0.113.5", AiwafEngine.rateLimitAddress("::ffff:203.0.113.5"));
        assertEquals("not-an-ip", AiwafEngine.rateLimitAddress("not-an-ip"));
    }
}
