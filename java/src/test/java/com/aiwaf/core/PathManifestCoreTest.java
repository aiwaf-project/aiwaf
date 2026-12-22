package com.aiwaf.core;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PathManifestCoreTest {
    @TempDir Path tempDir;

    @RestController
    @RequestMapping("/api/accounts")
    static class AccountController {
        @GetMapping("/{uuid}")
        ResponseEntity<String> account() { return ResponseEntity.ok("ok"); }

        @PostMapping("/login")
        ResponseEntity<String> login(@RequestBody Map<String, Object> body) { return ResponseEntity.ok("ok"); }
    }

    @RestController
    static class ExportController {
        @GetMapping("/media/export/{file}.js")
        ResponseEntity<String> export() { return ResponseEntity.ok("ok"); }
    }

    @Test
    @SuppressWarnings("unchecked")
    void controller_paths_named_like_files_keep_every_check() {
        Map<String, Object> manifest = PathManifestCore.buildManifest("spring",
                PathManifestCore.discoverControllerRoutes(ExportController.class));
        Map<String, Object> entry = (Map<String, Object>) ((Map<String, Object>) manifest.get("routes"))
                .get("/media/export/{file}.js");
        assertFalse("static".equals(entry.get("category")));
        assertEquals(Map.of("enabled", true),
                ((Map<String, Object>) entry.get("protections")).get("header_validation"));
    }

    @Test
    void discovers_real_controller_paths_and_methods() {
        List<PathManifestCore.RouteInfo> routes = PathManifestCore.discoverControllerRoutes(AccountController.class);
        assertEquals(2, routes.size());
        assertTrue(routes.stream().anyMatch(route -> route.path().equals("/api/accounts/{uuid}")
                && route.httpMethods().equals(List.of("GET"))));
        assertTrue(routes.stream().anyMatch(route -> route.path().equals("/api/accounts/login")
                && route.httpMethods().equals(List.of("POST"))));
    }

    @Test
    void writes_shared_manifest_schema_and_stable_context_hash() throws Exception {
        List<PathManifestCore.RouteInfo> routes = PathManifestCore.discoverControllerRoutes(AccountController.class);
        Map<String, Object> first = PathManifestCore.buildManifest("spring", routes);
        Map<String, Object> second = PathManifestCore.buildManifest("spring", routes);
        assertEquals(first.get("context_hash"), second.get("context_hash"));

        Path output = tempDir.resolve(".aiwaf/paths.json");
        PathManifestCore.writeManifest(first, output);
        assertTrue(Files.isRegularFile(output));
        JsonNode manifest = new ObjectMapper().readTree(output.toFile());
        assertEquals("1.0", manifest.path("schema_version").asText());
        assertEquals("spring", manifest.path("framework").asText());
        assertTrue(manifest.path("routes").has("/api/accounts/{uuid}"));
        assertEquals("api", manifest.path("routes").path("/api/accounts/{uuid}").path("category").asText());
        assertEquals("GET", manifest.path("routes").path("/api/accounts/{uuid}").path("methods").get(0).asText());
    }

    @Test
    void excludes_internal_aiwaf_routes() throws Exception {
        java.lang.reflect.Method method = AccountController.class.getDeclaredMethod("account");
        Map<String, Object> manifest = PathManifestCore.buildManifest("spring", List.of(
                new PathManifestCore.RouteInfo("/aiwaf/status", List.of("GET"), AccountController.class, method)
        ));
        assertFalse(((Map<?, ?>) manifest.get("routes")).containsKey("/aiwaf/status"));
    }

    @Test
    void compiles_manifest_protections_into_runtime_path_rules() {
        Map<String, Object> manifest = Map.of("routes", Map.of(
                "/api/accounts", Map.of("protections", Map.of(
                        "header_validation", Map.of("enabled", false),
                        "honeypot", false,
                        "rate_limit", Map.of("requests", 17, "window_seconds", 45, "flood", 31)
                ))
        ));

        List<AiwafConfig.PathRule> rules = PathManifestCore.compileManifestToPathRules(manifest);
        assertEquals(1, rules.size());
        AiwafConfig.PathRule rule = rules.get(0);
        assertTrue(rule.disables("header_validation"));
        assertTrue(rule.disables("honeypot"));
        assertEquals(17, rule.rateLimitMaxOverride);
        assertEquals(45, rule.rateLimitWindowOverride);
        assertEquals(31, rule.rateLimitFloodOverride);
    }

    @Test
    void engine_loads_manifest_once_and_keeps_explicit_equal_prefix_precedence() throws Exception {
        Path output = tempDir.resolve("paths.json");
        PathManifestCore.writeManifest(Map.of("schema_version", "1.0", "routes", Map.of(
                "/api", Map.of("protections", Map.of(
                        "header_validation", Map.of("enabled", false),
                        "rate_limit", Map.of("requests", 7)
                ))
        )), output);

        AiwafConfig config = new AiwafConfig();
        config.pathManifestPath = output.toString();
        config.pathRules.add(new AiwafConfig.PathRule("/api/", false, 99));
        new AiwafEngine(config);
        new AiwafEngine(config);

        assertEquals(2, config.pathRules.size());
        AiwafConfig.PathRule selected = ExemptionsCore.getPathRuleForPath("/api/users", config.pathRules);
        assertEquals(99, selected.rateLimitMaxOverride);
        assertFalse(selected.disables("header_validation"));
    }

    @org.junit.jupiter.api.Test
    void aFailedWriteKeepsTheOldManifest(@org.junit.jupiter.api.io.TempDir java.nio.file.Path directory) throws Exception {
        java.nio.file.Path output = directory.resolve("paths.json");
        PathManifestCore.writeManifest(java.util.Map.of("routes", java.util.Map.of("/a", java.util.Map.of())), output);
        String before = java.nio.file.Files.readString(output);
        java.util.Map<String, Object> bad = new java.util.LinkedHashMap<>();
        bad.put("routes", new Object());
        org.junit.jupiter.api.Assertions.assertThrows(IllegalStateException.class, () -> PathManifestCore.writeManifest(bad, output));
        org.junit.jupiter.api.Assertions.assertEquals(before, java.nio.file.Files.readString(output));
        try (var files = java.nio.file.Files.list(directory)) {
            org.junit.jupiter.api.Assertions.assertEquals(java.util.List.of("paths.json"), files.map(path -> path.getFileName().toString()).toList());
        }
    }

    @Test
    void policyHashChangesAfterSchemasAndOverridesWhileContextHashStaysDiscoveryBased() throws Exception {
        List<PathManifestCore.RouteInfo> routes = PathManifestCore.discoverControllerRoutes(AccountController.class);
        Map<String, Object> first = PathManifestCore.buildManifest("spring", routes);
        Map<String, Object> second = PathManifestCore.buildManifest("spring", routes);

        assertEquals(first.get("context_hash"), second.get("context_hash"));
        assertEquals(first.get("policy_hash"), second.get("policy_hash"));

        Path overrides = tempDir.resolve("overrides.json");
        Files.writeString(overrides, """
                {
                  "routes": {
                    "/api/accounts/{uuid}": {
                      "inputs": { "page": "int" },
                      "inputs_complete": true
                    }
                  }
                }
                """);
        ManifestOverridesCore.apply(second, overrides, true);

        assertEquals(first.get("context_hash"), second.get("context_hash"));
        org.junit.jupiter.api.Assertions.assertNotEquals(first.get("policy_hash"), second.get("policy_hash"));
    }

    @Test
    void policyHashStaysPortableAcrossCheckoutsAndChangesWhenRuleChanges() {
        Map<String, Object> routesA = new LinkedHashMap<>();
        Map<String, Object> itemA = new LinkedHashMap<>();
        itemA.put("methods", List.of("GET"));
        itemA.put("source_file", "/tmp/checkout-a/src/ItemController.java");
        itemA.put("schema_overrides", List.of("/tmp/checkout-a/openapi.yaml"));
        itemA.put("inputs", Map.of("page", "int"));
        routesA.put("/items", itemA);

        Map<String, Object> routesB = new LinkedHashMap<>();
        Map<String, Object> itemB = new LinkedHashMap<>();
        itemB.put("methods", List.of("GET"));
        itemB.put("source_file", "/var/builds/checkout-b/src/ItemController.java");
        itemB.put("schema_overrides", List.of("/var/builds/checkout-b/openapi.yaml"));
        itemB.put("inputs", Map.of("page", "int"));
        routesB.put("/items", itemB);

        Map<String, Object> manifestA = new LinkedHashMap<>();
        manifestA.put("routes", routesA);
        Map<String, Object> manifestB = new LinkedHashMap<>();
        manifestB.put("routes", routesB);
        String hashA = PathManifestCore.computePolicyHash(manifestA);
        String hashB = PathManifestCore.computePolicyHash(manifestB);
        assertEquals(hashA, hashB);

        Map<String, Object> changedRoutes = new LinkedHashMap<>();
        Map<String, Object> changedItem = new LinkedHashMap<>(itemB);
        changedItem.put("inputs", Map.of("page", "text"));
        changedRoutes.put("/items", changedItem);
        Map<String, Object> changedManifest = new LinkedHashMap<>();
        changedManifest.put("routes", changedRoutes);
        org.junit.jupiter.api.Assertions.assertNotEquals(hashA, PathManifestCore.computePolicyHash(changedManifest));
    }
}
