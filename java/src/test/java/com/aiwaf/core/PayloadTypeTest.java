package com.aiwaf.core;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

import java.io.IOException;
import java.lang.reflect.Method;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.ModelAttribute;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * payload_type is what the request body is, not what the response is: a form login in a
 * @RestController is a form. Consumers such as edge Content-Type rules rely on it.
 */
class PayloadTypeTest {
    @TempDir
    Path directory;

    @SuppressWarnings("unchecked")
    private Map<String, Map<String, Object>> routes(String source) throws IOException {
        Files.writeString(directory.resolve("App.java"), source);
        JavaSourceAnalysisCore.Report report = JavaSourceAnalysisCore.analyze(directory, false);
        return (Map<String, Map<String, Object>>) PathManifestCore.buildManifestFromSource("java-source", report.routes()).get("routes");
    }

    @Test
    void sourceScanReadsConsumesAndBodyParameters() throws IOException {
        Map<String, Map<String, Object>> routes = routes("""
                @RestController
                class App {
                    @GetMapping("/health") String health() { return "ok"; }
                    @PostMapping(path = "/login", consumes = MediaType.APPLICATION_FORM_URLENCODED_VALUE)
                    String login(@RequestParam String username) { return username; }
                    @PostMapping("/contact") String contact(@RequestParam String email) { return email; }
                    @PostMapping("/upload") String upload(@RequestPart MultipartFile file) { return "ok"; }
                    @PostMapping("/search") String search(@RequestParam String q, @RequestBody Map<String, Object> filters) { return q; }
                    @PostMapping(path = "/either", consumes = {"application/json", "application/x-www-form-urlencoded"})
                    String either(@RequestBody Map<String, Object> body) { return "ok"; }
                    @GetMapping("/items/{id}") Map<String, Object> get(@PathVariable long id) { return Map.of(); }
                    @PutMapping(path = "/items/{id}", consumes = "application/json")
                    Map<String, Object> put(@PathVariable long id, @RequestBody Map<String, Object> body) { return body; }
                    @PostMapping("/thing") String thingJson(@RequestBody Map<String, Object> body) { return "ok"; }
                    @PutMapping("/thing") String thingForm(@ModelAttribute Form form) { return "ok"; }
                }
                @RestController
                @RequestMapping(path = "/forms", consumes = "application/x-www-form-urlencoded")
                class Forms {
                    @PostMapping("/a") String a(@RequestParam String a) { return a; }
                }
                """);
        assertNull(routes.get("/health").get("payload_type"));  // A JSON response, no request body.
        assertEquals("form", routes.get("/login").get("payload_type"));
        assertEquals("form", routes.get("/contact").get("payload_type"));
        assertEquals("form", routes.get("/upload").get("payload_type"));
        assertEquals("json", routes.get("/search").get("payload_type"));  // @RequestParam is the query here.
        assertNull(routes.get("/either").get("payload_type"));  // consumes allows both.
        assertEquals("json", routes.get("/items/{id}").get("payload_type"));  // The GET takes no body.
        assertNull(routes.get("/thing").get("payload_type"));  // POST JSON, PUT form.
        assertEquals("form", routes.get("/forms/a").get("payload_type"));  // The class's consumes.
    }

    @RestController
    @RequestMapping(path = "/forms", consumes = MediaType.APPLICATION_FORM_URLENCODED_VALUE)
    static class FormController {
        @PostMapping("/a") public String a(@RequestParam String a) { return a; }
        @PostMapping(path = "/b", consumes = MediaType.APPLICATION_JSON_VALUE) public String b(@RequestBody Map<String, Object> b) { return "ok"; }
    }

    @RestController
    static class ApiController {
        @GetMapping("/health") public String health() { return "ok"; }
        @PostMapping("/login") public String login(@RequestParam String username) { return username; }
        @PutMapping("/items") public Map<String, Object> put(@RequestBody Map<String, Object> body) { return body; }
        @PostMapping("/profile") public String profile(@ModelAttribute Object form) { return "ok"; }
        @PostMapping(path = "/either", consumes = {MediaType.APPLICATION_JSON_VALUE, MediaType.TEXT_PLAIN_VALUE})
        public String either(@RequestBody String body) { return body; }
    }

    private static String runtime(Class<?> type, String name) {
        for (Method method : type.getDeclaredMethods()) {
            if (method.getName().equals(name)) return ApiDetectionCore.detectApiEndpoint(method, type, "/").payloadType();
        }
        throw new AssertionError(name);
    }

    @Test
    void runtimeDetectionReadsConsumesAndBodyParameters() {
        assertEquals("", runtime(ApiController.class, "health"));
        assertEquals("form", runtime(ApiController.class, "login"));
        assertEquals("json", runtime(ApiController.class, "put"));
        assertEquals("form", runtime(ApiController.class, "profile"));
        assertEquals("", runtime(ApiController.class, "either"));
        assertEquals("form", runtime(FormController.class, "a"));  // The class's consumes.
        assertEquals("json", runtime(FormController.class, "b"));  // The method's wins.
    }
}
