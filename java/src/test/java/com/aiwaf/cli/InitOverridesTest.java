package com.aiwaf.cli;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import java.nio.file.*;
import java.util.*;
import com.fasterxml.jackson.databind.ObjectMapper;
import static org.junit.jupiter.api.Assertions.*;

class InitOverridesTest {
    @TempDir Path directory;
    private String source(String route, String extra) { return """
        @WebServlet("%s") class Items extends HttpServlet {
            void doGet(HttpServletRequest req, HttpServletResponse res) { req.getParameter("id"); %s }
        }
        """.formatted(route, extra); }
    @Test void regeneratePreservesRulesAndRenameFailsWithoutReplacingManifest() throws Exception {
        Path source = Files.createDirectory(directory.resolve("src"));
        Path app = source.resolve("Items.java"), output = directory.resolve("paths.json"), overrides = directory.resolve("overrides.json");
        Files.writeString(app, source("/items", ""));
        String rules = """
            {"routes":{"/items":{"inputs_lists_by_method":{"GET":{"id":{"type":"int","max_items":5}}}}}}
            """;
        Files.writeString(overrides, rules);
        String[] args = {"init", "--source", source.toString(), "--output", output.toString(), "--overrides", overrides.toString()};
        assertEquals(0, AiwafConsole.handleGenerateManifest(args));
        Files.writeString(app, source("/items", "req.getParameter(\"tag\");"));
        assertEquals(0, AiwafConsole.handleGenerateManifest(args));
        var json = new ObjectMapper().readTree(Files.readString(output));
        assertEquals(5, json.at("/routes/~1items/inputs_lists_by_method/GET/id/max_items").asInt());
        assertTrue(json.at("/routes/~1items/inputs").has("tag"));
        String previous = Files.readString(output);
        assertEquals(1, AiwafConsole.handleGenerateManifest(new String[]{"init", "--source", source.toString(), "--output", output.toString()}));
        assertEquals(previous, Files.readString(output));
        Files.writeString(overrides, "{\"routes\":{}}");
        assertEquals(1, AiwafConsole.handleGenerateManifest(args));
        assertEquals(previous, Files.readString(output));
        Files.writeString(overrides, rules.replace("\"id\":{\"type\":\"int\",\"max_items\":5}", ""));
        assertEquals(1, AiwafConsole.handleGenerateManifest(args));
        assertEquals(previous, Files.readString(output));
        Files.writeString(overrides, rules);
        Files.writeString(app, source("/renamed", ""));
        assertEquals(1, AiwafConsole.handleGenerateManifest(args));
        assertEquals(previous, Files.readString(output));
        assertEquals(rules, Files.readString(overrides));
        Files.writeString(overrides, rules.replace("/items", "/renamed"));
        Path removals = directory.resolve("removals.json");
        Files.writeString(removals, "{\"/items\":{\"GET\":[\"id\"]}}");
        args = new String[]{"init", "--source", source.toString(), "--output", output.toString(), "--overrides", overrides.toString(), "--remove-list-rules", removals.toString()};
        assertEquals(0, AiwafConsole.handleGenerateManifest(args));
        assertEquals(5, new ObjectMapper().readTree(Files.readString(output)).at("/routes/~1renamed/inputs_lists_by_method/GET/id/max_items").asInt());
        previous = Files.readString(output);
        Files.writeString(overrides, rules.replace("/items", "/renamed").replace("max_items\":5", "max_items\":0"));
        assertEquals(1, AiwafConsole.handleGenerateManifest(args));
        assertEquals(previous, Files.readString(output));
    }
    @Test void unknownJacksonValuesIdentifyRouteFieldAndRemediation() throws Exception {
        Path app = directory.resolve("Orders.java"), output = directory.resolve("paths.json");
        Files.writeString(app, """
            @WebServlet("/orders") class Orders extends HttpServlet {
              void doPost(HttpServletRequest req, HttpServletResponse res) throws Exception {
                JsonNode node = mapper.readTree(req.getInputStream());
                save(node.get("order"));
                save(node.get("qty").asInt());
              }
            }
            """);
        assertEquals(0, AiwafConsole.handleGenerateManifest(new String[]{"init", "--source", directory.toString(), "--output", output.toString()}));
        var route = new ObjectMapper().readTree(Files.readString(output)).at("/routes/~1orders");
        var gap = route.path("inputs_unknown").get(0);
        assertEquals("order", gap.path("field").asText());
        assertEquals("/orders", gap.path("route").asText());
        assertEquals("POST", gap.path("method").asText());
        assertTrue(gap.path("remediation").asText().contains("overrides.json"));
        assertTrue(gap.path("line").asInt() > 0);
        assertEquals("text", route.path("inputs").path("order").asText());
        assertEquals("int", route.path("inputs").path("qty").asText());
        assertFalse(route.path("inputs_nested").has("order"));
    }
}
