package com.aiwaf.spring;

import com.aiwaf.core.*;
import com.aiwaf.servlet.AiwafServletFilter;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import jakarta.servlet.annotation.WebServlet;
import jakarta.servlet.http.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.mock.web.MockHttpServletRequest;
import org.springframework.mock.web.MockHttpServletResponse;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.web.bind.annotation.*;

import java.io.IOException;
import java.nio.file.*;
import java.util.*;

import static org.junit.jupiter.api.Assertions.*;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.*;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

/** Policies generated from these very handlers, installed before sending normal and invalid requests. */
class InitMatrixTest {
    @TempDir Path directory;
    private static final ObjectMapper JSON = new ObjectMapper();

    @WebServlet("/orders")
    public static class Orders extends HttpServlet {
        protected void doGet(HttpServletRequest req, HttpServletResponse res) throws IOException {
            res.getWriter().write("page=" + Integer.parseInt(req.getParameter("page")));
        }
        protected void doPost(HttpServletRequest req, HttpServletResponse res) throws IOException {
            Order order = JSON.readValue(req.getReader(), Order.class);
            res.getWriter().write(order.customer);
        }
        protected void doPatch(HttpServletRequest req, HttpServletResponse res) throws IOException {
            JsonNode node = JSON.readTree(req.getInputStream());
            res.getWriter().write(node.get("order").get("qty").asInt() + ":" + node.get("note").asText());
        }
    }
    public static class Order { public String customer; public List<Line> lines; }
    public static class Line { public String sku; public int qty; }

    @RestController
    public static class Reports {
        @PostMapping("/report")
        public String report(@RequestParam("limit") int limit, @RequestBody Label label) {
            return limit + ":" + label.limit;
        }
    }
    public static class Label { public String limit; }

    @SuppressWarnings("unchecked")
    private AiwafConfig policy() throws Exception {
        // Copy only this source into an isolated audit directory.
        Path source = directory.resolve("source");
        Files.createDirectories(source);
        Files.copy(Path.of(System.getProperty("basedir", "."), "src/test/java/com/aiwaf/spring/InitMatrixTest.java"), source.resolve("App.java"));
        var report = JavaSourceAnalysisCore.analyze(source, false);
        var manifest = PathManifestCore.buildManifestFromSource("java-source", report.routes());
        RouteRiskCore.applyReport(report, manifest);
        var routes = (Map<String, Map<String, Object>>) manifest.get("routes");
        var orders = routes.get("/orders");
        assertNotNull(orders);
        assertAll("Servlet contract aspects",
            () -> assertEquals(List.of("GET", "PATCH", "POST"), orders.get("methods"), "methods"),
            () -> assertEquals(true, orders.get("inputs_complete"), "completeness"),
            () -> assertEquals(Map.of("GET", List.of("page"), "POST", List.of("customer", "lines"), "PATCH", List.of("note", "order")), orders.get("inputs_by_method"), "method inputs"),
            () -> assertNull(orders.get("inputs_types_by_location"), "unlocated getParameter"),
            () -> assertEquals(Map.of("lines[]", List.of("qty", "sku"), "order", List.of("qty")), orders.get("inputs_nested"), "nested keys"));
        var spring = routes.get("/report");
        assertAll("Spring contract aspects",
            () -> assertEquals(List.of("POST"), spring.get("methods")),
            () -> assertEquals(true, spring.get("inputs_complete")),
            () -> assertNull(spring.get("inputs_types_by_location"), "RequestParam may also read form fields"));
        Path file = directory.resolve("paths.json");
        Files.writeString(file, JSON.writeValueAsString(manifest));
        AiwafConfig config = new AiwafConfig();
        config.pathManifestPath = file.toString();
        config.routeSchemaMode = "enforce";
        config.strictInputs = true;
        config.privateIpsExempted = false;
        config.headerValidationEnabled = false;
        config.rateLimitEnabled = false;
        config.loggingEnabled = false;
        config.aiEnabled = false;
        return config;
    }

    @Test
    void servletContractAndLiveEnforcement() throws Exception {
        var filter = new AiwafServletFilter(new AiwafEngine(policy()));
        var servlet = new Orders();
        for (var row : List.of(
                new String[]{"GET", "page", "2", "", "200"},
                new String[]{"POST", "", "", "{\"customer\":\"a\",\"lines\":[{\"sku\":\"b\",\"qty\":2}]}", "200"},
                new String[]{"PATCH", "", "", "{\"order\":{\"qty\":2},\"note\":\"weekly\"}", "200"},
                new String[]{"GET", "customer", "a", "", "403"},
                new String[]{"GET", "page", "many", "", "403"},
                new String[]{"PATCH", "", "", "{\"order\":{\"qty\":2,\"admin\":true},\"note\":\"n\"}", "403"})) {
            var req = new MockHttpServletRequest(row[0], "/orders");
            req.setRemoteAddr("198.51.100.90");
            if (!row[1].isEmpty()) { req.addParameter(row[1], row[2]); req.setQueryString(row[1] + "=" + row[2]); }
            if (!row[3].isEmpty()) { req.setContentType("application/json"); req.setContent(row[3].getBytes(java.nio.charset.StandardCharsets.UTF_8)); }
            var res = new MockHttpServletResponse();
            filter.doFilter(req, res, (request, response) -> servlet.service(request, response));
            assertEquals(Integer.parseInt(row[4]), res.getStatus(), Arrays.toString(row));
            if (res.getStatus() == 200) assertFalse(res.getContentAsString().isEmpty(), "handler ran");
        }
    }

    @Test
    void springContractAndLiveEnforcement() throws Exception {
        var controller = new Reports();
        var mvc = MockMvcBuilders.standaloneSetup(controller)
                .addFilters(new AiwafFilter(new AiwafEngine(policy()), controller)).build();
        var result = mvc.perform(post("/report").queryParam("limit", "15")
                .contentType("application/json").content("{\"limit\":\"weekly\"}"))
                .andExpect(status().isOk()).andReturn();
        assertEquals("15:weekly", result.getResponse().getContentAsString());
        mvc.perform(post("/report").queryParam("limit", "15").queryParam("admin", "true")
                .contentType("application/json").content("{\"limit\":\"weekly\"}"))
                .andExpect(status().isForbidden());
    }

    public static class TypedLine { public String sku; public int qty; }
    public static class TypedRecord { public String id; public boolean valid; }
    public static class TypedOrder {
        public String limit;
        public int quantity;
        public double subtotal;
        public boolean active;
        public double volume;
        public List<TypedLine> lines;
        public TypedRecord record;
    }
    public static class TypedReport { public String limit; public boolean active; public double volume; }

    private static AiwafConfig servletConfig(Path manifestFile) {
        AiwafConfig config = new AiwafConfig();
        config.pathManifestPath = manifestFile.toString();
        config.routeSchemaMode = "enforce";
        config.strictInputs = true;
        config.privateIpsExempted = false;
        config.headerValidationEnabled = false;
        config.rateLimitEnabled = false;
        config.loggingEnabled = false;
        config.aiEnabled = false;
        return config;
    }

    private static MockHttpServletResponse dispatch(AiwafServletFilter filter, HttpServlet servlet, String method,
                                                  String path, String limitParam, String jsonBody) throws Exception {
        var req = new MockHttpServletRequest(method, path);
        req.setRemoteAddr("198.51.100.91");
        if (limitParam != null) {
            req.addParameter("limit", limitParam);
            req.setQueryString("limit=" + limitParam);
        }
        if (jsonBody != null) {
            req.setContentType("application/json");
            req.setContent(jsonBody.getBytes(java.nio.charset.StandardCharsets.UTF_8));
        }
        var res = new MockHttpServletResponse();
        filter.doFilter(req, res, (request, response) -> servlet.service(request, response));
        return res;
    }

    @Test
    @SuppressWarnings("unchecked")
    void jakartaRawJsonVsTypedDtoAndLocationDeclarations() throws Exception {
        String rawSources = """
                import com.fasterxml.jackson.databind.*;
                import com.fasterxml.jackson.databind.node.*;
                import jakarta.servlet.annotation.WebServlet;
                import jakarta.servlet.http.*;
                import java.io.IOException;
                @WebServlet("/orders")
                class RawOrders extends HttpServlet {
                    private static final ObjectMapper JSON = new ObjectMapper();
                    protected void doPost(HttpServletRequest req, HttpServletResponse res) throws IOException {
                        int limit = Integer.parseInt(req.getParameter("limit"));
                        JsonNode body = JSON.readTree(req.getInputStream());
                        ObjectNode out = JSON.createObjectNode();
                        out.put("queryLimit", limit);
                        out.set("limit", body.get("limit"));
                        out.set("quantity", body.get("quantity"));
                        out.set("subtotal", body.get("subtotal"));
                        out.set("active", body.get("active"));
                        out.set("volume", body.get("volume"));
                        out.set("lines", body.get("lines"));
                        out.set("record", body.get("record"));
                        res.getWriter().write(JSON.writeValueAsString(out));
                    }
                }
                @WebServlet("/reports")
                class RawReports extends HttpServlet {
                    private static final ObjectMapper JSON = new ObjectMapper();
                    protected void doPost(HttpServletRequest req, HttpServletResponse res) throws IOException {
                        int limit = Integer.parseInt(req.getParameter("limit"));
                        JsonNode body = JSON.readTree(req.getInputStream());
                        ObjectNode out = JSON.createObjectNode();
                        out.put("queryLimit", limit);
                        out.set("limit", body.get("limit"));
                        out.set("active", body.get("active"));
                        out.set("volume", body.get("volume"));
                        res.getWriter().write(JSON.writeValueAsString(out));
                    }
                }
                """;
        Path rawDir = Files.createDirectories(directory.resolve("raw-src"));
        Files.writeString(rawDir.resolve("RawHandlers.java"), rawSources);
        var rawReport = JavaSourceAnalysisCore.analyze(rawDir, false);
        var rawManifest = PathManifestCore.buildManifestFromSource("java-source", rawReport.routes());
        RouteRiskCore.applyReport(rawReport, rawManifest);
        var rawRoutes = (Map<String, Map<String, Object>>) rawManifest.get("routes");
        var rawOrders = rawRoutes.get("/orders");
        var rawReports = rawRoutes.get("/reports");
        assertNotNull(rawOrders);
        assertNotNull(rawReports);
        assertAll("Raw JsonNode contract preserves top-level names without guessing types or closing subtrees",
                () -> assertEquals(true, rawOrders.get("inputs_complete")),
                () -> assertNull(rawOrders.get("inputs_types_by_location"), "Servlet getParameter must not assume query vs form"),
                () -> assertNull(rawOrders.get("inputs_nested"), "reading lines and record whole leaves subtrees open"),
                () -> assertEquals(Map.of("active", "text", "limit", "text", "lines", "text",
                        "quantity", "text", "record", "text", "subtotal", "text", "volume", "text"), rawOrders.get("inputs")),
                () -> assertEquals(Map.of(), rawOrders.get("inputs_proven")),
                () -> assertEquals(List.of("active", "limit", "lines", "quantity", "record", "subtotal", "volume"),
                        rawOrders.get("inputs_untyped")),
                () -> assertEquals(List.of("active", "limit", "volume"), rawReports.get("inputs_untyped")),
                () -> assertNull(rawReports.get("inputs_types_by_location")),
                () -> assertEquals(1, ((List<?>) rawOrders.get("inputs_location_hints")).size()),
                () -> assertEquals("\"locations\": {\"POST\": {\"query\": [\"limit\"]}}",
                        ((Map<?, ?>) ((List<?>) rawOrders.get("inputs_location_hints")).get(0)).get("suggestion")));
        var rawUnknown = (List<Map<String, Object>>) rawOrders.get("inputs_unknown");
        assertEquals(7, rawUnknown.size());
        assertTrue(rawUnknown.stream().allMatch(item -> "name".equals(item.get("known"))
                && List.of("value_type", "nested_shape").equals(item.get("unknown"))));

        // Applying a location declaration resolves Servlet getParameter("limit") to query while keeping body limit=text.
        Path locDecl = Files.writeString(directory.resolve("raw-decl.json"), """
                {"routes": {
                  "/orders": {"locations": {"POST": {"query": ["limit"]}}, "complete": false},
                  "/reports": {"locations": {"POST": {"query": ["limit"]}}, "complete": false}
                }}
                """);
        var rawDeclSources = new InputSourcesCore.Sources(Map.of(), Map.of(), InputSourcesCore.loadDeclarations(locDecl), Map.of(), Map.of());
        var rawResolvedManifest = PathManifestCore.buildManifestFromSource("java-source", rawReport.routes());
        RouteRiskCore.applyReport(rawReport, rawResolvedManifest, rawDeclSources);
        var resolvedRoutes = (Map<String, Map<String, Object>>) rawResolvedManifest.get("routes");
        assertEquals(Map.of("POST", Map.of("query", Map.of("limit", "int"))),
                resolvedRoutes.get("/orders").get("inputs_types_by_location"));
        assertEquals(Map.of("POST", Map.of("query", Map.of("limit", "int"))),
                resolvedRoutes.get("/reports").get("inputs_types_by_location"));
        assertNull(resolvedRoutes.get("/orders").get("inputs_location_hints"));
        assertNull(resolvedRoutes.get("/reports").get("inputs_location_hints"));

        Path rawManifestFile = Files.writeString(directory.resolve("raw-paths.json"), JSON.writeValueAsString(rawManifest));
        var rawFilter = new AiwafServletFilter(new AiwafEngine(servletConfig(rawManifestFile)));
        HttpServlet rawOrdersServlet = new HttpServlet() {
            @Override
            protected void doPost(HttpServletRequest req, HttpServletResponse res) throws IOException {
                int limit = Integer.parseInt(req.getParameter("limit"));
                JsonNode body = JSON.readTree(req.getInputStream());
                var out = JSON.createObjectNode();
                out.put("queryLimit", limit);
                out.set("limit", body.get("limit"));
                out.set("quantity", body.get("quantity"));
                out.set("subtotal", body.get("subtotal"));
                out.set("active", body.get("active"));
                out.set("volume", body.get("volume"));
                out.set("lines", body.get("lines"));
                out.set("record", body.get("record"));
                res.getWriter().write(JSON.writeValueAsString(out));
            }
        };
        HttpServlet rawReportsServlet = new HttpServlet() {
            @Override
            protected void doPost(HttpServletRequest req, HttpServletResponse res) throws IOException {
                int limit = Integer.parseInt(req.getParameter("limit"));
                JsonNode body = JSON.readTree(req.getInputStream());
                var out = JSON.createObjectNode();
                out.put("queryLimit", limit);
                out.set("limit", body.get("limit"));
                out.set("active", body.get("active"));
                out.set("volume", body.get("volume"));
                res.getWriter().write(JSON.writeValueAsString(out));
            }
        };
        String validOrderJson = "{\"limit\":\"weekly\",\"quantity\":3,\"subtotal\":12.5,\"active\":true,\"volume\":4.2,"
                + "\"lines\":[{\"sku\":\"SKU-1\",\"qty\":2,\"extra\":\"open\"}],\"record\":{\"id\":\"rec-1\",\"valid\":true,\"meta\":\"open\"}}";
        var rawOrderRes = dispatch(rawFilter, rawOrdersServlet, "POST", "/orders", "5", validOrderJson);
        assertEquals(200, rawOrderRes.getStatus());
        JsonNode echoedOrder = JSON.readTree(rawOrderRes.getContentAsString());
        assertEquals(5, echoedOrder.path("queryLimit").asInt());
        assertEquals("weekly", echoedOrder.path("limit").asText());
        assertEquals(3, echoedOrder.path("quantity").asInt());
        assertEquals(12.5, echoedOrder.path("subtotal").asDouble());
        assertEquals(true, echoedOrder.path("active").asBoolean());
        assertEquals(4.2, echoedOrder.path("volume").asDouble());
        assertEquals("open", echoedOrder.path("lines").get(0).path("extra").asText());
        assertEquals("open", echoedOrder.path("record").path("meta").asText());

        String validReportJson = "{\"limit\":\"monthly\",\"active\":false,\"volume\":9.5}";
        var rawReportRes = dispatch(rawFilter, rawReportsServlet, "POST", "/reports", "7", validReportJson);
        assertEquals(200, rawReportRes.getStatus());
        JsonNode echoedReport = JSON.readTree(rawReportRes.getContentAsString());
        assertEquals(7, echoedReport.path("queryLimit").asInt());
        assertEquals("monthly", echoedReport.path("limit").asText());
        assertEquals(403, dispatch(rawFilter, rawOrdersServlet, "POST", "/orders", "5",
                "{\"limit\":\"weekly\",\"unexpected\":1}").getStatus());

        // Typed DTO + explicit location declaration version for the same operations.
        String typedSources = """
                import com.fasterxml.jackson.databind.ObjectMapper;
                import jakarta.servlet.annotation.WebServlet;
                import jakarta.servlet.http.*;
                import java.io.IOException;
                import java.util.List;
                class TypedLine { public String sku; public int qty; }
                class TypedRecord { public String id; public boolean valid; }
                class TypedOrder {
                    public String limit;
                    public int quantity;
                    public double subtotal;
                    public boolean active;
                    public double volume;
                    public List<TypedLine> lines;
                    public TypedRecord record;
                }
                class TypedReport { public String limit; public boolean active; public double volume; }
                @WebServlet("/orders")
                class TypedOrders extends HttpServlet {
                    private static final ObjectMapper JSON = new ObjectMapper();
                    protected void doPost(HttpServletRequest req, HttpServletResponse res) throws IOException {
                        int limit = Integer.parseInt(req.getParameter("limit"));
                        TypedOrder order = JSON.readValue(req.getReader(), TypedOrder.class);
                        res.getWriter().write(limit + ":" + order.limit);
                    }
                }
                @WebServlet("/reports")
                class TypedReports extends HttpServlet {
                    private static final ObjectMapper JSON = new ObjectMapper();
                    protected void doPost(HttpServletRequest req, HttpServletResponse res) throws IOException {
                        int limit = Integer.parseInt(req.getParameter("limit"));
                        TypedReport report = JSON.readValue(req.getReader(), TypedReport.class);
                        res.getWriter().write(limit + ":" + report.limit);
                    }
                }
                """;
        Path typedDir = Files.createDirectories(directory.resolve("typed-src"));
        Files.writeString(typedDir.resolve("TypedHandlers.java"), typedSources);
        var typedReport = JavaSourceAnalysisCore.analyze(typedDir, false);
        var typedManifest = PathManifestCore.buildManifestFromSource("java-source", typedReport.routes());
        RouteRiskCore.applyReport(typedReport, typedManifest, rawDeclSources);
        var typedRoutes = (Map<String, Map<String, Object>>) typedManifest.get("routes");
        var typedOrders = typedRoutes.get("/orders");
        var typedReports = typedRoutes.get("/reports");
        assertAll("Typed DTO version infers scalar types, nested DTO fields, and resolved query location types",
                () -> assertEquals(true, typedOrders.get("inputs_complete")),
                () -> assertEquals("int", ((Map<?, ?>) typedOrders.get("inputs")).get("quantity")),
                () -> assertEquals("float", ((Map<?, ?>) typedOrders.get("inputs")).get("subtotal")),
                () -> assertEquals("bool", ((Map<?, ?>) typedOrders.get("inputs")).get("active")),
                () -> assertEquals("float", ((Map<?, ?>) typedOrders.get("inputs")).get("volume")),
                () -> assertEquals("text", ((Map<?, ?>) typedOrders.get("inputs")).get("limit")),
                () -> assertEquals(Map.of("lines[]", List.of("qty", "sku"), "record", List.of("id", "valid")),
                        typedOrders.get("inputs_nested")),
                () -> assertEquals(Map.of("POST", Map.of("query", Map.of("limit", "int"))),
                        typedOrders.get("inputs_types_by_location")),
                () -> assertEquals(Map.of("POST", Map.of("query", Map.of("limit", "int"))),
                        typedReports.get("inputs_types_by_location")),
                () -> assertNull(typedOrders.get("inputs_unknown")),
                () -> assertNull(typedOrders.get("inputs_untyped")),
                () -> assertNull(typedOrders.get("inputs_proven")));

        Path typedManifestFile = Files.writeString(directory.resolve("typed-paths.json"), JSON.writeValueAsString(typedManifest));
        var typedFilter = new AiwafServletFilter(new AiwafEngine(servletConfig(typedManifestFile)));
        HttpServlet typedOrdersServlet = new HttpServlet() {
            @Override
            protected void doPost(HttpServletRequest req, HttpServletResponse res) throws IOException {
                int limit = Integer.parseInt(req.getParameter("limit"));
                TypedOrder order = JSON.readValue(req.getReader(), TypedOrder.class);
                var out = JSON.createObjectNode();
                out.put("queryLimit", limit);
                out.put("limit", order.limit);
                out.put("quantity", order.quantity);
                out.put("subtotal", order.subtotal);
                out.put("active", order.active);
                out.put("volume", order.volume);
                out.set("lines", JSON.valueToTree(order.lines));
                out.set("record", JSON.valueToTree(order.record));
                res.getWriter().write(JSON.writeValueAsString(out));
            }
        };
        HttpServlet typedReportsServlet = new HttpServlet() {
            @Override
            protected void doPost(HttpServletRequest req, HttpServletResponse res) throws IOException {
                int limit = Integer.parseInt(req.getParameter("limit"));
                TypedReport report = JSON.readValue(req.getReader(), TypedReport.class);
                res.getWriter().write(limit + ":" + report.limit + ":" + report.active + ":" + report.volume);
            }
        };
        String closedOrderJson = "{\"limit\":\"weekly\",\"quantity\":3,\"subtotal\":12.5,\"active\":true,\"volume\":4.2,"
                + "\"lines\":[{\"sku\":\"SKU-1\",\"qty\":2}],\"record\":{\"id\":\"rec-1\",\"valid\":true}}";
        var typedOrderRes = dispatch(typedFilter, typedOrdersServlet, "POST", "/orders", "5", closedOrderJson);
        assertEquals(200, typedOrderRes.getStatus());
        JsonNode typedEcho = JSON.readTree(typedOrderRes.getContentAsString());
        assertEquals(5, typedEcho.path("queryLimit").asInt());
        assertEquals("weekly", typedEcho.path("limit").asText());
        assertEquals("SKU-1", typedEcho.path("lines").get(0).path("sku").asText());
        assertEquals(2, typedEcho.path("lines").get(0).path("qty").asInt());
        assertEquals("rec-1", typedEcho.path("record").path("id").asText());
        assertEquals(true, typedEcho.path("record").path("valid").asBoolean());

        var typedReportRes = dispatch(typedFilter, typedReportsServlet, "POST", "/reports", "7", validReportJson);
        assertEquals(200, typedReportRes.getStatus());
        assertEquals("7:monthly:false:9.5", typedReportRes.getContentAsString());

        // Typed version enforces query limit=int, body field types, and closed nested subtrees.
        assertEquals(403, dispatch(typedFilter, typedOrdersServlet, "POST", "/orders", "many", closedOrderJson).getStatus());
        assertEquals(403, dispatch(typedFilter, typedReportsServlet, "POST", "/reports", "many", validReportJson).getStatus());
        assertEquals(403, dispatch(typedFilter, typedOrdersServlet, "POST", "/orders", "5",
                "{\"limit\":\"weekly\",\"quantity\":\"bad\",\"subtotal\":12.5,\"active\":true,\"volume\":4.2,"
                + "\"lines\":[{\"sku\":\"SKU-1\",\"qty\":2}],\"record\":{\"id\":\"rec-1\",\"valid\":true}}").getStatus());
        assertEquals(403, dispatch(typedFilter, typedOrdersServlet, "POST", "/orders", "5",
                "{\"limit\":\"weekly\",\"quantity\":3,\"subtotal\":12.5,\"active\":true,\"volume\":4.2,"
                + "\"lines\":[{\"sku\":\"SKU-1\",\"qty\":2,\"extra\":1}],\"record\":{\"id\":\"rec-1\",\"valid\":true}}").getStatus());
        assertEquals(403, dispatch(typedFilter, typedOrdersServlet, "POST", "/orders", "5",
                "{\"limit\":\"weekly\",\"quantity\":3,\"subtotal\":12.5,\"active\":true,\"volume\":4.2,"
                + "\"lines\":[{\"sku\":\"SKU-1\",\"qty\":2}],\"record\":{\"id\":\"rec-1\",\"valid\":true,\"extra\":1}}").getStatus());
    }
}
