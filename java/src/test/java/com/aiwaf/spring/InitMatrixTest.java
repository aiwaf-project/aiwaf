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
}
