package com.aiwaf.servlet;

import com.aiwaf.core.*;
import com.aiwaf.spring.AiwafFilter;
import com.fasterxml.jackson.databind.ObjectMapper;
import jakarta.servlet.Filter;
import jakarta.servlet.http.*;
import org.apache.catalina.startup.Tomcat;
import org.apache.tomcat.util.descriptor.web.*;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.springframework.context.annotation.*;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.context.support.AnnotationConfigWebApplicationContext;
import org.springframework.web.servlet.DispatcherServlet;
import org.springframework.web.servlet.config.annotation.EnableWebMvc;
import java.io.IOException;
import java.net.URI;
import java.net.http.*;
import java.nio.file.*;
import java.util.*;
import static org.junit.jupiter.api.Assertions.*;

/** Actual HTTP requests through Tomcat's parameter parser and each AIWAF adapter. */
class TomcatParameterListsTest {
    @TempDir Path directory;
    @RestController
    public static class Controller {
        @RequestMapping(value="/items", method={RequestMethod.GET, RequestMethod.POST})
        public String items(@RequestParam("id") List<String> ids) { return String.join(",", ids); }
    }
    @Configuration @EnableWebMvc
    public static class WebConfig {
        @Bean Controller controller() { return new Controller(); }
    }
    public static class Items extends HttpServlet {
        @Override protected void service(HttpServletRequest req, HttpServletResponse res) throws IOException {
            res.getWriter().write(String.join(",", req.getParameterValues("id")));
        }
    }
    record Case(String method, String path, String form, int status, String answer) {}

    @ParameterizedTest @ValueSource(booleans={false, true})
    void explicitListsPreserveEveryValueAndRejectInvalidRepeats(boolean spring) throws Exception {
        Path manifest = directory.resolve("paths.json");
        var spec = Map.of("id", Map.of("type", "int", "max_items", 3));
        Files.writeString(manifest, new ObjectMapper().writeValueAsString(Map.of("routes", Map.of(
            "/items", Map.of("methods", List.of("GET", "POST", "PATCH"), "inputs", Map.of("id", "int", "title", "text"),
                "inputs_complete", true, "inputs_lists_by_method", Map.of("GET", spec, "POST", spec)),
            "/scalar", Map.of("inputs", Map.of("id", "int"), "inputs_complete", true)))));
        AiwafConfig config = new AiwafConfig();
        config.pathManifestPath = manifest.toString();
        config.privateIpsExempted = false;
        config.headerValidationEnabled = false;
        config.rateLimitEnabled = false;
        config.honeypotEnabled = false;
        config.aiEnabled = false;
        config.loggingEnabled = false;
        config.routeSchemaMode = "enforce";
        config.strictInputs = true;
        var engine = new AiwafEngine(config);
        Filter filter = spring ? new AiwafFilter(engine) : new AiwafServletFilter(engine);
        Tomcat tomcat = new Tomcat();
        tomcat.setBaseDir(directory.resolve("tomcat").toString());
        tomcat.setPort(0);
        var context = tomcat.addContext("", directory.toString());
        if (spring) {
            var application = new AnnotationConfigWebApplicationContext();
            application.register(WebConfig.class);
            var wrapper = Tomcat.addServlet(context, "app", new DispatcherServlet(application));
            wrapper.setLoadOnStartup(1);
        } else Tomcat.addServlet(context, "app", new Items());
        context.addServletMappingDecoded("/", "app");
        FilterDef definition = new FilterDef();
        definition.setFilterName("aiwaf"); definition.setFilter(filter); context.addFilterDef(definition);
        FilterMap mapping = new FilterMap(); mapping.setFilterName("aiwaf"); mapping.addURLPattern("/*"); context.addFilterMap(mapping);
        tomcat.getConnector();
        try {
            tomcat.start();
            var client = HttpClient.newHttpClient();
            String base = "http://127.0.0.1:" + tomcat.getConnector().getLocalPort();
            for (Case test : List.of(
                new Case("GET", "/items?id=3&id=1&id=2", null, 200, "3,1,2"),
                new Case("POST", "/items", "id=3&id=1&id=2", 200, "3,1,2"),
                new Case("GET", "/items?id=1&id=bad", null, 403, "schema_type_mismatch"),
                new Case("POST", "/items", "id=1&id=bad", 403, "schema_type_mismatch"),
                new Case("GET", "/items?id=1&id=2&id=3&id=4", null, 400, "schema_list_limit"),
                new Case("POST", "/items", "id=1&id=2&id=3&id=4", 400, "schema_list_limit"),
                new Case("GET", "/items?id=1&title=a&title=b", null, 400, "schema_duplicate_parameter"),
                new Case("GET", "/items?id=1&extra=a&extra=b", null, 400, "schema_duplicate_parameter"),
                new Case("PATCH", "/items?id=1&id=2", null, 400, "schema_duplicate_parameter"),
                new Case("GET", "/scalar?id=1&id=2", null, 400, "schema_duplicate_parameter"),
                new Case("GET", "/items?id=2&id=1", null, 200, "2,1"))) {
                // Isolate blocklists explicitly; the exact schema reason must explain every rejection.
                engine.runtimeStorage().blocklistStore().unblockIp("127.0.0.1");
                var builder = HttpRequest.newBuilder(URI.create(base + test.path()));
                if (test.form() != null) builder.header("Content-Type", "application/x-www-form-urlencoded");
                var result = client.send(builder.method(test.method(), test.form() == null ? HttpRequest.BodyPublishers.noBody()
                        : HttpRequest.BodyPublishers.ofString(test.form())).build(), HttpResponse.BodyHandlers.ofString());
                assertEquals(test.status(), result.statusCode(), test.toString() + result.body());
                if (test.status() == 200) assertEquals(test.answer(), result.body(), test.toString());
                else assertTrue(result.body().contains(test.answer()), test + result.body());
            }
        } finally { tomcat.stop(); tomcat.destroy(); }
    }
}
