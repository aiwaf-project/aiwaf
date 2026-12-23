package com.aiwaf.servlet;

import com.aiwaf.core.AiwafConfig;
import com.aiwaf.core.AiwafEngine;
import com.aiwaf.runtime.BlocklistManager;
import jakarta.servlet.http.HttpServlet;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import org.apache.catalina.Context;
import org.apache.catalina.startup.Tomcat;
import org.apache.tomcat.util.descriptor.web.FilterDef;
import org.apache.tomcat.util.descriptor.web.FilterMap;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** A blocklisted address is answered before its body arrives, which it could send slowly. */
class BlockedSlowBodyTest {
    @ParameterizedTest
    @ValueSource(strings = {"application/json", "application/x-www-form-urlencoded"})
    void isRefusedBeforeTheBodyArrives(String type) throws Exception {
        String base = Files.createTempDirectory("aiwaf-slow-").toString();
        Tomcat tomcat = new Tomcat();
        tomcat.setBaseDir(base);
        tomcat.setPort(0);
        Context context = tomcat.addContext("", base);
        Tomcat.addServlet(context, "app", new HttpServlet() {
            @Override protected void doPost(HttpServletRequest req, HttpServletResponse resp) { resp.setStatus(204); }
        });
        context.addServletMappingDecoded("/", "app");
        FilterDef definition = new FilterDef();
        definition.setFilterName("aiwaf");
        AiwafConfig config = new AiwafConfig();
        config.privateIpsExempted = false;
        definition.setFilter(new AiwafServletFilter(new AiwafEngine(config)));
        context.addFilterDef(definition);
        FilterMap mapping = new FilterMap();
        mapping.setFilterName("aiwaf");
        mapping.addURLPattern("/*");
        context.addFilterMap(mapping);
        tomcat.start();
        BlocklistManager.block("127.0.0.1", "test");
        try (Socket socket = new Socket("127.0.0.1", tomcat.getConnector().getLocalPort())) {
            socket.setSoTimeout(5000);
            socket.getOutputStream().write(("POST /x HTTP/1.1\r\nHost: localhost\r\nContent-Type: " + type
                    + "\r\nContent-Length: 1000\r\n\r\n{").getBytes(StandardCharsets.US_ASCII));
            String status = new BufferedReader(new InputStreamReader(socket.getInputStream(), StandardCharsets.US_ASCII)).readLine();
            assertEquals("HTTP/1.1 403", status.strip());
            // The thread is freed too, though the rest of the body never comes.
            long until = System.currentTimeMillis() + 2000;
            while (active(tomcat) > 0 && System.currentTimeMillis() < until) Thread.sleep(20);
            assertEquals(0, active(tomcat));
        } finally {
            BlocklistManager.unblock("127.0.0.1");
            tomcat.stop();
            tomcat.destroy();
        }
    }

    private static int active(Tomcat tomcat) {
        return ((org.apache.tomcat.util.threads.ThreadPoolExecutor) tomcat.getConnector().getProtocolHandler().getExecutor()).getActiveCount();
    }

    @Test
    void isRefusedByTheSpringInterceptorUnread() throws Exception {
        var interceptor = new com.aiwaf.spring.AiwafInterceptor(new AiwafEngine(new AiwafConfig()));
        BlocklistManager.block("203.0.113.78", "test");
        try {
            var request = new org.springframework.mock.web.MockHttpServletRequest("POST", "/x") {
                @Override public java.util.Map<String, String[]> getParameterMap() { throw new AssertionError("read the form"); }
            };
            request.setRemoteAddr("203.0.113.78");
            var response = new org.springframework.mock.web.MockHttpServletResponse();
            assertEquals(false, interceptor.preHandle(request, response, new Object()));
            assertEquals(403, response.getStatus());
        } finally {
            BlocklistManager.unblock("203.0.113.78");
        }
    }

    @Test
    void isRefusedByTheSpringFilterUnread() throws Exception {
        AiwafEngine engine = new AiwafEngine(new AiwafConfig());
        BlocklistManager.block("203.0.113.77", "test");
        try {
            var request = new org.springframework.mock.web.MockHttpServletRequest("POST", "/x") {
                @Override public jakarta.servlet.ServletInputStream getInputStream() { throw new AssertionError("read the body"); }
                @Override public java.util.Map<String, String[]> getParameterMap() { throw new AssertionError("read the form"); }
            };
            request.setRemoteAddr("203.0.113.77");
            request.setContentType("application/json");
            var response = new org.springframework.mock.web.MockHttpServletResponse();
            new com.aiwaf.spring.AiwafFilter(engine).doFilter(request, response, new org.springframework.mock.web.MockFilterChain());
            assertEquals(403, response.getStatus());
        } finally {
            BlocklistManager.unblock("203.0.113.77");
        }
    }

    @Test
    void aDatabaseLockedAtStartupIsUsedOnceItsFree() throws Exception {
        String file = Files.createTempDirectory("aiwaf-lock-").resolve("aiwaf.sqlite").toString();
        com.aiwaf.runtime.DbStorage storage;
        try (var other = java.sql.DriverManager.getConnection("jdbc:sqlite:" + file); var statement = other.createStatement()) {
            statement.execute("BEGIN EXCLUSIVE");
            storage = new com.aiwaf.runtime.DbStorage(file);
            assertEquals(false, storage.set("k", "v", null));
            statement.execute("COMMIT");
        }
        assertEquals(true, storage.set("k", "v", null));
        assertEquals("v", storage.get("k"));
    }
}
