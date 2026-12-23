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

import java.io.IOException;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** What a real container leaves unread or gives only in part is checked, and still reaches the application. */
class UnreadFormsTest {
    private static final String FORM = "application/x-www-form-urlencoded";
    private static final String ATTACK = "1'/**/UNION/**/SELECT/**/password/**/FROM/**/users--";

    @Test
    void areCheckedAndPassedOn() throws Exception {
        String base = Files.createTempDirectory("aiwaf-forms-").toString();
        Tomcat tomcat = new Tomcat();
        tomcat.setBaseDir(base);
        tomcat.setPort(0);
        Context context = tomcat.addContext("", base);
        Tomcat.addServlet(context, "app", new HttpServlet() {
            @Override protected void service(HttpServletRequest req, HttpServletResponse resp) throws IOException {
                String q = req.getParameter("q");
                resp.getOutputStream().write(("q=" + q + " body=").getBytes(StandardCharsets.UTF_8));
                req.getInputStream().transferTo(resp.getOutputStream());
            }
        });
        context.addServletMappingDecoded("/", "app");
        // One with limits of its own, whose error the application answers.
        var limited = Tomcat.addServlet(context, "limited", new HttpServlet() {
            @Override protected void service(HttpServletRequest req, HttpServletResponse resp) throws IOException {
                try {
                    resp.getOutputStream().print("parts=" + req.getParts().size());
                } catch (IllegalStateException | jakarta.servlet.ServletException tooLarge) {
                    resp.setStatus(422);
                }
            }
        });
        limited.setMultipartConfigElement(new jakarta.servlet.MultipartConfigElement(base, 20_000, 900_000, 0));
        context.addServletMappingDecoded("/limited", "limited");
        AiwafConfig config = new AiwafConfig();
        config.exemptPaths = new java.util.HashSet<>(java.util.Set.of("/open"));
        config.privateIpsExempted = false;
        config.rateLimitEnabled = false;
        FilterDef definition = new FilterDef();
        definition.setFilterName("aiwaf");
        definition.setFilter(new AiwafServletFilter(new AiwafEngine(config)));
        context.addFilterDef(definition);
        FilterMap mapping = new FilterMap();
        mapping.setFilterName("aiwaf");
        mapping.addURLPattern("/*");
        context.addFilterMap(mapping);
        tomcat.start();
        try {
            int port = tomcat.getConnector().getLocalPort();
            String part = "--b\r\nContent-Disposition: form-data; name=\"q\"\r\n\r\n";
            for (String method : new String[]{"POST", "PUT", "PATCH", "DELETE"}) {
                refused(send(port, method, "Content-Type: " + FORM + "\r\n", "q=" + ATTACK));
                refused(send(port, method, "Content-Type: multipart/form-data; boundary=b\r\n", part + ATTACK + "\r\n--b--\r\n"));
            }
            refused(send(port, "POST", "Content-Type: " + FORM + "x\r\n", ATTACK));
            refused(send(port, "POST", "Content-Type: multipart/form-datax; boundary=b\r\n", ATTACK));
            refused(send(port, "GET", "Cookie: a=b\r\nCookie: q=" + ATTACK + "\r\n", ""));
            refused(send(port, "GET", "X-Q: a\r\nX-Q: " + ATTACK + "\r\n", ""));

            String[] put = send(port, "PUT", "Content-Type: " + FORM + "\r\n", "q=it's");
            assertEquals("200 q=null body=q=it's", put[0] + " " + put[1]);
            String[] post = send(port, "POST", "Content-Type: " + FORM + "\r\n", "q=it's");
            assertEquals("200 q=it's body=", post[0] + " " + post[1]);
            String upload = part + "it's\r\n--b--\r\n";
            String[] form = send(port, "POST", "Content-Type: multipart/form-data; boundary=b\r\n", upload);
            assertEquals("200 q=null body=" + upload, form[0] + " " + form[1]);
            for (String boundary : new String[]{"----=_Part_1_2.3", "a/b", "a:b"}) {
                String type = "Content-Type: multipart/form-data; boundary=" + boundary + "\r\n";
                assertEquals("200", send(port, "POST", type, upload.replace("--b", "--" + boundary))[0], boundary);
                refused(send(port, "POST", type, upload.replace("--b", "--" + boundary).replace("it's", ATTACK)));
            }

            String multipart = "Content-Type: multipart/form-data; boundary=b\r\n";
            assertEquals("parts=1", send(port, "POST", "/limited", multipart, upload)[1]);
            refused(send(port, "POST", "/limited", multipart, upload.replace("it's", ATTACK)));
            String large = "--b\r\nContent-Disposition: form-data; name=\"f\"; filename=\"a\"\r\n\r\n" + "x".repeat(100_000) + "\r\n";
            assertEquals("422", send(port, "POST", "/limited", multipart, large + upload)[0]);
            refused(send(port, "POST", "/limited?q=" + java.net.URLEncoder.encode(ATTACK, java.nio.charset.StandardCharsets.UTF_8), multipart, large + upload));
            assertEquals("422", send(port, "POST", "/limited", multipart, upload.replace("--b--\r\n", "") + large + "--b--\r\n")[0]);

            // What can't be checked still reaches an exempt path.
            String long_ = "q=" + "x".repeat(100_000);
            for (String[] sent : new String[][]{{"PUT", "Content-Type: " + FORM + "\r\n", long_}, {"POST", multipart, "text\r\n" + upload}}) {
                assertEquals("413", send(port, sent[0], sent[1], sent[2])[0]);
                String[] open = send(port, sent[0], "/open/x", sent[1], sent[2]);
                assertEquals("200 q=null body=" + sent[2], open[0] + " " + open[1]);
            }
        } finally {
            BlocklistManager.unblock("127.0.0.1");
            tomcat.stop();
            tomcat.destroy();
        }
    }

    private static void refused(String[] answer) {
        assertEquals("403", answer[0]);
        assertTrue(answer[1].contains("sql_"), answer[1]);
    }

    private static String[] send(int port, String method, String headers, String body) throws IOException {
        return send(port, method, "/x", headers, body);
    }

    private static String[] send(int port, String method, String path, String headers, String body) throws IOException {
        BlocklistManager.unblock("127.0.0.1");
        try (Socket socket = new Socket("127.0.0.1", port)) {
            socket.setSoTimeout(5000);
            socket.getOutputStream().write((method + " " + path + " HTTP/1.0\r\nHost: localhost\r\nUser-Agent: Mozilla/5.0\r\nAccept: text/html\r\nAccept-Language: en\r\nAccept-Encoding: identity\r\n" + headers
                    + "Content-Length: " + body.length() + "\r\n\r\n" + body).getBytes(StandardCharsets.UTF_8));
            String answer = new String(socket.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            return new String[]{answer.split(" ", 3)[1], answer.substring(answer.indexOf("\r\n\r\n") + 4)};
        }
    }
}
