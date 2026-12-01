package com.aiwaf.spring;

import com.aiwaf.core.AiwafConfig;
import org.apache.catalina.Context;
import org.apache.catalina.Wrapper;
import org.apache.catalina.startup.Tomcat;
import org.apache.tomcat.websocket.server.WsSci;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.context.support.AnnotationConfigWebApplicationContext;
import org.springframework.web.servlet.DispatcherServlet;
import org.springframework.web.socket.BinaryMessage;
import org.springframework.web.socket.TextMessage;
import org.springframework.web.socket.WebSocketSession;
import org.springframework.web.socket.config.annotation.EnableWebSocket;
import org.springframework.web.socket.config.annotation.WebSocketConfigurer;
import org.springframework.web.socket.config.annotation.WebSocketHandlerRegistry;
import org.springframework.web.socket.handler.AbstractWebSocketHandler;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.WebSocket;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionStage;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** AiwafWebSocketHandler in a real Spring WebSocket server on Tomcat, with the JDK's WebSocket client. */
class AiwafWebSocketHandlerServerTest {
    private static Tomcat tomcat;
    private static int port;
    static final List<String> SEEN = new CopyOnWriteArrayList<>();

    /** Echoes text, and records binary messages. */
    static final class Echo extends AbstractWebSocketHandler {
        @Override
        protected void handleTextMessage(WebSocketSession session, TextMessage message) throws Exception {
            SEEN.add(message.getPayload());
            session.sendMessage(new TextMessage("got " + message.getPayload()));
        }

        @Override
        protected void handleBinaryMessage(WebSocketSession session, BinaryMessage message) {
            SEEN.add("bytes");
        }
    }

    /** Records each connection it hears of opening and closing. */
    static final class Opened extends AbstractWebSocketHandler {
        final List<String> events = new CopyOnWriteArrayList<>();

        @Override
        public void afterConnectionEstablished(WebSocketSession session) {
            events.add("open");
        }

        @Override
        public void afterConnectionClosed(WebSocketSession session, org.springframework.web.socket.CloseStatus status) {
            events.add("close");
        }
    }

    static final Opened GATED = new Opened();
    static final Opened FORBIDDING = new Opened();

    @Configuration
    @EnableWebSocket
    static class Sockets implements WebSocketConfigurer {
        @Bean
        AiwafConfig aiwafConfig() {
            return new AiwafConfig();
        }

        @Override
        public void registerWebSocketHandlers(WebSocketHandlerRegistry registry) {
            registry.addHandler(new AiwafWebSocketHandler(new Echo(), aiwafConfig()), "/ws");
            AiwafConfig gated = new AiwafConfig();
            gated.websocketAllowedOrigins = List.of("https://app.example.com");
            gated.websocketMaxConnectionsPerIp = 1;
            // Spring's own Origin check lets every origin through, so AIWAF's is the one tested.
            registry.addHandler(new AiwafWebSocketHandler(GATED, gated,
                    session -> !"nope".equals(session.getHandshakeHeaders().getFirst("X-Token"))), "/gated").setAllowedOriginPatterns("*");
            AiwafWebSocketHandler forbidding = new AiwafWebSocketHandler(FORBIDDING, gated);
            registry.addHandler(forbidding, "/forbidding").setAllowedOriginPatterns("*")
                    .addInterceptors(forbidding.handshakeInterceptor(request -> !"nope".equals(request.getHeaders().getFirst("X-Token"))));
            AiwafConfig rate = new AiwafConfig();
            rate.websocketMaxMessages = 2;
            rate.websocketMessageWindowSeconds = 60;
            registry.addHandler(new AiwafWebSocketHandler(new Echo(), rate), "/rate");
        }
    }

    @BeforeAll
    static void start() throws Exception {
        Path base = Files.createTempDirectory("aiwaf-spring-ws-");
        tomcat = new Tomcat();
        tomcat.setBaseDir(base.toString());
        tomcat.setPort(0);
        Context context = tomcat.addContext("", base.toString());
        context.addServletContainerInitializer(new WsSci(), null);
        AnnotationConfigWebApplicationContext spring = new AnnotationConfigWebApplicationContext();
        spring.register(Sockets.class);
        Wrapper dispatcher = Tomcat.addServlet(context, "dispatcher", new DispatcherServlet(spring));
        dispatcher.setLoadOnStartup(1);
        dispatcher.setAsyncSupported(true);
        context.addServletMappingDecoded("/", "dispatcher");
        tomcat.getConnector();
        tomcat.start();
        port = tomcat.getConnector().getLocalPort();
    }

    @AfterAll
    static void stop() throws Exception {
        tomcat.stop();
        tomcat.destroy();
    }

    /** A client that records replies and the close code. */
    private static final class Client implements WebSocket.Listener {
        final List<String> replies = new CopyOnWriteArrayList<>();
        final CompletableFuture<Integer> closed = new CompletableFuture<>();
        final CompletableFuture<Void> replied = new CompletableFuture<>();

        @Override
        public CompletionStage<?> onText(WebSocket socket, CharSequence data, boolean last) {
            replies.add(data.toString());
            replied.complete(null);
            socket.request(1);
            return null;
        }

        @Override
        public CompletionStage<?> onClose(WebSocket socket, int status, String reason) {
            closed.complete(status);
            return null;
        }
    }

    private static WebSocket connect(Client client) throws Exception {
        return HttpClient.newHttpClient().newWebSocketBuilder()
                .buildAsync(URI.create("ws://127.0.0.1:" + port + "/ws"), client).get(10, TimeUnit.SECONDS);
    }

    @Test
    void textReachesTheHandlerUntilAnAttackClosesTheSession() throws Exception {
        SEEN.clear();
        Client client = new Client();
        WebSocket socket = connect(client);
        socket.sendText("hello there", true).get(10, TimeUnit.SECONDS);
        client.replied.get(10, TimeUnit.SECONDS);
        socket.sendText("x;id", true).get(10, TimeUnit.SECONDS);
        assertClosedForPolicy(client.closed.get(10, TimeUnit.SECONDS));
        assertEquals(List.of("hello there"), SEEN);
        assertEquals(List.of("got hello there"), client.replies);
    }

    @Test
    void aBinarySerializedObjectClosesTheSession() throws Exception {
        SEEN.clear();
        Client client = new Client();
        WebSocket socket = connect(client);
        socket.sendBinary(ByteBuffer.wrap(new byte[] {(byte) 0xac, (byte) 0xed, 0, 5, 's', 'r'}), true).get(10, TimeUnit.SECONDS);
        assertClosedForPolicy(client.closed.get(10, TimeUnit.SECONDS));
        assertEquals(List.of(), SEEN);
    }

    /**
     * The session was closed for a policy violation. Over a real socket the client can also see
     * 1006 (closed without a close frame): when the server closes the connection right after its
     * close frame, a reset can reach the client before it reads that frame, on a slow machine.
     * AiwafWebSocketHandlerTest checks the code AIWAF sends; this checks the session ended.
     */
    private static void assertClosedForPolicy(int code) {
        org.junit.jupiter.api.Assertions.assertTrue(code == 1008 || code == 1006, "closed with " + code);
    }

    private static WebSocket connect(String path, Client client, String... headers) throws Exception {
        WebSocket.Builder builder = HttpClient.newHttpClient().newWebSocketBuilder();
        for (int i = 0; i < headers.length; i += 2) builder.header(headers[i], headers[i + 1]);
        return builder.buildAsync(URI.create("ws://127.0.0.1:" + port + path), client).get(10, TimeUnit.SECONDS);
    }

    @Test
    void handshakesAreCheckedBeforeTheHandlerHearsOfTheConnection() throws Exception {
        GATED.events.clear();
        // An origin not allowed, and a client authorize turns away: closed before the handler opens.
        Client foreign = new Client();
        connect("/gated", foreign, "Origin", "https://evil.example.net");
        assertClosedForPolicy(foreign.closed.get(10, TimeUnit.SECONDS));
        Client unauthorized = new Client();
        connect("/gated", unauthorized, "Origin", "https://app.example.com", "X-Token", "nope");
        assertClosedForPolicy(unauthorized.closed.get(10, TimeUnit.SECONDS));
        assertEquals(List.of(), GATED.events);
        // One connection per address: a second is refused, and the place is free once the first closes.
        Client first = new Client();
        WebSocket held = connect("/gated", first, "Origin", "https://app.example.com");
        Client second = new Client();
        connect("/gated", second);
        assertClosedForPolicy(second.closed.get(10, TimeUnit.SECONDS));
        held.sendClose(1000, "").get(10, TimeUnit.SECONDS);
        first.closed.get(10, TimeUnit.SECONDS);
        waitFor(() -> GATED.events.size() == 2);
        Client third = new Client();
        connect("/gated", third).sendClose(1000, "").get(10, TimeUnit.SECONDS);
        assertEquals(1000, third.closed.get(10, TimeUnit.SECONDS));
        waitFor(() -> GATED.events.size() == 4);
        assertEquals(List.of("open", "close", "open", "close"), GATED.events);
    }

    private static void waitFor(java.util.function.BooleanSupplier done) throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10);
        while (!done.getAsBoolean() && System.nanoTime() < deadline) Thread.sleep(10);
    }

    private static int refusedWith(String path, String... headers) {
        Exception refused = org.junit.jupiter.api.Assertions.assertThrows(Exception.class, () -> connect(path, new Client(), headers));
        return ((java.net.http.WebSocketHandshakeException) refused.getCause()).getResponse().statusCode();
    }

    @Test
    void theInterceptorRefusesWith403DuringTheHandshake() throws Exception {
        FORBIDDING.events.clear();
        assertEquals(403, refusedWith("/forbidding", "Origin", "https://evil.example.net"));
        assertEquals(403, refusedWith("/forbidding", "X-Token", "nope"));
        Client first = new Client();
        WebSocket held = connect("/forbidding", first, "Origin", "https://app.example.com");
        waitFor(() -> FORBIDDING.events.size() == 1);
        // The address holds its one connection: the next is refused before the upgrade.
        assertEquals(403, refusedWith("/forbidding"));
        held.sendClose(1000, "").get(10, TimeUnit.SECONDS);
        first.closed.get(10, TimeUnit.SECONDS);
        waitFor(() -> FORBIDDING.events.size() == 2);
        connect("/forbidding", new Client()).sendClose(1000, "").get(10, TimeUnit.SECONDS);
        waitFor(() -> FORBIDDING.events.size() == 4);
        assertEquals(List.of("open", "close", "open", "close"), FORBIDDING.events);
    }

    @Test
    void aClientSendingTooFastIsClosed() throws Exception {
        SEEN.clear();
        Client client = new Client();
        WebSocket socket = connect("/rate", client);
        socket.sendText("one", true).get(10, TimeUnit.SECONDS);
        socket.sendText("two", true).get(10, TimeUnit.SECONDS);
        socket.sendText("three", true).get(10, TimeUnit.SECONDS);
        assertClosedForPolicy(client.closed.get(10, TimeUnit.SECONDS));
        assertEquals(List.of("one", "two"), SEEN);
    }
}
