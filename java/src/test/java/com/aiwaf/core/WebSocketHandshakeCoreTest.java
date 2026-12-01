package com.aiwaf.core;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class WebSocketHandshakeCoreTest {
    @Test
    void originsMatchExactlyOrBySubdomain() {
        List<String> allowed = List.of("https://app.example.com/", "https://*.example.org");
        assertTrue(WebSocketHandshakeCore.originAllowed("https://APP.example.com", allowed));
        assertTrue(WebSocketHandshakeCore.originAllowed("https://a.b.example.org", allowed));
        assertFalse(WebSocketHandshakeCore.originAllowed("https://example.org", allowed));
        assertFalse(WebSocketHandshakeCore.originAllowed("https://evil-example.org", allowed));
        assertFalse(WebSocketHandshakeCore.originAllowed("http://app.example.com", allowed));
        assertFalse(WebSocketHandshakeCore.originAllowed("https://app.example.com.evil.net", allowed));
        // None listed, or no Origin sent: allowed. "*" allows any.
        assertTrue(WebSocketHandshakeCore.originAllowed("https://evil.net", List.of()));
        assertTrue(WebSocketHandshakeCore.originAllowed(null, allowed));
        assertTrue(WebSocketHandshakeCore.originAllowed("https://evil.net", List.of("*")));
    }

    @Test
    void theClientAddressComesThroughTrustedProxiesOnly() {
        AiwafConfig config = new AiwafConfig();
        config.trustedProxyCidrs = Set.of("10.0.0.0/8");
        assertEquals("203.0.113.9", WebSocketHandshakeCore.clientIp("10.0.0.2", "198.51.100.1, 203.0.113.9, 10.0.0.5", null, config));
        assertEquals("203.0.113.7", WebSocketHandshakeCore.clientIp("10.0.0.2", null, "203.0.113.7", config));
        // A peer that isn't a trusted proxy can't name another address.
        assertEquals("198.51.100.4", WebSocketHandshakeCore.clientIp("198.51.100.4", "203.0.113.9", "203.0.113.7", config));
        assertEquals("10.0.0.2", WebSocketHandshakeCore.clientIp("10.0.0.2", "not-an-ip", null, config));
    }

    @Test
    void connectionsAreCountedUpToTheLimit() {
        WebSocketHandshakeCore.Connections connections = new WebSocketHandshakeCore.Connections();
        assertTrue(connections.acquire("a", 2));
        assertTrue(connections.acquire("a", 2));
        assertFalse(connections.acquire("a", 2));
        assertTrue(connections.acquire("b", 2));
        connections.release("a");
        assertTrue(connections.acquire("a", 2));
        assertTrue(connections.acquire("c", 0));
    }

    @Test
    void refusalsBlockUnlessMonitored() {
        AiwafConfig config = new AiwafConfig();
        assertTrue(WebSocketHandshakeCore.refuse(config, "/ws", "websocket_origin"));
        config.sqlInjectionMode = "monitor";
        assertFalse(WebSocketHandshakeCore.refuse(config, "/ws", "websocket_origin"));
    }

    @Test
    void settingsComeFromStructuredConfigAndTheEnvironment() {
        AiwafConfig structured = AiwafConfigCompatCore.fromStructured(Map.of("security",
                Map.of("websocket_allowed_origins", List.of("https://app.example.com"), "websocket_max_connections_per_ip", 5)));
        assertEquals(List.of("https://app.example.com"), structured.websocketAllowedOrigins);
        assertEquals(5, structured.websocketMaxConnectionsPerIp);
        AiwafConfig env = AiwafConfigCompatCore.fromStructuredAndEnv(Map.of(), Map.of(
                "AIWAF_WEBSOCKET_ALLOWED_ORIGINS", "https://a.example.com, https://*.example.org",
                "AIWAF_WEBSOCKET_MAX_CONNECTIONS_PER_IP", "3"));
        assertEquals(List.of("https://a.example.com", "https://*.example.org"), env.websocketAllowedOrigins);
        assertEquals(3, env.websocketMaxConnectionsPerIp);
    }

    @Test
    void messagesAreCountedOverASlidingWindow() {
        long[] now = {0};
        WebSocketHandshakeCore.MessageRate rate = new WebSocketHandshakeCore.MessageRate(2, 10, () -> now[0]);
        assertTrue(rate.allow());
        assertTrue(rate.allow());
        assertFalse(rate.allow());
        now[0] = 10_000_000_000L;
        assertTrue(rate.allow());
        assertTrue(rate.allow());
        assertFalse(rate.allow());
        AiwafConfig config = new AiwafConfig();
        assertEquals(null, WebSocketHandshakeCore.messageRate(config));
        config.websocketMaxMessages = 5;
        assertTrue(WebSocketHandshakeCore.messageRate(config) != null);
        config.websocketMessageWindowSeconds = 0;
        org.junit.jupiter.api.Assertions.assertThrows(IllegalArgumentException.class, () -> WebSocketHandshakeCore.messageRate(config));
        AiwafConfig env = AiwafConfigCompatCore.fromStructuredAndEnv(Map.of(), Map.of(
                "AIWAF_WEBSOCKET_MAX_MESSAGES", "30", "AIWAF_WEBSOCKET_MESSAGE_WINDOW_SECONDS", "2.5"));
        assertEquals(30, env.websocketMaxMessages);
        assertEquals(2.5, env.websocketMessageWindowSeconds);
        WebSocketHandshakeCore.Connections connections = new WebSocketHandshakeCore.Connections();
        assertFalse(connections.atLimit("a", 1));
        connections.acquire("a", 1);
        assertTrue(connections.atLimit("a", 1));
        assertFalse(connections.atLimit("a", 0));
    }
}
