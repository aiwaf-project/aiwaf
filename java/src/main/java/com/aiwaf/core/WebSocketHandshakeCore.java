package com.aiwaf.core;

import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Pattern;

/**
 * Checks a WebSocket handshake before the app sees the connection, as Python's and Node.js's
 * guards do: its Origin ({@code websocketAllowedOrigins}) and how many connections the client's
 * address holds open ({@code websocketMaxConnectionsPerIp}). The app's own authorization is a
 * hook each adapter takes. A refusal is logged as {@code aiwaf.websocket} with the rule
 * ({@code websocket_origin}, {@code websocket_unauthorized} or {@code websocket_connection_limit}).
 */
public final class WebSocketHandshakeCore {
    private WebSocketHandshakeCore() {}

    /**
     * Whether an Origin is one the app allows: exact (https://app.example.com), any subdomain
     * (https://*.example.com), or * for any. Every origin passes when none are listed, and a
     * handshake with no Origin passes too: browsers always send it, other clients send anything.
     */
    public static boolean originAllowed(String origin, List<String> allowed) {
        if (allowed == null || allowed.isEmpty() || origin == null || origin.isBlank()) return true;
        String sent = trim(origin);
        for (String raw : allowed) {
            String pattern = trim(raw);
            if (pattern.isEmpty()) continue;
            if (pattern.equals("*") || pattern.equals(sent)) return true;
            if (pattern.contains("*")) {
                String regex = Pattern.quote(pattern).replace("*", "\\E[a-z0-9-]+(?:\\.[a-z0-9-]+)*\\Q");
                if (Pattern.matches(regex, sent)) return true;
            }
        }
        return false;
    }

    private static String trim(String value) {
        return value.trim().toLowerCase(Locale.ROOT).replaceAll("/+$", "");
    }

    /** The client's address, through proxy headers only from a trusted peer, as HTTP requests resolve it. */
    public static String clientIp(String remote, String forwardedFor, String realIp, AiwafConfig config) {
        TrustedProxies.Compiled trusted = TrustedProxies.compile(config.trustedProxyCidrs);
        String peer = remote == null || remote.isBlank() ? "127.0.0.1" : remote;
        forwardedFor = forwardedFor == null ? null : TrustedProxies.forwardedFor(config.proxyHeader, forwardedFor);
        realIp = realIp == null ? null : TrustedProxies.realIp(config.proxyHeader, realIp);
        if (!trusted.contains(peer)) return peer;
        if (forwardedFor != null && !forwardedFor.isBlank() && forwardedFor.length() <= 4096) {
            String[] parts = forwardedFor.split(",");
            for (int i = parts.length - 1; i >= 0; i--) {
                String candidate = parts[i].trim();
                if (!ServletRequestMapper.isIpLiteral(candidate)) break;
                if (!trusted.contains(candidate)) return candidate;
            }
        }
        if (realIp != null && ServletRequestMapper.isIpLiteral(realIp.trim())) return realIp.trim();
        return peer;
    }

    /** Open connections by client address, bounded by a limit (0 for none). */
    public static final class Connections {
        private final Map<String, Integer> open = new ConcurrentHashMap<>();

        /** Counts a connection for ip; false, counting nothing, when ip is at the limit. */
        public boolean acquire(String ip, int limit) {
            boolean[] counted = {false};
            open.compute(ip, (key, held) -> {
                int now = held == null ? 0 : held;
                if (limit > 0 && now >= limit) return held;
                counted[0] = true;
                return now + 1;
            });
            return counted[0];
        }

        /** Whether ip holds limit connections already (never, with no limit). */
        public boolean atLimit(String ip, int limit) {
            Integer held = open.get(ip);
            return limit > 0 && held != null && held >= limit;
        }

        public void release(String ip) {
            open.computeIfPresent(ip, (key, held) -> held > 1 ? held - 1 : null);
        }
    }

    /**
     * One connection's message count over a sliding window: {@code config.websocketMaxMessages} in
     * any {@code config.websocketMessageWindowSeconds}. Null from {@link #messageRate} when off.
     */
    public static final class MessageRate {
        private final int limit;
        private final long windowNanos;
        private final java.util.function.LongSupplier clock;
        private final java.util.ArrayDeque<Long> sent = new java.util.ArrayDeque<>();

        public MessageRate(int limit, double windowSeconds, java.util.function.LongSupplier clock) {
            if (limit < 1) throw new IllegalArgumentException("websocketMaxMessages must be 1 or more for a limit");
            if (!(windowSeconds > 0)) throw new IllegalArgumentException("websocketMessageWindowSeconds must be more than 0");
            this.limit = limit;
            this.windowNanos = (long) (windowSeconds * 1_000_000_000L);
            this.clock = clock;
        }

        /** Counts one message; false, counting nothing, once the client is past the limit. */
        public synchronized boolean allow() {
            long now = clock.getAsLong();
            while (!sent.isEmpty() && now - sent.peekFirst() >= windowNanos) sent.pollFirst();
            if (sent.size() >= limit) return false;
            sent.addLast(now);
            return true;
        }
    }

    /** A new connection's message count, or null when the config sets no limit. */
    public static MessageRate messageRate(AiwafConfig config) {
        return config.websocketMaxMessages > 0
                ? new MessageRate(config.websocketMaxMessages, config.websocketMessageWindowSeconds, System::nanoTime) : null;
    }

    /** Logs a refusal; true when the connection should be refused (not in monitor mode). */
    public static boolean refuse(AiwafConfig config, String path, String rule) {
        String mode = config.sqlInjectionMode == null ? "block" : config.sqlInjectionMode;
        AiwafMessageCore.report(mode, path, rule);
        return !"monitor".equals(mode);
    }
}
