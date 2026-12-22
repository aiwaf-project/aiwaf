package com.aiwaf.spring;

import com.aiwaf.core.AiwafConfig;
import com.aiwaf.core.AiwafMessageCore;
import org.springframework.web.socket.BinaryMessage;
import org.springframework.web.socket.CloseStatus;
import org.springframework.web.socket.TextMessage;
import org.springframework.web.socket.WebSocketHandler;
import org.springframework.web.socket.WebSocketMessage;
import org.springframework.web.socket.WebSocketSession;
import org.springframework.web.socket.handler.WebSocketHandlerDecorator;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Checks each message a client sends before the wrapped handler sees it, as request bodies are
 * checked: {@code registry.addHandler(new AiwafWebSocketHandler(handler, config), "/ws")}. A
 * message with a finding closes the session with 1008 (1009 when too large to check). It follows
 * {@code sqlInjectionMode}: "monitor" logs and passes the message, "off" checks nothing.
 *
 * <p>Messages are checked whole. The wrapper asks the container for whole messages
 * ({@link #supportsPartialMessages()} is false), so an attack split across frames is checked as
 * one message; the wrapped handler gets each message whole, with {@code isLast()} true. Parts that
 * still arrive (from another decorator in front) are put together up to
 * {@code requestBodyInspectionBytes} before the check, as {@code AiwafEndpoint} does.
 *
 * <p>Each connection is checked as it opens, before the wrapped handler hears of it: its Origin
 * must be in {@code websocketAllowedOrigins}, {@code authorize} (when given) must accept the
 * session, and its client address may hold at most {@code websocketMaxConnectionsPerIp}
 * connections. A refusal closes it with 1008 after the upgrade (in monitor mode it's logged and
 * allowed). To refuse with HTTP 403 during the handshake instead, add
 * {@link #handshakeInterceptor()} to the registration:
 * {@code registry.addHandler(guarded, "/ws").addInterceptors(guarded.handshakeInterceptor())}.
 *
 * <p>Each session may send {@code websocketMaxMessages} messages in any
 * {@code websocketMessageWindowSeconds} (off until set); a client past it is closed with 1008.
 *
 * <p>Inspects message payloads only after the handshake: configure a Spring
 * {@code HandshakeInterceptor} and {@code setAllowedOriginPatterns(...)} / Spring Security for
 * Origin checks, authentication, and connection limits, and enforce message rate limits separately
 * from {@code requestBodyInspectionBytes}.
 */
public class AiwafWebSocketHandler extends WebSocketHandlerDecorator {
    private final AiwafConfig config;
    /** Parts of a message still arriving, by session id. */
    private final Map<String, Parts> parts = new ConcurrentHashMap<>();
    private final java.util.function.Predicate<WebSocketSession> authorize;
    private final com.aiwaf.core.WebSocketHandshakeCore.Connections connections = new com.aiwaf.core.WebSocketHandshakeCore.Connections();
    /** The address each counted session holds; sessions refused as they opened. */
    private final Map<String, String> counted = new ConcurrentHashMap<>();
    private final java.util.Set<String> refused = ConcurrentHashMap.newKeySet();
    /** Each session's message count, when websocketMaxMessages sets a limit. */
    private final Map<String, com.aiwaf.core.WebSocketHandshakeCore.MessageRate> rates = new ConcurrentHashMap<>();

    private static final class Parts {
        final StringBuilder text = new StringBuilder();
        final ByteArrayOutputStream binary = new ByteArrayOutputStream();
        boolean isBinary;
        int bytes;
        /** Monitor mode, past the size limit: the rest of the message is handed on as it comes. */
        boolean passing;
    }

    public AiwafWebSocketHandler(WebSocketHandler delegate, AiwafConfig config) {
        this(delegate, config, null);
    }

    /** As above, with authorize deciding which sessions may connect (true to let one in). */
    public AiwafWebSocketHandler(WebSocketHandler delegate, AiwafConfig config, java.util.function.Predicate<WebSocketSession> authorize) {
        super(delegate);
        this.config = config;
        this.authorize = authorize;
    }

    /** Set by the interceptor: the Origin and its authorize hook were checked during the handshake. */
    static final String CHECKED_ATTRIBUTE = "aiwaf.handshake.checked";

    /**
     * A {@code HandshakeInterceptor} that refuses with HTTP 403 before the upgrade: an Origin not
     * in {@code websocketAllowedOrigins}, and a client address already holding
     * {@code websocketMaxConnectionsPerIp} connections of this handler. In monitor mode it lets
     * them through, and the handler logs them as the session opens.
     */
    public org.springframework.web.socket.server.HandshakeInterceptor handshakeInterceptor() {
        return handshakeInterceptor(null);
    }

    /** As above, and authorize (true to let a request in) is asked during the handshake too. */
    public org.springframework.web.socket.server.HandshakeInterceptor handshakeInterceptor(
            java.util.function.Predicate<org.springframework.http.server.ServerHttpRequest> authorize) {
        return new org.springframework.web.socket.server.HandshakeInterceptor() {
            @Override
            public boolean beforeHandshake(org.springframework.http.server.ServerHttpRequest request,
                                           org.springframework.http.server.ServerHttpResponse response,
                                           WebSocketHandler wsHandler, Map<String, Object> attributes) {
                String mode = config.sqlInjectionMode == null ? "block" : config.sqlInjectionMode;
                if ("monitor".equals(mode)) return true; // Logged once, as the session opens.
                org.springframework.http.HttpHeaders headers = request.getHeaders();
                String rule = null;
                if (!com.aiwaf.core.WebSocketHandshakeCore.originAllowed(headers.getOrigin(), config.websocketAllowedOrigins)) {
                    rule = "websocket_origin";
                } else if (authorize != null && !test(authorize, request)) {
                    rule = "websocket_unauthorized";
                } else if (connections.atLimit(clientIp(request.getRemoteAddress(), headers), config.websocketMaxConnectionsPerIp)) {
                    rule = "websocket_connection_limit";
                }
                if (rule != null) {
                    com.aiwaf.core.WebSocketHandshakeCore.refuse(config, request.getURI().getPath(), rule);
                    response.setStatusCode(org.springframework.http.HttpStatus.FORBIDDEN);
                    return false;
                }
                attributes.put(CHECKED_ATTRIBUTE, Boolean.TRUE);
                return true;
            }

            @Override
            public void afterHandshake(org.springframework.http.server.ServerHttpRequest request,
                                       org.springframework.http.server.ServerHttpResponse response,
                                       WebSocketHandler wsHandler, Exception exception) {
            }
        };
    }

    private static <T> boolean test(java.util.function.Predicate<T> hook, T subject) {
        try {
            return hook.test(subject);
        } catch (RuntimeException ex) {
            return false; // A failing hook lets no one in.
        }
    }

    private String clientIp(java.net.InetSocketAddress remote, org.springframework.http.HttpHeaders headers) {
        String peer = remote == null || remote.getAddress() == null ? null : remote.getAddress().getHostAddress();
        return com.aiwaf.core.WebSocketHandshakeCore.clientIp(peer,
                headers == null || headers.get("X-Forwarded-For") == null ? null : String.join(", ", headers.get("X-Forwarded-For")), headers == null ? null : headers.getFirst("X-Real-IP"), config);
    }

    @Override
    public void afterConnectionEstablished(WebSocketSession session) throws Exception {
        String rule = refusal(session);
        if (rule != null && com.aiwaf.core.WebSocketHandshakeCore.refuse(config, path(session), rule)) {
            refused.add(session.getId());
            session.close(new CloseStatus(1008, "aiwaf"));
            return;
        }
        super.afterConnectionEstablished(session);
    }

    /** The rule a new session's handshake breaks, counting it when none, or null. */
    private String refusal(WebSocketSession session) {
        org.springframework.http.HttpHeaders headers = session.getHandshakeHeaders();
        Map<String, Object> attributes = session.getAttributes();
        // The interceptor checked the Origin already, refusing with 403.
        boolean checked = attributes != null && Boolean.TRUE.equals(attributes.get(CHECKED_ATTRIBUTE));
        if (!checked && !com.aiwaf.core.WebSocketHandshakeCore.originAllowed(headers == null ? null : headers.getOrigin(), config.websocketAllowedOrigins)) {
            return "websocket_origin";
        }
        if (authorize != null && !test(authorize, session)) return "websocket_unauthorized";
        if (config.websocketMaxConnectionsPerIp > 0) {
            // Counted here, as the session opens: another connection may have opened since the handshake.
            String ip = clientIp(session.getRemoteAddress(), headers);
            if (!connections.acquire(ip, config.websocketMaxConnectionsPerIp)) return "websocket_connection_limit";
            counted.put(session.getId(), ip);
        }
        return null;
    }

    /** Whole messages only, so each is checked as one: the container puts frames together. */
    @Override
    public boolean supportsPartialMessages() {
        return false;
    }

    @Override
    public void handleMessage(WebSocketSession session, WebSocketMessage<?> message) throws Exception {
        if (refused.contains(session.getId())) return;
        // A message counts once, as its last part arrives.
        if (message.isLast() && !withinRate(session)) {
            parts.remove(session.getId());
            return;
        }
        String mode = config.sqlInjectionMode == null ? "block" : config.sqlInjectionMode;
        if (!"off".equals(mode) && (!message.isLast() || parts.containsKey(session.getId()))) {
            Parts pending = parts.get(session.getId());
            if (pending != null && pending.passing) {
                if (message.isLast()) parts.remove(session.getId());
                super.handleMessage(session, message);
                return;
            }
            message = assembled(session, message);
            if (message == null) return;
        }
        Object payload = null;
        if (message instanceof TextMessage text) {
            payload = text.getPayload();
        } else if (message instanceof BinaryMessage binary) {
            ByteBuffer buffer = binary.getPayload().asReadOnlyBuffer();
            byte[] bytes = new byte[buffer.remaining()];
            buffer.get(bytes);
            payload = bytes;
        }
        String rule = payload == null ? null : AiwafMessageCore.check(payload, config, path(session));
        if (rule != null) {
            session.close(new CloseStatus(AiwafMessageCore.closeCode(rule), "aiwaf"));
            return;
        }
        super.handleMessage(session, message);
    }

    /**
     * A part added to its message: the whole message once its last part arrives, else null. A
     * message past {@code requestBodyInspectionBytes} closes the session with 1009 (in monitor
     * mode it's logged and handed on whole).
     */
    private WebSocketMessage<?> assembled(WebSocketSession session, WebSocketMessage<?> message) throws Exception {
        Parts pending = parts.computeIfAbsent(session.getId(), key -> new Parts());
        byte[] chunk;
        if (message instanceof BinaryMessage binary) {
            ByteBuffer buffer = binary.getPayload().asReadOnlyBuffer();
            chunk = new byte[buffer.remaining()];
            buffer.get(chunk);
            pending.isBinary = true;
            pending.binary.write(chunk, 0, chunk.length);
        } else if (message instanceof TextMessage text) {
            chunk = text.getPayload().getBytes(StandardCharsets.UTF_8);
            pending.text.append(text.getPayload());
        } else {
            parts.remove(session.getId());
            return message;
        }
        pending.bytes += chunk.length;
        if (pending.bytes > Math.max(1, config.requestBodyInspectionBytes)) {
            String rule = AiwafMessageCore.checkTooLarge(config, path(session));
            if (rule != null) {
                parts.remove(session.getId());
                session.close(new CloseStatus(AiwafMessageCore.closeCode(rule), "aiwaf"));
                return null;
            }
            // Monitor mode: logged; what's put together goes on, and the rest of the message as it comes.
            WebSocketMessage<?> sofar = pending.isBinary ? new BinaryMessage(pending.binary.toByteArray(), message.isLast())
                    : new TextMessage(pending.text.toString(), message.isLast());
            if (message.isLast()) parts.remove(session.getId());
            else {
                pending.passing = true;
                pending.text.setLength(0);
                pending.binary.reset();
            }
            super.handleMessage(session, sofar);
            return null;
        }
        if (!message.isLast()) return null;
        parts.remove(session.getId());
        return pending.isBinary ? new BinaryMessage(pending.binary.toByteArray(), true) : new TextMessage(pending.text.toString(), true);
    }

    /** True when the session may send another message; otherwise (unless monitored) it's closed. */
    private boolean withinRate(WebSocketSession session) throws Exception {
        com.aiwaf.core.WebSocketHandshakeCore.MessageRate rate =
                rates.computeIfAbsent(session.getId(), key -> com.aiwaf.core.WebSocketHandshakeCore.messageRate(config));
        if (rate == null || rate.allow()) return true;
        if (!com.aiwaf.core.WebSocketHandshakeCore.refuse(config, path(session), "websocket_message_rate")) return true;
        session.close(new CloseStatus(1008, "aiwaf"));
        return false;
    }

    @Override
    public void afterConnectionClosed(WebSocketSession session, CloseStatus closeStatus) throws Exception {
        parts.remove(session.getId());
        rates.remove(session.getId());
        String ip = counted.remove(session.getId());
        if (ip != null) connections.release(ip);
        // A session refused as it opened was never the wrapped handler's.
        if (refused.remove(session.getId())) return;
        super.afterConnectionClosed(session, closeStatus);
    }

    private static String path(WebSocketSession session) {
        return session.getUri() == null ? "" : session.getUri().getPath();
    }
}
