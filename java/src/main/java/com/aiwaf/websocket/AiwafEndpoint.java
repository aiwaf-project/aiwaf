package com.aiwaf.websocket;

import com.aiwaf.core.AiwafConfig;
import com.aiwaf.core.AiwafMessageCore;
import jakarta.websocket.CloseReason;
import jakarta.websocket.Endpoint;
import jakarta.websocket.EndpointConfig;
import jakarta.websocket.MessageHandler;
import jakarta.websocket.Session;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.lang.reflect.InvocationHandler;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.ParameterizedType;
import java.lang.reflect.Proxy;
import java.lang.reflect.Type;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

/**
 * A Jakarta WebSocket endpoint that checks each complete message a client sends before the wrapped
 * endpoint's handlers see it, as request bodies are checked. Register it in place of the
 * endpoint, as in a {@code ServerEndpointConfig.Configurator} returning
 * {@code new AiwafEndpoint(new ChatEndpoint(), config)}. A message with a finding closes the
 * session with 1008 (1009 when too large to check). It follows {@code sqlInjectionMode} (including
 * via {@link AiwafConfig#applyProfile(String)}).
 *
 * <p>To check the handshake too (Origin, an authorize hook, connections per client address),
 * register it through {@link Handshake} instead. {@code requestBodyInspectionBytes} caps
 * per-message inspection size, not message rate limits.
 *
 * <p>The wrapped endpoint's message handlers are checked: text ({@code String}) and binary
 * ({@code ByteBuffer} or {@code byte[]}). {@link MessageHandler.Partial} parts are buffered up to
 * {@code requestBodyInspectionBytes} across parts and only handed to the wrapped handler once the
 * complete message finishes and passes inspection. A handler added with
 * {@code addMessageHandler(handler)} must name its message type in its class, as a class
 * implementing {@code MessageHandler.Whole<String>}; a lambda can't be read, so add it with
 * {@code addMessageHandler(String.class, handler)}. For annotated {@code @ServerEndpoint} classes,
 * call {@link AiwafMessageCore#check} in the {@code @OnMessage} method (requiring whole messages).
 */
public class AiwafEndpoint extends Endpoint {
    private final Endpoint delegate;
    private final AiwafConfig config;
    /**
     * The wrapped endpoint's asynchronous sends still in flight, by session. Closing while one is
     * being written makes the container drop the connection without a close frame (the client
     * sees 1006, not 1008), so a close waits for them first, up to SEND_WAIT_MILLIS.
     */
    private final Map<Session, List<Future<?>>> sending = new ConcurrentHashMap<>();
    private final Map<Session, List<PartialBuffer>> partialBuffers = new ConcurrentHashMap<>();
    static final long SEND_WAIT_MILLIS = 5_000;

    private static final class PartialBuffer {
        final StringBuilder text = new StringBuilder();
        final ByteArrayOutputStream binary = new ByteArrayOutputStream();
        int bytes;
        boolean exceeded;
        boolean binaryByteBuffer;

        void reset() {
            text.setLength(0);
            binary.reset();
            bytes = 0;
            exceeded = false;
            binaryByteBuffer = false;
        }
    }

    /** Connections open per client address, shared by the endpoints one Handshake makes. */
    private final com.aiwaf.core.WebSocketHandshakeCore.Connections connections;
    /** The address each counted session holds; sessions refused at open, which the app never saw. */
    private final Map<Session, String> counted = new ConcurrentHashMap<>();
    private final java.util.Set<Session> refused = ConcurrentHashMap.newKeySet();
    /** Each session's message count, when websocketMaxMessages sets a limit. */
    private final Map<Session, com.aiwaf.core.WebSocketHandshakeCore.MessageRate> rates = new ConcurrentHashMap<>();
    static final String IP_PROPERTY = "aiwaf.handshake.ip";
    static final String AUTHORIZED_PROPERTY = "aiwaf.handshake.authorized";
    private static final java.util.concurrent.atomic.AtomicBoolean WARNED_NO_ADDRESS = new java.util.concurrent.atomic.AtomicBoolean();

    public AiwafEndpoint(Endpoint delegate, AiwafConfig config) {
        this(delegate, config, new com.aiwaf.core.WebSocketHandshakeCore.Connections());
    }

    AiwafEndpoint(Endpoint delegate, AiwafConfig config, com.aiwaf.core.WebSocketHandshakeCore.Connections connections) {
        this.delegate = delegate;
        this.config = config;
        this.connections = connections;
    }

    /**
     * A configurator that checks each handshake before the app sees the connection, and makes
     * the AiwafEndpoint for it: use it as {@code ServerEndpointConfig.Builder.create(AiwafEndpoint.class,
     * "/chat").configurator(new AiwafEndpoint.Handshake(new ChatEndpoint(), config))}. Its Origin
     * must be in {@code websocketAllowedOrigins} (refused with 403 during the handshake);
     * {@code authorize}, when given, must accept the handshake request, and the client's address
     * may hold at most {@code websocketMaxConnectionsPerIp} connections (both refused with 1008
     * as the connection opens, before the wrapped endpoint's onOpen). The address comes from the
     * container (Tomcat's handshake request), through trusted proxies as HTTP requests resolve it;
     * where the container doesn't give it, the limit isn't applied and a warning says so once.
     */
    public static class Handshake extends jakarta.websocket.server.ServerEndpointConfig.Configurator {
        private final Endpoint inner;
        private final AiwafConfig config;
        private final java.util.function.Predicate<jakarta.websocket.server.HandshakeRequest> authorize;
        private final com.aiwaf.core.WebSocketHandshakeCore.Connections connections = new com.aiwaf.core.WebSocketHandshakeCore.Connections();

        public Handshake(Endpoint inner, AiwafConfig config) {
            this(inner, config, null);
        }

        public Handshake(Endpoint inner, AiwafConfig config, java.util.function.Predicate<jakarta.websocket.server.HandshakeRequest> authorize) {
            this.inner = inner;
            this.config = config;
            this.authorize = authorize;
        }

        @Override
        public <T> T getEndpointInstance(Class<T> type) {
            return type.cast(new AiwafEndpoint(inner, config, connections));
        }

        @Override
        public boolean checkOrigin(String origin) {
            if (com.aiwaf.core.WebSocketHandshakeCore.originAllowed(origin, config.websocketAllowedOrigins)) return true;
            return !com.aiwaf.core.WebSocketHandshakeCore.refuse(config, "", "websocket_origin");
        }

        @Override
        public void modifyHandshake(jakarta.websocket.server.ServerEndpointConfig sec, jakarta.websocket.server.HandshakeRequest request,
                                    jakarta.websocket.HandshakeResponse response) {
            if (authorize != null) {
                boolean allowed;
                try {
                    allowed = authorize.test(request);
                } catch (RuntimeException ex) {
                    allowed = false; // A failing hook lets no one in.
                }
                sec.getUserProperties().put(AUTHORIZED_PROPERTY, allowed);
            }
            String peer = peerAddress(request);
            if (peer != null) {
                sec.getUserProperties().put(IP_PROPERTY, com.aiwaf.core.WebSocketHandshakeCore.clientIp(
                        peer, all(request, "X-Forwarded-For"), first(request, "X-Real-IP"), config));
            }
        }

        /** Every line of a repeated header, joined: a proxy may add its own X-Forwarded-For line after the client's. */
        private static String all(jakarta.websocket.server.HandshakeRequest request, String name) {
            List<String> values = new java.util.ArrayList<>();
            for (Map.Entry<String, List<String>> header : request.getHeaders().entrySet()) {
                if (header.getKey() != null && header.getKey().equalsIgnoreCase(name)) {
                    values.addAll(header.getValue());
                }
            }
            return values.isEmpty() ? null : String.join(", ", values);
        }

        private static String first(jakarta.websocket.server.HandshakeRequest request, String name) {
            for (Map.Entry<String, List<String>> header : request.getHeaders().entrySet()) {
                if (header.getKey() != null && header.getKey().equalsIgnoreCase(name) && !header.getValue().isEmpty()) {
                    return header.getValue().get(0);
                }
            }
            return null;
        }

        /** The peer's address from the container's handshake request (Tomcat keeps the servlet request), or null. */
        static String peerAddress(jakarta.websocket.server.HandshakeRequest request) {
            try {
                java.lang.reflect.Field field = request.getClass().getDeclaredField("request");
                field.setAccessible(true);
                return field.get(request) instanceof jakarta.servlet.ServletRequest servlet ? servlet.getRemoteAddr() : null;
            } catch (ReflectiveOperationException | RuntimeException ex) {
                return null;
            }
        }
    }

    @Override
    public void onOpen(Session session, EndpointConfig endpointConfig) {
        String rule = null;
        Map<String, Object> handshake = session.getUserProperties();
        if (handshake == null) handshake = Map.of();
        if (Boolean.FALSE.equals(handshake.get(AUTHORIZED_PROPERTY))) rule = "websocket_unauthorized";
        Object ip = handshake.get(IP_PROPERTY);
        if (rule == null && config.websocketMaxConnectionsPerIp > 0) {
            if (ip instanceof String address) {
                if (connections.acquire(address, config.websocketMaxConnectionsPerIp)) counted.put(session, address);
                else rule = "websocket_connection_limit";
            } else if (WARNED_NO_ADDRESS.compareAndSet(false, true)) {
                java.util.logging.Logger.getLogger("com.aiwaf.websocket").warning("AIWAF can't limit WebSocket connections per address: "
                        + "the container doesn't give AiwafEndpoint.Handshake the client's address. Limit them at the proxy.");
            }
        }
        if (rule != null && com.aiwaf.core.WebSocketHandshakeCore.refuse(config, sessionPath(session), rule)) {
            refused.add(session);
            try {
                session.close(new CloseReason(CloseReason.CloseCodes.VIOLATED_POLICY, "aiwaf"));
            } catch (IOException ignored) {
                // The client is gone already.
            }
            return;
        }
        delegate.onOpen(checkedSession(session), endpointConfig);
    }

    @Override
    public void onClose(Session session, CloseReason closeReason) {
        sending.remove(session);
        partialBuffers.remove(session);
        rates.remove(session);
        String ip = counted.remove(session);
        if (ip != null) connections.release(ip);
        // A session refused as it opened was never the wrapped endpoint's.
        if (refused.remove(session)) return;
        delegate.onClose(session, closeReason);
    }

    @Override
    public void onError(Session session, Throwable error) {
        delegate.onError(session, error);
    }

    private static String sessionPath(Session session) {
        return session.getRequestURI() == null ? "" : session.getRequestURI().getPath();
    }

    private static byte[] toBytes(Object part) {
        if (part == null) return new byte[0];
        if (part instanceof ByteBuffer buffer) {
            ByteBuffer copy = buffer.asReadOnlyBuffer();
            byte[] bytes = new byte[copy.remaining()];
            copy.get(bytes);
            return bytes;
        }
        if (part instanceof byte[] bytes) {
            return bytes;
        }
        return String.valueOf(part).getBytes(StandardCharsets.UTF_8);
    }

    private void closeWithRule(Session session, String rule) {
        finishSends(session);
        try {
            session.close(new CloseReason(CloseReason.CloseCodes.getCloseCode(AiwafMessageCore.closeCode(rule)), "aiwaf"));
        } catch (IOException ignored) {
            // The client is gone already.
        }
    }

    /** True when the session may send another message; otherwise (unless monitored) it's closed. */
    boolean withinRate(Session session) {
        com.aiwaf.core.WebSocketHandshakeCore.MessageRate rate =
                rates.computeIfAbsent(session, key -> com.aiwaf.core.WebSocketHandshakeCore.messageRate(config));
        if (rate == null || rate.allow()) return true;
        if (!com.aiwaf.core.WebSocketHandshakeCore.refuse(config, sessionPath(session), "websocket_message_rate")) return true;
        closeWithRule(session, "websocket_message_rate");
        return false;
    }

    /** True to let the message through; otherwise the session is closed. */
    boolean allowed(Session session, Object message) {
        Object payload = message instanceof ByteBuffer ? toBytes(message) : message;
        String rule = AiwafMessageCore.check(payload, config, sessionPath(session));
        if (rule == null) return true;
        closeWithRule(session, rule);
        return false;
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    private MessageHandler checked(Session session, MessageHandler handler) {
        if (handler instanceof MessageHandler.Partial partial) {
            PartialBuffer buffer = new PartialBuffer();
            partialBuffers.computeIfAbsent(session, key -> new CopyOnWriteArrayList<>()).add(buffer);
            return (MessageHandler.Partial<Object>) (part, last) -> {
                // A message counts once, as its last part arrives.
                if (last && !withinRate(session)) {
                    synchronized (buffer) {
                        buffer.reset();
                    }
                    return;
                }
                String mode = config.sqlInjectionMode == null ? "block" : config.sqlInjectionMode;
                if ("off".equals(mode)) {
                    partial.onMessage(part, last);
                    return;
                }
                Object complete = null;
                Object bufferedPrefix = null;
                synchronized (buffer) {
                    if (buffer.exceeded) {
                        if (last) buffer.reset();
                        if ("monitor".equals(mode)) {
                            partial.onMessage(part, last);
                        }
                        return;
                    }
                    boolean isBinary = part instanceof ByteBuffer || part instanceof byte[];
                    byte[] chunk = toBytes(part);
                    int budget = Math.max(1, config.requestBodyInspectionBytes);
                    if (buffer.bytes + chunk.length > budget) {
                        buffer.exceeded = true;
                        String rule = AiwafMessageCore.checkTooLarge(config, sessionPath(session));
                        if (rule != null) {
                            buffer.reset();
                            closeWithRule(session, rule);
                            return;
                        }
                        // Monitor mode: flush what was buffered before handing through the overflowing chunk.
                        if (buffer.bytes > 0) {
                            if (isBinary) {
                                byte[] prefix = buffer.binary.toByteArray();
                                bufferedPrefix = buffer.binaryByteBuffer ? ByteBuffer.wrap(prefix) : prefix;
                            } else {
                                bufferedPrefix = buffer.text.toString();
                            }
                        }
                        if (last) buffer.reset();
                    } else {
                        buffer.bytes += chunk.length;
                        if (isBinary) {
                            buffer.binaryByteBuffer = buffer.binaryByteBuffer || (part instanceof ByteBuffer);
                            buffer.binary.write(chunk, 0, chunk.length);
                            if (last) {
                                byte[] all = buffer.binary.toByteArray();
                                complete = buffer.binaryByteBuffer ? ByteBuffer.wrap(all) : all;
                                buffer.reset();
                            }
                        } else {
                            if (part != null) buffer.text.append(part);
                            if (last) {
                                complete = buffer.text.toString();
                                buffer.reset();
                            }
                        }
                        if (!last) return;
                    }
                }
                if (bufferedPrefix != null) {
                    partial.onMessage(bufferedPrefix, false);
                }
                if (complete == null) {
                    partial.onMessage(part, last);
                } else if (allowed(session, complete)) {
                    partial.onMessage(complete, true);
                }
            };
        }
        MessageHandler.Whole whole = (MessageHandler.Whole) handler;
        return (MessageHandler.Whole<Object>) message -> {
            if (withinRate(session) && allowed(session, message)) whole.onMessage(message);
        };
    }

    /** The message type a handler class names, as T in MessageHandler.Whole<T>, or null. */
    static Class<?> messageType(MessageHandler handler) {
        for (Class<?> type = handler.getClass(); type != null; type = type.getSuperclass()) {
            for (Type implemented : type.getGenericInterfaces()) {
                if (implemented instanceof ParameterizedType parameterized
                        && (parameterized.getRawType() == MessageHandler.Whole.class || parameterized.getRawType() == MessageHandler.Partial.class)
                        && parameterized.getActualTypeArguments()[0] instanceof Class<?> argument) {
                    return argument;
                }
            }
        }
        return null;
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    /** Waits for the session's asynchronous sends still in flight, for at most SEND_WAIT_MILLIS in all. */
    void finishSends(Session session) {
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(SEND_WAIT_MILLIS);
        for (Future<?> send : sending.getOrDefault(session, List.of())) {
            long left = deadline - System.nanoTime();
            if (left <= 0) return;
            try {
                send.get(left, TimeUnit.NANOSECONDS);
            } catch (InterruptedException ex) {
                Thread.currentThread().interrupt();
                return;
            } catch (Exception ex) {
                // A send that failed or timed out: the close goes ahead.
            }
        }
    }

    /** The session's async remote, with each send recorded until it completes. */
    private jakarta.websocket.RemoteEndpoint.Async trackedAsync(Session session, jakarta.websocket.RemoteEndpoint.Async remote) {
        List<Future<?>> pending = sending.computeIfAbsent(session, key -> new CopyOnWriteArrayList<>());
        InvocationHandler calls = (proxy, method, args) -> {
            Object[] call = args == null ? null : args.clone();
            CompletableFuture<Void> done = null;
            if (method.getName().startsWith("send") && call != null && call.length > 0
                    && call[call.length - 1] instanceof jakarta.websocket.SendHandler handler) {
                CompletableFuture<Void> finished = new CompletableFuture<>();
                done = finished;
                call[call.length - 1] = (jakarta.websocket.SendHandler) result -> {
                    finished.complete(null);
                    handler.onResult(result);
                };
            }
            Object result;
            try {
                result = method.invoke(remote, call);
            } catch (InvocationTargetException ex) {
                throw ex.getCause();
            }
            Future<?> send = done != null ? done : result instanceof Future<?> future ? future : null;
            if (send != null) {
                pending.removeIf(Future::isDone);
                pending.add(send);
            }
            return result;
        };
        return (jakarta.websocket.RemoteEndpoint.Async) Proxy.newProxyInstance(
                jakarta.websocket.RemoteEndpoint.Async.class.getClassLoader(),
                new Class<?>[] {jakarta.websocket.RemoteEndpoint.Async.class}, calls);
    }

    private Session checkedSession(Session session) {
        InvocationHandler calls = (proxy, method, args) -> {
            if (method.getName().equals("getAsyncRemote")) {
                return trackedAsync(session, session.getAsyncRemote());
            }
            if (method.getName().equals("addMessageHandler")) {
                if (args.length == 1) {
                    MessageHandler handler = (MessageHandler) args[0];
                    Class<?> type = messageType(handler);
                    if (type == null) {
                        throw new IllegalArgumentException("AiwafEndpoint can't read this handler's message type; "
                                + "add it with addMessageHandler(String.class, handler) or a ByteBuffer.class form");
                    }
                    return register(session, type, checked(session, handler));
                }
                return register(session, (Class<?>) args[0], checked(session, (MessageHandler) args[1]));
            }
            try {
                return method.invoke(session, args);
            } catch (InvocationTargetException ex) {
                throw ex.getCause();
            }
        };
        return (Session) Proxy.newProxyInstance(Session.class.getClassLoader(), new Class<?>[] {Session.class}, calls);
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    private static Object register(Session session, Class type, MessageHandler handler) {
        if (handler instanceof MessageHandler.Partial partial) {
            session.addMessageHandler(type, partial);
        } else {
            session.addMessageHandler(type, (MessageHandler.Whole) handler);
        }
        return null;
    }
}
