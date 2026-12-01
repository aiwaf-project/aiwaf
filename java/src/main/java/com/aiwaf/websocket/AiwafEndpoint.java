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
 * <p>This wrapper inspects post-handshake messages only: use
 * {@code ServerEndpointConfig.Configurator.checkOrigin} / {@code modifyHandshake} (or servlet
 * filters mapped to the upgrade path) for Origin checks, authentication, and connection limits.
 * {@code requestBodyInspectionBytes} caps per-message inspection size, not message rate limits.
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

    public AiwafEndpoint(Endpoint delegate, AiwafConfig config) {
        this.delegate = delegate;
        this.config = config;
    }

    @Override
    public void onOpen(Session session, EndpointConfig endpointConfig) {
        delegate.onOpen(checkedSession(session), endpointConfig);
    }

    @Override
    public void onClose(Session session, CloseReason closeReason) {
        sending.remove(session);
        partialBuffers.remove(session);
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
            if (allowed(session, message)) whole.onMessage(message);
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
