package com.aiwaf.core;

import jakarta.servlet.http.HttpServletRequest;
import com.aiwaf.runtime.CidrUtil;

import java.util.Collections;
import java.util.Enumeration;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;

public final class ServletRequestMapper {
    private ServletRequestMapper() {}

    public static AiwafRequest from(HttpServletRequest req) {
        return from(req, Set.of(), new AiwafConfig());
    }

    public static AiwafRequest from(HttpServletRequest req, Set<String> disabledMiddlewares) {
        return from(req, disabledMiddlewares, new AiwafConfig());
    }

    public static AiwafRequest from(HttpServletRequest req, Set<String> disabledMiddlewares, AiwafConfig config) {
        return from(req, disabledMiddlewares, config, "");
    }

    public static AiwafRequest from(HttpServletRequest req, Set<String> disabledMiddlewares, AiwafConfig config, String bodyPreview) {
        Map<String, String> headers = headers(req);

        Map<String, String> query = new HashMap<>();
        Map<String, java.util.List<String>> parameterValues = new HashMap<>();
        boolean[] duplicateParameters = {false};
        parameters(req).forEach((k, v) -> {
            if (v != null && v.length > 1) duplicateParameters[0] = true;
            parameterValues.put(k, v == null ? java.util.List.of() : java.util.List.copyOf(java.util.Arrays.asList(v)));
            query.put(k, (v != null && v.length > 0) ? v[0] : "");
        });
        Object pathVariables = req.getAttribute("org.springframework.web.servlet.HandlerMapping.uriTemplateVariables");
        if (pathVariables instanceof Map<?, ?> variables) {
            for (Map.Entry<?, ?> entry : variables.entrySet()) {
                if (entry.getKey() == null || entry.getValue() == null) continue;
                String name = String.valueOf(entry.getKey());
                boolean uuidName = config.uuidParameterNames.stream()
                        .filter(java.util.Objects::nonNull)
                        .anyMatch(candidate -> candidate.equalsIgnoreCase(name));
                if (uuidName) query.putIfAbsent(name, String.valueOf(entry.getValue()));
            }
        }
        if (duplicateParameters[0]) headers.put("AIWAF-Internal-Duplicate-Parameters", "true");

        TrustedProxies.Compiled trusted = TrustedProxies.compile(config.trustedProxyCidrs);
        boolean trustedPeer = trusted.contains(req.getRemoteAddr());
        String clientIp = resolveClientIp(req, headers, config, trusted, trustedPeer);
        String country = trustedPeer ? firstLine(req, "X-Country").trim().toUpperCase(java.util.Locale.ROOT) : "";
        if (!country.matches("[A-Z]{2}")) country = "";
        if (country.isBlank() && (config.geoBlockEnabled
                || !config.geoAllowedCountries.isEmpty() || !config.geoBlockedCountries.isEmpty())) {
            String lookedUp = GeoIpCore.lookupCountryCached(
                    clientIp, config.geoIpDatabasePath, config.geoCacheSeconds, config.geoMaxCacheEntries);
            if (lookedUp != null && lookedUp.matches("[A-Z]{2}")) country = lookedUp;
        }
        // Joined, a line's start is hidden from the rules that look there.
        Map<String, java.util.List<String>> repeated = new HashMap<>();
        for (String name : headers.keySet()) {
            java.util.List<String> lines = Collections.list(req.getHeaders(name));
            if (lines.size() > 1) repeated.put(name, java.util.List.copyOf(lines));
        }
        return new AiwafRequest(
                req.getMethod(),
                req.getRequestURI(),
                clientIp,
                country,
                Collections.unmodifiableMap(headers),
                Collections.unmodifiableMap(query),
                System.currentTimeMillis(),
                disabledMiddlewares == null ? Set.of() : Set.copyOf(disabledMiddlewares),
                bodyPreview == null ? "" : bodyPreview,
                parameterValues,
                true,
                repeated,
                req.getContextPath()
        );
    }

    /** The parameters, or the query string's alone when the container refused an upload, which Tomcat throws again here. */
    private static Map<String, String[]> parameters(HttpServletRequest req) {
        try {
            return req.getParameterMap();
        } catch (IllegalStateException refused) {
            String type = req.getContentType() == null ? "" : req.getContentType().toLowerCase(java.util.Locale.ROOT);
            if (!type.split(";", 2)[0].trim().equals("multipart/form-data")) throw refused;
        }
        Map<String, java.util.List<String>> values = new HashMap<>();
        for (String field : (req.getQueryString() == null ? "" : req.getQueryString()).split("&")) {
            if (field.isEmpty()) continue;
            String[] pair = field.split("=", 2);
            values.computeIfAbsent(decoded(pair[0]), name -> new java.util.ArrayList<>()).add(pair.length < 2 ? "" : decoded(pair[1]));
        }
        Map<String, String[]> out = new HashMap<>();
        values.forEach((name, list) -> out.put(name, list.toArray(new String[0])));
        return out;
    }

    private static String decoded(String text) {
        return new String(RceCore.decodeBytes(text), java.nio.charset.StandardCharsets.UTF_8);
    }

    private static Map<String, String> headers(HttpServletRequest req) {
        Map<String, String> headers = new HashMap<>();
        Enumeration<String> names = req.getHeaderNames();
        while (names != null && names.hasMoreElements()) {
            String name = names.nextElement();
            // A proxy such as HAProxy adds its own X-Forwarded-For line instead of extending the
            // client's, and getHeader returns only the first, which the client wrote. Every line is
            // read, in order, so the walk from the right starts at the proxy's entry. The application
            // can read every line of any other header too.
            headers.put(name, String.join("cookie".equalsIgnoreCase(name) ? "; " : ", ",
                    java.util.Collections.list(req.getHeaders(name))));
        }
        headers.entrySet().removeIf(e -> "aiwaf-internal-duplicate-parameters".equalsIgnoreCase(e.getKey()));
        return headers;
    }

    /** The address the request counts as, without reading its parameters, which can wait for the body. */
    public static String clientIp(HttpServletRequest req, AiwafConfig config) {
        TrustedProxies.Compiled trusted = TrustedProxies.compile(config.trustedProxyCidrs);
        return resolveClientIp(req, headers(req), config, trusted, trusted.contains(req.getRemoteAddr()));
    }

    /** The request without its parameters: reading them makes the container wait for a form's body. */
    public static AiwafRequest withoutBody(HttpServletRequest req, Set<String> disabledMiddlewares, AiwafConfig config) {
        return from(new jakarta.servlet.http.HttpServletRequestWrapper(req) {
            @Override public Map<String, String[]> getParameterMap() { return Map.of(); }
        }, disabledMiddlewares, config);
    }

    /**
     * Sends a refusal made before the body was read. Tomcat reads the rest of a refused body before it
     * frees the thread, however slowly it arrives, unless the application says to close the connection.
     * It does so by throwing Tomcat's own exception, returned here for the caller to throw once it's
     * done; null when there's no need.
     */
    public static java.io.IOException refuseUnread(HttpServletRequest req, jakarta.servlet.http.HttpServletResponse resp,
                                                   int status, String reason) throws java.io.IOException {
        java.io.IOException close = req.getContentLengthLong() > 0 || req.getHeader("Transfer-Encoding") != null
                ? tomcatClose(req) : null;
        if (close == null) {
            resp.sendError(status, reason);
            return null;
        }
        // Sent whole first: the connection closes at once. An error page would come too late.
        byte[] body = reason.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        resp.setStatus(status);
        resp.setContentType("text/plain;charset=UTF-8");
        resp.setContentLength(body.length);
        if (req.getProtocol().startsWith("HTTP/1")) resp.setHeader("Connection", "close");
        resp.getOutputStream().write(body);
        resp.flushBuffer();
        return close;
    }

    private static java.io.IOException tomcatClose(HttpServletRequest req) {
        jakarta.servlet.ServletRequest inner = req;
        while (inner instanceof jakarta.servlet.ServletRequestWrapper wrapper) inner = wrapper.getRequest();
        if (!inner.getClass().getName().startsWith("org.apache.catalina.")) return null;
        try {
            return (java.io.IOException) Class.forName("org.apache.coyote.CloseNowException", true, inner.getClass().getClassLoader())
                    .getConstructor(String.class).newInstance("AIWAF refused the request before its body was read");
        } catch (ReflectiveOperationException | LinkageError missing) {
            return null;
        }
    }

    private static String resolveClientIp(HttpServletRequest req, Map<String, String> headers, AiwafConfig config,
                                          TrustedProxies.Compiled trusted, boolean trustedPeer) {
        String remote = req.getRemoteAddr();
        String forwardedFor = TrustedProxies.forwardedFor(config.proxyHeader, getHeader(headers, "X-Forwarded-For"));
        if (!trustedPeer) {
            String realIpHeader = TrustedProxies.realIp(config.proxyHeader, firstLine(req, "X-Real-IP"));
            if (remote != null && isIpLiteral(remote) && !trusted.isEmpty()
                    && (!forwardedFor.isBlank() || !realIpHeader.isBlank())) {
                TrustedProxies.warnUntrustedPeerOnce(remote, forwardedFor.isBlank() ? "X-Real-IP" : "X-Forwarded-For");
            }
            return (remote == null || remote.isBlank()) ? "127.0.0.1" : remote;
        }
        if (!forwardedFor.isBlank() && forwardedFor.length() <= 4096) {
            String[] parts = forwardedFor.split(",");
            int start = Math.max(0, parts.length - Math.max(1, config.maxForwardedForEntries));
            for (int i = parts.length - 1; i >= start; i--) {
                String candidate = parts[i].trim();
                // Stop rather than skip, so a malformed hop can't expose
                // client-supplied values to its left.
                if (!isIpLiteral(candidate)) {
                    break;
                }
                if (!trusted.contains(candidate)) {
                    return candidate;
                }
            }
        }
        String realIp = TrustedProxies.realIp(config.proxyHeader, firstLine(req, "X-Real-IP"));
        if (!realIp.isBlank() && !"unknown".equalsIgnoreCase(realIp) && isIpLiteral(realIp.trim())) {
            return realIp.trim();
        }
        return (remote == null || remote.isBlank()) ? "127.0.0.1" : remote;
    }

    static boolean isIpLiteral(String value) {
        return CidrUtil.isLiteral(value);
    }

    private static String firstLine(HttpServletRequest req, String name) {
        String value = req.getHeader(name);
        return value == null ? "" : value;
    }

    private static String getHeader(Map<String, String> headers, String name) {
        for (Map.Entry<String, String> entry : headers.entrySet()) {
            if (name.equalsIgnoreCase(entry.getKey())) {
                return entry.getValue() == null ? "" : entry.getValue();
            }
        }
        return "";
    }
}
