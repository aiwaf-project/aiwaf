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
        Map<String, String> headers = new HashMap<>();
        Enumeration<String> names = req.getHeaderNames();
        while (names != null && names.hasMoreElements()) {
            String name = names.nextElement();
            // A proxy such as HAProxy adds its own X-Forwarded-For line instead of extending the
            // client's, and getHeader returns only the first, which the client wrote. Every line is
            // read, in order, so the walk from the right starts at the proxy's entry.
            headers.put(name, "x-forwarded-for".equalsIgnoreCase(name)
                    ? String.join(", ", java.util.Collections.list(req.getHeaders(name)))
                    : req.getHeader(name));
        }
        headers.entrySet().removeIf(e -> "aiwaf-internal-duplicate-parameters".equalsIgnoreCase(e.getKey()));

        Map<String, String> query = new HashMap<>();
        Map<String, java.util.List<String>> parameterValues = new HashMap<>();
        boolean[] duplicateParameters = {false};
        req.getParameterMap().forEach((k, v) -> {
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
        String country = trustedPeer ? getHeader(headers, "X-Country").trim().toUpperCase(java.util.Locale.ROOT) : "";
        if (!country.matches("[A-Z]{2}")) country = "";
        if (country.isBlank() && (config.geoBlockEnabled
                || !config.geoAllowedCountries.isEmpty() || !config.geoBlockedCountries.isEmpty())) {
            String lookedUp = GeoIpCore.lookupCountryCached(
                    clientIp, config.geoIpDatabasePath, config.geoCacheSeconds, config.geoMaxCacheEntries);
            if (lookedUp != null && lookedUp.matches("[A-Z]{2}")) country = lookedUp;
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
                parameterValues
        );
    }

    private static String resolveClientIp(HttpServletRequest req, Map<String, String> headers, AiwafConfig config,
                                          TrustedProxies.Compiled trusted, boolean trustedPeer) {
        String remote = req.getRemoteAddr();
        String forwardedFor = TrustedProxies.forwardedFor(config.proxyHeader, getHeader(headers, "X-Forwarded-For"));
        if (!trustedPeer) {
            String realIpHeader = TrustedProxies.realIp(config.proxyHeader, getHeader(headers, "X-Real-IP"));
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
        String realIp = TrustedProxies.realIp(config.proxyHeader, getHeader(headers, "X-Real-IP"));
        if (!realIp.isBlank() && !"unknown".equalsIgnoreCase(realIp) && isIpLiteral(realIp.trim())) {
            return realIp.trim();
        }
        return (remote == null || remote.isBlank()) ? "127.0.0.1" : remote;
    }

    static boolean isIpLiteral(String value) {
        return CidrUtil.isLiteral(value);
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
