package com.aiwaf.core;

import java.util.Map;
import java.util.Set;
import java.util.HashMap;

public record AiwafRequest(
        String method,
        String path,
        String ip,
        String country,
        Map<String, String> headers,
        Map<String, String> query,
        long nowEpochMillis,
        Set<String> disabledMiddlewares,
        String bodyPreview,
        Map<String, java.util.List<String>> parameterValues,
        // False when the request goes to a servlet the detected static folders weren't checked for.
        boolean autoExemptAllowed,
        // Each line of a header sent more than once, which headers holds joined.
        Map<String, java.util.List<String>> repeatedHeaders,
        // The path the application is deployed at, which path starts with and the manifest's routes don't.
        String contextPath
) {
    public AiwafRequest {
        Map<String, java.util.List<String>> values = new HashMap<>();
        if (query != null) query.forEach((key, value) -> values.put(key, java.util.List.of(value == null ? "" : value)));
        if (parameterValues != null) parameterValues.forEach((key, list) -> values.put(key, java.util.List.copyOf(list)));
        parameterValues = Map.copyOf(values);
        repeatedHeaders = repeatedHeaders == null ? Map.of() : Map.copyOf(repeatedHeaders);
        contextPath = contextPath == null ? "" : contextPath;
    }

    public AiwafRequest(String method, String path, String ip, String country,
            Map<String, String> headers, Map<String, String> query, long nowEpochMillis,
            Set<String> disabledMiddlewares, String bodyPreview, Map<String, java.util.List<String>> parameterValues,
            boolean autoExemptAllowed, Map<String, java.util.List<String>> repeatedHeaders) {
        this(method, path, ip, country, headers, query, nowEpochMillis, disabledMiddlewares, bodyPreview, parameterValues, autoExemptAllowed, repeatedHeaders, "");
    }

    /** The path below the context path, as sent. */
    String pathInContext() {
        String sent = path == null || path.isEmpty() ? "/" : path;
        String rest = !contextPath.isEmpty() && sent.startsWith(contextPath) ? sent.substring(contextPath.length()) : sent;
        return rest.isEmpty() ? "/" : rest.startsWith("/") || rest.startsWith(";") ? rest : sent;
    }

    /** The path the container looks the application's routes up by: see {@link RouteRiskCore#servedPath}. */
    String routePath() {
        return RouteRiskCore.servedPath(pathInContext());
    }

    public AiwafRequest(String method, String path, String ip, String country,
            Map<String, String> headers, Map<String, String> query, long nowEpochMillis,
            Set<String> disabledMiddlewares, String bodyPreview, Map<String, java.util.List<String>> parameterValues,
            boolean autoExemptAllowed) {
        this(method, path, ip, country, headers, query, nowEpochMillis, disabledMiddlewares, bodyPreview, parameterValues, autoExemptAllowed, Map.of());
    }

    public AiwafRequest(String method, String path, String ip, String country,
            Map<String, String> headers, Map<String, String> query, long nowEpochMillis,
            Set<String> disabledMiddlewares, String bodyPreview, Map<String, java.util.List<String>> parameterValues) {
        this(method, path, ip, country, headers, query, nowEpochMillis, disabledMiddlewares, bodyPreview, parameterValues, true);
    }

    /** Compatibility constructor; adapters should supply every parameter value. */
    public AiwafRequest(String method, String path, String ip, String country,
            Map<String, String> headers, Map<String, String> query, long nowEpochMillis,
            Set<String> disabledMiddlewares, String bodyPreview) {
        this(method, path, ip, country, headers, query, nowEpochMillis, disabledMiddlewares, bodyPreview, null);
    }

    public AiwafRequest(
            String method, String path, String ip, String country,
            Map<String, String> headers, Map<String, String> query,
            long nowEpochMillis, Set<String> disabledMiddlewares
    ) {
        this(method, path, ip, country, headers, query, nowEpochMillis, disabledMiddlewares, "");
    }

    public AiwafRequest withDisabledMiddlewares(Set<String> disabled) {
        return new AiwafRequest(method, path, ip, country, headers, query, nowEpochMillis, disabled, bodyPreview,
                parameterValues, autoExemptAllowed, repeatedHeaders, contextPath);
    }

    /** The same request, with the detected static folders not exempting it. */
    public AiwafRequest withoutAutoExemption() {
        return new AiwafRequest(method, path, ip, country, headers, query, nowEpochMillis, disabledMiddlewares,
                bodyPreview, parameterValues, false, repeatedHeaders, contextPath);
    }

    public AiwafRequest withQueryParameter(String name, String value) {
        if (name == null || name.isBlank() || value == null) return this;
        Map<String, String> updated = new HashMap<>(query == null ? Map.of() : query);
        updated.putIfAbsent(name, value);
        return new AiwafRequest(method, path, ip, country, headers, Map.copyOf(updated),
                nowEpochMillis, disabledMiddlewares, bodyPreview, parameterValues, autoExemptAllowed, repeatedHeaders, contextPath);
    }
}
