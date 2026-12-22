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
        boolean autoExemptAllowed
) {
    public AiwafRequest {
        Map<String, java.util.List<String>> values = new HashMap<>();
        if (query != null) query.forEach((key, value) -> values.put(key, java.util.List.of(value == null ? "" : value)));
        if (parameterValues != null) parameterValues.forEach((key, list) -> values.put(key, java.util.List.copyOf(list)));
        parameterValues = Map.copyOf(values);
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
                parameterValues, autoExemptAllowed);
    }

    /** The same request, with the detected static folders not exempting it. */
    public AiwafRequest withoutAutoExemption() {
        return new AiwafRequest(method, path, ip, country, headers, query, nowEpochMillis, disabledMiddlewares,
                bodyPreview, parameterValues, false);
    }

    public AiwafRequest withQueryParameter(String name, String value) {
        if (name == null || name.isBlank() || value == null) return this;
        Map<String, String> updated = new HashMap<>(query == null ? Map.of() : query);
        updated.putIfAbsent(name, value);
        return new AiwafRequest(method, path, ip, country, headers, Map.copyOf(updated),
                nowEpochMillis, disabledMiddlewares, bodyPreview, parameterValues, autoExemptAllowed);
    }
}
