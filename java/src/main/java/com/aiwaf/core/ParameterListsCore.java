package com.aiwaf.core;

import com.fasterxml.jackson.databind.node.TextNode;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

/** Explicit servlet parameter lists; no inference from a repeated request or a scalar type. */
final class ParameterListsCore {
    private ParameterListsCore() {}
    private record ListSpec(String type, int maxItems) {}
    private record Route(RouteRiskCore.CompiledRoute pattern, String path,
                         Map<String, Map<String, ListSpec>> methods) {}
    private static final Map<String, List<Route>> CACHE = new ConcurrentHashMap<>();

    private static List<Route> load(String file) {
        Map<String, Object> manifest = PathManifestCore.loadManifest(Path.of(file));
        List<Route> routes = new ArrayList<>();
        if (manifest == null || !(manifest.get("routes") instanceof Map<?, ?> entries)) return routes;
        entries.forEach((path, value) -> {
            if (!(value instanceof Map<?, ?> route)) return;
            Map<String, Map<String, ListSpec>> methods = new HashMap<>();
            if (route.get("inputs_lists_by_method") instanceof Map<?, ?> declared) declared.forEach((method, fields) -> {
                Map<String, ListSpec> specs = new HashMap<>();
                if (fields instanceof Map<?, ?> names) names.forEach((name, definition) -> {
                    if (!(definition instanceof Map<?, ?> spec)) return;
                    Object type = spec.get("type"), bound = spec.get("max_items");
                    if (!(type instanceof String kind) || !RouteSchemaCore.INPUT_TYPES.contains(kind)
                            || !(bound instanceof Number count) || count.doubleValue() != count.intValue()
                            || count.intValue() < 1 || count.intValue() > 512) return;
                    specs.put(String.valueOf(name), new ListSpec(kind, count.intValue()));
                });
                methods.put(String.valueOf(method).toUpperCase(Locale.ROOT), specs);
            });
            String pattern = String.valueOf(path);
            // Include scalar routes too, so an exact route cannot inherit a wildcard's allowance.
            routes.add(new Route(RouteRiskCore.compileRoute(pattern), pattern, methods));
        });
        routes.sort(Comparator.<Route>comparingInt(r -> r.pattern().names().size()).thenComparingInt(r -> -r.path().length()));
        return List.copyOf(routes);
    }

    static AiwafDecision validate(AiwafRequest request, AiwafConfig config) {
        if (request.parameterValues().isEmpty()) return null;
        Map<String, ListSpec> declared = Map.of();
        if (config.pathManifestEnabled) {
            String file = config.pathManifestPath == null || config.pathManifestPath.isBlank()
                    ? PathManifestCore.DEFAULT_MANIFEST_PATH : config.pathManifestPath;
            List<Route> routes = CACHE.computeIfAbsent(file, ParameterListsCore::load);
            String path = request.path() == null || request.path().isEmpty() ? "/" : request.path();
            String method = request.method() == null ? "" : request.method().toUpperCase(Locale.ROOT);
            for (Route route : routes) if (route.pattern().pattern().matcher(path).matches()) {
                declared = route.methods().getOrDefault(method, Map.of());
                break;
            }
        }
        for (var entry : request.parameterValues().entrySet()) {
            List<String> values = entry.getValue();
            ListSpec spec = declared.get(entry.getKey());
            if (spec == null) {
                if (values.size() > 1 && !config.allowDuplicateParameters)
                    return AiwafDecision.deny(400, "schema_duplicate_parameter");
                continue;
            }
            if (values.size() > spec.maxItems()) return AiwafDecision.deny(400, "schema_list_limit");
            for (String value : values) {
                if (!RouteSchemaCore.fits(spec.type(), TextNode.valueOf(value)))
                    return AiwafDecision.deny(403, "schema_type_mismatch");
            }
        }
        return null;
    }
}
