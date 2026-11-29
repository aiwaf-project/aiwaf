package com.aiwaf.core;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.core.JsonParser;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;

/** User-owned schema rules, validated completely before the generated manifest is written. */
public final class ManifestOverridesCore {
    private ManifestOverridesCore() {}
    private static final Set<String> KEYS = Set.of("inputs", "inputs_complete", "inputs_by_method", "inputs_nested",
            "inputs_types_by_method", "inputs_types_by_location", "inputs_lists_by_method");
    private static Map<?, ?> object(Object value, String at) {
        if (!(value instanceof Map<?, ?> map)) throw new IllegalArgumentException(at + " must be an object");
        return map;
    }
    private static void names(Object value, String at) {
        if (!(value instanceof List<?> list) || list.stream().anyMatch(v -> !(v instanceof String s) || s.isBlank()))
            throw new IllegalArgumentException(at + " must be an array of field names");
    }
    private static void types(Object value, String at) {
        object(value, at).forEach((name, kind) -> {
            if (!(name instanceof String s) || s.isBlank() || !(kind instanceof String type) || !RouteSchemaCore.INPUT_TYPES.contains(type))
                throw new IllegalArgumentException(at + "." + name + " must use text, int, float, bool or uuid");
        });
    }
    @SuppressWarnings("unchecked")
    private static void merge(Map<String, Object> into, Map<?, ?> patch) {
        patch.forEach((key, value) -> {
            String name = String.valueOf(key);
            if (value instanceof Map<?, ?> map) {
                Map<String, Object> child = into.get(name) instanceof Map<?, ?> old ? new LinkedHashMap<>((Map<String,Object>) old) : new LinkedHashMap<>();
                merge(child, map); into.put(name, child);
            } else into.put(name, value);
        });
    }
    public static void apply(Map<String, Object> manifest, Path file, boolean required) throws IOException {
        if (!Files.exists(file) && !required) return;
        ObjectMapper json = new ObjectMapper().enable(JsonParser.Feature.STRICT_DUPLICATE_DETECTION);
        Map<?, ?> root = object(json.readValue(Files.readString(file), Object.class), file.toString());
        if (!root.keySet().equals(Set.of("routes"))) throw new IllegalArgumentException(file + " must contain only a routes object");
        Map<?, ?> patches = object(root.get("routes"), file + ".routes");
        Map<?, ?> routes = object(manifest.get("routes"), "generated routes");
        Map<String, Map<String, Object>> pending = new LinkedHashMap<>();
        for (var entry : patches.entrySet()) {
            String path = String.valueOf(entry.getKey());
            String at = file + " routes[" + path + "]";
            if (!routes.containsKey(path)) throw new IllegalArgumentException(at + ": route no longer exists. Retarget or remove this override after the route rename; manifest was not written.");
            Map<?, ?> generated = object(routes.get(path), path);
            Map<?, ?> patch = object(entry.getValue(), at);
            for (Object key : patch.keySet()) if (!KEYS.contains(key)) throw new IllegalArgumentException(at + ": unknown schema key " + key);
            Map<String, Object> combined = new LinkedHashMap<>();
            merge(combined, generated); merge(combined, patch);
            for (var rule : patch.entrySet()) {
                String key = String.valueOf(rule.getKey());
                Object value = rule.getValue();
                if (key.equals("inputs")) types(value, at + ".inputs");
                else if (key.equals("inputs_complete")) {
                    if (!(value instanceof Boolean)) throw new IllegalArgumentException(at + ".inputs_complete must be boolean");
                } else if (key.equals("inputs_nested")) object(value, at).forEach((field, children) -> names(children, at + "." + field));
                else for (var method : object(value, at + "." + key).entrySet()) {
                    String verb = String.valueOf(method.getKey());
                    if (!(generated.get("methods") instanceof Collection<?> methods) || !methods.contains(verb))
                        throw new IllegalArgumentException(at + ": method " + verb + " is not a discovered method; update the override");
                    String here = at + "." + key + "." + verb;
                    if (key.equals("inputs_by_method")) names(method.getValue(), here);
                    else if (key.equals("inputs_types_by_method")) types(method.getValue(), here);
                    else if (key.equals("inputs_types_by_location")) object(method.getValue(), here).forEach((where, fields) -> {
                        if (!Set.of("query", "body").contains(where)) throw new IllegalArgumentException(here + ": unknown location " + where);
                        types(fields, here + "." + where);
                    });
                    else for (var field : object(method.getValue(), here).entrySet()) {
                        Map<?, ?> spec = object(field.getValue(), here + "." + field.getKey());
                        if (!spec.keySet().equals(Set.of("type", "max_items")) || !(spec.get("type") instanceof String type) || !RouteSchemaCore.INPUT_TYPES.contains(type)
                                || !(spec.get("max_items") instanceof Number count) || count.doubleValue() != count.intValue()
                                || count.intValue() < 1 || count.intValue() > 512)
                            throw new IllegalArgumentException(here + "." + field.getKey() + " needs a valid type and max_items integer from 1 to 512");
                        Map<?, ?> inputs = object(combined.get("inputs"), at + ".inputs");
                        if (!inputs.containsKey(field.getKey())) throw new IllegalArgumentException(here + ": unknown field " + field.getKey() + "; declare it in inputs explicitly");
                        if (combined.get("inputs_by_method") instanceof Map<?, ?> own && own.get(verb) instanceof List<?> fields && !fields.contains(field.getKey()))
                            throw new IllegalArgumentException(here + ": field " + field.getKey() + " is not declared for this method");
                    }
                }
            }
            if (combined.get("inputs_location_hints") instanceof List<?> hints && combined.get("inputs_types_by_location") instanceof Map<?, ?> locs) {
                List<Object> keptHints = new ArrayList<>();
                for (Object item : hints) {
                    if (!(item instanceof Map<?, ?> hint)) continue;
                    String verb = String.valueOf(hint.get("method"));
                    String field = String.valueOf(hint.get("field"));
                    boolean resolved = locs.get(verb) instanceof Map<?, ?> whereMap && whereMap.values().stream()
                            .anyMatch(fields -> fields instanceof Map<?, ?> map && map.containsKey(field));
                    if (!resolved) keptHints.add(item);
                }
                if (keptHints.isEmpty()) combined.remove("inputs_location_hints");
                else combined.put("inputs_location_hints", keptHints);
            }
            pending.put(path, combined);
        }
        @SuppressWarnings("unchecked") Map<String,Object> target = (Map<String,Object>) routes;
        pending.forEach(target::put);
        manifest.put("schema_overrides", file.toAbsolutePath().normalize().toString());
        manifest.put("policy_hash", PathManifestCore.computePolicyHash(manifest));
    }
}
