package com.aiwaf.core;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import java.nio.file.*;
import java.util.*;
import static org.junit.jupiter.api.Assertions.*;

class ParameterListsCoreTest {
    @TempDir Path directory;
    @Test
    void everyValueReachesGenericInspectionEvenWithTheLegacyOverride() {
        var request = new AiwafRequest("GET", "/items", "198.51.100.1", "", Map.of(), Map.of("tag", "safe"),
                1, Set.of(), "", Map.of("tag", List.of("safe", "' OR 1=1--")));
        var config = new AiwafConfig();
        config.allowDuplicateParameters = true;
        config.pathManifestEnabled = false;
        assertNull(ParameterListsCore.validate(request, config));
        assertEquals("sql_breakout_single_quote", SqlInjectionCore.inspect(request, config));
        assertEquals(request.parameterValues(), request.withDisabledMiddlewares(Set.of("logging")).parameterValues());
        assertEquals(List.of("safe", "' OR 1=1--"), request.withQueryParameter("id", "2").parameterValues().get("tag"));
    }
    @Test
    void invalidDeclarationsAndExactScalarRoutesDoNotGrantWildcardListPermission() throws Exception {
        Path manifest = directory.resolve("paths.json");
        Files.writeString(manifest, """
            {"routes": {
              "/items/<slug>": {"inputs": {"id":"int"}, "inputs_lists_by_method":{"GET":{"id":{"type":"int","max_items":3}}}},
              "/items/scalar": {"inputs":{"id":"int"}},
              "/invalid": {"inputs":{"id":"int"}, "inputs_lists_by_method":{"GET":{"id":{"type":"int","max_items":0}}}}
            }}
            """);
        var config = new AiwafConfig();
        config.pathManifestPath = manifest.toString();
        for (String path : List.of("/items/scalar", "/invalid")) {
            var request = new AiwafRequest("GET", path, "a", "", Map.of(), Map.of("id", "1"), 1, Set.of(), "",
                    Map.of("id", List.of("1", "2")));
            assertEquals("schema_duplicate_parameter", ParameterListsCore.validate(request, config).reason());
        }
    }
}
