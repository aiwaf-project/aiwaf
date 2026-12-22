package com.aiwaf.core;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

public final class AiwafConfig {
    public enum RateLimitScope { PER_PATH, GLOBAL_IP }

    public static final class PathRule {
        public final String prefix;
        public final boolean disableHeaderValidation;
        public final Integer rateLimitMaxOverride;
        public final Integer rateLimitWindowOverride;
        public final Integer rateLimitFloodOverride;
        public final Set<String> disabledMiddlewares;
        public final Map<String, Map<String, Integer>> middlewareOverrides;

        public PathRule(String prefix, boolean disableHeaderValidation, Integer rateLimitMaxOverride) {
            this(prefix, disableHeaderValidation, rateLimitMaxOverride, null, null, new HashSet<>(), new HashMap<>());
        }

        public PathRule(
                String prefix,
                boolean disableHeaderValidation,
                Integer rateLimitMaxOverride,
                Integer rateLimitWindowOverride,
                Integer rateLimitFloodOverride,
                Set<String> disabledMiddlewares
        ) {
            this(prefix, disableHeaderValidation, rateLimitMaxOverride, rateLimitWindowOverride, rateLimitFloodOverride, disabledMiddlewares, new HashMap<>());
        }

        public PathRule(
                String prefix,
                boolean disableHeaderValidation,
                Integer rateLimitMaxOverride,
                Integer rateLimitWindowOverride,
                Integer rateLimitFloodOverride,
                Set<String> disabledMiddlewares,
                Map<String, Map<String, Integer>> middlewareOverrides
        ) {
            this.prefix = prefix;
            this.disableHeaderValidation = disableHeaderValidation;
            this.rateLimitMaxOverride = rateLimitMaxOverride;
            this.rateLimitWindowOverride = rateLimitWindowOverride;
            this.rateLimitFloodOverride = rateLimitFloodOverride;
            this.disabledMiddlewares = disabledMiddlewares == null ? new HashSet<>() : new HashSet<>(disabledMiddlewares);
            this.middlewareOverrides = normalizeOverrides(middlewareOverrides);
        }

        public boolean disables(String middlewareName) {
            if (middlewareName == null || middlewareName.isBlank()) {
                return false;
            }
            String target = ExemptionsCore.normalizeMiddlewareName(middlewareName);
            if ("header_validation".equals(target) && disableHeaderValidation) {
                return true;
            }
            for (String m : disabledMiddlewares) {
                if (ExemptionsCore.normalizeMiddlewareName(m).equals(target)) {
                    return true;
                }
            }
            return false;
        }

        public Integer getOverride(String middlewareName, String key) {
            if (middlewareName == null || key == null) {
                return null;
            }
            String mw = ExemptionsCore.normalizeMiddlewareName(middlewareName);
            Map<String, Integer> forMiddleware = middlewareOverrides.get(mw);
            if (forMiddleware == null) {
                return null;
            }
            return forMiddleware.get(key.toLowerCase(Locale.ROOT));
        }

        private static Map<String, Map<String, Integer>> normalizeOverrides(Map<String, Map<String, Integer>> source) {
            if (source == null || source.isEmpty()) {
                return Collections.emptyMap();
            }
            Map<String, Map<String, Integer>> out = new HashMap<>();
            for (Map.Entry<String, Map<String, Integer>> entry : source.entrySet()) {
                String middleware = ExemptionsCore.normalizeMiddlewareName(entry.getKey());
                Map<String, Integer> values = new HashMap<>();
                if (entry.getValue() != null) {
                    for (Map.Entry<String, Integer> kv : entry.getValue().entrySet()) {
                        if (kv.getKey() != null && kv.getValue() != null) {
                            values.put(kv.getKey().toLowerCase(Locale.ROOT), kv.getValue());
                        }
                    }
                }
                out.put(middleware, values);
            }
            return out;
        }
    }

    public boolean headerValidationEnabled = true;
    public boolean rateLimitEnabled = true;
    public int rateLimitMax = 20;
    public int rateLimitWindowSeconds = 10;
    public RateLimitScope rateLimitScope = RateLimitScope.PER_PATH;
    public boolean blockIpOnRateLimitBreach = false;
    public boolean blockIpOnFloodBreach = false;
    public int rateLimitFloodThreshold = 40;
    /** Addresses, CIDR ranges, or the names "default" and "cloudflare". Empty trusts no proxy. */
    public Set<String> trustedProxyCidrs = new HashSet<>(TrustedProxies.DEFAULT);
    public int maxForwardedForEntries = 16;
    /** Which header a trusted proxy sets: auto (X-Forwarded-For, then X-Real-IP), x-forwarded-for or x-real-ip. */
    public String proxyHeader = "auto";
    public Set<String> exemptIps = new HashSet<>();
    public Set<String> exemptIpPatterns = new HashSet<>();
    public boolean privateIpsExempted = true;
    /** Separate loopback exemption; privateIpsExempted already covers loopback by default. */
    public boolean localhostExempted = false;
    public Set<String> autoExemptPathPrefixes = new HashSet<>();
    /** In Spring, exempt the folders the app's static resource handlers serve (found on the first request). */
    public boolean exemptStaticFolders = true;
    // No extension patterns such as *.js: they matched any path ending that way, and routes ending
    // in a parameter run the app for those, so every check was skipped.
    public Set<String> exemptPaths = new HashSet<>(Arrays.asList(
            "/favicon.ico", "/robots.txt", "/sitemap.xml", "/sitemap.txt", "/ads.txt", "/security.txt",
            "/.well-known/", "/apple-touch-icon.png", "/apple-touch-icon-precomposed.png",
            "/manifest.json", "/browserconfig.xml", "/health", "/healthcheck", "/ping", "/status",
            // No folder names such as /static/ or /images/: they matched app routes too. Spring's
            // static resource folders are found (exemptStaticFolders).
            "/healthz", "/metrics", "/api/health", "/api/status"
    ));
    public boolean exemptAllowWildcards = true;
    public boolean exemptAllowPrefix = true;
    public boolean geoBlockEnabled = false;
    public Set<String> geoAllowedCountries = new HashSet<>();
    public Set<String> geoBlockedCountries = new HashSet<>();
    public Set<String> geoExemptPaths = new HashSet<>();
    /** Optional filesystem MMDB path. A null/blank value uses AIWAF's packaged database. */
    public String geoIpDatabasePath = null;
    public int geoCacheSeconds = 3600;
    public int geoMaxCacheEntries = 10_000;
    public boolean honeypotEnabled = true;
    public double minFormTimeSeconds = 1.0;
    public double maxFormPageTimeSeconds = 240.0;
    public double loginMinFormTimeSeconds = 0.1;
    public Set<String> loginPathPrefixes = new HashSet<>(Set.of(
            "/admin/login/",
            "/login/",
            "/accounts/login/",
            "/auth/login/",
            "/signin/"
    ));
    public boolean uuidTamperEnabled = true;
    public boolean uuidScoreEnabled = true;
    public int uuidScoreWindowSeconds = 60;
    public int uuidScoreBlockThreshold = 5;
    public int uuidMalformedWeight = 5;
    public int uuidNotFoundWeight = 1;
    public int uuidSuccessDecay = 2;
    public Set<String> uuidParameterNames = new HashSet<>(Set.of("uuid"));
    public boolean ipKeywordBlockEnabled = true;
    public boolean methodValidationEnabled = true;
    public Set<String> allowedMethods = new HashSet<>(Arrays.asList("GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"));
    public Set<String> enabledMiddlewares = new HashSet<>();
    public Set<String> disabledMiddlewares = new HashSet<>();
    public int maxHeaderBytes = 32 * 1024;
    public int maxHeaderCount = 100;
    public int maxUserAgentLength = 500;
    public int maxAcceptLength = 4096;
    /** Confirm a User-Agent claiming a known bot (Googlebot, Bingbot...) by its IP ranges or DNS before trusting it. */
    public boolean verifyCrawlers = true;
    /** Bots and bot categories let in once confirmed, besides search engines: AIWAF_ALLOWED_BOTS. */
    public Set<String> allowedBots = new HashSet<>(BotRegistryCore.DEFAULT_ALLOWED_BOTS);
    /** Download the allowed AI bots' IP lists from their providers once a day: AIWAF_BOT_LIST_REFRESH. The monitor profile turns it off. */
    public boolean botListRefresh = true;
    /** Where the downloaded lists are kept. */
    public String botListFile = BotListsCore.DEFAULT_FILE;
    public int maxRequestBodyBytes = 1024 * 1024;
    public int requestBodyInspectionBytes = 64 * 1024;
    public boolean requestBodyInspectionEnabled = true;
    public String sqlInjectionMode = "block";
    /**
     * AIWAF_PROFILE: balanced keeps the defaults; strict halves the rate limits and turns header,
     * method and UUID checks on; monitor is a dry run, logging what would be blocked and blocking
     * nothing. Settings given explicitly win, since the profile is applied first.
     */
    public String profile = "balanced";
    public static final java.util.List<String> PROFILES = java.util.List.of("strict", "balanced", "monitor");

    /** Sets a profile's values; call it before applying explicit settings. */
    public AiwafConfig applyProfile(String name) {
        String chosen = name == null || name.isBlank() ? "balanced" : name.trim().toLowerCase(java.util.Locale.ROOT);
        if (!PROFILES.contains(chosen)) {
            throw new IllegalArgumentException("AIWAF_PROFILE must be one of strict, balanced, monitor, not " + name);
        }
        profile = chosen;
        if (chosen.equals("strict")) {
            rateLimitMax = Math.max(1, rateLimitMax / 2);
            rateLimitFloodThreshold = Math.max(2, rateLimitFloodThreshold / 2);
            headerValidationEnabled = true;
            methodValidationEnabled = true;
            uuidScoreEnabled = true;
            sqlInjectionMode = "block";
            injectionRiskMode = "block";
        } else if (chosen.equals("monitor")) {
            sqlInjectionMode = "monitor";
            injectionRiskMode = "log";
            botListRefresh = false;
        }
        return this;
    }

    public boolean monitoring() {
        return "monitor".equals(profile);
    }
    /** How saved audit findings are used: "block" (default) blocks and logs matches, "log" only logs, "off" skips them. */
    public String injectionRiskMode = "block";
    /**
     * What the inputs init saved for each route do: "enforce" blocks a typed input sent with a value
     * of another type and lets through findings the schema clears, "monitor" (default) only logs
     * both, "off" skips them.
     */
    public String routeSchemaMode = "monitor";
    /**
     * Strict inputs (off by default): on a route whose saved input list is complete, a query or
     * body name the route never reads is unexpected, logged in routeSchemaMode monitor and blocked
     * (schema_unexpected_input) in enforce. CSRF tokens, utm_*, fbclid, gclid, msclkid and _ are
     * always allowed; strictInputsAllow adds names (a trailing * matches any rest).
     */
    public boolean strictInputs = false;
    public List<String> strictInputsAllow = new ArrayList<>();
    /** Path prefixes strict inputs skips, as /webhooks/ or /legacy/*. */
    public List<String> strictInputsExempt = new ArrayList<>();
    /**
     * WebSocket handshakes: the Origins allowed (exact, https://*.example.com for any subdomain,
     * or *; empty allows any), and how many connections one client address may hold open (0 for
     * no limit). Checked by AiwafWebSocketHandler and AiwafEndpoint before the app sees the
     * connection; a refusal closes it with 1008 (in monitor mode it's logged and allowed).
     */
    public List<String> websocketAllowedOrigins = new ArrayList<>();
    public int websocketMaxConnectionsPerIp = 0;
    /**
     * How many messages one WebSocket connection may send in any {@code websocketMessageWindowSeconds}
     * (0, the default, for no limit). A client past it is closed with 1008
     * ({@code websocket_message_rate}); in monitor mode it's logged and the message passes.
     */
    public int websocketMaxMessages = 0;
    public double websocketMessageWindowSeconds = 10;
    public boolean allowCompressedRequestBodies = false;
    public int maxRuntimeStateEntries = 10_000;
    public int maxParameterCount = 200;
    public int maxParameterBytes = 16 * 1024;
    public boolean allowDuplicateParameters = false;
    public Map<String, Set<String>> allowedContentTypesByPathPrefix = new HashMap<>();
    public int minHeaderQualityScore = 3;
    public List<String> requiredHeaders = new ArrayList<>(HeaderValidationCore.REQUIRED_HEADERS);
    public Map<String, List<String>> requiredHeadersByMethod = new HashMap<>();
    public Set<String> blockedPathPatterns = new HashSet<>(Arrays.asList(".env", "../", "%2e%2e", "wp-admin", "phpmyadmin", ".git"));
    public List<PathRule> pathRules = new ArrayList<>();
    public boolean pathManifestEnabled = true;
    public String pathManifestPath = ".aiwaf/paths.json";
    boolean pathManifestApplied = false;
    public boolean aiEnabled = true;
    public boolean aiLazyLoadModel = true;
    public boolean aiBackgroundPreload = false;
    public String aiModelPath = "aiwaf-model.bin";
    public double aiAnomalyScoreThreshold = 0.7;
    public boolean aiRequireBehaviorConfirmation = true;
    public int aiRecentWindowSeconds = 300;
    public int aiMinRecentSamplesToBlock = 5;
    public boolean aiTimingLogsEnabled = false;
    public boolean enableKeywordLearning = true;
    public int dynamicTopN = 10;
    public Set<String> exemptKeywords = new HashSet<>();
    public Set<String> legitimatePathKeywords = new HashSet<>();
    public boolean storeExtendedBlockInfo = true;
    public int blockInfoMaxHeaders = 50;
    public int blockInfoMaxHeaderValueLength = 512;
    public Set<String> blockInfoRedactHeaders = new HashSet<>(Set.of("authorization", "cookie", "set-cookie"));
    public Set<String> sensitiveParameterNames = new HashSet<>(Set.of(
            "password", "passwd", "pwd", "token", "access_token", "refresh_token",
            "secret", "api_key", "apikey", "authorization", "code", "session", "sessionid"
    ));
    public boolean logQueryParameters = false;
    public boolean observabilityEnabled = true;
    public boolean loggingEnabled = true;
    public String logDir = "aiwaf_logs";
    public String logFormat = "combined";
    public String storageBackend = "memory";
    public String storageFilePath = null;
    public String storageRedisUrl = null;
    public String storageKeyPrefix = "aiwaf:";
    public String storageRedisMode = "standalone";
    public String storageRedisFailureMode = "fail_closed";
    public int storageRedisConnectionTimeoutMillis = 1_000;
    public int storageRedisSocketTimeoutMillis = 2_000;
    public int storageRedisPoolMaxTotal = 32;
    public int storageRedisPoolMaxIdle = 16;
    public int storageRedisPoolMinIdle = 0;
    public int storageRedisPoolMaxWaitMillis = 250;
    public Set<String> legitimateRouteHints = new HashSet<>();

    public boolean isAutoExemptPath(String path) {
        if (path == null || path.isBlank()) {
            return false;
        }
        String served = ExemptionsCore.canonicalPath(path);
        for (String prefix : autoExemptPathPrefixes) {
            if (served.startsWith(prefix)) {
                return true;
            }
        }
        return false;
    }

    public boolean isMethodAllowed(String method) {
        if (method == null || method.isBlank()) {
            return false;
        }
        return allowedMethods.contains(method.toUpperCase(Locale.ROOT));
    }

    public List<String> resolveRequiredHeaders(String method) {
        if (method != null) {
            List<String> byMethod = requiredHeadersByMethod.get(method.toUpperCase(Locale.ROOT));
            if (byMethod != null) {
                return byMethod;
            }
        }
        List<String> defaultHeaders = requiredHeadersByMethod.get("DEFAULT");
        if (defaultHeaders != null) {
            return defaultHeaders;
        }
        return requiredHeaders;
    }

    public boolean isMiddlewareEnabled(String middlewareName) {
        String normalized = ExemptionsCore.normalizeMiddlewareName(middlewareName);
        if (!enabledMiddlewares.isEmpty() && !containsNormalized(enabledMiddlewares, normalized)) {
            return false;
        }
        return !containsNormalized(disabledMiddlewares, normalized);
    }

    private static boolean containsNormalized(Set<String> values, String target) {
        for (String value : values) {
            if (ExemptionsCore.normalizeMiddlewareName(value).equals(target)) {
                return true;
            }
        }
        return false;
    }
}
