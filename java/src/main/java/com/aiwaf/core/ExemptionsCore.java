package com.aiwaf.core;

import java.util.Collection;
import java.util.Locale;

public final class ExemptionsCore {
    private ExemptionsCore() {}

    /**
     * The path the servlet container serves for {@code rawPath} (getRequestURI()): ";" parameters
     * dropped from each segment, %2e read as a dot, and "." and ".." segments resolved. The container
     * does all three before choosing a servlet, so "/admin;.js", "/static/../admin" and
     * "/health/..;/admin" all reach /admin, and exemptions and path rules must judge them as /admin.
     */
    public static String canonicalPath(String rawPath) {
        if (rawPath == null || rawPath.isEmpty()) {
            return rawPath;
        }
        if (rawPath.indexOf(';') < 0 && rawPath.indexOf('.') < 0 && !rawPath.toLowerCase(Locale.ROOT).contains("%2e")) {
            return rawPath;
        }
        if (!rawPath.startsWith("/")) {
            return canonicalPath("/" + rawPath).substring(1);
        }
        String[] parts = rawPath.split("/", -1);
        java.util.ArrayList<String> segments = new java.util.ArrayList<>();
        for (int i = 0; i < parts.length; i++) {
            String segment = parts[i];
            int parameters = segment.indexOf(';');
            if (parameters >= 0) {
                segment = segment.substring(0, parameters);
            }
            String dots = segment.replace("%2e", ".").replace("%2E", ".");
            boolean last = i == parts.length - 1;
            if (dots.equals(".") || dots.equals("..")) {
                if (dots.equals("..") && segments.size() > 1) {
                    segments.remove(segments.size() - 1);
                }
                if (last) {
                    segments.add("");
                }
                continue;
            }
            segments.add(segment);
        }
        String joined = String.join("/", segments);
        return joined.isEmpty() ? "/" : joined;
    }

    public static String normalizePath(String path, Boolean trailingSlash) {
        if (path == null || path.isBlank()) {
            return "/";
        }

        String input = canonicalPath(path.trim());
        if (input.isEmpty()) {
            return "/";
        }
        StringBuilder result = new StringBuilder(input.length() + 2);

        if (input.charAt(0) != '/') {
            result.append('/');
        }

        boolean previousSlash = false;

        for (int i = 0; i < input.length(); i++) {
            char c = input.charAt(i);

            if (c == '/') {
                if (!previousSlash) {
                    result.append('/');
                }
                previousSlash = true;
            } else {
                result.append(c);
                previousSlash = false;
            }
        }

        int length = result.length();

        if (Boolean.TRUE.equals(trailingSlash)) {
            if (result.charAt(length - 1) != '/') {
                result.append('/');
            }
        } else if (Boolean.FALSE.equals(trailingSlash)) {
            if (length > 1 && result.charAt(length - 1) == '/') {
                result.setLength(length - 1);
            }
        }

        return result.toString().toLowerCase(Locale.ROOT);
    }

    public static boolean isPathExempt(
            String path,
            Collection<String> exemptPaths,
            boolean allowWildcards,
            boolean allowPrefix
    ) {
        if (path == null || path.isBlank() || exemptPaths == null || exemptPaths.isEmpty()) {
            return false;
        }
        String pathLower = normalizePath(path, null);
        for (String exempt : exemptPaths) {
            if (exempt == null || exempt.isBlank()) {
                continue;
            }
            String exemptNorm = normalizePath(exempt, null);
            if (allowWildcards && exemptNorm.contains("*")) {
                String regex = exemptNorm.replace(".", "\\.").replace("*", ".*");
                if (pathLower.matches(regex)) {
                    return true;
                }
                continue;
            }
            if (pathLower.equals(exemptNorm)) {
                return true;
            }
            if (allowPrefix) {
                String prefix = exemptNorm.endsWith("/") && exemptNorm.length() > 1
                        ? exemptNorm.substring(0, exemptNorm.length() - 1)
                        : exemptNorm;
                if (!prefix.isBlank() && (pathLower.equals(prefix) || pathLower.startsWith(prefix + "/"))) {
                    return true;
                }
            }
        }
        return false;
    }

    public static AiwafConfig.PathRule getPathRuleForPath(String path, Collection<AiwafConfig.PathRule> rules) {
        if (path == null || path.isBlank() || rules == null || rules.isEmpty()) {
            return null;
        }
        String normalizedPath = normalizePath(path, false);
        AiwafConfig.PathRule best = null;
        int bestLen = -1;
        for (AiwafConfig.PathRule rule : rules) {
            if (rule == null || rule.prefix == null || rule.prefix.isBlank()) {
                continue;
            }
            String prefix = normalizePath(rule.prefix, true);
            String prefixTrimmed = prefix.endsWith("/") ? prefix.substring(0, prefix.length() - 1) : prefix;
            if (normalizedPath.equals(prefixTrimmed) || normalizedPath.startsWith(prefix)) {
                if (prefix.length() > bestLen) {
                    best = rule;
                    bestLen = prefix.length();
                }
            }
        }
        return best;
    }

    public static String normalizeMiddlewareName(String name) {
        if (name == null || name.isBlank()) {
            return "";
        }
        String v = name.trim();
        int idx = v.lastIndexOf('.');
        if (idx >= 0 && idx + 1 < v.length()) {
            v = v.substring(idx + 1);
        }
        String lower = v.toLowerCase(Locale.ROOT);
        String normalized = lower.replace('-', '_');
        return switch (normalized) {
            case "headervalidationmiddleware", "header_validation", "headervalidation" -> "header_validation";
            case "ratelimitmiddleware", "rate_limit", "ratelimiting", "ratelimit" -> "rate_limit";
            case "ipandkeywordblockmiddleware", "ip_keyword_block", "ipkeywordblock" -> "ip_keyword_block";
            case "geoblockmiddleware", "geo_block", "geoblock" -> "geo_block";
            case "honeypottimingmiddleware", "honeypot" -> "honeypot";
            case "uuidtampermiddleware", "uuid_tamper" -> "uuid_tamper";
            case "aianomalymiddleware", "ai_anomaly" -> "ai_anomaly";
            case "aiwafloggingmiddleware", "logging_middleware", "logging" -> "logging";
            default -> lower;
        };
    }
}
