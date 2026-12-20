package com.aiwaf.core;

import java.net.Inet4Address;
import java.net.Inet6Address;
import java.net.InetAddress;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.BiPredicate;
import java.util.regex.Pattern;

/**
 * Search engine crawlers confirmed by DNS.
 *
 * <p>A User-Agent can claim anything, so a request naming Googlebot, Bingbot, Applebot, YandexBot or
 * Baiduspider is trusted only when its address is confirmed as the search engine's: the address's
 * reverse DNS name ends in one of the engine's domains, and that name resolves back to the address.
 * Other listed bots (link previews, uptime monitors) publish no such check and are still trusted on
 * their User-Agent.
 */
public final class CrawlerVerificationCore {
    public static final String UNVERIFIED_CRAWLER_REASON = "Suspicious user agent: unverified crawler";

    private record Crawler(Pattern pattern, List<String> domains) {}

    private static final List<Crawler> VERIFIABLE_CRAWLERS = List.of(
            new Crawler(Pattern.compile("googlebot|google-inspectiontool|googleother|storebot-google|adsbot-google"
                    + "|mediapartners-google|feedfetcher-google", Pattern.CASE_INSENSITIVE),
                    List.of(".googlebot.com", ".google.com", ".googleusercontent.com")),
            new Crawler(Pattern.compile("bingbot|adidxbot|bingpreview|msnbot", Pattern.CASE_INSENSITIVE),
                    List.of(".search.msn.com")),
            new Crawler(Pattern.compile("applebot", Pattern.CASE_INSENSITIVE), List.of(".applebot.apple.com")),
            new Crawler(Pattern.compile("yandex(bot|images|mobilebot)", Pattern.CASE_INSENSITIVE),
                    List.of(".yandex.ru", ".yandex.net", ".yandex.com")),
            new Crawler(Pattern.compile("baiduspider", Pattern.CASE_INSENSITIVE),
                    List.of(".crawl.baidu.com", ".crawl.baidu.jp"))
    );

    private static final long CACHE_MILLIS = 24L * 60 * 60 * 1000;
    private static final int CACHE_MAX = 10_000;
    private record Answer(boolean verified, long expires) {}
    private static final Map<String, Answer> CACHE = new ConcurrentHashMap<>();
    private static volatile BiPredicate<String, List<String>> resolver = CrawlerVerificationCore::confirmByDns;

    private CrawlerVerificationCore() {}

    /** The DNS domains of the search crawler {@code userAgent} names, or null when it names none. */
    public static List<String> claimedCrawlerDomains(String userAgent) {
        if (userAgent == null || userAgent.isEmpty()) return null;
        for (Crawler crawler : VERIFIABLE_CRAWLERS) {
            if (crawler.pattern().matcher(userAgent).find()) return crawler.domains();
        }
        return null;
    }

    /**
     * The refusal for {@code userAgent} from {@code ip}: null when it names no search crawler or DNS
     * confirms it, else {@link #UNVERIFIED_CRAWLER_REASON}.
     */
    public static String crawlerIssue(String userAgent, String ip) {
        List<String> domains = claimedCrawlerDomains(userAgent);
        if (domains == null) return null;
        return isVerifiedCrawler(userAgent, ip) ? null : UNVERIFIED_CRAWLER_REASON;
    }

    /** Whether {@code userAgent} names a search crawler and DNS confirms {@code ip} is one of its addresses. */
    public static boolean isVerifiedCrawler(String userAgent, String ip) {
        List<String> domains = claimedCrawlerDomains(userAgent);
        InetAddress address = publicAddress(ip);
        if (domains == null || address == null) return false;
        String key = address.getHostAddress() + "|" + String.join(",", domains);
        long now = System.currentTimeMillis();
        Answer cached = CACHE.get(key);
        if (cached != null && cached.expires() > now) return cached.verified();
        boolean verified;
        try {
            verified = resolver.test(address.getHostAddress(), domains);
        } catch (RuntimeException e) {
            verified = false;
        }
        if (CACHE.size() >= CACHE_MAX) CACHE.clear();
        CACHE.put(key, new Answer(verified, now + CACHE_MILLIS));
        return verified;
    }

    /** Only literal public addresses are looked up: private, loopback and reserved ones never are. */
    static InetAddress publicAddress(String ip) {
        if (ip == null || ip.isBlank()) return null;
        String text = ip.trim();
        // A literal only: getByName on a name would itself query DNS.
        if (!text.matches("[0-9.]+") && !text.matches("[0-9A-Fa-f:.%]+")) return null;
        if (!text.contains(":") && !text.matches("\\d{1,3}(\\.\\d{1,3}){3}")) return null;
        try {
            InetAddress address = InetAddress.getByName(text);
            if (address.isLoopbackAddress() || address.isSiteLocalAddress() || address.isLinkLocalAddress()
                    || address.isAnyLocalAddress() || address.isMulticastAddress()) {
                return null;
            }
            if (address instanceof Inet4Address) {
                byte[] b = address.getAddress();
                int a0 = b[0] & 0xff;
                int a1 = b[1] & 0xff;
                if (a0 == 0 || a0 >= 240 || (a0 == 100 && a1 >= 64 && a1 <= 127) || (a0 == 192 && a1 == 0)
                        || (a0 == 198 && (a1 == 18 || a1 == 19))) {
                    return null;
                }
            } else if (address instanceof Inet6Address) {
                byte[] b = address.getAddress();
                if ((b[0] & 0xfe) == 0xfc) return null;
                if ((b[0] & 0xff) == 0x20 && (b[1] & 0xff) == 0x01 && (b[2] & 0xff) == 0x0d && (b[3] & 0xff) == 0xb8) {
                    return null;
                }
            }
            return address;
        } catch (Exception e) {
            return null;
        }
    }

    private static boolean confirmByDns(String ip, List<String> domains) {
        try {
            InetAddress address = InetAddress.getByName(ip);
            String host = address.getCanonicalHostName().toLowerCase(Locale.ROOT);
            if (host.endsWith(".")) host = host.substring(0, host.length() - 1);
            if (host.equals(address.getHostAddress())) return false;
            boolean inDomain = false;
            for (String domain : domains) {
                if (host.endsWith(domain)) {
                    inDomain = true;
                    break;
                }
            }
            if (!inDomain) return false;
            for (InetAddress forward : InetAddress.getAllByName(host)) {
                if (forward.equals(address)) return true;
            }
            return false;
        } catch (Exception e) {
            return false;
        }
    }

    /** Forgets cached answers. */
    public static void clearCache() {
        CACHE.clear();
    }

    /** For tests: replaces the DNS lookups with {@code fn(ip, domains)}; null restores them. */
    public static void setResolver(BiPredicate<String, List<String>> fn) {
        resolver = fn == null ? CrawlerVerificationCore::confirmByDns : fn;
        CACHE.clear();
    }
}
