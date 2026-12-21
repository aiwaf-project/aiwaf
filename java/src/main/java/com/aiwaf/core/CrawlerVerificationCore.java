package com.aiwaf.core;

import java.net.Inet4Address;
import java.net.Inet6Address;
import java.net.InetAddress;
import java.net.UnknownHostException;
import java.util.Collection;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.BiPredicate;
import java.util.function.LongSupplier;

/**
 * Known bots confirmed by their published IP ranges, or by DNS.
 *
 * <p>A User-Agent can claim anything, so a request naming a bot in {@link BotRegistryCore} (Googlebot,
 * Bingbot, OAI-SearchBot...) is trusted only when its address is the bot's: it is in the ranges the
 * provider publishes, or its reverse DNS name ends in one of the provider's domains and that name
 * resolves back to the address. The ranges are checked first, so most requests need no DNS. Other
 * listed bots (link previews, uptime monitors) publish no such check and are still trusted on their
 * User-Agent.
 */
public final class CrawlerVerificationCore {
    public static final String UNVERIFIED_CRAWLER_REASON = "Suspicious user agent: unverified crawler";

    /** What to do with a request naming a known bot. */
    public enum Verdict {
        /** The address is the bot's: the header checks are skipped. */
        VERIFIED,
        /** DNS says it isn't: the request is refused. */
        UNVERIFIED,
        /**
         * No such bot is named, or nothing can settle it (an address missing from the ranges of a bot
         * without DNS names isn't proof of a fake): the ordinary header checks decide.
         */
        NONE
    }

    private static final long CACHE_MILLIS = 24L * 60 * 60 * 1000;
    /** A lookup that got no answer proves nothing, so it is tried again soon. */
    private static final long UNRESOLVED_MILLIS = 5L * 60 * 1000;
    private static final int CACHE_MAX = 10_000;
    /** The current time in milliseconds; tests replace it. */
    static volatile LongSupplier clock = System::currentTimeMillis;
    private record Answer(boolean verified, long expires) {}
    private static final Map<String, Answer> CACHE = new ConcurrentHashMap<>();
    private static volatile BiPredicate<String, List<String>> resolver = CrawlerVerificationCore::confirmByDns;

    private CrawlerVerificationCore() {}

    /** The verdict on {@code userAgent} from {@code ip}; {@code allowed} holds the bot ids and categories let in. */
    public static Verdict botVerdict(String userAgent, String ip, Collection<String> allowed) {
        BotRegistryCore.Match bot = BotRegistryCore.identify(userAgent, ip, allowed);
        if (bot == null || bot.status() == BotRegistryCore.Status.UNKNOWN) return Verdict.NONE;
        boolean verified = bot.status() == BotRegistryCore.Status.VERIFIED || dnsConfirms(ip, bot.dnsSuffixes());
        return verified ? Verdict.VERIFIED : Verdict.UNVERIFIED;
    }

    /** The DNS domains of the search crawler {@code userAgent} names, or null when it names none. */
    public static List<String> claimedCrawlerDomains(String userAgent) {
        BotRegistryCore.Match bot = BotRegistryCore.identify(userAgent, null, List.of());
        return bot == null ? null : bot.dnsSuffixes();
    }

    /**
     * The refusal for {@code userAgent} from {@code ip}: null when it names no search crawler or it is
     * confirmed as one, else {@link #UNVERIFIED_CRAWLER_REASON}.
     */
    public static String crawlerIssue(String userAgent, String ip) {
        return botVerdict(userAgent, ip, List.of()) == Verdict.UNVERIFIED ? UNVERIFIED_CRAWLER_REASON : null;
    }

    /** Whether {@code userAgent} names a search crawler and {@code ip} is confirmed as one of its addresses. */
    public static boolean isVerifiedCrawler(String userAgent, String ip) {
        return botVerdict(userAgent, ip, List.of()) == Verdict.VERIFIED;
    }

    private static boolean dnsConfirms(String ip, List<String> domains) {
        InetAddress address = publicAddress(ip);
        if (address == null) return false;
        String key = address.getHostAddress() + "|" + String.join(",", domains);
        long now = clock.getAsLong();
        Answer cached = CACHE.get(key);
        if (cached != null && cached.expires() > now) return cached.verified();
        boolean verified;
        long lifetime = CACHE_MILLIS;
        try {
            verified = resolver.test(address.getHostAddress(), domains);
        } catch (RuntimeException e) {
            verified = false;
            lifetime = UNRESOLVED_MILLIS;
        }
        if (CACHE.size() >= CACHE_MAX) CACHE.clear();
        CACHE.put(key, new Answer(verified, now + lifetime));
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

    /** Whether DNS confirms {@code ip}; throws when a lookup fails. */
    private static boolean confirmByDns(String ip, List<String> domains) {
        try {
            InetAddress address = InetAddress.getByName(ip);
            String host = address.getCanonicalHostName().toLowerCase(Locale.ROOT);
            if (host.endsWith(".")) host = host.substring(0, host.length() - 1);
            // The address itself comes back when the lookup fails.
            if (host.equalsIgnoreCase(address.getHostAddress())) throw new UnknownHostException(ip);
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
        } catch (UnknownHostException e) {
            throw new IllegalStateException("DNS lookup failed", e);
        }
    }

    /** Forgets cached answers. */
    public static void clearCache() {
        CACHE.clear();
    }

    /** For tests: replaces the DNS lookups with {@code fn(ip, domains)}, which throws when a lookup fails; null restores them. */
    public static void setResolver(BiPredicate<String, List<String>> fn) {
        resolver = fn == null ? CrawlerVerificationCore::confirmByDns : fn;
        CACHE.clear();
    }
}
