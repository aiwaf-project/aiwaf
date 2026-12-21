package com.aiwaf.core;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.math.BigInteger;
import java.net.InetAddress;
import java.net.UnknownHostException;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Which known bot a User-Agent names, and whether the address is in that bot's published ranges.
 *
 * <p>bot_registry.json is the registry every AIWAF runtime uses; scripts/sync_bot_registry.py copies it.
 */
public final class BotRegistryCore {
    /** Always checked: these User-Agents are otherwise trusted as sent. */
    public static final String SEARCH_ENGINES = "search_engine";
    /** Bot categories let in by default, besides search engines. */
    public static final Set<String> DEFAULT_ALLOWED_BOTS = Set.of("ai_search", "ai_assistant");

    public enum Status {
        /** The address is in the bot's published ranges. */
        VERIFIED,
        /** Not in them; reverse DNS can still confirm it. */
        DNS,
        /** Not in them, and the bot publishes nothing else to check. This doesn't prove a fake. */
        UNKNOWN
    }

    public record Match(String id, String category, Status status, List<String> dnsSuffixes) {}

    record Bot(String id, String category, List<String> userAgents, List<String> dnsSuffixes,
               List<String> sources, Ranges ranges) {
        /** Whether only the provider's IP list can confirm it, so that list is worth refreshing. */
        boolean listOnly() {
            return dnsSuffixes.isEmpty() && !sources.isEmpty();
        }
    }

    /** {@code v4} and {@code v6} map the first address of each range to its last. */
    private record Ranges(TreeMap<BigInteger, BigInteger> v4, TreeMap<BigInteger, BigInteger> v6) {
        static Ranges of(List<String> ranges) {
            Ranges found = new Ranges(new TreeMap<>(), new TreeMap<>());
            for (String range : ranges) {
                String[] parts = range.split("/");
                byte[] address = literal(parts[0]);
                if (address == null) throw new IllegalArgumentException("Invalid range " + range);
                BigInteger first = new BigInteger(1, address);
                BigInteger size = BigInteger.ONE.shiftLeft(address.length * 8 - Integer.parseInt(parts[1]));
                (address.length == 4 ? found.v4 : found.v6).merge(first, first.add(size).subtract(BigInteger.ONE), BigInteger::max);
            }
            withoutNested(found.v4);
            withoutNested(found.v6);
            return found;
        }

        /** Networks are either nested or apart, so dropping the nested ones leaves no overlap. */
        private static void withoutNested(TreeMap<BigInteger, BigInteger> ranges) {
            BigInteger[] last = {BigInteger.ONE.negate()};
            ranges.values().removeIf(end -> {
                if (end.compareTo(last[0]) <= 0) return true;
                last[0] = end;
                return false;
            });
        }
    }

    private static final System.Logger LOGGER = System.getLogger(BotRegistryCore.class.getName());
    private static final Set<String> REPORTED = ConcurrentHashMap.newKeySet();
    private static String version;
    private static final List<Bot> BOTS = load();
    /** Downloaded ranges used in place of the registry's, by bot id. */
    private static final Map<String, Ranges> REFRESHED = new ConcurrentHashMap<>();

    private BotRegistryCore() {}

    /**
     * The bot {@code userAgent} names, checked against its published ranges. {@code allowed} holds the
     * bot ids and categories the site lets in; search engines are always checked. Null when the
     * User-Agent names no such bot, and the ordinary checks then decide.
     */
    public static Match identify(String userAgent, String ip, Collection<String> allowed) {
        Bot bot = claimed(userAgent, allowed);
        if (bot == null) return null;
        Status status = inRanges(bot, ip) ? Status.VERIFIED : bot.dnsSuffixes().isEmpty() ? Status.UNKNOWN : Status.DNS;
        return new Match(bot.id(), bot.category(), status, bot.dnsSuffixes());
    }

    /** Names in {@code allowed} that match no bot or category are reported once and otherwise ignored. */
    static void reportUnknown(Collection<String> allowed) {
        Set<String> known = new TreeSet<>();
        for (Bot bot : BOTS) {
            known.add(bot.id());
            known.add(bot.category());
        }
        for (String name : allowed) {
            if (name != null && !known.contains(normal(name)) && REPORTED.add(name)) {
                LOGGER.log(System.Logger.Level.WARNING, "AIWAF_ALLOWED_BOTS: ignored " + name
                        + ". Use a bot or category from bot_registry.json: " + String.join(", ", known));
            }
        }
    }

    static List<Bot> bots() {
        return BOTS;
    }

    /** The date of the lists that came with AIWAF, as yyyy-mm-dd. */
    static String version() {
        return version;
    }

    /** Uses {@code ranges} for the bot from now on, or the registry's own again when null. */
    static void setRanges(String id, List<String> ranges) {
        if (ranges == null) REFRESHED.remove(id);
        else REFRESHED.put(id, Ranges.of(ranges));
    }

    static Bot claimed(String userAgent, Collection<String> allowed) {
        if (userAgent == null || userAgent.isEmpty()) return null;
        String agent = userAgent.toLowerCase(Locale.ROOT);
        for (Bot bot : BOTS) {
            for (String token : bot.userAgents()) {
                if (agent.contains(token)) return isAllowed(bot, allowed) ? bot : null;
            }
        }
        return null;
    }

    static boolean isAllowed(Bot bot, Collection<String> allowed) {
        if (bot.category().equals(SEARCH_ENGINES)) return true;
        for (String name : allowed) {
            if (name != null && (normal(name).equals(bot.id()) || normal(name).equals(bot.category()))) return true;
        }
        return false;
    }

    private static String normal(String name) {
        return name.trim().toLowerCase(Locale.ROOT);
    }

    private static boolean inRanges(Bot bot, String ip) {
        byte[] address = literal(ip);
        if (address == null) return false;
        BigInteger value = new BigInteger(1, address);
        Ranges ranges = REFRESHED.getOrDefault(bot.id(), bot.ranges());
        Map.Entry<BigInteger, BigInteger> range = (address.length == 4 ? ranges.v4() : ranges.v6()).floorEntry(value);
        return range != null && value.compareTo(range.getValue()) <= 0;
    }

    /** The bytes of a literal address, IPv4-mapped IPv6 as IPv4; null when it isn't one. Never queries DNS. */
    static byte[] literal(String ip) {
        if (ip == null) return null;
        boolean literal = ip.contains(":") ? ip.matches("[0-9A-Fa-f:.]+")
                : ip.matches("(0|[1-9]\\d{0,2})(\\.(0|[1-9]\\d{0,2})){3}");
        if (!literal) return null;
        try {
            return InetAddress.getByName(ip).getAddress();
        } catch (UnknownHostException e) {
            return null;
        }
    }

    private static List<Bot> load() {
        try (InputStream in = BotRegistryCore.class.getResourceAsStream("bot_registry.json")) {
            if (in == null) throw new IllegalStateException("bot_registry.json is missing from aiwaf-java");
            List<Bot> bots = new ArrayList<>();
            JsonNode registry = new ObjectMapper().readTree(in);
            version = registry.get("version").asText();
            for (JsonNode node : registry.get("bots")) {
                bots.add(new Bot(node.get("id").asText(), node.get("category").asText(),
                        strings(node.get("user_agents")), strings(node.get("dns_suffixes")),
                        strings(node.get("sources")), Ranges.of(strings(node.get("ranges")))));
            }
            return List.copyOf(bots);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static List<String> strings(JsonNode array) {
        List<String> values = new ArrayList<>();
        for (JsonNode value : array) values.add(value.asText());
        return List.copyOf(values);
    }
}
