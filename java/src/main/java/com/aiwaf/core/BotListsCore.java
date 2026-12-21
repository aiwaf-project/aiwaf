package com.aiwaf.core;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.io.InputStream;
import java.math.BigInteger;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Duration;
import java.time.LocalDate;
import java.time.ZoneOffset;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.TimeUnit;
import java.util.function.LongSupplier;

/**
 * Daily downloads of the IP lists AI providers publish, when AIWAF_BOT_LIST_REFRESH is on.
 *
 * <p>An AI bot can be confirmed only by its provider's IP list (search engines have DNS as well), so
 * a list older than the provider's newest address refuses a real bot. With the setting on, a request
 * naming such a bot makes this class check, at most once a day, the lists of the AI bots the site
 * allows. The download runs on a background thread: that request and every other one use the lists
 * already here.
 *
 * <p>A list is taken whole or not at all, and only over HTTPS from the address in bot_registry.json.
 * The last good lists are kept in one file, which the site's processes share, for up to seven days;
 * then the ones that came with AIWAF are used again.
 */
final class BotListsCore {
    static final String DEFAULT_FILE = "aiwaf_data/bot_lists.json";
    private static final long REFRESH_SECONDS = 24 * 60 * 60;
    /** Between attempts, so a provider that is down isn't asked again on every request. */
    private static final long RETRY_SECONDS = 60 * 60;
    private static final long STALE_SECONDS = 7 * 24 * 60 * 60;
    /** How often a process looks for lists another one downloaded. */
    private static final long REREAD_SECONDS = 60;
    private static final Duration DOWNLOAD_TIMEOUT = Duration.ofSeconds(5);
    private static final int MAX_BYTES = 1_000_000;
    private static final int MAX_RANGES = 10_000;
    /** A published range wider than these is taken for a mistake. */
    private static final int WIDEST_V4 = 14;
    private static final int WIDEST_V6 = 32;
    /** Addresses that aren't on the public internet. A range that only partly covers one is refused too. */
    private static final List<String> RESERVED = List.of(
            "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12",
            "192.0.0.0/24", "192.0.2.0/24", "192.168.0.0/16", "198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24",
            "224.0.0.0/3", "::/3", "2001::/23", "2001:db8::/32", "2002::/16", "3fff::/20",
            "4000::/2", "8000::/1");
    private static final System.Logger LOGGER = System.getLogger(BotListsCore.class.getName());
    private static final ObjectMapper JSON = new ObjectMapper();
    private static final Map<Path, BotListsCore> OPEN = new ConcurrentHashMap<>();

    /** Fetches and checks one list; tests replace it. */
    interface Source {
        List<String> ranges(String url) throws Exception;
    }

    private record Entry(long fetched, List<String> ranges) {}

    /** The lists this process holds, and its lock. Files share it, as they share the registry's ranges. */
    static final class Store {
        private final Map<String, Entry> lists = new HashMap<>();
        /** The ranges handed to the registry, by bot id; null for the built-in ones. */
        private final Map<String, List<String>> applied = new HashMap<>();
    }

    private static final Store SHARED = new Store();

    private final Path file;
    private final Source source;
    private final LongSupplier clock;
    private final Store store;
    private final Map<String, Entry> lists;
    private final Map<String, List<String>> applied;
    /** Lists that came with AIWAF replace older downloads. */
    private final long builtIn = LocalDate.parse(BotRegistryCore.version()).atStartOfDay(ZoneOffset.UTC).toEpochSecond();
    private long attempted;
    private Long readAt;
    private Thread running;

    BotListsCore(Path file, Source source, LongSupplier clock, Store store) {
        this.store = store;
        this.lists = store.lists;
        this.applied = store.applied;
        this.file = file.toAbsolutePath();
        this.source = source;
        this.clock = clock;
    }

    /**
     * Keeps the lists in {@code file} current when {@code userAgent} names a bot only a list can
     * confirm. Never waits for a download and never fails the request.
     */
    static void check(String file, String userAgent, Collection<String> allowed) {
        BotRegistryCore.Bot bot = BotRegistryCore.claimed(userAgent, allowed);
        if (bot == null || !bot.listOnly()) return;
        try {
            Path path = Path.of(file == null || file.isBlank() ? DEFAULT_FILE : file).toAbsolutePath();
            OPEN.computeIfAbsent(path, p -> new BotListsCore(p, BotListsCore::download, () -> System.currentTimeMillis() / 1000, SHARED))
                    .check(allowed);
        } catch (RuntimeException e) {
            LOGGER.log(System.Logger.Level.WARNING, "AIWAF could not check its bot IP lists: " + e.getMessage());
        }
    }

    /**
     * Uses the newest lists on disk and starts a download when one the allowed bots need is due.
     * Returns the download's thread, or null when none was started.
     */
    Thread check(Collection<String> allowed) {
        synchronized (store) {
            return checkLocked(allowed);
        }
    }

    private Thread checkLocked(Collection<String> allowed) {
        long now = clock.getAsLong();
        if (readAt == null || now < readAt || now - readAt >= REREAD_SECONDS) read(now);
        TreeSet<String> due = new TreeSet<>();
        for (BotRegistryCore.Bot bot : BotRegistryCore.bots()) {
            if (!bot.listOnly() || !BotRegistryCore.isAllowed(bot, allowed)) continue;
            for (String url : bot.sources()) if (age(url, now) >= REFRESH_SECONDS) due.add(url);
        }
        if (due.isEmpty() || running != null || (now >= attempted && now - attempted < RETRY_SECONDS)) return null;
        // Saved first, so the site's other processes don't download the same lists.
        attempted = now;
        Thread thread = new Thread(() -> refresh(due), "aiwaf-bot-lists");
        thread.setDaemon(true);
        running = thread;
        try {
            thread.start();
        } catch (OutOfMemoryError e) { // no more threads
            running = null;
            return null;
        }
        return thread;
    }

    private long age(String url, long now) {
        Entry entry = lists.get(url);
        // A time in the future (a clock set back) counts as too old.
        return entry == null || entry.fetched() > now ? Long.MAX_VALUE : now - entry.fetched();
    }

    private void refresh(Collection<String> urls) {
        try {
            synchronized (store) {
                write();
            }
            for (String url : urls) {
                try {
                    List<String> ranges = source.ranges(url);
                    synchronized (store) {
                        lists.put(url, new Entry(clock.getAsLong(), ranges));
                    }
                } catch (Exception e) {
                    LOGGER.log(System.Logger.Level.WARNING, "AIWAF kept its IP list for " + url
                            + ": the download failed (" + e.getClass().getSimpleName() + ")");
                }
            }
            synchronized (store) {
                write();
                use(clock.getAsLong());
            }
        } catch (RuntimeException e) {
            LOGGER.log(System.Logger.Level.WARNING, "AIWAF could not refresh its bot IP lists: " + e.getMessage());
        } finally {
            synchronized (store) {
                running = null;
            }
        }
    }

    private void read(long now) {
        readAt = now;
        try {
            JsonNode data = JSON.readTree(Files.readString(file));
            if (!data.path("attempted").isNumber() || !data.path("lists").isObject()) throw new IOException("not a list file");
            attempted = Math.max(attempted, Math.min(data.get("attempted").asLong(), now));
            var fields = data.get("lists").fields();
            while (fields.hasNext()) {
                Map.Entry<String, JsonNode> field = fields.next();
                JsonNode fetched = field.getValue().path("fetched");
                if (!fetched.isNumber()) throw new IOException("no download time");
                Entry current = lists.get(field.getKey());
                if (current == null || fetched.asLong() > current.fetched()) {
                    lists.put(field.getKey(), new Entry(fetched.asLong(), parseRanges(field.getValue().path("ranges"))));
                }
            }
        } catch (NoSuchFileException e) {
            // Nothing downloaded yet.
        } catch (IOException | RuntimeException e) {
            LOGGER.log(System.Logger.Level.WARNING, "AIWAF ignored " + file + ": it isn't a list file AIWAF wrote");
        }
        use(now);
    }

    private void use(long now) {
        for (BotRegistryCore.Bot bot : BotRegistryCore.bots()) {
            if (!bot.listOnly()) continue;
            List<String> ranges = new ArrayList<>();
            for (String url : bot.sources()) {
                if (ranges == null || age(url, now) > STALE_SECONDS || lists.get(url).fetched() < builtIn) ranges = null;
                else ranges.addAll(lists.get(url).ranges());
            }
            if (!applied.containsKey(bot.id()) || !java.util.Objects.equals(applied.get(bot.id()), ranges)) {
                BotRegistryCore.setRanges(bot.id(), ranges);
                applied.put(bot.id(), ranges);
            }
        }
    }

    private void write() {
        Path temporary = null;
        try {
            Files.createDirectories(file.getParent());
            temporary = Files.createTempFile(file.getParent(), "bot_lists", ".tmp");
            JSON.writeValue(temporary.toFile(), Map.of("attempted", attempted, "lists", lists));
            Files.move(temporary, file, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException | RuntimeException e) {
            // The lists still work in this process.
            LOGGER.log(System.Logger.Level.WARNING, "AIWAF could not save its bot IP lists in " + file + ": " + e.getMessage());
            try {
                if (temporary != null) Files.deleteIfExists(temporary);
            } catch (IOException ignored) {
                // A stray temporary file does no harm.
            }
        }
    }

    static List<String> download(String url) throws Exception {
        if (!url.startsWith("https://")) throw new IOException("not an https address");
        HttpClient client = HttpClient.newBuilder().connectTimeout(DOWNLOAD_TIMEOUT)
                .followRedirects(HttpClient.Redirect.NEVER).build();
        HttpRequest request = HttpRequest.newBuilder(URI.create(url)).timeout(DOWNLOAD_TIMEOUT)
                .header("User-Agent", "aiwaf-bot-lists").header("Accept", "application/json").build();
        var pending = client.sendAsync(request, HttpResponse.BodyHandlers.ofInputStream());
        HttpResponse<InputStream> response = pending.get(DOWNLOAD_TIMEOUT.toMillis(), TimeUnit.MILLISECONDS);
        try (InputStream body = response.body()) {
            if (response.statusCode() != 200) throw new IOException("HTTP " + response.statusCode());
            // The request's timeout ends with the headers: closing the body stops a stalled one.
            var limit = java.util.concurrent.CompletableFuture.runAsync(() -> {
                try {
                    body.close();
                } catch (IOException ignored) {
                    // Already closed.
                }
            }, java.util.concurrent.CompletableFuture.delayedExecutor(DOWNLOAD_TIMEOUT.toMillis(), TimeUnit.MILLISECONDS));
            byte[] bytes = body.readNBytes(MAX_BYTES + 1);
            limit.cancel(false);
            if (bytes.length > MAX_BYTES) throw new IOException("the list is too large");
            return parseList(new String(bytes, java.nio.charset.StandardCharsets.UTF_8));
        }
    }

    /** The ranges in a provider's published list; throws when it isn't one. */
    static List<String> parseList(String body) throws IOException {
        JsonNode prefixes = JSON.readTree(body).path("prefixes");
        if (!prefixes.isArray()) throw new IOException("not a list of prefixes");
        var ranges = JSON.createArrayNode();
        for (JsonNode entry : prefixes) {
            ranges.add(entry.has("ipv4Prefix") ? entry.get("ipv4Prefix") : entry.path("ipv6Prefix"));
        }
        return parseRanges(ranges);
    }

    /** Whether no address of the network is reserved. Networks overlap when the shorter prefix matches. */
    private static boolean isPublic(byte[] address, int bits) {
        for (String range : RESERVED) {
            String[] parts = range.split("/");
            byte[] reserved = BotRegistryCore.literal(parts[0]);
            if (reserved.length != address.length) continue;
            int shift = address.length * 8 - Math.min(bits, Integer.parseInt(parts[1]));
            if (new BigInteger(1, address).shiftRight(shift).equals(new BigInteger(1, reserved).shiftRight(shift))) return false;
        }
        return true;
    }

    /** {@code ranges} when every one is a public network of a believable size; throws otherwise. */
    static List<String> parseRanges(JsonNode ranges) throws IOException {
        if (!ranges.isArray() || ranges.isEmpty() || ranges.size() > MAX_RANGES) throw new IOException("not a list of ranges");
        List<String> found = new ArrayList<>();
        for (JsonNode range : ranges) {
            String text = range.isTextual() ? range.asText() : "";
            String[] parts = text.matches("[0-9A-Fa-f.:]+/\\d{1,3}") ? text.split("/") : new String[]{"", "0"};
            byte[] address = BotRegistryCore.literal(parts[0]);
            int bits = Integer.parseInt(parts[1]);
            // An IPv4-mapped IPv6 address comes back as four bytes; no list should hold one.
            boolean v4 = !parts[0].contains(":");
            if (address == null || address.length != (v4 ? 4 : 16) || bits < (v4 ? WIDEST_V4 : WIDEST_V6)
                    || bits > address.length * 8 || !isPublic(address, bits)) {
                throw new IOException("unexpected range " + text);
            }
            BigInteger value = new BigInteger(1, address);
            if (value.signum() != 0 && value.getLowestSetBit() < address.length * 8 - bits) {
                throw new IOException("unexpected range " + text);
            }
            found.add(text);
        }
        return List.copyOf(found);
    }
}
