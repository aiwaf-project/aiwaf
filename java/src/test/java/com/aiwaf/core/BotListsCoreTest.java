package com.aiwaf.core;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.time.ZoneOffset;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BotListsCoreTest {
    private static final long DAY = 24 * 60 * 60;
    private static final String SEARCHBOT = "Mozilla/5.0 (compatible; OAI-SearchBot/1.0; +https://openai.com/searchbot)";
    private static final Set<String> SEARCH = Set.of("ai_search");
    private final long built = LocalDate.parse(BotRegistryCore.version()).atStartOfDay(ZoneOffset.UTC).toEpochSecond();
    // After the built-in lists' date, whatever day the tests run.
    private long now = built + 2 * DAY;
    private final List<String> asked = new ArrayList<>();
    @TempDir Path folder;

    @AfterEach
    void restore() {
        for (BotRegistryCore.Bot bot : BotRegistryCore.bots()) BotRegistryCore.setRanges(bot.id(), null);
    }

    private BotListsCore open(Path file, BotListsCore.Source source) {
        return open(file, source, new BotListsCore.Store());
    }

    private BotListsCore open(Path file, BotListsCore.Source source, BotListsCore.Store store) {
        return new BotListsCore(file, url -> {
            asked.add(url);
            return source.ranges(url);
        }, () -> now, store);
    }

    private static boolean run(BotListsCore lists) throws InterruptedException {
        Thread thread = lists.check(SEARCH);
        if (thread != null) thread.join(10_000);
        return thread != null;
    }

    private static boolean verified(String ip) {
        return BotRegistryCore.identify(SEARCHBOT, ip, SEARCH).status() == BotRegistryCore.Status.VERIFIED;
    }

    @Test
    void apps_with_different_files_keep_each_others_lists() throws Exception {
        BotListsCore.Store store = new BotListsCore.Store();
        Thread first = open(folder.resolve("a/bot_lists.json"), url -> List.of("8.8.8.0/24"), store).check(Set.of("gptbot"));
        first.join(10_000);
        assertTrue(run(open(folder.resolve("b/bot_lists.json"), url -> List.of("8.8.8.0/24"), store)));
        assertTrue(verified("8.8.8.8"));
        assertEquals(BotRegistryCore.Status.VERIFIED,
                BotRegistryCore.identify("GPTBot/1.2", "8.8.8.8", Set.of("gptbot")).status());
    }

    @Test
    void takes_the_shared_provider_lists_or_refuses_them_whole() throws Exception {
        JsonNode cases = new ObjectMapper().readTree(Path.of("..", "tests", "fixtures", "bot_list_cases.json").toFile()).get("cases");
        assertTrue(cases.size() > 20);
        for (JsonNode each : cases) {
            List<String> found = null;
            try {
                found = BotListsCore.parseList(each.get("body").asText());
            } catch (IOException e) {
                // refused
            }
            List<String> expected = null;
            if (!each.get("ranges").isNull()) {
                expected = new ArrayList<>();
                for (JsonNode range : each.get("ranges")) expected.add(range.asText());
            }
            assertEquals(expected, found, each.get("name").asText());
        }
    }

    @Test
    void downloads_once_a_day_and_keeps_the_lists_for_seven_days() throws Exception {
        Path file = folder.resolve("data").resolve("bot_lists.json");
        // Nested ranges: the outer one still counts after the inner one ends.
        BotListsCore first = open(file, url -> List.of("8.8.0.0/16", "8.8.4.0/24"));
        assertFalse(verified("8.8.8.8"));
        assertTrue(run(first));
        assertEquals(3, asked.size());
        assertTrue(verified("8.8.8.8") && verified("8.8.4.4"));
        now += DAY - 1;
        assertFalse(run(first));

        // Another process finds them on disk; a day later its failed download keeps them.
        restore();
        BotListsCore second = open(file, url -> { throw new IOException("down"); });
        assertFalse(run(second));
        assertTrue(verified("8.8.8.8"));
        now += 2;
        assertTrue(run(second));
        assertTrue(verified("8.8.8.8"));
        now += 3599;
        assertFalse(run(second), "tried again only after an hour");
        now += 2;
        assertTrue(run(second));
        now += 7 * DAY;
        run(second);
        assertFalse(verified("8.8.8.8"));
    }

    @Test
    void old_future_or_damaged_files_are_not_used() throws Exception {
        Path file = folder.resolve("bot_lists.json");
        String url = "https://openai.com/searchbot.json";
        for (String contents : List.of(
                "{\"attempted\":" + now + ",\"lists\":{\"" + url + "\":{\"fetched\":" + (built - 1) + ",\"ranges\":[\"8.8.8.0/24\"]}}}",
                "{\"attempted\":" + now + ",\"lists\":{\"" + url + "\":{\"fetched\":" + (now + 3600) + ",\"ranges\":[\"8.8.8.0/24\"]}}}",
                "{\"attempted\":" + now + ",\"lists\":{\"" + url + "\":{\"fetched\":" + now + ",\"ranges\":[\"0.0.0.0/0\"]}}}",
                "", "[]", "{}")) {
            Files.writeString(file, contents);
            Thread refresh = open(file, u -> { throw new IOException("down"); }).check(SEARCH);
            assertFalse(verified("8.8.8.8"), contents);
            // It writes the file, so it must end before the folder is deleted or the next file is written.
            if (refresh != null) refresh.join(10_000);
            assertFalse(verified("8.8.8.8"), contents);
        }
    }

    @Test
    void a_folder_that_cannot_be_written_keeps_the_lists_in_memory() throws Exception {
        Path notAFolder = Files.writeString(folder.resolve("data"), "a file, not a folder");
        assertTrue(run(open(notAFolder.resolve("bot_lists.json"), url -> List.of("8.8.8.0/24"))));
        assertTrue(verified("8.8.8.8"));
    }

    @Test
    void the_engine_uses_the_saved_lists_only_when_turned_on() throws Exception {
        long time = System.currentTimeMillis() / 1000;
        StringBuilder lists = new StringBuilder();
        for (BotRegistryCore.Bot bot : BotRegistryCore.bots()) {
            if (bot.category().equals("ai_search")) {
                for (String url : bot.sources()) {
                    lists.append(lists.isEmpty() ? "" : ",").append("\"").append(url).append("\":{\"fetched\":").append(time)
                            .append(",\"ranges\":[\"8.8.8.0/24\"]}");
                }
            }
        }
        AiwafConfig config = new AiwafConfig();
        config.privateIpsExempted = false;
        config.headerValidationEnabled = true;
        config.botListFile = Files.writeString(folder.resolve("bot_lists.json"),
                "{\"attempted\":" + time + ",\"lists\":{" + lists + "}}").toString();
        AiwafRequest request = new AiwafRequest("GET", "/docs", "8.8.8.8", "US", Map.of("User-Agent", SEARCHBOT), Map.of(), time, Set.of());
        config.botListRefresh = false;
        assertFalse(new AiwafEngine(config).evaluate(request).allowed());
        config.botListRefresh = true;
        assertTrue(new AiwafEngine(config).evaluate(request).allowed());
    }

    @Test
    void downloads_only_over_https_and_not_in_monitor_mode() {
        assertThrows(IOException.class, () -> BotListsCore.download("http://openai.com/searchbot.json"));
        AiwafConfig config = new AiwafConfig();
        assertTrue(config.botListRefresh);
        assertTrue(new AiwafConfig().applyProfile("strict").botListRefresh);
        config.applyProfile("monitor");
        assertFalse(config.botListRefresh);
        AiwafConfigCompatCore.applyEnv(config, Map.of("AIWAF_BOT_LIST_REFRESH", "true", "AIWAF_BOT_LIST_FILE", "lists.json"));
        assertTrue(config.botListRefresh);
        assertEquals("lists.json", config.botListFile);
        // Search engines have DNS, so they never start a download.
        Path file = folder.resolve("bot_lists.json");
        BotListsCore.check(file.toString(), "Googlebot/2.1", SEARCH);
        BotListsCore.check(file.toString(), "GPTBot/1.2", SEARCH);
        assertFalse(Files.exists(file));
        assertNull(BotRegistryCore.claimed("GPTBot/1.2", SEARCH));
        assertNotNull(BotRegistryCore.claimed(SEARCHBOT, SEARCH));
    }
}
