package com.aiwaf.core;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class CrawlerVerificationCoreTest {
    // The DNS tests use 8.8.4.4: it isn't in any crawler's published ranges, so DNS is asked.
    private static final String GOOGLEBOT = "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)";

    @AfterEach
    void restore() {
        CrawlerVerificationCore.setResolver(null);
        CrawlerVerificationCore.clock = System::currentTimeMillis;
    }

    @Test
    void search_crawlers_pass_only_when_dns_confirms_them() {
        List<String> looked = new ArrayList<>();
        CrawlerVerificationCore.setResolver((ip, domains) -> {
            looked.add(ip);
            return ip.equals("8.8.4.4") && domains.contains(".googlebot.com");
        });
        AiwafConfig config = new AiwafConfig();
        config.botListRefresh = false; // Tests don't contact the providers.
        config.privateIpsExempted = false;
        config.headerValidationEnabled = true;
        AiwafEngine engine = new AiwafEngine(config);

        // Confirmed: the header checks are skipped, though it sends only a User-Agent.
        assertTrue(engine.evaluate(req("8.8.4.4", Map.of("User-Agent", GOOGLEBOT))).allowed());
        AiwafDecision fake = engine.evaluate(req("203.0.113.7", Map.of("User-Agent", GOOGLEBOT, "Accept", "*/*")));
        assertEquals(403, fake.statusCode());
        assertEquals(CrawlerVerificationCore.UNVERIFIED_CRAWLER_REASON, fake.reason());
        // Cached for a day; private addresses are never looked up.
        engine.evaluate(req("8.8.4.4", Map.of("User-Agent", GOOGLEBOT)));
        assertFalse(CrawlerVerificationCore.isVerifiedCrawler(GOOGLEBOT, "10.0.0.1"));
        assertEquals(List.of("8.8.4.4", "203.0.113.7"), looked);

        // Link previews and monitors aren't verifiable and are judged as before.
        assertNull(CrawlerVerificationCore.claimedCrawlerDomains("facebookexternalhit/1.1"));
        Map<String, String> preview = browser();
        preview.put("User-Agent", "facebookexternalhit/1.1");
        assertTrue(engine.evaluate(req("203.0.113.8", preview)).allowed());

        // Turned off, a claimed crawler is trusted on its User-Agent again.
        config.verifyCrawlers = false;
        Map<String, String> claimed = browser();
        claimed.put("User-Agent", GOOGLEBOT);
        assertTrue(new AiwafEngine(config).evaluate(req("203.0.113.9", claimed)).allowed());
    }

    @Test
    void google_cloud_names_do_not_confirm_googlebot() {
        // Google Cloud names every customer's server under googleusercontent.com.
        assertEquals(List.of(".googlebot.com", ".google.com"), CrawlerVerificationCore.claimedCrawlerDomains(GOOGLEBOT));
    }

    @Test
    void failed_lookups_are_retried_after_five_minutes_and_refusals_after_a_day() {
        long[] now = {1_000_000L};
        CrawlerVerificationCore.clock = () -> now[0];
        List<String> looked = new ArrayList<>();
        boolean[] down = {true};
        CrawlerVerificationCore.setResolver((ip, domains) -> {
            looked.add(ip);
            if (down[0]) throw new IllegalStateException("DNS lookup failed");
            return ip.equals("8.8.4.4");
        });
        assertFalse(CrawlerVerificationCore.isVerifiedCrawler(GOOGLEBOT, "8.8.4.4"));
        down[0] = false;
        now[0] += 299_000;
        assertFalse(CrawlerVerificationCore.isVerifiedCrawler(GOOGLEBOT, "8.8.4.4"));
        assertEquals(1, looked.size());
        now[0] += 2_000;
        assertTrue(CrawlerVerificationCore.isVerifiedCrawler(GOOGLEBOT, "8.8.4.4"));

        looked.clear();
        for (long step : new long[] {0, 3_600_000, 86_400_000}) {
            now[0] += step;
            assertFalse(CrawlerVerificationCore.isVerifiedCrawler(GOOGLEBOT, "203.0.113.9"));
        }
        assertEquals(2, looked.size());
    }

    @Test
    void setting_loads_from_config_and_environment() {
        AiwafConfig config = new AiwafConfig();
        assertTrue(config.verifyCrawlers);
        AiwafConfigCompatCore.applyEnv(config, Map.of("AIWAF_VERIFY_CRAWLERS", "false"));
        assertFalse(config.verifyCrawlers);
        assertEquals(Set.of("ai_search", "ai_assistant"), config.allowedBots);
        AiwafConfigCompatCore.applyEnv(config, Map.of("AIWAF_ALLOWED_BOTS", "gptbot, seo"));
        assertEquals(Set.of("gptbot", "seo"), config.allowedBots);
        AiwafConfigCompatCore.applyEnv(config, Map.of("AIWAF_ALLOWED_BOTS", ""));
        assertEquals(Set.of(), config.allowedBots);
    }

    @Test
    void registry_gives_the_shared_answers() throws Exception {
        for (JsonNode test : shared()) {
            List<String> allowed = new ArrayList<>();
            test.get("allowed").forEach(name -> allowed.add(name.asText()));
            BotRegistryCore.Match found = BotRegistryCore.identify(test.get("user_agent").asText(), test.get("ip").asText(), allowed);
            assertEquals(test.get("bot").asText(null), found == null ? null : found.id(), test.toString());
            assertEquals(test.get("category").asText(null), found == null ? null : found.category(), test.toString());
            assertEquals(test.get("status").asText(null),
                    found == null ? null : found.status().name().toLowerCase(java.util.Locale.ROOT), test.toString());
        }
    }

    @Test
    void listed_bots_pass_by_address_when_allowed() throws Exception {
        CrawlerVerificationCore.setResolver((ip, domains) -> { throw new AssertionError("looked up " + ip); });
        AiwafConfig config = new AiwafConfig();
        config.headerValidationEnabled = true;
        String searchbot = "Mozilla/5.0 (compatible; OAI-SearchBot/1.0; +https://openai.com/searchbot)";
        String gptbot = "Mozilla/5.0 (compatible; GPTBot/1.2; +https://openai.com/gptbot)";
        AiwafEngine engine = new AiwafEngine(config);
        assertTrue(engine.evaluate(req(listed("googlebot"), Map.of("User-Agent", GOOGLEBOT))).allowed());
        assertTrue(engine.evaluate(req(listed("oai-searchbot"), Map.of("User-Agent", searchbot))).allowed());
        // No DNS names to settle it: the ordinary checks refuse anything calling itself a bot.
        assertFalse(engine.evaluate(req("8.8.4.4", Map.of("User-Agent", searchbot))).allowed());
        assertFalse(engine.evaluate(req(listed("gptbot"), Map.of("User-Agent", gptbot))).allowed());
        config.allowedBots = Set.of("GPTBot");
        assertTrue(new AiwafEngine(config).evaluate(req(listed("gptbot"), Map.of("User-Agent", gptbot))).allowed());
    }

    private static JsonNode shared() throws Exception {
        return new ObjectMapper().readTree(Path.of("../tests/fixtures/bot_registry_cases.json").toFile()).get("cases");
    }

    private static String listed(String bot) throws Exception {
        for (JsonNode test : shared()) {
            if (bot.equals(test.get("bot").asText(null)) && test.get("status").asText().equals("verified")) return test.get("ip").asText();
        }
        throw new AssertionError(bot);
    }

    private static Map<String, String> browser() {
        Map<String, String> headers = new HashMap<>();
        headers.put("Accept", "text/html,application/xhtml+xml");
        headers.put("Accept-Language", "en-US,en;q=0.9");
        headers.put("Accept-Encoding", "gzip, deflate, br");
        headers.put("Connection", "keep-alive");
        return headers;
    }

    private static AiwafRequest req(String ip, Map<String, String> headers) {
        return new AiwafRequest("GET", "/docs", ip, "US", headers, Map.of(), System.currentTimeMillis(), Set.of());
    }
}
