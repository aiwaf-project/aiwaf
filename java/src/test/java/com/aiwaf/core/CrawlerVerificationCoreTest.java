package com.aiwaf.core;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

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
    private static final String GOOGLEBOT = "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)";

    @AfterEach
    void restore() {
        CrawlerVerificationCore.setResolver(null);
    }

    @Test
    void search_crawlers_pass_only_when_dns_confirms_them() {
        List<String> looked = new ArrayList<>();
        CrawlerVerificationCore.setResolver((ip, domains) -> {
            looked.add(ip);
            return ip.equals("66.249.66.1") && domains.contains(".googlebot.com");
        });
        AiwafConfig config = new AiwafConfig();
        config.privateIpsExempted = false;
        config.headerValidationEnabled = true;
        AiwafEngine engine = new AiwafEngine(config);

        // Confirmed: the header checks are skipped, though it sends only a User-Agent.
        assertTrue(engine.evaluate(req("66.249.66.1", Map.of("User-Agent", GOOGLEBOT))).allowed());
        AiwafDecision fake = engine.evaluate(req("203.0.113.7", Map.of("User-Agent", GOOGLEBOT, "Accept", "*/*")));
        assertEquals(403, fake.statusCode());
        assertEquals(CrawlerVerificationCore.UNVERIFIED_CRAWLER_REASON, fake.reason());
        // Cached for a day; private addresses are never looked up.
        engine.evaluate(req("66.249.66.1", Map.of("User-Agent", GOOGLEBOT)));
        assertFalse(CrawlerVerificationCore.isVerifiedCrawler(GOOGLEBOT, "10.0.0.1"));
        assertEquals(List.of("66.249.66.1", "203.0.113.7"), looked);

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
    void setting_loads_from_config_and_environment() {
        AiwafConfig config = new AiwafConfig();
        assertTrue(config.verifyCrawlers);
        AiwafConfigCompatCore.applyEnv(config, Map.of("AIWAF_VERIFY_CRAWLERS", "false"));
        assertFalse(config.verifyCrawlers);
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
