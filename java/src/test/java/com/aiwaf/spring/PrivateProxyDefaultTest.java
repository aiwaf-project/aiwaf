package com.aiwaf.spring;

import com.aiwaf.core.AiwafConfig;
import com.aiwaf.core.AiwafEngine;
import org.junit.jupiter.api.Test;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/** Behind a proxy on a private network, the default settings still check the real client. */
class PrivateProxyDefaultTest {
    @RestController
    static class Search {
        @GetMapping("/search")
        public String search(@RequestParam("q") String q) { return "ok"; }
    }

    @Test
    void a_private_network_proxy_does_not_exempt_its_clients() throws Exception {
        Search search = new Search();
        MockMvc mvc = MockMvcBuilders.standaloneSetup(search)
                .addFilters(new AiwafFilter(new AiwafEngine(new AiwafConfig()), search)).build();
        for (String proxy : new String[]{"10.0.0.5", "172.18.0.2", "192.168.1.10", "fd00::5"}) {
            mvc.perform(get("/search").param("q", "1' UNION SELECT password FROM users--")
                            .header("User-Agent", "sqlmap/1.7").header("X-Forwarded-For", "203.0.113.9")
                            .with(request -> { request.setRemoteAddr(proxy); return request; }))
                    .andExpect(status().isForbidden());
        }
    }
}
