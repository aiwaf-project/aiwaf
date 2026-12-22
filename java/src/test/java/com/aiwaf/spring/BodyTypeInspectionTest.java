package com.aiwaf.spring;

import com.aiwaf.core.AiwafConfig;
import com.aiwaf.core.AiwafEngine;
import org.junit.jupiter.api.Test;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RestController;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/** An endpoint taking the raw body accepts any type, so the type mustn't decide whether it's checked. */
class BodyTypeInspectionTest {
    @RestController
    static class Echo {
        @PostMapping("/echo")
        public String echo(@RequestBody String body) { return "got " + body.length(); }
    }

    private static MockMvc mvc() {
        AiwafConfig config = new AiwafConfig();
        config.headerValidationEnabled = false;
        config.privateIpsExempted = false;
        config.localhostExempted = false;
        config.rateLimitEnabled = false;
        Echo echo = new Echo();
        return MockMvcBuilders.standaloneSetup(echo).addFilters(new AiwafFilter(new AiwafEngine(config), echo)).build();
    }

    @Test
    void injections_are_found_whatever_multipart_type_the_body_claims() throws Exception {
        MockMvc mvc = mvc();
        String injection = "{\"q\":\"1' UNION SELECT password FROM users--\"}";
        for (String type : new String[]{"application/json", "text/plain", "multipart/mixed", "multipart/related; boundary=x"}) {
            mvc.perform(post("/echo").contentType(type).content(injection)).andExpect(status().isForbidden());
        }
        mvc.perform(post("/echo").contentType("multipart/mixed").content("plain words")).andExpect(status().isOk());
    }
}
