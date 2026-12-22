package com.aiwaf.spring;

import com.aiwaf.core.AiwafConfig;
import com.aiwaf.core.AiwafEngine;
import org.junit.jupiter.api.Test;
import org.springframework.context.annotation.Configuration;
import org.springframework.mock.web.MockServletContext;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.context.support.AnnotationConfigWebApplicationContext;
import org.springframework.web.servlet.config.annotation.EnableWebMvc;
import org.springframework.web.servlet.config.annotation.ResourceHandlerRegistry;
import org.springframework.web.servlet.config.annotation.WebMvcConfigurer;

import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;

/** The folders static resource handlers serve are exempt; a file extension elsewhere is not. */
class StaticFolderExemptionTest {
    @Configuration
    @EnableWebMvc
    static class Web implements WebMvcConfigurer {
        @Override
        public void addResourceHandlers(ResourceHandlerRegistry registry) {
            registry.addResourceHandler("/public/**").addResourceLocations("classpath:/nothing/");
            registry.addResourceHandler("/docs/**").addResourceLocations("classpath:/nothing/");
            registry.addResourceHandler("/**").addResourceLocations("classpath:/nothing/");
        }

        @RestController
        static class Pages {
            @GetMapping("/users/{name}")
            public String user(@PathVariable String name) { return name; }

            @GetMapping("/docs/admin")
            public String docsAdmin() { return "admin"; }
        }
    }

    private static AnnotationConfigWebApplicationContext context() {
        AnnotationConfigWebApplicationContext context = new AnnotationConfigWebApplicationContext();
        context.setServletContext(new MockServletContext());
        context.register(Web.class, Web.Pages.class);
        context.refresh();
        return context;
    }

    @Configuration
    @EnableWebMvc
    static class Functional implements WebMvcConfigurer {
        @Override
        public void addResourceHandlers(ResourceHandlerRegistry registry) {
            registry.addResourceHandler("/public/**").addResourceLocations("classpath:/nothing/");
            registry.addResourceHandler("/docs/**").addResourceLocations("classpath:/nothing/");
            registry.addResourceHandler("/img/**").addResourceLocations("classpath:/nothing/");
        }

        @Override
        public void addViewControllers(org.springframework.web.servlet.config.annotation.ViewControllerRegistry registry) {
            registry.addViewController("/img/gallery/{id}").setViewName("gallery");
        }

        @org.springframework.context.annotation.Bean
        org.springframework.web.servlet.function.RouterFunction<org.springframework.web.servlet.function.ServerResponse> spa() {
            // Neither matches a GET to a path one level under /public/.
            return org.springframework.web.servlet.function.RouterFunctions.route()
                    .POST("/{*path}", request -> org.springframework.web.servlet.function.ServerResponse.ok().body("form"))
                    .build();
        }

        @org.springframework.context.annotation.Bean
        org.springframework.web.servlet.function.RouterFunction<org.springframework.web.servlet.function.ServerResponse> admin() {
            return org.springframework.web.servlet.function.RouterFunctions.route()
                    .nest(org.springframework.web.servlet.function.RequestPredicates.path("/docs"), builder -> builder
                            .GET("/admin/**", request -> org.springframework.web.servlet.function.ServerResponse.ok().body("admin")))
                    .build();
        }
    }

    @Test
    void a_folder_a_functional_route_answers_under_is_not_exempt() {
        try (AnnotationConfigWebApplicationContext functional = new AnnotationConfigWebApplicationContext();
             AnnotationConfigWebApplicationContext plain = context()) {
            functional.setServletContext(new MockServletContext());
            functional.register(Functional.class);
            functional.refresh();
            org.springframework.mock.web.MockHttpServletRequest request =
                    new org.springframework.mock.web.MockHttpServletRequest("GET", "/app/users/a");
            request.setContextPath("/app");
            assertEquals(Set.of(), SpringPathManifest.staticPathPrefixes(functional, request,
                    SpringPathManifest.discoverHandlerRoutes(functional)));
            assertEquals(Set.of("/app/public/"), SpringPathManifest.staticPathPrefixes(plain, request,
                    SpringPathManifest.discoverHandlerRoutes(plain)));
            // The live request keeps its own attributes.
            org.junit.jupiter.api.Assertions.assertFalse(request.getAttributeNames().hasMoreElements());
        }
    }

    private static AiwafConfig config() {
        AiwafConfig config = new AiwafConfig();
        config.headerValidationEnabled = false;
        config.privateIpsExempted = false;
        config.localhostExempted = false;
        config.rateLimitEnabled = false;
        return config;
    }

    @Test
    void controller_patterns_that_could_match_under_a_folder_keep_it_checked() {
        for (String route : new String[]{"/{*path}", "/{section}/{file}", "/**", "/*/x", "/public", "/Public/a", "/p{n}/x"}) {
            org.junit.jupiter.api.Assertions.assertTrue(SpringPathManifest.mayMatchUnder(route, "/public/"), route);
        }
        for (String route : new String[]{"/users/{name}", "/", "/{id}", "/docs/**", "/publication/{x}"}) {
            org.junit.jupiter.api.Assertions.assertFalse(SpringPathManifest.mayMatchUnder(route, "/public/"), route);
        }
    }

    @Test
    void only_folders_that_answer_with_files_alone_are_found() {
        try (AnnotationConfigWebApplicationContext context = context()) {
            // /docs/ has a controller route under it, and /** covers every path: both are left out.
            assertEquals(Set.of("/app/public/"), SpringPathManifest.staticPathPrefixes(context, "/app",
                    SpringPathManifest.discoverHandlerRoutes(context)));
        }
    }

    @Test
    void requests_under_a_static_folder_skip_checks_and_extensions_elsewhere_do_not() throws Exception {
        try (AnnotationConfigWebApplicationContext context = context()) {
            AiwafConfig config = config();
            MockMvc mvc = MockMvcBuilders.webAppContextSetup(context)
                    .addFilters(new AiwafFilter(new AiwafEngine(config), context)).build();
            String attack = "1' UNION SELECT password FROM users--";
            assertEquals(404, mvc.perform(get("/public/app.js").param("id", attack)).andReturn().getResponse().getStatus());
            assertEquals(403, mvc.perform(get("/users/a.js").param("id", attack)).andReturn().getResponse().getStatus());

            AiwafConfig off = config();
            off.exemptStaticFolders = false;
            MockMvc checked = MockMvcBuilders.webAppContextSetup(context)
                    .addFilters(new AiwafFilter(new AiwafEngine(off), context)).build();
            assertEquals(403, checked.perform(get("/public/app.js").param("id", attack)).andReturn().getResponse().getStatus());
        }
    }
}
