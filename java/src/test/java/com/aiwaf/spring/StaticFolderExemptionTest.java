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
        context.setServletContext(servletContext(""));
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
            MockMvc mvc = dispatched(context, config);
            String attack = "1' UNION SELECT password FROM users--";
            assertEquals(404, mvc.perform(get("/public/app.js").param("id", attack)).andReturn().getResponse().getStatus());
            // Under the folder, but the container sends it to another servlet (*.jsp to the JSP servlet).
            assertEquals(403, mvc.perform(get("/public/report.jsp").param("id", attack)
                    .with(mapping("jsp", jakarta.servlet.http.MappingMatch.EXTENSION))).andReturn().getResponse().getStatus());
            assertEquals(403, mvc.perform(get("/users/a.js").param("id", attack)).andReturn().getResponse().getStatus());

            AiwafConfig off = config();
            off.exemptStaticFolders = false;
            MockMvc checked = dispatched(context, off);
            assertEquals(403, checked.perform(get("/public/app.js").param("id", attack)).andReturn().getResponse().getStatus());
        }
    }

    @Configuration
    @EnableWebMvc
    static class BootLayout implements WebMvcConfigurer {
        @Override
        public void addResourceHandlers(ResourceHandlerRegistry registry) {
            // Spring Boot's default: classpath:/static/ served at /**.
            registry.addResourceHandler("/**").addResourceLocations("classpath:/aiwaf-static-test/");
        }

        @RestController
        static class Pages {
            @org.springframework.web.bind.annotation.PostMapping("/css/owned.css")
            public String owned() { return "app"; }
        }
    }

    @Test
    void files_of_a_root_resource_handler_skip_checks_and_nothing_else_does() throws Exception {
        try (AnnotationConfigWebApplicationContext context = new AnnotationConfigWebApplicationContext()) {
            context.setServletContext(servletContext(""));
            context.register(BootLayout.class, BootLayout.Pages.class);
            context.refresh();
            MockMvc mvc = dispatched(context, config());
            String attack = "1' UNION SELECT password FROM users--";
            assertEquals(200, mvc.perform(get("/css/app.css").param("id", attack)).andReturn().getResponse().getStatus());
            // Not a file, another case, a dot segment, or a path a controller answers for some method.
            assertEquals(403, mvc.perform(get("/css/missing.css").param("id", attack)).andReturn().getResponse().getStatus());
            assertEquals(403, mvc.perform(get("/CSS/app.css").param("id", attack)).andReturn().getResponse().getStatus());
            assertEquals(403, mvc.perform(get("/css/../css/app.css").param("id", attack)).andReturn().getResponse().getStatus());
            assertEquals(403, mvc.perform(get("/css/owned.css").param("id", attack)).andReturn().getResponse().getStatus());
            assertEquals(403, mvc.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders
                    .post("/css/app.css").param("id", attack)).andReturn().getResponse().getStatus());
            // The same file sent to another servlet (*.jsp to the JSP servlet) runs that servlet.
            assertEquals(403, mvc.perform(get("/css/app.css").param("id", attack)
                    .with(mapping("jsp", jakarta.servlet.http.MappingMatch.EXTENSION))).andReturn().getResponse().getStatus());

            AiwafConfig off = config();
            off.exemptStaticFolders = false;
            MockMvc checked = dispatched(context, off);
            assertEquals(403, checked.perform(get("/css/app.css").param("id", attack)).andReturn().getResponse().getStatus());
        }
    }

    @Configuration
    @EnableWebMvc
    static class WarLayout implements WebMvcConfigurer {
        @Override
        public void configureDefaultServletHandling(
                org.springframework.web.servlet.config.annotation.DefaultServletHandlerConfigurer configurer) {
            configurer.enable();
        }

        @RestController
        static class Pages {
            @org.springframework.web.bind.annotation.PostMapping("/css/owned.css")
            public String owned() { return "app"; }
        }
    }

    @Test
    void files_the_default_servlet_serves_skip_checks_and_nothing_else_does() throws Exception {
        try (AnnotationConfigWebApplicationContext context = new AnnotationConfigWebApplicationContext()) {
            // The WAR's own files (src/main/webapp).
            context.setServletContext(servletContext("classpath:aiwaf-static-test"));
            context.register(WarLayout.class, WarLayout.Pages.class);
            context.refresh();
            MockMvc mvc = dispatched(context, config());
            String attack = "1' UNION SELECT password FROM users--";
            assertEquals(200, mvc.perform(get("/css/app.css").param("id", attack)).andReturn().getResponse().getStatus());
            assertEquals(403, mvc.perform(get("/css/missing.css").param("id", attack)).andReturn().getResponse().getStatus());
            assertEquals(403, mvc.perform(get("/WEB-INF/web.xml").param("id", attack)).andReturn().getResponse().getStatus());
            assertEquals(403, mvc.perform(get("/css/owned.css").param("id", attack)).andReturn().getResponse().getStatus());
            assertEquals(403, mvc.perform(get("/css/app.css").param("id", attack)
                    .with(mapping("jsp", jakarta.servlet.http.MappingMatch.EXTENSION))).andReturn().getResponse().getStatus());
        }
    }

    @Test
    void files_the_container_serves_beside_a_dispatcher_on_a_sub_path_are_exempt() {
        MockServletContext servletContext = servletContext("classpath:aiwaf-static-test");
        try (AnnotationConfigWebApplicationContext context = new AnnotationConfigWebApplicationContext()) {
            context.setServletContext(servletContext);
            context.register(Web.class);
            context.refresh();
            assertEquals(true, SpringPathManifest.rootResourceServes(context, served(servletContext, "/css/app.css", "default")));
            assertEquals(false, SpringPathManifest.rootResourceServes(context, served(servletContext, "/css/missing.css", "default")));
            assertEquals(false, SpringPathManifest.rootResourceServes(context, served(servletContext, "/WEB-INF/web.xml", "default")));
            // DispatcherServlet itself at "/": its own handlers decide.
            assertEquals(false, SpringPathManifest.rootResourceServes(context, served(servletContext, "/css/app.css", "dispatcher")));
        }
    }

    /** Servlets as a container registers them: "dispatcher" is Spring's, any other name the container's. */
    private static MockServletContext servletContext(String base) {
        return new MockServletContext(base) {
            @Override
            public jakarta.servlet.ServletRegistration getServletRegistration(String name) {
                String className = "dispatcher".equals(name) ? "org.springframework.web.servlet.DispatcherServlet"
                        : "jakarta.servlet.http.HttpServlet";
                return (jakarta.servlet.ServletRegistration) java.lang.reflect.Proxy.newProxyInstance(
                        getClass().getClassLoader(), new Class<?>[]{jakarta.servlet.ServletRegistration.class},
                        (proxy, method, args) -> "getClassName".equals(method.getName()) ? className : null);
            }
        };
    }

    private static org.springframework.test.web.servlet.request.RequestPostProcessor mapping(
            String servlet, jakarta.servlet.http.MappingMatch match) {
        return request -> {
            request.setHttpServletMapping(new org.springframework.mock.web.MockHttpServletMapping("", "/", servlet, match));
            return request;
        };
    }

    /** Requests the container sends to DispatcherServlet through its "/" mapping, unless a test says otherwise. */
    private static MockMvc dispatched(AnnotationConfigWebApplicationContext context, AiwafConfig config) {
        return MockMvcBuilders.webAppContextSetup(context)
                .defaultRequest(get("/").with(mapping("dispatcher", jakarta.servlet.http.MappingMatch.DEFAULT)))
                .addFilters(new AiwafFilter(new AiwafEngine(config), context)).build();
    }

    private static org.springframework.mock.web.MockHttpServletRequest served(
            MockServletContext servletContext, String uri, String servlet) {
        org.springframework.mock.web.MockHttpServletRequest request =
                new org.springframework.mock.web.MockHttpServletRequest(servletContext, "GET", uri);
        request.setHttpServletMapping(new org.springframework.mock.web.MockHttpServletMapping(
                "", "/", servlet, jakarta.servlet.http.MappingMatch.DEFAULT));
        return request;
    }
}
