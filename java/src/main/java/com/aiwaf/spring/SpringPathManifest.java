package com.aiwaf.spring;

import com.aiwaf.core.PathManifestCore;
import org.springframework.context.ApplicationContext;
import org.springframework.context.ConfigurableApplicationContext;
import org.springframework.context.annotation.AnnotationConfigApplicationContext;
import org.springframework.web.bind.annotation.RequestMethod;
import org.springframework.web.method.HandlerMethod;
import org.springframework.web.servlet.mvc.method.RequestMappingInfo;
import org.springframework.web.servlet.mvc.method.annotation.RequestMappingHandlerMapping;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

/** Live Spring application route discovery for the Java equivalent of {@code aiwaf init}. */
public final class SpringPathManifest {
    private SpringPathManifest() {}

    public static List<PathManifestCore.RouteInfo> discoverRoutes(ApplicationContext context) {
        return discoverHandlerRoutes(context).stream()
                .map(route -> new PathManifestCore.RouteInfo(
                        route.path(), route.httpMethods(), route.handler().getBeanType(), route.handler().getMethod()))
                .toList();
    }

    /**
     * The folders static resource handlers serve (Spring Boot's {@code /webjars/**}, a
     * {@code spring.mvc.static-path-pattern}, an {@code addResourceHandlers} mapping), as
     * {@code /webjars/}, under {@code contextPath}. A handler on {@code /**} is left out, as is a
     * folder that a controller route also sits under: only there does every request get a file.
     */
    public static java.util.Set<String> staticPathPrefixes(ApplicationContext context, String contextPath,
                                                           List<MappedRoute> routes) {
        return staticPathPrefixes(context, contextPath, routes, null);
    }

    /**
     * As above; given a live request, each folder is also kept only if, of all the app's handler
     * mappings in the order DispatcherServlet tries them, the first to answer a path under it is
     * the resource handler: functional routes (RouterFunctionMapping) and view controllers come
     * first and would answer there instead.
     */
    public static java.util.Set<String> staticPathPrefixes(ApplicationContext context,
                                                           jakarta.servlet.http.HttpServletRequest request,
                                                           List<MappedRoute> routes) {
        return staticPathPrefixes(context, request.getContextPath(), routes, request);
    }

    private static java.util.Set<String> staticPathPrefixes(ApplicationContext context, String contextPath,
                                                            List<MappedRoute> routes,
                                                            jakarta.servlet.http.HttpServletRequest request) {
        java.util.Set<String> prefixes = new java.util.TreeSet<>();
        if (context == null) return prefixes;
        String base = contextPath == null ? "" : contextPath.replaceAll("/+$", "");
        // Every other route of the app, read from its patterns whatever the method or headers:
        // annotated controllers, functional routes, and URL-mapped handlers such as view controllers.
        List<String> others = new ArrayList<>();
        routes.forEach(route -> others.add(route.path()));
        others.addAll(functionalRoutePatterns(context));
        for (org.springframework.web.servlet.handler.AbstractUrlHandlerMapping mapping
                : context.getBeansOfType(org.springframework.web.servlet.handler.AbstractUrlHandlerMapping.class).values()) {
            mapping.getHandlerMap().forEach((pattern, handler) -> {
                if (!(handler instanceof org.springframework.web.servlet.resource.ResourceHttpRequestHandler)) others.add(pattern);
            });
        }
        for (org.springframework.web.servlet.handler.AbstractUrlHandlerMapping mapping
                : context.getBeansOfType(org.springframework.web.servlet.handler.AbstractUrlHandlerMapping.class).values()) {
            for (Map.Entry<String, Object> entry : mapping.getHandlerMap().entrySet()) {
                if (!(entry.getValue() instanceof org.springframework.web.servlet.resource.ResourceHttpRequestHandler)) continue;
                String pattern = entry.getKey();
                if (!pattern.endsWith("/**")) continue;
                String folder = pattern.substring(0, pattern.length() - 2);
                if (!folder.startsWith("/") || folder.equals("/") || folder.matches(".*[*?{].*")) continue;
                // Controller and functional mappings win over resource handlers, so a folder another
                // route could match ({var}, *, ** or {*rest} segments included) isn't exempt.
                boolean shared = others.stream().anyMatch(other -> mayMatchUnder(other, folder));
                if (!shared && (request == null || resourceHandlerAnswers(context, request, base + folder + "aiwaf-probe"))) {
                    prefixes.add(base + folder);
                }
            }
        }
        return prefixes;
    }

    /**
     * True if the controller pattern {@code routePath} could match the folder {@code folder} (ending
     * in /) or a path under it: each of the folder's segments meets a literal equal to it or a
     * segment with a variable or wildcard, and a {@code **} or {@code {*rest}} segment matches all.
     */
    static boolean mayMatchUnder(String routePath, String folder) {
        String[] route = PathManifestCore.normalizePath(routePath).substring(1).split("/", -1);
        String[] dir = PathManifestCore.normalizePath(folder).substring(1).split("/", -1);
        for (int i = 0; i < dir.length; i++) {
            if (i >= route.length) return false;
            String segment = route[i];
            if (segment.equals("**") || segment.startsWith("{*")) return true;
            if (!segment.equals(dir[i]) && !segment.matches(".*[*?{].*")) return false;
        }
        // A pattern ending at the folder only matches the folder itself, which isn't exempt, unless
        // it is that very path.
        return route.length > dir.length || java.util.Arrays.equals(route, dir);
    }

    /**
     * The path patterns of the app's functional routes (RouterFunction beans), nested prefixes
     * joined. A route whose paths can't be read (no path predicate, a negated or unknown one) is
     * given {@code /**}, as it may answer anywhere.
     */
    static List<String> functionalRoutePatterns(ApplicationContext context) {
        List<String> out = new ArrayList<>();
        for (org.springframework.web.servlet.function.support.RouterFunctionMapping mapping
                : context.getBeansOfType(org.springframework.web.servlet.function.support.RouterFunctionMapping.class).values()) {
            org.springframework.web.servlet.function.RouterFunction<?> function = mapping.getRouterFunction();
            if (function == null) continue;
            java.util.Deque<List<String>> nested = new java.util.ArrayDeque<>();
            nested.push(List.of(""));
            function.accept(new org.springframework.web.servlet.function.RouterFunctions.Visitor() {
                @Override public void startNested(org.springframework.web.servlet.function.RequestPredicate predicate) {
                    nested.push(joinPaths(nested.peek(), predicatePaths(predicate)));
                }
                @Override public void endNested(org.springframework.web.servlet.function.RequestPredicate predicate) {
                    nested.pop();
                }
                @Override public void route(org.springframework.web.servlet.function.RequestPredicate predicate,
                                            org.springframework.web.servlet.function.HandlerFunction<?> handler) {
                    out.addAll(joinPaths(nested.peek(), predicatePaths(predicate)));
                }
                @Override public void resources(java.util.function.Function<org.springframework.web.servlet.function.ServerRequest,
                        java.util.Optional<org.springframework.core.io.Resource>> lookup) {
                    // Files only.
                }
                @Override public void attributes(Map<String, Object> attributes) {}
                @Override public void unknown(org.springframework.web.servlet.function.RouterFunction<?> routerFunction) {
                    out.add("/**");
                }
            });
        }
        return out;
    }

    private static List<String> joinPaths(List<String> prefixes, List<String> paths) {
        List<String> out = new ArrayList<>();
        for (String prefix : prefixes) {
            for (String path : paths) {
                out.add(prefix.replaceAll("/+$", "") + (path.startsWith("/") ? path : "/" + path));
            }
        }
        return out;
    }

    /** The paths a request predicate can match, or {@code /**} when they can't be read from it. */
    private static List<String> predicatePaths(org.springframework.web.servlet.function.RequestPredicate predicate) {
        List<String> paths = new ArrayList<>();
        boolean[] anywhere = {false};
        int[] negated = {0};
        predicate.accept(new org.springframework.web.servlet.function.RequestPredicates.Visitor() {
            @Override public void method(java.util.Set<org.springframework.http.HttpMethod> methods) {}
            @Override public void path(String pattern) {
                if (negated[0] > 0) anywhere[0] = true; else paths.add(pattern);
            }
            @Override public void pathExtension(String extension) {}
            @Override public void header(String name, String value) {}
            @Override public void param(String name, String value) {}
            @Override public void version(String version) {}
            @Override public void startAnd() {}
            @Override public void and() {}
            @Override public void endAnd() {}
            @Override public void startOr() {}
            @Override public void or() {}
            @Override public void endOr() {}
            @Override public void startNegate() { negated[0]++; }
            @Override public void endNegate() { negated[0]--; }
            @Override public void unknown(org.springframework.web.servlet.function.RequestPredicate unknown) {
                anywhere[0] = true;
            }
        });
        return anywhere[0] || paths.isEmpty() ? List.of("/**") : paths;
    }

    /** A file of the web application itself (src/main/webapp), outside WEB-INF and META-INF. */
    private static boolean webappFile(jakarta.servlet.ServletContext servletContext, String path) {
        try {
            return servletContext != null && servletContext.getResource(path) != null;
        } catch (java.net.MalformedURLException | RuntimeException e) {
            return false;
        }
    }

    /**
     * True if the request goes to the container's default servlet (mapped at "/") and that servlet
     * isn't a DispatcherServlet: DispatcherServlet sits on a sub-path, and the container serves the
     * WAR's files itself.
     */
    private static boolean containerDefaultServlet(jakarta.servlet.http.HttpServletRequest request) {
        return Boolean.FALSE.equals(defaultServletIsSpring(request));
    }

    /**
     * True if the container sends the request to a DispatcherServlet (a FrameworkServlet), whatever
     * its mapping: the servlet whose handlers the static folders were checked against. A *.jsp page
     * or a servlet of its own mapped under a folder runs that servlet instead.
     */
    public static boolean reachesFrameworkServlet(jakarta.servlet.http.HttpServletRequest request) {
        try {
            jakarta.servlet.http.HttpServletMapping mapping = request.getHttpServletMapping();
            return mapping != null && Boolean.TRUE.equals(servletIsSpring(request, mapping.getServletName()));
        } catch (RuntimeException e) {
            return false;
        }
    }

    /** True if the request goes through a DispatcherServlet (a FrameworkServlet) mapped at "/". */
    private static boolean dispatcherDefault(jakarta.servlet.http.HttpServletRequest request) {
        return Boolean.TRUE.equals(defaultServletIsSpring(request));
    }

    /**
     * For a request the container sends through the "/" mapping: whether that servlet is a
     * FrameworkServlet. Null for any other mapping, or when the servlet can't be told.
     */
    private static Boolean defaultServletIsSpring(jakarta.servlet.http.HttpServletRequest request) {
        try {
            jakarta.servlet.http.HttpServletMapping mapping = request.getHttpServletMapping();
            if (mapping == null || mapping.getMappingMatch() != jakarta.servlet.http.MappingMatch.DEFAULT) return null;
            return servletIsSpring(request, mapping.getServletName());
        } catch (RuntimeException e) {
            return null;
        }
    }

    /** Whether the named servlet is a FrameworkServlet; null when it can't be told. */
    private static Boolean servletIsSpring(jakarta.servlet.http.HttpServletRequest request, String name) {
        try {
            jakarta.servlet.ServletRegistration registration =
                    request.getServletContext().getServletRegistration(name);
            if (registration == null || registration.getClassName() == null) return null;
            Class<?> servlet = Class.forName(registration.getClassName(), false,
                    Thread.currentThread().getContextClassLoader());
            return org.springframework.web.servlet.FrameworkServlet.class.isAssignableFrom(servlet);
        } catch (ClassNotFoundException | LinkageError | RuntimeException e) {
            return null;
        }
    }

    private static final List<String> PROBE_METHODS = List.of("GET", "POST", "PUT", "PATCH", "DELETE");

    /** Plain path segments: no encoding, matrix parameters, dot segments or hidden names. */
    private static final java.util.regex.Pattern PLAIN_PATH =
            java.util.regex.Pattern.compile("(/[A-Za-z0-9_\\-][A-Za-z0-9._\\-]*)+");

    /**
     * True if a GET or HEAD request is for a file a resource handler mapped at {@code /**} (Spring
     * Boot's classpath:/static/ and the like) holds, and that handler is the one to answer the path
     * for every method. That folder is the whole site, so it can't be exempt by prefix.
     */
    public static boolean rootResourceServes(ApplicationContext context, jakarta.servlet.http.HttpServletRequest request) {
        if (context == null || !("GET".equals(request.getMethod()) || "HEAD".equals(request.getMethod()))) return false;
        String uri = request.getRequestURI();
        String base = request.getContextPath() == null ? "" : request.getContextPath();
        if (uri == null || !uri.startsWith(base)) return false;
        String path = uri.substring(base.length());
        if (!PLAIN_PATH.matcher(path).matches()) return false;
        String first = path.substring(1).split("/", 2)[0].toUpperCase(java.util.Locale.ROOT);
        if (first.equals("WEB-INF") || first.equals("META-INF")) return false;
        jakarta.servlet.ServletContext servletContext = request.getServletContext();
        if (containerDefaultServlet(request) && webappFile(servletContext, path)) return true;
        // The handlers below are DispatcherServlet's: only a request the container sends it through
        // its "/" mapping. A *.jsp request goes to the JSP servlet, and a path or exact mapping to
        // its own servlet, though the same file is there.
        if (!dispatcherDefault(request)) return false;
        boolean held = false;
        for (org.springframework.web.servlet.handler.AbstractUrlHandlerMapping mapping
                : context.getBeansOfType(org.springframework.web.servlet.handler.AbstractUrlHandlerMapping.class).values()) {
            Object root = mapping.getHandlerMap().get("/**");
            // configureDefaultServletHandling(): the container's default servlet serves the WAR's files.
            if (root instanceof org.springframework.web.servlet.resource.DefaultServletHttpRequestHandler
                    && webappFile(servletContext, path)) {
                held = true;
                break;
            }
            if (!(root instanceof org.springframework.web.servlet.resource.ResourceHttpRequestHandler handler)) continue;
            for (org.springframework.core.io.Resource location : handler.getLocations()) {
                try {
                    org.springframework.core.io.Resource file = location.createRelative(path.substring(1));
                    if (file.exists() && file.isReadable()) {
                        held = true;
                        break;
                    }
                } catch (java.io.IOException | RuntimeException e) {
                    // Not a file of this location.
                }
            }
            if (held) break;
        }
        return held && resourceHandlerAnswers(context, request, uri);
    }

    /**
     * True if, for each method, the first handler mapping to answer {@code uri} gives a static
     * resource handler: a check for handler mappings whose routes can't be read (custom ones).
     */
    static boolean resourceHandlerAnswers(ApplicationContext context, jakarta.servlet.http.HttpServletRequest request,
                                          String uri) {
        List<org.springframework.web.servlet.HandlerMapping> mappings = new ArrayList<>(
                context.getBeansOfType(org.springframework.web.servlet.HandlerMapping.class).values());
        org.springframework.core.annotation.AnnotationAwareOrderComparator.sort(mappings);
        for (String method : PROBE_METHODS) {
            jakarta.servlet.http.HttpServletRequest probe = new ProbeRequest(request, uri, method);
            try {
                org.springframework.web.util.ServletRequestPathUtils.parseAndCache(probe);
                for (org.springframework.web.servlet.HandlerMapping mapping : mappings) {
                    org.springframework.web.servlet.HandlerExecutionChain chain = mapping.getHandler(probe);
                    if (chain != null) {
                        if (!(chain.getHandler() instanceof org.springframework.web.servlet.resource.ResourceHttpRequestHandler)
                                && !(chain.getHandler() instanceof org.springframework.web.servlet.resource.DefaultServletHttpRequestHandler)) {
                            return false;
                        }
                        break;
                    }
                }
            } catch (Exception e) {
                return false; // A mapping that fails on the path (a method mismatch, say) still owns it.
            }
        }
        return true;
    }

    /** A request for another path and method, with attributes of its own so the live request is left untouched. */
    private static final class ProbeRequest extends jakarta.servlet.http.HttpServletRequestWrapper {
        private final String uri;
        private final String method;
        private final Map<String, Object> attributes = new java.util.HashMap<>();

        ProbeRequest(jakarta.servlet.http.HttpServletRequest request, String uri, String method) {
            super(request);
            this.uri = uri;
            this.method = method;
        }

        @Override public String getMethod() { return method; }
        @Override public String getRequestURI() { return uri; }
        @Override public StringBuffer getRequestURL() { return new StringBuffer(uri); }
        @Override public String getQueryString() { return null; }
        @Override public String getServletPath() {
            String context = getContextPath();
            return uri.startsWith(context) ? uri.substring(context.length()) : uri;
        }
        @Override public String getPathInfo() { return null; }
        @Override public jakarta.servlet.http.HttpServletMapping getHttpServletMapping() {
            return new jakarta.servlet.http.HttpServletMapping() {
                @Override public String getMatchValue() { return ""; }
                @Override public String getPattern() { return "/"; }
                @Override public String getServletName() { return ""; }
                @Override public jakarta.servlet.http.MappingMatch getMappingMatch() {
                    return jakarta.servlet.http.MappingMatch.DEFAULT;
                }
            };
        }
        @Override public Object getAttribute(String name) { return attributes.get(name); }
        @Override public java.util.Enumeration<String> getAttributeNames() {
            return java.util.Collections.enumeration(attributes.keySet());
        }
        @Override public void setAttribute(String name, Object value) { attributes.put(name, value); }
        @Override public void removeAttribute(String name) { attributes.remove(name); }
    }

    /** Discover live mappings while retaining the real HandlerMethod for route annotations. */
    public static List<MappedRoute> discoverHandlerRoutes(ApplicationContext context) {
        if (context == null) throw new IllegalArgumentException("application context must not be null");
        List<MappedRoute> routes = new ArrayList<>();
        Map<String, RequestMappingHandlerMapping> mappings = context.getBeansOfType(RequestMappingHandlerMapping.class);
        for (RequestMappingHandlerMapping mapping : mappings.values()) {
            for (Map.Entry<RequestMappingInfo, HandlerMethod> entry : mapping.getHandlerMethods().entrySet()) {
                RequestMappingInfo info = entry.getKey();
                HandlerMethod handler = entry.getValue();
                List<String> methods = info.getMethodsCondition().getMethods().stream()
                        .map(RequestMethod::name)
                        .sorted()
                        .toList();
                if (methods.isEmpty()) methods = List.of("DELETE", "GET", "PATCH", "POST", "PUT");
                for (String path : info.getPatternValues()) {
                    routes.add(new MappedRoute(
                            PathManifestCore.normalizePath(path),
                            methods,
                            handler
                    ));
                }
            }
        }
        routes.sort(Comparator.comparing(MappedRoute::path)
                .thenComparing(route -> route.handler().getMethod().getName()));
        return routes;
    }

    public static Map<String, Object> generate(ApplicationContext context, String outputPath) {
        List<PathManifestCore.RouteInfo> routes = discoverRoutes(context);
        Map<String, Object> manifest = PathManifestCore.buildManifest("spring", routes);
        PathManifestCore.writeManifest(manifest, Path.of(
                outputPath == null || outputPath.isBlank() ? PathManifestCore.DEFAULT_MANIFEST_PATH : outputPath));
        return manifest;
    }

    /** A written manifest and the live routes it came from, whose handlers init reads by reflection. */
    public record Generated(Map<String, Object> manifest, List<PathManifestCore.RouteInfo> routes) {}

    /** Start, inspect, and close a Spring Boot or plain annotation application context. */
    public static Map<String, Object> launchAndGenerate(String applicationClassName, String outputPath, String... applicationArgs) {
        return launchAndGenerateWithRoutes(applicationClassName, outputPath, applicationArgs).manifest();
    }

    /** As launchAndGenerate, also returning the discovered routes. */
    public static Generated launchAndGenerateWithRoutes(String applicationClassName, String outputPath, String... applicationArgs) {
        List<PathManifestCore.RouteInfo> routes = launchAndDiscover(applicationClassName, applicationArgs);
        Map<String, Object> manifest = PathManifestCore.buildManifest("spring", routes);
        PathManifestCore.writeManifest(manifest, Path.of(
                outputPath == null || outputPath.isBlank() ? PathManifestCore.DEFAULT_MANIFEST_PATH : outputPath));
        return new Generated(manifest, routes);
    }

    /**
     * Start a Spring Boot or plain annotation application context, read its routes, and close it,
     * writing nothing. A Spring Boot web server listens on a free port meanwhile (server.port=0)
     * unless applicationArgs set one, so init works while the app, or anything else, holds its port.
     */
    public static List<PathManifestCore.RouteInfo> launchAndDiscover(String applicationClassName, String... applicationArgs) {
        if (applicationClassName == null || applicationClassName.isBlank()) {
            throw new IllegalArgumentException("--app requires a Spring application class");
        }
        ConfigurableApplicationContext context = null;
        try {
            Class<?> applicationClass = Class.forName(applicationClassName);
            context = launch(applicationClass, withFreePort(applicationArgs));
            return discoverRoutes(context);
        } catch (ClassNotFoundException ex) {
            throw new IllegalStateException("Spring application class not found: " + applicationClassName
                    + " (check the name and that the app's classes are on the classpath)", ex);
        } catch (ReflectiveOperationException ex) {
            Throwable cause = ex instanceof InvocationTargetException invocation && invocation.getCause() != null
                    ? invocation.getCause() : ex;
            throw new IllegalStateException("Could not initialize Spring application " + applicationClassName
                    + ": " + cause.getMessage(), cause);
        } finally {
            if (context != null) context.close();
        }
    }

    /** The arguments with --server.port=0 first, unless they already set the port. */
    static String[] withFreePort(String[] applicationArgs) {
        String[] given = applicationArgs == null ? new String[0] : applicationArgs;
        for (String arg : given) {
            if (arg != null && (arg.startsWith("--server.port=") || arg.equals("--server.port"))) return given;
        }
        String[] args = new String[given.length + 1];
        args[0] = "--server.port=0";
        System.arraycopy(given, 0, args, 1, given.length);
        return args;
    }

    private static ConfigurableApplicationContext launch(Class<?> applicationClass, String[] applicationArgs)
            throws ReflectiveOperationException {
        try {
            Class<?> springApplication = Class.forName("org.springframework.boot.SpringApplication");
            Method run = springApplication.getMethod("run", Class.class, String[].class);
            Object context = run.invoke(null, applicationClass, applicationArgs);
            if (!(context instanceof ConfigurableApplicationContext configurable)) {
                throw new IllegalStateException("SpringApplication.run did not return an application context");
            }
            return configurable;
        } catch (ClassNotFoundException ignored) {
            AnnotationConfigApplicationContext context = new AnnotationConfigApplicationContext();
            context.register(applicationClass);
            context.refresh();
            return context;
        }
    }

    public record MappedRoute(String path, List<String> httpMethods, HandlerMethod handler) {}
}
