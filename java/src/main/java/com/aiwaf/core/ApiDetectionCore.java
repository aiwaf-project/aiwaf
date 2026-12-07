package com.aiwaf.core;

import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Set;

public class ApiDetectionCore {

    public static ApiDetection detectApiEndpoint(Method method, Class<?> controllerClass, String path) {
        int score = 0;
        int formScore = 0;
        List<String> signals = new ArrayList<>();
        List<String> formSignals = new ArrayList<>();
        boolean requestBody = false;
        String payloadType = "";

        String pathLower = path != null ? path.toLowerCase(Locale.ROOT) : "";

        if (pathLower.startsWith("/api/") || pathLower.startsWith("/v1/") || pathLower.startsWith("/v2/") || pathLower.contains("/api/")) {
            score += 30;
            signals.add("path:/api");
        }
        if (pathLower.endsWith("/graphql") || pathLower.endsWith("/graphql/") || pathLower.endsWith("/token") || pathLower.endsWith("/token/")) {
            score += 30;
            signals.add("path:graphql_or_token");
        }
        if (pathLower.contains("/webhook") || pathLower.contains("/callback")) {
            score += 25;
            signals.add("path:webhook");
        }

        if (controllerClass != null) {
            if (hasAnnotation(controllerClass, "org.springframework.web.bind.annotation.RestController")) {
                score += 50;
                signals.add("class:@RestController");
                payloadType = "json";
            }
            if (hasAnnotation(controllerClass, "org.springframework.stereotype.Controller") && !hasAnnotation(controllerClass, "org.springframework.web.bind.annotation.RestController")) {
                formScore += 30;
                formSignals.add("class:@Controller");
            }
        }

        if (method != null) {
            if (hasAnnotation(method, "org.springframework.web.bind.annotation.ResponseBody")) {
                score += 40;
                signals.add("method:@ResponseBody");
                payloadType = "json";
            }

            // Check return type
            Class<?> returnType = method.getReturnType();
            if (returnType.getName().equals("org.springframework.http.ResponseEntity") ||
                returnType.getName().equals("java.util.Map") ||
                returnType.getName().equals("java.util.List")) {
                score += 40;
                signals.add("return_annotation:" + returnType.getSimpleName());
            } else if (returnType.getName().equals("java.lang.String") ||
                       returnType.getName().equals("org.springframework.web.servlet.ModelAndView")) {
                if (formScore > 0) { // Only count as form if it's a @Controller
                    formScore += 40;
                    formSignals.add("return_annotation:" + returnType.getSimpleName());
                }
            }

            // Check parameters
            for (java.lang.reflect.Parameter param : method.getParameters()) {
                if (hasAnnotation(param, "org.springframework.web.bind.annotation.RequestBody")) {
                    score += 50;
                    signals.add("param:@RequestBody");
                    requestBody = true;
                    payloadType = "json";
                }
                if (hasAnnotation(param, "org.springframework.web.bind.annotation.ModelAttribute")) {
                    formScore += 45;
                    formSignals.add("param:@ModelAttribute");
                    requestBody = true;
                    payloadType = "form";
                }
            }
        }

        boolean isForm = formScore >= 50 && formScore >= score;
        boolean isApi = score >= 50 && !isForm;

        double confidence = Math.min(0.99, score / 100.0);
        double formConfidence = Math.min(0.99, formScore / 100.0);
        String responseType = "";

        if (isApi) {
            responseType = "json";
        } else if (isForm) {
            responseType = score > 0 ? "mixed" : "html";
        }

        // The request body's type: the mapping's consumes (the method's, else the class's) when it
        // declares one, else the parameters that bind the body. A JSON response (@RestController,
        // @ResponseBody) says nothing about what the request sends.
        payloadType = requestPayload(method, controllerClass);
        return new ApiDetection(isApi, responseType, payloadType, confidence, signals, requestBody, formConfidence, formSignals);
    }

    static String requestPayload(Method method, Class<?> controllerClass) {
        if (method == null) return "";
        String consumes = consumesKind(method.getAnnotations());
        if (consumes == null && controllerClass != null) consumes = consumesKind(controllerClass.getAnnotations());
        if (consumes != null) return consumes;
        boolean json = false;
        boolean form = false;
        boolean formParameter = false;
        boolean bodyMethod = bodyMethod(method.getAnnotations());
        for (java.lang.reflect.Parameter param : method.getParameters()) {
            if (hasAnnotation(param, "org.springframework.web.bind.annotation.RequestBody")) json = true;
            if (hasAnnotation(param, "org.springframework.web.bind.annotation.ModelAttribute")
                    || hasAnnotation(param, "org.springframework.web.bind.annotation.RequestPart")) form = true;
            if (bodyMethod && hasAnnotation(param, "org.springframework.web.bind.annotation.RequestParam")) formParameter = true;
        }
        if (json && form) return "";
        if (json) return "json";
        return form || formParameter ? "form" : "";
    }

    /** "json", "form", "" for several or other media types, or null when no mapping declares consumes. */
    static String consumesKind(java.lang.annotation.Annotation[] annotations) {
        for (java.lang.annotation.Annotation annotation : annotations) {
            String type = annotation.annotationType().getName();
            if (!type.startsWith("org.springframework.web.bind.annotation.") || !type.endsWith("Mapping")) continue;
            String[] values;
            try {
                values = (String[]) annotation.annotationType().getMethod("consumes").invoke(annotation);
            } catch (ReflectiveOperationException | ClassCastException e) {
                continue;
            }
            if (values == null || values.length == 0) continue;
            java.util.Set<String> kinds = new java.util.TreeSet<>();
            for (String value : values) {
                String text = value.toLowerCase(Locale.ROOT);
                if (text.contains("json")) kinds.add("json");
                else if (text.contains("x-www-form-urlencoded") || text.contains("multipart/")) kinds.add("form");
                else kinds.add("other");
            }
            return kinds.size() == 1 && !kinds.contains("other") ? kinds.iterator().next() : "";
        }
        return null;
    }

    private static boolean bodyMethod(java.lang.annotation.Annotation[] annotations) {
        for (java.lang.annotation.Annotation annotation : annotations) {
            String simple = annotation.annotationType().getSimpleName();
            if (Set.of("PostMapping", "PutMapping", "PatchMapping").contains(simple)) return true;
            if (simple.equals("RequestMapping")) {
                try {
                    Object[] verbs = (Object[]) annotation.annotationType().getMethod("method").invoke(annotation);
                    if (verbs.length == 0) return true;
                    for (Object verb : verbs) if (Set.of("POST", "PUT", "PATCH").contains(String.valueOf(verb))) return true;
                } catch (ReflectiveOperationException | ClassCastException e) {
                    return false;
                }
            }
        }
        return false;
    }

    private static boolean hasAnnotation(java.lang.reflect.AnnotatedElement element, String annotationName) {
        for (java.lang.annotation.Annotation a : element.getAnnotations()) {
            if (a.annotationType().getName().equals(annotationName)) {
                return true;
            }
        }
        return false;
    }
}
