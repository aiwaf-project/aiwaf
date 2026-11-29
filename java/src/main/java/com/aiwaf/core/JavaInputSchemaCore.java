package com.aiwaf.core;

import com.sun.source.tree.AnnotationTree;
import com.sun.source.tree.AssignmentTree;
import com.sun.source.tree.BinaryTree;
import com.sun.source.tree.ClassTree;
import com.sun.source.tree.CompilationUnitTree;
import com.sun.source.tree.ExpressionTree;
import com.sun.source.tree.IdentifierTree;
import com.sun.source.tree.LiteralTree;
import com.sun.source.tree.MemberSelectTree;
import com.sun.source.tree.MethodInvocationTree;
import com.sun.source.tree.MethodTree;
import com.sun.source.tree.NewArrayTree;
import com.sun.source.tree.ParameterizedTypeTree;
import com.sun.source.tree.ArrayTypeTree;
import com.sun.source.tree.Tree;
import com.sun.source.tree.VariableTree;
import com.sun.source.util.SourcePositions;
import com.sun.source.util.TreePath;
import com.sun.source.util.TreePathScanner;
import com.sun.source.util.TreeScanner;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * What each Spring or servlet handler reads from the query and body, with types, for the route
 * manifest. {@code init} saves these as each route's {@code inputs} (name to int, float, bool, uuid
 * or text) and {@code inputs_complete}: true only when every read was understood. Requests are
 * then reviewed against them: see {@link RouteSchemaCore}.
 *
 * <p>Anything not understood makes the list incomplete rather than guessed, and says why: the
 * request passed to a method that isn't followed ({@code helper}), the parameter map read or a
 * {@code Map} bound ({@code container_whole}), a key that isn't a constant ({@code dynamic_key}),
 * the raw body, query string or a multipart part read ({@code raw_body}), a body type that isn't in
 * the sources ({@code external_class}), a class with {@code @JsonAnySetter} ({@code model_fields}),
 * or {@code @InitBinder} and {@code @ModelAttribute} methods ({@code class_view}). Body classes
 * come from every scanned file, and the request is followed into static methods of other classes.
 */
public final class JavaInputSchemaCore {
    /** Why a handler's list is incomplete: a code from the shared list, a detail, and its line (0 when unknown). */
    public record Reason(String code, String detail, long line) {}

    /** One handler's inputs, labelled Class.method as the audit labels its findings. */
    /** nested: the keys inside object-valued inputs, from a body class's nested classes. */
    /**
     * locations: each name's type where the source says which location it's read from (a body
     * parsed with Jackson, a @RequestBody); unlocated: names read where it doesn't (getParameter()
     * and @RequestParam read the query string or form fields alike).
     */
    public record Inputs(String function, String file, Map<String, String> inputs, boolean complete, List<Reason> reasons,
                         Map<String, List<String>> nested, Map<String, Map<String, String>> locations, Set<String> unlocated,
                         List<Map<String, Object>> unknown, Map<String, String> unlocatedTypes, Set<String> unproven,
                         Set<String> parameterReads) {
        public Inputs(String function, String file, Map<String, String> inputs, boolean complete, List<Reason> reasons,
                      Map<String, List<String>> nested, Map<String, Map<String, String>> locations, Set<String> unlocated,
                      List<Map<String, Object>> unknown, Map<String, String> unlocatedTypes, Set<String> unproven) {
            this(function, file, inputs, complete, reasons, nested, locations, unlocated, unknown, unlocatedTypes, unproven, Set.of());
        }
        public Inputs(String function, String file, Map<String, String> inputs, boolean complete, List<Reason> reasons,
                      Map<String, List<String>> nested, Map<String, Map<String, String>> locations, Set<String> unlocated,
                      List<Map<String, Object>> unknown) {
            this(function, file, inputs, complete, reasons, nested, locations, unlocated, unknown, Map.of(), Set.of(), Set.of());
        }
        public Inputs(String function, String file, Map<String, String> inputs, boolean complete, List<Reason> reasons,
                      Map<String, List<String>> nested, Map<String, Map<String, String>> locations, Set<String> unlocated) {
            this(function, file, inputs, complete, reasons, nested, locations, unlocated, List.of(), Map.of(), Set.of());
        }
        public Inputs(String function, String file, Map<String, String> inputs, boolean complete) {
            this(function, file, inputs, complete, List.of());
        }

        public Inputs(String function, String file, Map<String, String> inputs, boolean complete, List<Reason> reasons) {
            this(function, file, inputs, complete, reasons, Map.of());
        }

        public Inputs(String function, String file, Map<String, String> inputs, boolean complete, List<Reason> reasons,
                      Map<String, List<String>> nested) {
            this(function, file, inputs, complete, reasons, nested, Map.of(), Set.of());
        }
    }

    /** A reason as the manifest and reports save it: code, detail and, when known, line. */
    public static Map<String, Object> asMap(Reason reason) {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("code", reason.code());
        out.put("detail", reason.detail());
        if (reason.line() > 0) out.put("line", reason.line());
        return out;
    }

    /** The reasons one handler's list is incomplete, with lines from the unit they're in. */
    private static final class Gaps {
        final List<Reason> reasons = new ArrayList<>();
        final List<Map<String, Object>> unknown = new ArrayList<>();
        // Keys inside inputs a body class parsed from the raw body gives (readValue(..., Dto.class)).
        final Map<String, List<String>> nested = new java.util.TreeMap<>();
        // Body reads' types, unlocated reads' types, and names read where the location isn't known.
        final Map<String, String> body = new LinkedHashMap<>();
        final Map<String, String> unlocatedTypes = new LinkedHashMap<>();
        final Set<String> unlocated = new java.util.TreeSet<>();
        final Set<String> unproven = new java.util.TreeSet<>();
        final Set<String> parameterReads = new java.util.TreeSet<>();
        final SourcePositions positions;

        Gaps(SourcePositions positions) {
            this.positions = positions;
        }

        void add(CompilationUnitTree unit, String code, String detail, Tree at) {
            long line = 0;
            if (positions != null && unit != null && at != null) {
                long start = positions.getStartPosition(unit, at);
                if (start >= 0) line = unit.getLineMap().getLineNumber(start);
            }
            Reason reason = new Reason(code, detail, line);
            if (!reasons.contains(reason)) reasons.add(reason);
        }
    }

    private static final Set<String> MAPPINGS = Set.of("DeleteMapping", "GetMapping", "PatchMapping", "PostMapping", "PutMapping", "RequestMapping");
    private static final Set<String> SERVLET_METHODS = Set.of("doGet", "doPost", "doPut", "doDelete", "doPatch", "service");
    private static final Set<String> REQUEST_TYPES = Set.of("HttpServletRequest", "ServletRequest");
    // Parameters that carry no query or body values.
    private static final Set<String> NOT_INPUTS = Set.of(
            "HttpServletResponse", "ServletResponse", "Model", "ModelMap", "BindingResult", "Errors", "Principal", "Authentication",
            "Locale", "HttpSession", "SessionStatus", "RedirectAttributes", "UriComponentsBuilder", "HttpHeaders", "TimeZone",
            "ZoneId", "HttpMethod");
    private static final Set<String> NOT_INPUT_ANNOTATIONS = Set.of(
            "RequestHeader", "CookieValue", "AuthenticationPrincipal", "RequestAttribute", "SessionAttribute", "Value", "PathVariable");
    private static final Map<String, String> TYPES = Map.ofEntries(
            Map.entry("int", "int"), Map.entry("Integer", "int"), Map.entry("long", "int"), Map.entry("Long", "int"),
            Map.entry("short", "int"), Map.entry("Short", "int"), Map.entry("byte", "int"), Map.entry("Byte", "int"),
            Map.entry("BigInteger", "int"), Map.entry("double", "float"), Map.entry("Double", "float"), Map.entry("float", "float"),
            Map.entry("Float", "float"), Map.entry("BigDecimal", "float"), Map.entry("boolean", "bool"), Map.entry("Boolean", "bool"),
            Map.entry("UUID", "uuid"), Map.entry("String", "text"), Map.entry("CharSequence", "text"), Map.entry("char", "text"),
            Map.entry("Character", "text"), Map.entry("LocalDate", "text"), Map.entry("LocalDateTime", "text"),
            Map.entry("Instant", "text"), Map.entry("OffsetDateTime", "text"), Map.entry("ZonedDateTime", "text"));
    private static final Map<String, String> PARSERS = Map.of(
            "Integer.parseInt", "int", "Integer.valueOf", "int", "Long.parseLong", "int", "Long.valueOf", "int",
            "Double.parseDouble", "float", "Double.valueOf", "float", "Float.parseFloat", "float",
            "Boolean.parseBoolean", "bool", "Boolean.valueOf", "bool", "UUID.fromString", "uuid");
    private static final Set<String> CONTAINERS = Set.of("List", "Set", "Collection", "Optional", "Iterable");
    // How deep nested keys are kept, as the other languages' init does.
    private static final int MAX_NESTED_DEPTH = 4;
    // Request methods that read the query or body other than one named parameter at a time.
    private static final Set<String> RAW_READS = Set.of(
            "getParameterMap", "getParameterNames", "getInputStream", "getReader", "getQueryString", "getParts", "getPart",
            "getRequestURL", "getAttribute");

    private JavaInputSchemaCore() {}

    private static String simpleName(Tree tree) {
        if (tree == null) return "";
        if (tree instanceof ParameterizedTypeTree parameterized) return simpleName(parameterized.getType());
        if (tree instanceof AnnotationTree annotation) return simpleName(annotation.getAnnotationType());
        String text = tree.toString();
        int generic = text.indexOf('<');
        if (generic >= 0) text = text.substring(0, generic);
        return text.substring(text.lastIndexOf('.') + 1).trim();
    }

    private static Map<String, AnnotationTree> annotations(List<? extends AnnotationTree> items) {
        Map<String, AnnotationTree> out = new HashMap<>();
        for (AnnotationTree item : items) out.put(simpleName(item.getAnnotationType()), item);
        return out;
    }

    /** The first string in an annotation's value, name or path, as in @RequestParam("q"). */
    private static String annotationName(AnnotationTree annotation) {
        for (ExpressionTree argument : annotation.getArguments()) {
            ExpressionTree value = argument;
            if (argument instanceof AssignmentTree assignment) {
                String key = assignment.getVariable().toString();
                if (!key.equals("value") && !key.equals("name")) continue;
                value = assignment.getExpression();
            }
            if (value instanceof NewArrayTree array && array.getInitializers() != null && !array.getInitializers().isEmpty()) {
                value = array.getInitializers().get(0);
            }
            if (value instanceof LiteralTree literal && literal.getValue() instanceof String text && !text.isEmpty()) return text;
        }
        return null;
    }

    private static void merge(Map<String, String> inputs, String name, String kind) {
        // A name read as two types, or as text anywhere, is text: the weaker reading wins.
        inputs.merge(name, kind, (old, now) -> old.equals(now) ? old : "text");
    }

    /** int, float, bool, uuid or text for a type, through List, Set, Optional and arrays; null for others. */
    private static String scalar(Tree type) {
        if (type instanceof ArrayTypeTree array) return scalar(array.getType());
        if (type instanceof ParameterizedTypeTree parameterized && CONTAINERS.contains(simpleName(parameterized.getType()))
                && parameterized.getTypeArguments().size() == 1) {
            return scalar(parameterized.getTypeArguments().get(0));
        }
        return TYPES.get(simpleName(type));
    }

    /** Classes and records in the project whose fields a body or form binds to. */
    private static final class Dtos {
        final Map<String, ClassTree> classes = new HashMap<>();
        final Map<ClassTree, CompilationUnitTree> units = new HashMap<>();
        final Set<String> enums = new java.util.HashSet<>();

        Dtos(List<CompilationUnitTree> units) {
            for (CompilationUnitTree unit : units) {
                new TreeScanner<Void, Void>() {
                    @Override
                    public Void visitClass(ClassTree node, Void unused) {
                        classes.putIfAbsent(node.getSimpleName().toString(), node);
                        Dtos.this.units.putIfAbsent(node, unit);
                        if (node.getKind() == Tree.Kind.ENUM) enums.add(node.getSimpleName().toString());
                        return super.visitClass(node, unused);
                    }
                }.scan(unit, null);
            }
        }

        /** A class's bound fields and their types, or null when they can't all be known. */
        Map<String, String> fields(Tree type, int depth) {
            ClassTree node = classes.get(simpleName(type));
            if (node == null || depth > 8 || node.getKind() == Tree.Kind.ENUM || node.getKind() == Tree.Kind.INTERFACE) return null;
            Map<String, String> fields = new LinkedHashMap<>();
            if (node.getExtendsClause() != null) {
                Map<String, String> inherited = fields(node.getExtendsClause(), depth + 1);
                if (inherited == null) return null;
                fields.putAll(inherited);
            }
            for (Tree member : node.getMembers()) {
                if (member instanceof MethodTree method && annotations(method.getModifiers().getAnnotations()).containsKey("JsonAnySetter")) {
                    return null;  // Takes any property sent.
                }
                if (!(member instanceof VariableTree field) || field.getModifiers().getFlags().contains(javax.lang.model.element.Modifier.STATIC)) {
                    continue;
                }
                Map<String, AnnotationTree> marks = annotations(field.getModifiers().getAnnotations());
                if (marks.containsKey("JsonIgnore")) continue;
                if (marks.containsKey("JsonAnySetter")) return null;
                String name = marks.containsKey("JsonProperty") && annotationName(marks.get("JsonProperty")) != null
                        ? annotationName(marks.get("JsonProperty")) : field.getName().toString();
                String kind = scalar(field.getType());
                // An enum, a nested object or a map: text, which fits any value.
                merge(fields, name, kind == null ? "text" : kind);
            }
            return fields;
        }

        /**
         * The keys inside a body class's fields whose type is another class of the scanned sources,
         * by path: what Jackson can fill in it, as {"author": ["name"]}; for a list or array of such
         * classes each element's, as {"lines[]": ["sku"]}; and deeper, as "lines[].product".
         */
        Map<String, List<String>> nested(Tree type) {
            Map<String, List<String>> nested = new java.util.TreeMap<>();
            nestedPaths(type, "", 0, nested, new java.util.HashSet<>());
            return nested;
        }

        private void nestedPaths(Tree type, String prefix, int depth, Map<String, List<String>> out, Set<String> seen) {
            String className = simpleName(type);
            ClassTree node = classes.get(className);
            if (node == null || node.getKind() == Tree.Kind.ENUM || node.getKind() == Tree.Kind.INTERFACE
                    || depth >= MAX_NESTED_DEPTH || !seen.add(className)) return;
            for (Tree member : node.getMembers()) {
                if (!(member instanceof VariableTree field) || field.getModifiers().getFlags().contains(javax.lang.model.element.Modifier.STATIC)) continue;
                Map<String, AnnotationTree> marks = annotations(field.getModifiers().getAnnotations());
                Tree element = field.getType();
                boolean list = false;
                // Through Optional, and into a List, Set or array's element type.
                while (true) {
                    if (element instanceof ArrayTypeTree array) {
                        element = array.getType();
                        list = true;
                    } else if (element instanceof ParameterizedTypeTree parameterized && CONTAINERS.contains(simpleName(parameterized.getType()))
                            && parameterized.getTypeArguments().size() == 1) {
                        list = list || !"Optional".equals(simpleName(parameterized.getType()));
                        element = parameterized.getTypeArguments().get(0);
                    } else {
                        break;
                    }
                }
                if (marks.containsKey("JsonIgnore") || TYPES.containsKey(simpleName(element)) || isEnum(element)) continue;
                Map<String, String> inner = fields(element, 1);
                if (inner == null) continue;
                String name = marks.containsKey("JsonProperty") && annotationName(marks.get("JsonProperty")) != null
                        ? annotationName(marks.get("JsonProperty")) : field.getName().toString();
                String path = prefix + name + (list ? "[]" : "");
                out.put(path, List.copyOf(new java.util.TreeSet<>(inner.keySet())));
                nestedPaths(element, path + ".", depth + 1, out, seen);
            }
            seen.remove(className);
        }

        boolean isEnum(Tree type) {
            return enums.contains(simpleName(type));
        }

        /** Why a class's fields can't be read: (code, detail). */
        String[] why(Tree type) {
            String name = simpleName(type);
            ClassTree node = classes.get(name);
            if (node == null) return new String[] {"external_class", name + " isn't in the scanned sources"};
            if (node.getKind() == Tree.Kind.INTERFACE || node.getKind() == Tree.Kind.ENUM) {
                return new String[] {"external_class", name + " is an interface or enum"};
            }
            if (node.getExtendsClause() != null && fields(node.getExtendsClause(), 1) == null) return why(node.getExtendsClause());
            return new String[] {"model_fields", name + " takes any property (@JsonAnySetter)"};
        }
    }

    /** Each handler's inputs in the parsed units, with each unit's display name. */
    public static List<Inputs> inputs(List<CompilationUnitTree> units, java.util.function.Function<CompilationUnitTree, String> display) {
        return inputs(units, display, null);
    }

    /** Each handler's inputs; with positions, each reason carries its line. */
    public static List<Inputs> inputs(List<CompilationUnitTree> units, java.util.function.Function<CompilationUnitTree, String> display,
                                      SourcePositions positions) {
        Dtos dtos = new Dtos(units);
        List<Inputs> results = new ArrayList<>();
        for (CompilationUnitTree unit : units) {
            String file = display.apply(unit);
            new TreeScanner<Void, Void>() {
                @Override
                public Void visitClass(ClassTree type, Void unused) {
                    handlers(unit, type, file, dtos, results, positions);
                    return super.visitClass(type, unused);
                }
            }.scan(unit, null);
        }
        return results;
    }

    private static void handlers(CompilationUnitTree unit, ClassTree type, String file, Dtos dtos, List<Inputs> results,
                                 SourcePositions positions) {
        // Methods every handler of the class runs first, which may read anything.
        MethodTree shared = type.getMembers().stream().filter(member -> member instanceof MethodTree method
                && (annotations(method.getModifiers().getAnnotations()).containsKey("InitBinder")
                    || annotations(method.getModifiers().getAnnotations()).containsKey("ModelAttribute")))
                .map(MethodTree.class::cast).findFirst().orElse(null);
        for (Tree member : type.getMembers()) {
            if (!(member instanceof MethodTree method) || method.getBody() == null) continue;
            Map<String, AnnotationTree> marks = annotations(method.getModifiers().getAnnotations());
            boolean mapped = MAPPINGS.stream().anyMatch(marks::containsKey);
            boolean servlet = SERVLET_METHODS.contains(method.getName().toString())
                    && method.getParameters().stream().anyMatch(parameter -> REQUEST_TYPES.contains(simpleName(parameter.getType())));
            if (!mapped && !servlet) continue;
            Map<String, String> inputs = new LinkedHashMap<>();
            Gaps gaps = new Gaps(positions);
            if (shared != null) {
                gaps.add(unit, "class_view", type.getSimpleName() + "." + shared.getName()
                        + " runs before every handler and may read anything", shared);
            }
            List<String> requests = new ArrayList<>();
            Map<String, List<String>> nested = new java.util.TreeMap<>();
            for (VariableTree parameter : method.getParameters()) {
                parameter(unit, parameter, dtos, inputs, gaps, requests);
                if (annotations(parameter.getModifiers().getAnnotations()).containsKey("RequestBody")) nested.putAll(dtos.nested(parameter.getType()));
            }
            if (!requests.isEmpty()) reads(unit, type, method, requests, inputs, gaps, dtos, new java.util.HashSet<>());
            nested.putAll(gaps.nested);
            results.add(new Inputs(type.getSimpleName() + "." + method.getName(), file, inputs, gaps.reasons.isEmpty(),
                    List.copyOf(gaps.reasons), Map.copyOf(nested), gaps.body.isEmpty() ? Map.of() : Map.of("body", Map.copyOf(gaps.body)),
                    Set.copyOf(gaps.unlocated), List.copyOf(gaps.unknown), Map.copyOf(gaps.unlocatedTypes), Set.copyOf(gaps.unproven),
                    Set.copyOf(gaps.parameterReads)));
        }
    }

    private static void parameter(CompilationUnitTree unit, VariableTree parameter, Dtos dtos, Map<String, String> inputs, Gaps gaps,
                                  List<String> requests) {
        Map<String, AnnotationTree> marks = annotations(parameter.getModifiers().getAnnotations());
        String type = simpleName(parameter.getType());
        String name = parameter.getName().toString();
        if (REQUEST_TYPES.contains(type)) {
            requests.add(name);
            return;
        }
        if (NOT_INPUTS.contains(type) || marks.keySet().stream().anyMatch(NOT_INPUT_ANNOTATIONS::contains)) return;
        if (type.equals("Pageable")) {
            merge(inputs, "page", "int");
            merge(inputs, "size", "int");
            merge(inputs, "sort", "text");
            return;
        }
        if (Set.of("WebRequest", "NativeWebRequest").contains(type)) {
            gaps.add(unit, "helper", "parameter " + name + " is the whole request (" + type + ")", parameter);
            return;
        }
        if (Set.of("MultipartFile", "MultipartHttpServletRequest", "HttpEntity", "RequestEntity", "InputStream", "Reader").contains(type)
                || marks.containsKey("RequestPart")) {
            gaps.add(unit, "raw_body", "parameter " + name + " reads the raw body or a multipart part (" + type + ")", parameter);
            return;
        }
        String kind = scalar(parameter.getType());
        if (marks.containsKey("RequestParam") || (kind != null && !marks.containsKey("RequestBody") && !marks.containsKey("ModelAttribute"))) {
            if (kind == null && !dtos.isEnum(parameter.getType())) {
                // A map of every parameter, or a type that isn't known.
                if (Set.of("Map", "MultiValueMap", "HashMap", "LinkedHashMap").contains(type)) {
                    gaps.add(unit, "container_whole", "parameter " + name + " binds every parameter (" + type + ")", parameter);
                } else {
                    gaps.add(unit, "external_class", "parameter " + name + " has a type that isn't known (" + type + ")", parameter);
                }
                return;
            }
            String named = marks.containsKey("RequestParam") ? annotationName(marks.get("RequestParam")) : null;
            String paramName = named != null ? named : name;
            String resolved = kind == null ? "text" : kind;
            merge(inputs, paramName, resolved);
            gaps.unlocated.add(paramName);  // The query string or form fields.
            merge(gaps.unlocatedTypes, paramName, resolved);
            return;
        }
        // A @RequestBody, or a @ModelAttribute or other object bound from the form and query.
        Map<String, String> fields = dtos.fields(parameter.getType(), 0);
        if (fields == null) {
            if (Set.of("Map", "MultiValueMap", "HashMap", "LinkedHashMap", "JsonNode", "ObjectNode", "Object", "String").contains(type)) {
                gaps.add(unit, "container_whole", "parameter " + name + " takes the whole body (" + type + ")", parameter);
            } else {
                String[] why = dtos.why(parameter.getType());
                gaps.add(unit, why[0], why[1], parameter);
            }
            return;
        }
        fields.forEach((field, fieldKind) -> merge(inputs, field, fieldKind));
        // A @RequestBody is the body; a @ModelAttribute binds the query string and form fields.
        if (marks.containsKey("RequestBody")) fields.forEach((field, fieldKind) -> merge(gaps.body, field, fieldKind));
        else {
            gaps.unlocated.addAll(fields.keySet());
            fields.forEach((field, fieldKind) -> merge(gaps.unlocatedTypes, field, fieldKind));
        }
    }

    /** The class's static final String constants, as private static final String PAGE = "page". */
    private static Map<String, String> constants(ClassTree type) {
        Map<String, String> out = new HashMap<>();
        for (Tree member : type.getMembers()) {
            if (member instanceof VariableTree field && field.getInitializer() instanceof LiteralTree literal
                    && literal.getValue() instanceof String text
                    && field.getModifiers().getFlags().containsAll(Set.of(javax.lang.model.element.Modifier.STATIC, javax.lang.model.element.Modifier.FINAL))) {
                out.put(field.getName().toString(), text);
            }
        }
        return out;
    }

    /**
     * The method a call names, as helper(request) or this.helper(request) in the class, or
     * Helpers.helper(request), a static method of another scanned class, with as many parameters.
     */
    private static Object[] method(ClassTree type, CompilationUnitTree unit, MethodInvocationTree call, Dtos dtos) {
        ExpressionTree select = call.getMethodSelect();
        ClassTree owner = type;
        String name = null;
        if (select instanceof IdentifierTree identifier) name = identifier.getName().toString();
        else if (select instanceof MemberSelectTree member) {
            String target = member.getExpression().toString();
            if (target.equals("this")) name = member.getIdentifier().toString();
            else if (dtos.classes.containsKey(target.substring(target.lastIndexOf('.') + 1))) {
                owner = dtos.classes.get(target.substring(target.lastIndexOf('.') + 1));
                name = member.getIdentifier().toString();
            }
        }
        if (name == null) return null;
        for (Tree member : owner.getMembers()) {
            if (member instanceof MethodTree candidate && candidate.getName().contentEquals(name) && candidate.getBody() != null
                    && candidate.getParameters().size() == call.getArguments().size()
                    && (owner == type || candidate.getModifiers().getFlags().contains(javax.lang.model.element.Modifier.STATIC))) {
                return new Object[] {owner, owner == type ? unit : dtos.units.get(owner), candidate};
            }
        }
        return null;
    }

    /**
     * The type a local holding a read is parsed to: every use of it parses it to that one type,
     * apart from checks of whether it was sent (raw == null, raw.isEmpty()). Null, so text, when
     * any use does anything else.
     */
    // Jackson's JsonNode accessors and what each gives a value as.
    private static final Map<String, String> NODE_KINDS = Map.ofEntries(
            Map.entry("asInt", "int"), Map.entry("intValue", "int"), Map.entry("asLong", "int"), Map.entry("longValue", "int"),
            Map.entry("asDouble", "float"), Map.entry("doubleValue", "float"), Map.entry("asBoolean", "bool"),
            Map.entry("booleanValue", "bool"), Map.entry("asText", "text"), Map.entry("textValue", "text"));
    private static final Set<String> NODE_KEYS = Set.of("get", "path", "has", "hasNonNull", "findValue");
    private static final Set<String> NODE_PREDICATES = Set.of(
            "has", "hasNonNull", "isNull", "isMissingNode", "isObject", "isArray",
            "isTextual", "isNumber", "isInt", "isBoolean", "isEmpty", "size");

    private static boolean applyDtoClass(CompilationUnitTree unit, ExpressionTree classExpr, Tree at,
                                         Map<String, String> inputs, Gaps gaps, Dtos dtos) {
        if (!(classExpr instanceof MemberSelectTree literal) || !literal.getIdentifier().contentEquals("class")) {
            return false;
        }
        Map<String, String> fields = dtos.fields(literal.getExpression(), 0);
        if (fields == null) {
            String[] why = dtos.why(literal.getExpression());
            gaps.add(unit, why[0], why[1], at);
            return true;
        }
        fields.forEach((name, kind) -> merge(inputs, name, kind));
        fields.forEach((name, kind) -> merge(gaps.body, name, kind));
        gaps.nested.putAll(dtos.nested(literal.getExpression()));
        return true;
    }

    private static boolean isReaderForDtoRead(MethodInvocationTree parse) {
        return parse.getMethodSelect() instanceof MemberSelectTree parser
                && parser.getIdentifier().contentEquals("readValue")
                && parse.getArguments().size() == 1
                && parser.getExpression() instanceof MethodInvocationTree readerCall
                && readerCall.getMethodSelect() instanceof MemberSelectTree readerSel
                && readerSel.getIdentifier().contentEquals("readerFor")
                && readerCall.getArguments().size() == 1;
    }

    /**
     * If a request reader/stream local variable is only passed straight to a Jackson parser call,
     * returns the TreePath of that use so Jackson inference can analyze it cleanly.
     */
    private static TreePath singleReaderParse(CompilationUnitTree unit, MethodTree method, VariableTree local) {
        if (method.getBody() == null) return null;
        String varName = local.getName().toString();
        List<TreePath> uses = new ArrayList<>();
        new TreePathScanner<Void, Void>() {
            @Override
            public Void visitIdentifier(IdentifierTree node, Void unused) {
                if (!node.getName().contentEquals(varName)) return null;
                TreePath path = getCurrentPath();
                Tree parent = path.getParentPath() == null ? null : path.getParentPath().getLeaf();
                if (parent == local) return null;
                if (parent instanceof BinaryTree binary
                        && (binary.getKind() == Tree.Kind.EQUAL_TO || binary.getKind() == Tree.Kind.NOT_EQUAL_TO)
                        && (binary.getLeftOperand().getKind() == Tree.Kind.NULL_LITERAL || binary.getRightOperand().getKind() == Tree.Kind.NULL_LITERAL)) {
                    return null;
                }
                uses.add(path);
                return null;
            }
        }.scan(TreePath.getPath(unit, method.getBody()), null);
        if (uses.size() != 1) return null;
        TreePath usePath = uses.get(0);
        Tree parent = usePath.getParentPath() == null ? null : usePath.getParentPath().getLeaf();
        if (!(parent instanceof MethodInvocationTree parse) || parse.getArguments().isEmpty()
                || parse.getArguments().get(0) != usePath.getLeaf()
                || !(parse.getMethodSelect() instanceof MemberSelectTree parser)) {
            return null;
        }
        String how = parser.getIdentifier().toString();
        return how.equals("readValue") || how.equals("readTree") ? usePath : null;
    }

    /**
     * The raw body parsed with Jackson, when what it gives can be followed: readValue(body,
     * Dto.class) gives the class's fields; readTree(body) into a local or direct chain whose reads
     * use constant keys (node.get("sku").asText(), node.path("qty").asInt()) gives those keys.
     */
    private static boolean parsedBody(CompilationUnitTree unit, MethodTree method, TreePath streamPath, ExpressionTree stream,
                                      Map<String, String> inputs, Gaps gaps, Dtos dtos) {
        TreePath parsePath = streamPath.getParentPath();
        if (parsePath == null || !(parsePath.getLeaf() instanceof MethodInvocationTree parse) || parse.getArguments().isEmpty()
                || parse.getArguments().get(0) != stream || !(parse.getMethodSelect() instanceof MemberSelectTree parser)) return false;
        String how = parser.getIdentifier().toString();
        if (how.equals("readValue") && parse.getArguments().size() == 2) {
            return applyDtoClass(unit, parse.getArguments().get(1), parse, inputs, gaps, dtos);
        }
        if (isReaderForDtoRead(parse)) {
            MethodInvocationTree readerCall = (MethodInvocationTree) parser.getExpression();
            return applyDtoClass(unit, readerCall.getArguments().get(0), parse, inputs, gaps, dtos);
        }
        if (!how.equals("readTree")) return false;
        TreeState state = new TreeState(dtos);
        Map<String, String> keys;
        if (parsePath.getParentPath() != null
                && parsePath.getParentPath().getLeaf() instanceof VariableTree local && local.getInitializer() == parse) {
            keys = nodeKeys(unit, method, local.getName().toString(), "", state);
        } else {
            keys = new LinkedHashMap<>();
            if (!inspectChain(unit, method, parsePath, "", keys, state)) {
                keys = null;
            }
        }
        if (keys == null) {
            unknownTree(unit, parse, "$body", "none", List.of("top_level_names", "value_type", "nested_shape"), gaps);
            return false;
        }
        for (String candidate : state.candidateOpen) {
            if (state.provenTypes.containsKey(candidate)) continue;
            if (!state.open.contains(candidate) && hasKnownNested(state.nested, candidate)) continue;
            state.open.add(candidate);
        }
        Set<String> reportedUnknown = new java.util.TreeSet<>();
        for (String field : state.open) {
            String displayField = field.endsWith("[]") ? field.substring(0, field.length() - 2) : field;
            if (!reportedUnknown.add(displayField)) continue;
            boolean isNestedPath = displayField.contains(".");
            boolean hasNestedKeys = !isNestedPath && state.nested.containsKey(displayField);
            String known = isNestedPath ? "path" : "name";
            List<String> unknownKinds = hasNestedKeys
                    ? List.of("nested_shape")
                    : List.of("value_type", "nested_shape");
            unknownTree(unit, parse, displayField, known, unknownKinds, gaps);
            if (!isNestedPath && unknownKinds.contains("value_type")) {
                gaps.unproven.add(displayField);
            }
        }
        keys.forEach((name, kind) -> merge(inputs, name, kind));
        keys.forEach((name, kind) -> merge(gaps.body, name, kind));
        // Keys read further down a constant chain, as qty in node.get("order").get("qty"); a
        // subtree used any other way leaves its shape open, so none are kept at or under it.
        state.nested.forEach((path, inner) -> {
            if (state.open.stream().noneMatch(prefix -> path.equals(prefix) || path.startsWith(prefix + ".") || path.startsWith(prefix + "[]"))) {
                gaps.nested.put(path, List.copyOf(inner));
            }
        });
        return true;
    }

    private static final class TreeState {
        final Map<String, Set<String>> nested = new java.util.TreeMap<>();
        final Set<String> open = new java.util.TreeSet<>();
        final Set<String> candidateOpen = new java.util.TreeSet<>();
        final Map<String, String> provenTypes = new LinkedHashMap<>();
        final Set<String> activeVars = new java.util.HashSet<>();
        final Dtos dtos;

        TreeState(Dtos dtos) {
            this.dtos = dtos;
        }
    }

    private static boolean hasKnownNested(Map<String, Set<String>> nested, String path) {
        return nested.containsKey(path) || nested.containsKey(path + "[]")
                || nested.keySet().stream().anyMatch(key -> key.startsWith(path + ".") || key.startsWith(path + "[]."));
    }

    private static void unknownTree(CompilationUnitTree unit, Tree parse, String field, String known,
                                    List<String> unknownKinds, Gaps gaps) {
        Map<String, Object> item = new LinkedHashMap<>();
        item.put("code", "unknown_jackson_value");
        item.put("field", field);
        item.put("known", known);
        item.put("unknown", unknownKinds);
        String detail;
        if ("none".equals(known)) {
            detail = "Raw Jackson node is passed, stored, or used by an unsupported operation; its top-level names, value type, and subtree keys are unknown. Shape remains open.";
        } else if ("path".equals(known)) {
            detail = "Nested field path \"" + field + "\" is known, but its value type and nested shape are unknown; \"text\" in inputs is a permissive fallback, not a proven string type.";
        } else if (!unknownKinds.contains("value_type")) {
            detail = "Top-level field name \"" + field + "\" is known, but its nested shape is open and unknown.";
        } else {
            detail = "Top-level field name \"" + field + "\" is known, but its value type and nested shape are unknown; \"text\" in inputs is a permissive fallback, not a proven string type.";
        }
        item.put("detail", detail);
        item.put("remediation", "Use readValue(..., Dto.class) with typed DTO fields or an explicit .asInt()/.asDouble()/.asBoolean()/.asText() accessor, or declare this route's inputs / inputs_nested in .aiwaf/overrides.json (or --overrides).");
        if (gaps.positions != null) {
            long start = gaps.positions.getStartPosition(unit, parse);
            if (start >= 0) item.put("line", unit.getLineMap().getLineNumber(start));
        }
        gaps.unknown.add(item);
    }

    private static boolean inspectChain(CompilationUnitTree unit, MethodTree method, TreePath rootPath, String prefix,
                                        Map<String, String> keys, TreeState state) {
        TreePath call = keyCall(rootPath);
        String key = call == null ? null : keyOf(call);
        if (key == null) return false;
        String path = prefix + key;
        String kind = "text";
        // Down a chain of constant keys (or array element index .get(i) / .path(0)): each level records nested keys.
        while (true) {
            TreePath next = keyCall(call);
            if (next == null) break;
            String deeper = keyOf(next);
            if (deeper != null) {
                state.nested.computeIfAbsent(path, item -> new java.util.TreeSet<>()).add(deeper);
                path = path + "." + deeper;
                call = next;
                continue;
            }
            if (isIndexCall(next)) {
                path = path + "[]";
                call = next;
                continue;
            }
            break;
        }
        TreePath outer = call.getParentPath();
        if (outer != null && outer.getLeaf() instanceof MemberSelectTree accessor
                && outer.getParentPath() != null && outer.getParentPath().getLeaf() instanceof MethodInvocationTree outerCall) {
            String accessorName = accessor.getIdentifier().toString();
            if (NODE_KINDS.containsKey(accessorName)) {
                String accessorKind = NODE_KINDS.get(accessorName);
                if (path.equals(prefix + key)) kind = accessorKind;
                merge(state.provenTypes, path, accessorKind);
            } else if (NODE_PREDICATES.contains(accessorName) && outerCall.getArguments().isEmpty()) {
                state.candidateOpen.add(path);
            } else {
                state.open.add(path);
            }
        } else if (outer != null && outer.getLeaf() instanceof BinaryTree binary
                && (binary.getKind() == Tree.Kind.EQUAL_TO || binary.getKind() == Tree.Kind.NOT_EQUAL_TO)
                && (binary.getLeftOperand().getKind() == Tree.Kind.NULL_LITERAL || binary.getRightOperand().getKind() == Tree.Kind.NULL_LITERAL)) {
            // Null guard on a subtree (node.get("order") != null); only open if no nested/scalar read proves it.
            state.candidateOpen.add(path);
        } else if (outer != null && outer.getLeaf() instanceof com.sun.source.tree.EnhancedForLoopTree loop && loop.getExpression() == call.getLeaf()) {
            String loopPrefix = path.endsWith("[]") ? path + "." : path + "[].";
            Map<String, String> element = nodeKeys(unit, method, loop.getVariable().getName().toString(), loopPrefix, state);
            if (element == null || element.isEmpty()) state.open.add(path);
            else {
                String containerKey = path.endsWith("[]") ? path : path + "[]";
                state.nested.computeIfAbsent(containerKey, item -> new java.util.TreeSet<>()).addAll(element.keySet());
            }
        } else if (outer != null && outer.getLeaf() instanceof VariableTree subVar && subVar.getInitializer() == call.getLeaf()) {
            String subPrefix = path + ".";
            Map<String, String> subKeys = nodeKeys(unit, method, subVar.getName().toString(), subPrefix, state);
            if (subKeys == null) {
                state.open.add(path);
            } else if (!subKeys.isEmpty()) {
                state.nested.computeIfAbsent(path, item -> new java.util.TreeSet<>()).addAll(subKeys.keySet());
            } else if (state.provenTypes.containsKey(path)) {
                if (path.equals(prefix + key)) kind = state.provenTypes.get(path);
            } else if (!hasKnownNested(state.nested, path)) {
                state.candidateOpen.add(path);
            }
        } else if (outer != null && outer.getLeaf() instanceof MethodInvocationTree treeCall
                && treeCall.getMethodSelect() instanceof MemberSelectTree treeSelect
                && Set.of("treeToValue", "convertValue").contains(treeSelect.getIdentifier().toString())
                && treeCall.getArguments().size() == 2 && treeCall.getArguments().get(0) == call.getLeaf()
                && treeCall.getArguments().get(1) instanceof MemberSelectTree dtoLiteral && dtoLiteral.getIdentifier().contentEquals("class")) {
            Map<String, String> dtoFields = state.dtos.fields(dtoLiteral.getExpression(), 0);
            if (dtoFields == null) state.open.add(path);
            else {
                String containerPath = path;
                state.nested.computeIfAbsent(containerPath, item -> new java.util.TreeSet<>()).addAll(dtoFields.keySet());
                state.dtos.nested(dtoLiteral.getExpression()).forEach((subPath, subKeys) ->
                        state.nested.computeIfAbsent(containerPath + "." + subPath, item -> new java.util.TreeSet<>()).addAll(subKeys));
                dtoFields.forEach((subField, subKind) -> merge(state.provenTypes, containerPath + "." + subField, subKind));
            }
        } else if (call.getLeaf() instanceof MethodInvocationTree mCall
                && mCall.getMethodSelect() instanceof MemberSelectTree mSel
                && Set.of("has", "hasNonNull").contains(mSel.getIdentifier().toString())) {
            state.candidateOpen.add(path);
        } else {
            state.open.add(path);
        }
        if (!prefix.isEmpty() || !path.equals(key)) merge(keys, key, "text");
        else merge(keys, key, kind);
        return true;
    }

    /**
     * The constant keys a JsonNode local is read with, and their types, or null when it's used any
     * other way. Keys read further down a chain (node.get("order").get("qty").asInt()), through
     * subtree locals (JsonNode order = node.get("order")), or iterated with for-each/indexed loops
     * go in nested by path.
     */
    private static Map<String, String> nodeKeys(CompilationUnitTree unit, MethodTree method, String name, String prefix,
                                                TreeState state) {
        if (!state.activeVars.add(name)) return null;
        try {
            Map<String, String> keys = new LinkedHashMap<>();
            boolean[] other = {false};
            String subPath = prefix.endsWith(".") ? prefix.substring(0, prefix.length() - 1) : prefix;
            new TreePathScanner<Void, Void>() {
                @Override
                public Void visitIdentifier(IdentifierTree node, Void unused) {
                    if (!node.getName().contentEquals(name)) return null;
                    TreePath current = getCurrentPath();
                    Tree parent = current.getParentPath() == null ? null : current.getParentPath().getLeaf();
                    if (parent instanceof VariableTree varDecl && varDecl.getName().contentEquals(name)
                            && current.getParentPath() != null && current.getParentPath().getLeaf() == varDecl) {
                        // Declaration site itself isn't a read use (except when inside an EnhancedForLoopTree variable).
                        Tree grand = current.getParentPath().getParentPath() == null ? null : current.getParentPath().getParentPath().getLeaf();
                        if (!(grand instanceof com.sun.source.tree.EnhancedForLoopTree)) return null;
                    }
                    // Direct for-each over a subtree JsonNode local: for (JsonNode line : lines)
                    if (!prefix.isEmpty() && parent instanceof com.sun.source.tree.EnhancedForLoopTree loop && loop.getExpression() == node) {
                        String containerKey = subPath + "[]";
                        Map<String, String> element = nodeKeys(unit, method, loop.getVariable().getName().toString(),
                                containerKey + ".", state);
                        if (element == null || element.isEmpty()) {
                            other[0] = true;
                        } else {
                            state.nested.computeIfAbsent(containerKey, item -> new java.util.TreeSet<>()).addAll(element.keySet());
                        }
                        return null;
                    }
                    // Indexed array read on a subtree local: lines.get(i).get("sku") or JsonNode line = lines.get(i)
                    if (!prefix.isEmpty()) {
                        TreePath indexed = indexCall(current);
                        if (indexed != null) {
                            String containerKey = subPath + "[]";
                            TreePath outer = indexed.getParentPath();
                            if (outer != null && outer.getLeaf() instanceof VariableTree itemVar && itemVar.getInitializer() == indexed.getLeaf()) {
                                Map<String, String> element = nodeKeys(unit, method, itemVar.getName().toString(),
                                        containerKey + ".", state);
                                if (element == null || element.isEmpty()) other[0] = true;
                                else {
                                    state.nested.computeIfAbsent(containerKey, item -> new java.util.TreeSet<>()).addAll(element.keySet());
                                }
                                return null;
                            }
                            Map<String, String> element = new LinkedHashMap<>();
                            if (inspectChain(unit, method, indexed, containerKey + ".", element, state)) {
                                if (!element.isEmpty()) {
                                    state.nested.computeIfAbsent(containerKey, item -> new java.util.TreeSet<>()).addAll(element.keySet());
                                }
                                return null;
                            }
                        }
                    }
                    // Pure inspection/predicate checks or scalar conversions on a subtree variable.
                    if (!prefix.isEmpty()) {
                        if (parent instanceof MemberSelectTree select && select.getExpression() == node
                                && NODE_KINDS.containsKey(select.getIdentifier().toString())
                                && current.getParentPath().getParentPath() != null
                                && current.getParentPath().getParentPath().getLeaf() instanceof MethodInvocationTree) {
                            merge(state.provenTypes, subPath, NODE_KINDS.get(select.getIdentifier().toString()));
                            return null;
                        }
                        if (parent instanceof MemberSelectTree select && select.getExpression() == node
                                && NODE_PREDICATES.contains(select.getIdentifier().toString())
                                && current.getParentPath().getParentPath() != null
                                && current.getParentPath().getParentPath().getLeaf() instanceof MethodInvocationTree call
                                && call.getArguments().isEmpty()) {
                            state.candidateOpen.add(subPath);
                            return null;
                        }
                        if (parent instanceof BinaryTree binary
                                && (binary.getKind() == Tree.Kind.EQUAL_TO || binary.getKind() == Tree.Kind.NOT_EQUAL_TO)
                                && (binary.getLeftOperand().getKind() == Tree.Kind.NULL_LITERAL || binary.getRightOperand().getKind() == Tree.Kind.NULL_LITERAL)) {
                            state.candidateOpen.add(subPath);
                            return null;
                        }
                    }
                    if (!inspectChain(unit, method, current, prefix, keys, state)) {
                        other[0] = true;
                    }
                    return null;
                }
            }.scan(TreePath.getPath(unit, method.getBody()), null);
            return other[0] ? null : keys;
        } finally {
            state.activeVars.remove(name);
        }
    }

    /** The call reading a constant key off what path leads to, as node.get("sku"), or null. */
    private static TreePath keyCall(TreePath path) {
        TreePath up = path.getParentPath();
        TreePath call = up == null ? null : up.getParentPath();
        return up != null && up.getLeaf() instanceof MemberSelectTree select && select.getExpression() == path.getLeaf()
                && NODE_KEYS.contains(select.getIdentifier().toString())
                && call != null && call.getLeaf() instanceof MethodInvocationTree read && read.getArguments().size() == 1 ? call : null;
    }

    private static TreePath indexCall(TreePath path) {
        TreePath up = path.getParentPath();
        TreePath call = up == null ? null : up.getParentPath();
        return up != null && up.getLeaf() instanceof MemberSelectTree select && select.getExpression() == path.getLeaf()
                && Set.of("get", "path").contains(select.getIdentifier().toString())
                && call != null && call.getLeaf() instanceof MethodInvocationTree read && read.getArguments().size() == 1
                && isIndexCall(call) ? call : null;
    }

    private static boolean isIndexCall(TreePath call) {
        MethodInvocationTree read = (MethodInvocationTree) call.getLeaf();
        ExpressionTree arg = read.getArguments().get(0);
        return (read.getMethodSelect() instanceof MemberSelectTree select && Set.of("get", "path").contains(select.getIdentifier().toString()))
                && ((arg instanceof LiteralTree literal && literal.getValue() instanceof Number)
                    || (arg instanceof IdentifierTree));
    }

    private static String keyOf(TreePath call) {
        MethodInvocationTree read = (MethodInvocationTree) call.getLeaf();
        return read.getArguments().get(0) instanceof LiteralTree literal && literal.getValue() instanceof String key ? key : null;
    }

    static String castLater(CompilationUnitTree unit, MethodTree method, String name) {
        if (method.getBody() == null) return null;
        Set<String> kinds = new java.util.HashSet<>();
        boolean[] other = {false};
        new TreePathScanner<Void, Void>() {
            @Override
            public Void visitIdentifier(IdentifierTree node, Void unused) {
                if (!node.getName().contentEquals(name)) return null;
                Tree parent = getCurrentPath().getParentPath().getLeaf();
                if (parent instanceof AssignmentTree assignment && assignment.getVariable() == node) return null;
                if (parent instanceof MethodInvocationTree call && !call.getArguments().isEmpty() && call.getArguments().get(0) == node
                        && PARSERS.containsKey(call.getMethodSelect().toString())) {
                    kinds.add(PARSERS.get(call.getMethodSelect().toString()));
                } else if (parent instanceof BinaryTree binary
                        && (binary.getKind() == Tree.Kind.EQUAL_TO || binary.getKind() == Tree.Kind.NOT_EQUAL_TO)
                        && (binary.getLeftOperand().getKind() == Tree.Kind.NULL_LITERAL || binary.getRightOperand().getKind() == Tree.Kind.NULL_LITERAL)) {
                    return null;
                } else if (parent instanceof MemberSelectTree select && select.getExpression() == node
                        && Set.of("isEmpty", "isBlank").contains(select.getIdentifier().toString())
                        && getCurrentPath().getParentPath().getParentPath().getLeaf() instanceof MethodInvocationTree check
                        && check.getArguments().isEmpty()) {
                    return null;
                } else {
                    other[0] = true;
                }
                return null;
            }
        }.scan(TreePath.getPath(unit, method.getBody()), null);
        return !other[0] && kinds.size() == 1 ? kinds.iterator().next() : null;
    }

    /**
     * What a handler reads from its HttpServletRequest, as request.getParameter("q"), following the
     * request into the class's own methods, as in return render(request).
     */
    private static void reads(CompilationUnitTree unit, ClassTree type, MethodTree method, List<String> requests, Map<String, String> inputs,
                              Gaps gaps, Dtos dtos, Set<MethodTree> active) {
        Map<String, String> constants = constants(type);
        active.add(method);
        new TreePathScanner<Void, Void>() {
            @Override
            public Void visitIdentifier(IdentifierTree node, Void unused) {
                if (!requests.contains(node.getName().toString())) return null;
                Tree parent = getCurrentPath().getParentPath().getLeaf();
                if (parent instanceof MethodInvocationTree call && call.getArguments().contains(node)) {
                    Object[] found = method(type, unit, call, dtos);
                    MethodTree target = found == null ? null : (MethodTree) found[2];
                    if (target != null && found[1] != null && !active.contains(target) && active.size() < 4) {
                        String name = target.getParameters().get(call.getArguments().indexOf(node)).getName().toString();
                        reads((CompilationUnitTree) found[1], (ClassTree) found[0], target, List.of(name), inputs, gaps, dtos, active);
                        active.remove(target);
                        return null;
                    }
                    gaps.add(unit, "helper", "the request is passed to " + call.getMethodSelect() + ", which isn't followed", call);
                    return null;
                }
                if (!(parent instanceof MemberSelectTree select) || select.getExpression() != node) {
                    gaps.add(unit, "helper", "the request is stored or returned where it may be read", node);
                    return null;
                }
                String called = select.getIdentifier().toString();
                TreePath callPath = getCurrentPath().getParentPath().getParentPath();
                Tree call = callPath == null ? null : callPath.getLeaf();
                if (called.equals("getParameter") || called.equals("getParameterValues")) {
                    MethodInvocationTree invocation = call instanceof MethodInvocationTree item ? item : null;
                    ExpressionTree key = invocation == null || invocation.getArguments().isEmpty() ? null : invocation.getArguments().get(0);
                    String text = key instanceof LiteralTree literal && literal.getValue() instanceof String value ? value
                            : key instanceof IdentifierTree identifier ? constants.get(identifier.getName().toString()) : null;
                    if (text != null) {
                        Tree outer = callPath.getParentPath() == null ? null : callPath.getParentPath().getLeaf();
                        String kind = outer instanceof MethodInvocationTree parse && !parse.getArguments().isEmpty()
                                && parse.getArguments().get(0) == invocation ? PARSERS.get(parse.getMethodSelect().toString()) : null;
                        // String raw = request.getParameter("n"), parsed later: Integer.parseInt(raw).
                        if (kind == null && outer instanceof VariableTree local && local.getInitializer() == invocation) {
                            kind = castLater(unit, method, local.getName().toString());
                        }
                        String resolvedKind = kind == null ? "text" : kind;
                        merge(inputs, text, resolvedKind);
                        gaps.unlocated.add(text);  // getParameter() reads the query string or form fields.
                        gaps.parameterReads.add(text);
                        merge(gaps.unlocatedTypes, text, resolvedKind);
                    } else {
                        gaps.add(unit, "dynamic_key", "request." + called + " is called with a key that isn't a constant", call);
                    }
                } else if (("getInputStream".equals(called) || "getReader".equals(called)) && call instanceof MethodInvocationTree stream) {
                    if (parsedBody(unit, method, callPath, stream, inputs, gaps, dtos)) {
                        return null;  // Parsed with Jackson, and every read of what it parsed followed.
                    }
                    Tree outer = callPath.getParentPath() == null ? null : callPath.getParentPath().getLeaf();
                    if (outer instanceof VariableTree local && local.getInitializer() == stream) {
                        TreePath usePath = singleReaderParse(unit, method, local);
                        if (usePath != null && parsedBody(unit, method, usePath, (IdentifierTree) usePath.getLeaf(), inputs, gaps, dtos)) {
                            return null;
                        }
                    }
                    gaps.add(unit, "raw_body", "request." + called + "() reads the raw body or URL", call);
                } else if (RAW_READS.contains(called)) {
                    String code = Set.of("getParameterMap", "getParameterNames").contains(called) ? "container_whole"
                            : called.equals("getAttribute") ? "helper" : "raw_body";
                    gaps.add(unit, code, "request." + called + "() reads " + (code.equals("helper")
                            ? "attributes that may hold input" : code.equals("raw_body") ? "the raw body or URL" : "every parameter"), call);
                }
                return null;
            }
        }.scan(TreePath.getPath(unit, method.getBody()), null);
    }
}
