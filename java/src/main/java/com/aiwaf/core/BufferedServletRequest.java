package com.aiwaf.core;

import jakarta.servlet.ReadListener;
import jakarta.servlet.ServletInputStream;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletRequestWrapper;

import java.io.BufferedReader;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.util.Locale;

public final class BufferedServletRequest extends HttpServletRequestWrapper {
    private static final com.fasterxml.jackson.databind.ObjectMapper JSON = new com.fasterxml.jackson.databind.ObjectMapper();
    private static final java.util.logging.Logger LOGGER = java.util.logging.Logger.getLogger("com.aiwaf.body");
    private final byte[] body;

    private BufferedServletRequest(HttpServletRequest request, byte[] body) {
        super(request);
        this.body = body;
    }

    public static Result prepare(HttpServletRequest request, AiwafConfig config) throws IOException {
        return prepare(request, config, () -> false);
    }

    /** exempt says whether the engine leaves the request's body unchecked. It's asked only about a form. */
    public static Result prepare(HttpServletRequest request, AiwafConfig config,
                                 java.util.function.BooleanSupplier exempt) throws IOException {
        int max = Math.max(1, config.maxRequestBodyBytes);
        long declared = request.getContentLengthLong();
        if (declared > max) return new Result(request, "", true);

        String contentType = request.getContentType() == null ? "" : request.getContentType().toLowerCase(Locale.ROOT);
        String media = contentType.split(";", 2)[0].trim();
        boolean multipart = media.equals("multipart/form-data");
        boolean form = multipart || media.equals("application/x-www-form-urlencoded");
        if (form && declared < 0) return new Result(request, "", true);
        if (!config.requestBodyInspectionEnabled) return new Result(request, "", false);
        if (multipart) {
            // The container parses the form, and the payload check reads its parts.
            String preview = MultipartPreview.of(request, config.requestBodyInspectionBytes);
            if (!preview.isEmpty()) return new Result(request, preview, false);
        } else if (form) {
            request.getParameterMap();
        }
        if (form && exempt.getAsBoolean()) return new Result(request, "", false);
        // A form the container parsed into parameters or parts leaves nothing to read. Any other body
        // is read and checked here, whatever its type says: Tomcat parses a form only when it's a POST,
        // and parts only for a servlet with a multipart config, and the application reads the rest.

        byte[] bytes;
        try {
            bytes = request.getInputStream().readNBytes(max + 1);
        } catch (IOException ex) {
            if (multipart) return new Result(request, "", false);
            throw ex;
        }
        // The container read the form and refused it, as one over the servlet's limits. The application
        // gets that error from getParts, and nothing of the form.
        if (multipart && bytes.length < declared) return new Result(request, "", false);
        if (bytes.length > max) return new Result(request, "", true);
        if (!multipart && "block".equals(config.sqlInjectionMode) && bytes.length > config.requestBodyInspectionBytes) {
            return new Result(request, "", true);
        }
        BufferedServletRequest wrapped = new BufferedServletRequest(request, bytes);
        // A compressed body, when allowCompressedRequestBodies lets one in, is checked inflated;
        // the application still gets it as sent. One that can't be read can't be checked.
        byte[] inspected = bytes;
        String encoding = request.getHeader("Content-Encoding") == null ? "" : request.getHeader("Content-Encoding").trim().toLowerCase(Locale.ROOT);
        if (!encoding.isEmpty() && !encoding.equals("identity")) {
            byte[] inflated = encoding.equals("gzip") || encoding.equals("x-gzip") || encoding.equals("deflate")
                    ? RceCore.inflate(bytes, config.requestBodyInspectionBytes + 1) : null;
            if (inflated == null || inflated.length > config.requestBodyInspectionBytes) {
                return form ? unreadable(wrapped, config) : new Result(request, "", true);
            }
            inspected = inflated;
        }
        if (form) {
            if (inspected.length == 0) return new Result(wrapped, "", false);
            if (!multipart && MarkupCore.charsets(contentType).stream().anyMatch(BodyCharset::known)) {
                java.util.List<String> readings = MarkupCore.unreadableCharset(contentType, true) ? null : BodyCharset.formReadings(contentType, inspected);
                return readings == null ? unreadable(wrapped, config) : new Result(wrapped, flagged(readings, contentType, config), false);
            }
            if (MarkupCore.unreadableCharset(contentType, false)) return unreadable(wrapped, config);
            // The query string's parameters count towards the same limit.
            int query = request.getQueryString() == null ? 0 : request.getQueryString().length();
            int room = config.requestBodyInspectionBytes - query;
            String preview = multipart
                    ? MultipartPreview.read(request.getContentType(), inspected, room, false)
                    : new String(inspected, 0, Math.min(inspected.length, config.requestBodyInspectionBytes), StandardCharsets.UTF_8);
            if (preview != null) return new Result(wrapped, preview, false);
            Result result = unreadable(wrapped, config);
            // Passed on in monitor mode, so what fits is still checked.
            String partial = result.tooLarge() ? null : MultipartPreview.read(request.getContentType(), inspected, room, true);
            return partial == null ? result : new Result(wrapped, partial, false);
        }
        // A body in a character set that hides an attack can't be checked. JSON and XML readers tell
        // UTF-16 and UTF-32 by their bytes, whatever the header says, so the check does too.
        boolean structured = contentType.contains("json") || contentType.contains("xml");
        if (inspected.length > 0 && MarkupCore.unreadableCharset(contentType, true)
                || inspected.length > 3 && (inspected[0] & 0xff) == 0x4c && (inspected[1] & 0xff) == 0x6f && (inspected[2] & 0xff) == 0xa7) {
            return new Result(request, "", true);
        }
        java.util.List<String> readings = BodyCharset.readings(contentType, inspected);
        if (readings == null) {
            if (MarkupCore.charsets(contentType).stream().anyMatch(BodyCharset::known)) return new Result(request, "", true);
            // Only its XML declaration names one, which the engine refuses by its mode and exemptions.
            readings = java.util.List.of();
        }
        if (!readings.isEmpty() && RceCore.classifyBinary(inspected) == null) {
            return new Result(wrapped, flagged(readings, contentType, config), false);
        }
        Charset charset = charset(request);
        Charset detected = MarkupCore.unicode(inspected);
        boolean wide = charset.name().startsWith("UTF-16") || charset.name().startsWith("UTF-32");
        if (detected != null && (structured || wide)) {
            String text = new String(inspected, detected);
            // Bytes that read differently by the header, or aren't the JSON they claim to be, are unclear.
            if (wide && !MarkupCore.start(text).equals(MarkupCore.start(new String(inspected, charset)))
                    || contentType.contains("json") && !json(text)) return new Result(request, "", true);
            charset = detected;
        } else if (detected == null && wide && (structured || !hasZeroByte(inspected))) {
            // An attack in UTF-16 or UTF-32 has zero bytes, so without one these bytes are UTF-8.
            // Text with zero bytes is read as declared: it may start with a Chinese character, say.
            charset = StandardCharsets.UTF_8;
        }
        int previewLength = Math.min(inspected.length, Math.max(0, config.requestBodyInspectionBytes));
        boolean javaObject = inspected.length >= 4 && (inspected[0] & 0xff) == 0xac && (inspected[1] & 0xff) == 0xed
                && inspected[2] == 0 && inspected[3] == 5;
        // Other binary objects, as in pickle, are kept as base64, which the check decodes, since
        // reading them as text would lose their bytes.
        String preview = javaObject ? "aced0005"
                : RceCore.classifyBinary(inspected) != null
                ? java.util.Base64.getEncoder().encodeToString(java.util.Arrays.copyOf(inspected, Math.min(previewLength, 12000)))
                : new String(inspected, 0, previewLength, charset);
        return new Result(wrapped, preview, false);
    }

    /** A form that can't be checked: refused, or in monitor mode logged and passed on. */
    private static Result unreadable(BufferedServletRequest form, AiwafConfig config) {
        // Read only for the route checks.
        if ("off".equals(config.sqlInjectionMode)) return new Result(form, "", false);
        if (!"monitor".equals(config.sqlInjectionMode)) return new Result(form, "", true);
        RuntimeTelemetry.count("request_inspection", "monitor");
        LOGGER.warning("AIWAF couldn't check a form body, and passed it on in monitor mode.");
        return new Result(form, "", false);
    }

    /** The check takes one text: the reading with a finding, or else the decoded body. */
    private static String flagged(java.util.List<String> readings, String contentType, AiwafConfig config) {
        return readings.stream()
                .filter(text -> SqlInjectionCore.inspectQueryAndBody(null, text,
                        BodyCharset.budget(contentType, text, config.requestBodyInspectionBytes)) != null)
                .findFirst().orElse(readings.get(0));
    }

    private static boolean hasZeroByte(byte[] bytes) {
        for (byte b : bytes) if (b == 0) return true;
        return false;
    }

    private static boolean json(String text) {
        try {
            JSON.readTree(MarkupCore.start(text));
            return true;
        } catch (Exception ex) {
            return false;
        }
    }

    private static Charset charset(HttpServletRequest request) {
        try {
            return request.getCharacterEncoding() == null
                    ? StandardCharsets.UTF_8 : Charset.forName(request.getCharacterEncoding());
        } catch (Exception ignored) {
            return StandardCharsets.UTF_8;
        }
    }

    @Override
    public ServletInputStream getInputStream() {
        ByteArrayInputStream input = new ByteArrayInputStream(body);
        return new ServletInputStream() {
            @Override public boolean isFinished() { return input.available() == 0; }
            @Override public boolean isReady() { return true; }
            @Override public void setReadListener(ReadListener listener) {
                if (listener == null) return;
                try {
                    if (isFinished()) listener.onAllDataRead(); else listener.onDataAvailable();
                } catch (IOException ex) {
                    listener.onError(ex);
                }
            }
            @Override public int read() { return input.read(); }
            @Override public int read(byte[] b, int off, int len) { return input.read(b, off, len); }
        };
    }

    @Override
    public BufferedReader getReader() {
        return new BufferedReader(new InputStreamReader(getInputStream(), charset(this)));
    }

    public record Result(HttpServletRequest request, String preview, boolean tooLarge) {}
}
