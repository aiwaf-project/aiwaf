package com.aiwaf.servlet;

import com.aiwaf.core.AiwafLoggingCore;
import com.aiwaf.core.AiwafRequest;
import com.aiwaf.core.AiwafDecision;
import com.aiwaf.core.AiwafEngine;
import com.aiwaf.core.ServletRequestMapper;
import com.aiwaf.core.BufferedServletRequest;
import jakarta.servlet.Filter;
import jakarta.servlet.FilterChain;
import jakarta.servlet.ServletException;
import jakarta.servlet.ServletRequest;
import jakarta.servlet.ServletResponse;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;

import java.io.IOException;

public final class AiwafServletFilter implements Filter {
    private final AiwafEngine engine;

    public AiwafServletFilter(AiwafEngine engine) {
        this.engine = engine;
        com.aiwaf.core.RuntimeTelemetry.configure("servlet", null,
                engine.config().monitoring() ? "monitor" : "block", engine.config().storageBackend);
    }

    @Override
    public void doFilter(ServletRequest request, ServletResponse response, FilterChain chain) throws IOException, ServletException {
        if (!(request instanceof HttpServletRequest httpReq) || !(response instanceof HttpServletResponse httpResp)) {
            chain.doFilter(request, response);
            return;
        }
        long start = System.currentTimeMillis();
        AiwafDecision listed = engine.evaluateBlocklist(ServletRequestMapper.clientIp(httpReq, engine.config()));
        if (listed != null) {
            // Refused before the body is read, which a blocked client could send slowly.
            IOException close = ServletRequestMapper.refuseUnread(httpReq, httpResp, listed.statusCode(), listed.reason());
            log(ServletRequestMapper.withoutBody(httpReq, java.util.Set.of(), engine.config()), listed,
                    listed.statusCode(), System.currentTimeMillis() - start);
            if (close != null) throw close;
            return;
        }
        BufferedServletRequest.Result buffered = BufferedServletRequest.prepare(httpReq, engine.config(),
                () -> engine.payloadUnchecked(ServletRequestMapper.withoutBody(httpReq, java.util.Set.of(), engine.config())));
        if (buffered.tooLarge()) {
            httpResp.sendError(413, "Request body too large");
            return;
        }
        HttpServletRequest inspectedRequest = buffered.request();
        AiwafRequest aiwafReq = ServletRequestMapper.from(
                inspectedRequest, java.util.Set.of(), engine.config(), buffered.preview());
        AiwafDecision decision = engine.evaluate(aiwafReq);
        if (!decision.allowed()) {
            httpResp.sendError(decision.statusCode(), decision.reason());
            log(aiwafReq, decision, decision.statusCode(), System.currentTimeMillis() - start);
            return;
        }
        chain.doFilter(inspectedRequest, response);
        log(aiwafReq, decision, httpResp.getStatus(), System.currentTimeMillis() - start);
    }

    private void log(AiwafRequest request, AiwafDecision decision, int status, long responseTimeMs) {
        if (engine.shouldApplyMiddleware(request, "logging")) {
            AiwafLoggingCore.log(engine.config(), request, decision, status, responseTimeMs, 0);
        }
    }
}
