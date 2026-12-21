# Flask-adapted HeaderValidationMiddleware
import re
from flask import request, jsonify, current_app
from .utils import get_blocklist_extended_info, get_ip, is_exempt
from .blocklist_manager import BlocklistManager
from .exemption_decorators import should_apply_middleware
from .storage import _get_data_dir
from aiwaf.core import rust_backend
from aiwaf.core import header_validation
from aiwaf.core import crawler_verification

def _get_min_quality_score(config_required_headers=None, method=None):
    default_min = current_app.config.get("AIWAF_HEADER_QUALITY_MIN_SCORE", 3)
    required_headers = header_validation.resolve_required_headers(config_required_headers, method)
    if not required_headers:
        return 0
    return default_min

from .monitor import monitored_init

class HeaderValidationMiddleware:
    def __init__(self, app=None):
        self.app = app
        if app is not None:
            self.init_app(app)

    @monitored_init
    def init_app(self, app):
        @app.before_request
        def before_request():
            # Check exemption status first - skip if exempt from header validation
            if not should_apply_middleware('header_validation'):
                return None  # Allow request to proceed without header validation
            
            # Legacy exemption check for backward compatibility
            if is_exempt(request):
                return None  # Allow request to proceed
            
            ip = get_ip()

            # A known bot confirmed by its IP ranges or DNS skips the header checks; one that only
            # claims to be a search crawler is refused (without being blocklisted, below).
            crawler_reason = None
            if current_app.config.get("AIWAF_VERIFY_CRAWLERS", True):
                verdict = crawler_verification.bot_verdict(
                    request.headers.get("User-Agent", ""), ip,
                    crawler_verification.allowed_bots(current_app.config.get("AIWAF_ALLOWED_BOTS")),
                    lists=crawler_verification.list_file(current_app.config.get("AIWAF_BOT_LIST_REFRESH"),
                                                         _get_data_dir()))
                if verdict == "verified":
                    return None
                if verdict == "unverified":
                    crawler_reason = crawler_verification.UNVERIFIED_CRAWLER_REASON

            req_method = (request.method or "GET").upper()
            configured_required = current_app.config.get("AIWAF_REQUIRED_HEADERS")

            effective_required_headers = header_validation.resolve_required_headers(configured_required, req_method)
            min_score = _get_min_quality_score(configured_required, req_method)

            used_rust, reason = (True, crawler_reason) if crawler_reason else rust_backend.evaluate_headers_full_default(
                request.environ, effective_required_headers, min_score
            )
            if not used_rust:
                reason = header_validation.evaluate_header_policy(
                    request.environ,
                    method=req_method,
                    config_required_headers=configured_required,
                    min_score=min_score,
                )

            if reason:
                # A User-Agent alone refuses the request but doesn't blocklist the address.
                if not crawler_verification.is_user_agent_only(reason):
                    BlocklistManager.block(
                        ip,
                        reason,
                        extended_request_info=get_blocklist_extended_info(request),
                    )
                logger = getattr(current_app, "aiwaf_logger", None)
                if logger is not None:
                    logger.mark_request_blocked(reason)
                from aiwaf.core.telemetry_hook import count_runtime_rule
                count_runtime_rule("header_validation", framework="flask")
                return jsonify({"error": "blocked"}), 403


# Compatibility aliases for callers using the previous terminology.
get_blacklist_extended_info = get_blocklist_extended_info
BlacklistManager = BlocklistManager
