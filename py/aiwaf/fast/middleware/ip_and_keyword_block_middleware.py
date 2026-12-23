"""FastAPI IP/keyword blocking middleware."""

from starlette.middleware.base import BaseHTTPMiddleware
from fastapi.responses import JSONResponse

from ..blocklist import BlocklistManager
from ..storage import get_keyword_store
from ..utils import get_blocklist_extended_info, get_ip, is_exempt
from ..decorators import should_apply_middleware
from ...core.ip_keyword import evaluate_keyword_policy, extract_path_segments
from ...core.request_context import extract_query_keys_from_fastapi_request
from ...core.sql_injection import SQLInjectionPolicy, inspect_asgi_request
from ...core.request_engine import prepare_request_engine
from ...core.native_runtime import native_override
from ...core.runtime_storage import KeywordStore, CSVStorage
from ...core.policy_csv_storage import PolicyCSVStorage

_DEFAULT_EVALUATE = evaluate_keyword_policy
# Path words the keyword check never learns, besides any found in the app's routes.
DEFAULT_LEGITIMATE = frozenset({
    "profile", "user", "users", "account", "accounts", "settings", "dashboard",
    "home", "about", "contact", "help", "search", "list", "lists", "view",
    "views", "edit", "create", "update", "delete", "detail", "details", "api",
    "auth", "login", "logout", "register", "signup", "signin", "reset",
    "confirm", "activate", "verify", "page", "pages", "category", "categories",
    "tag", "tags", "post", "posts", "article", "articles", "blog", "blogs",
    "news", "item", "items", "admin", "administration", "manage", "manager",
    "control", "panel", "config", "configuration", "option", "options",
    "preference", "preferences",
})
_DEFAULT_INSPECT = inspect_asgi_request
_DEFAULT_ADD = KeywordStore.add_keyword
_DEFAULT_TOP = KeywordStore.get_top_keywords
_DEFAULT_QUERY_KEYS = extract_query_keys_from_fastapi_request


from aiwaf.core.route_risks import observer_for
from ..csv_pipeline import route_paths


class IPAndKeywordBlockMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, path_rules=None, malicious_keywords=None, sql_injection_mode=None, payload_max_bytes=None, source_app=None):
        super().__init__(app)
        self.sql_policy = SQLInjectionPolicy(sql_injection_mode, payload_max_bytes)
        self.path_rules = path_rules or []
        self.malicious_keywords = set(malicious_keywords or [
            ".php",
            "xmlrpc",
            "wp-",
            ".env",
            ".git",
            ".bak",
            "shell",
            "filemanager",
        ])
        self.keyword_learning_enabled = True
        self.dynamic_top_n = 10
        self.exempt_keywords = set()
        self.legitimate_path_keywords = set()
        self.safe_prefixes = set()
        self._source_app = source_app or app
        self._init_rich_policy(self._source_app)

    def _init_rich_policy(self, app):
        try:
            app_state = app
            state_obj = getattr(app_state, "state", None)
            cfg = getattr(state_obj, "aiwaf_config", None)
            if cfg is not None:
                self.keyword_learning_enabled = bool(cfg.get("ai_anomaly.enabled", True) if hasattr(cfg, "get") else True)
                self.dynamic_top_n = int(cfg.get("AIWAF_DYNAMIC_TOP_N", 10) if hasattr(cfg, "get") else 10)
        except Exception:
            pass
        # Conservative defaults mirroring Django baseline + route extraction.
        default_legitimate = set(DEFAULT_LEGITIMATE)
        from ..runtime_policy import route_keywords as discover_keywords
        route_keywords, safe_prefixes = discover_keywords(app)
        self.legitimate_path_keywords = default_legitimate | route_keywords
        self.safe_prefixes = safe_prefixes

    @staticmethod
    def _answered(request, response):
        """The app's response, or the finding in a multipart text field past the checked start."""
        finding = request.scope.get("aiwaf.late_finding")
        if not finding:
            return response
        request.state.aiwaf_blocked = True
        request.state.aiwaf_block_reason = finding.rule
        return JSONResponse({"error": finding.rule}, status_code=finding.status)

    async def dispatch(self, request, call_next):
        if not should_apply_middleware(request, "ip_keyword_block", self.path_rules):
            return await call_next(request)
        if is_exempt(request):
            return await call_next(request)

        if self._source_app is not request.app:
            self._source_app = request.app
            self._init_rich_policy(request.app)

        ip = get_ip(request)
        path = request.url.path.lower()
        from ..csv_pipeline import route_facts
        path_exists = route_facts(request.app.router, request.scope)[1]

        if BlocklistManager.is_blocked(ip):
            request.state.aiwaf_blocked = True
            request.state.aiwaf_block_reason = f"IP blocklisted: {ip}"
            from aiwaf.core.telemetry_hook import count_runtime_rule
            count_runtime_rule("blocklist", framework="fastapi")
            return JSONResponse({"error": "blocked"}, status_code=403)

        keyword_store = get_keyword_store()
        prepared = None
        cfg = getattr(request.app.state, 'aiwaf_config', None)
        has_config = cfg is not None and callable(getattr(cfg, 'get', None))
        use_rust = bool(cfg.get('AIWAF_USE_RUST', True) and cfg.get('AIWAF_RUST_CSV', True)) if has_config else True
        with native_override(use_rust):
            if (has_config and cfg.get('AIWAF_RUST_REQUEST_ENGINE', False)
                    and len(request.scope.get('query_string', b'')) <= self.sql_policy.max_bytes
                    and type(keyword_store) is KeywordStore and type(keyword_store.storage) in {CSVStorage, PolicyCSVStorage}
                    and getattr(keyword_store.add_keyword, '__func__', None) is _DEFAULT_ADD
                    and getattr(keyword_store.get_top_keywords, '__func__', None) is _DEFAULT_TOP
                    and extract_query_keys_from_fastapi_request is _DEFAULT_QUERY_KEYS
                    and evaluate_keyword_policy is _DEFAULT_EVALUATE and inspect_asgi_request is _DEFAULT_INSPECT):
                prepared = prepare_request_engine(self, enabled=True, policy=self.sql_policy,
                    path=request.url.path, query_context=str(request.url.query),
                    query_keys=extract_query_keys_from_fastapi_request(request), exists=path_exists,
                    learning=self.keyword_learning_enabled, top_n=self.dynamic_top_n,
                    file=(keyword_store.storage.data_dir / 'keywords.csv' if type(keyword_store.storage) is PolicyCSVStorage
                          else keyword_store.storage.file_path),
                    counts=type(keyword_store.storage) is CSVStorage, static=self.malicious_keywords,
                    legitimate=self.legitimate_path_keywords, exempt=self.exempt_keywords,
                    prefixes=self.safe_prefixes, malicious=self.malicious_keywords)
        def evaluate_combined(query, body):
            with native_override(bool(cfg.get('AIWAF_USE_RUST', True) and cfg.get('AIWAF_RUST_CSV', True))):
                return prepared[0](query, body)

        observer = observer_for(
            cfg.get('AIWAF_INJECTION_RISK_MODE') if has_config else None,
            (cfg.get('AIWAF_PATH_MANIFEST') or cfg.get('path_manifest') or cfg.get('PATH_MANIFEST')) if has_config else None,
            route_paths(request.scope), request.method,
            cfg.get('AIWAF_ROUTE_SCHEMA_MODE') if has_config else None,
            cfg.get('AIWAF_STRICT_INPUTS') if has_config else None,
            cfg.get('AIWAF_STRICT_INPUTS_ALLOW') if has_config else None,
            cfg.get('AIWAF_STRICT_INPUTS_EXEMPT') if has_config else None)
        # A field found as the app reads its form is answered after call_next (see _answered).
        request.scope.setdefault("aiwaf.late_finding", None)
        finding = (await inspect_asgi_request(request, self.sql_policy, evaluator=evaluate_combined, observer=observer)
                   if prepared else await inspect_asgi_request(request, self.sql_policy, observer=observer))
        if finding:
            request.state.aiwaf_blocked = True
            request.state.aiwaf_block_reason = finding.rule
            from aiwaf.core.telemetry_hook import count_runtime_rule
            count_runtime_rule("ip_keyword_block", framework="fastapi")
            return JSONResponse({"error": finding.rule}, status_code=finding.status)
        if prepared and prepared[1]:
            decision = prepared[1][0]
            if decision.block_reason:
                BlocklistManager.block(ip, decision.block_reason, extended_request_info=get_blocklist_extended_info(request))
                request.state.aiwaf_blocked = True
                request.state.aiwaf_block_reason = decision.block_reason
                from aiwaf.core.telemetry_hook import count_runtime_rule
                count_runtime_rule("ip_keyword_block", framework="fastapi")
                return JSONResponse({"error": "blocked"}, status_code=403)
            return self._answered(request, await call_next(request))
        dynamic_top = keyword_store.get_top_keywords(self.dynamic_top_n) if self.keyword_learning_enabled else []

        def _is_malicious_context(seg: str) -> bool:
            query = str(request.url.query).lower()
            if seg in query and any(token in query for token in ("union", "select", "drop", "insert", "script", "alert", "eval")):
                return True
            if "../" in path or "..\\" in path:
                return True
            if seg.startswith(".") and not path_exists:
                return True
            if (not path_exists) and any(ext in seg for ext in (".php", ".asp", ".jsp", ".cgi")):
                return True
            return False

        decision = evaluate_keyword_policy(
            path=request.url.path,
            query_keys=list(extract_query_keys_from_fastapi_request(request)),
            path_exists=path_exists,
            keyword_learning_enabled=self.keyword_learning_enabled,
            static_keywords=self.malicious_keywords,
            dynamic_keywords=dynamic_top,
            legitimate_keywords=set(self.legitimate_path_keywords),
            exempt_keywords=set(self.exempt_keywords),
            safe_prefixes=self.safe_prefixes,
            malicious_keywords=set(self.malicious_keywords),
            is_malicious_context=_is_malicious_context,
        )
        for seg in decision.learned_keywords:
            keyword_store.add_keyword(seg)
        if decision.block_reason:
            BlocklistManager.block(
                ip,
                decision.block_reason,
                extended_request_info=get_blocklist_extended_info(request),
            )
            request.state.aiwaf_blocked = True
            request.state.aiwaf_block_reason = decision.block_reason
            from aiwaf.core.telemetry_hook import count_runtime_rule
            count_runtime_rule("ip_keyword_block", framework="fastapi")
            return JSONResponse({"error": "blocked"}, status_code=403)

        return self._answered(request, await call_next(request))


# Compatibility aliases for callers using the previous terminology.
BlacklistManager = BlocklistManager
get_blacklist_extended_info = get_blocklist_extended_info
