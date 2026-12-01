import logging
from django.conf import settings
from aiwaf.core.middleware_plan import should_enable_geo, should_enable_logging
from aiwaf.core.middleware_plan import should_enable_uuid_tamper
from aiwaf.core.route_capabilities import detect_uuid_routes_in_django_resolver

_APPLIED = False
_MONITOR_AUTO = set()


def apply_legacy_settings() -> None:
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True
    _MONITOR_AUTO.clear()

    def set_if_missing(name, value):
        if not hasattr(settings, name):
            setattr(settings, name, value)
            return True
        return False

    # AIWAF_PROFILE fills in what isn't set explicitly; Django's rate defaults are 20 and 40.
    from aiwaf.core import profiles

    had_sql = hasattr(settings, "AIWAF_SQL_INJECTION_MODE")
    had_risk = hasattr(settings, "AIWAF_INJECTION_RISK_MODE")
    applied_profile = profiles.apply(
        {name: getattr(settings, name) for name in dir(settings) if name == profiles.PROFILE_SETTING},
        set_if_missing, rate_max=20, rate_flood=40,
    )
    if applied_profile == "monitor":
        if not had_sql and hasattr(settings, "AIWAF_SQL_INJECTION_MODE"):
            _MONITOR_AUTO.add("AIWAF_SQL_INJECTION_MODE")
        if not had_risk and hasattr(settings, "AIWAF_INJECTION_RISK_MODE"):
            _MONITOR_AUTO.add("AIWAF_INJECTION_RISK_MODE")

    legacy = getattr(settings, "AIWAF_SETTINGS", None)
    if not isinstance(legacy, dict):
        _expand_middleware_all_alias()
        return

    logger = logging.getLogger("aiwaf.settings")

    # Storage mode compatibility
    storage_type = legacy.get("STORAGE_TYPE")
    if storage_type:
        set_if_missing("AIWAF_STORAGE_MODE", storage_type)

    # Training mode compatibility
    training_mode = legacy.get("TRAINING_MODE")
    if training_mode is False:
        set_if_missing("AIWAF_DISABLE_AI", True)

    # Rate limiting compatibility
    rate = legacy.get("RATE_LIMITING")
    if isinstance(rate, dict):
        rpm = rate.get("REQUESTS_PER_MINUTE")
        if rpm is not None:
            set_if_missing("AIWAF_RATE_WINDOW", 60)
            set_if_missing("AIWAF_RATE_MAX", rpm)
        burst = rate.get("BURST_THRESHOLD")
        if burst is not None:
            set_if_missing("AIWAF_RATE_FLOOD", burst)

    # Exemptions compatibility
    exemptions = legacy.get("EXEMPTIONS")
    if isinstance(exemptions, dict):
        paths = exemptions.get("PATHS")
        if paths:
            set_if_missing("AIWAF_EXEMPT_PATHS", list(paths))
        ips = exemptions.get("IPS")
        if ips:
            set_if_missing("AIWAF_EXEMPT_IPS", list(ips))

    # Path rules compatibility
    path_rules = legacy.get("PATH_RULES")
    if path_rules is not None:
        set_if_missing(
            "AIWAF_PATH_RULES",
            list(path_rules) if isinstance(path_rules, (list, tuple)) else path_rules,
        )

    # Keyword detection compatibility
    keyword = legacy.get("KEYWORD_DETECTION")
    if isinstance(keyword, dict):
        enabled = keyword.get("ENABLED")
        if enabled is not None:
            set_if_missing("AIWAF_ENABLE_KEYWORD_LEARNING", bool(enabled))

        sensitivity = keyword.get("SENSITIVITY_LEVEL")
        sensitivity_map = {"low": 5, "medium": 10, "high": 20}
        if isinstance(sensitivity, str):
            mapped = sensitivity_map.get(sensitivity.lower())
            if mapped is not None:
                set_if_missing("AIWAF_DYNAMIC_TOP_N", mapped)

        patterns = keyword.get("CUSTOM_PATTERNS")
        if patterns:
            existing = list(getattr(settings, "AIWAF_MALICIOUS_KEYWORDS", []))
            merged = []
            for token in existing + list(patterns):
                if token not in merged:
                    merged.append(token)
            setattr(settings, "AIWAF_MALICIOUS_KEYWORDS", merged)

    # IP blocking compatibility
    ip_blocking = legacy.get("IP_BLOCKING")
    if isinstance(ip_blocking, dict):
        enabled = ip_blocking.get("ENABLED")
        if enabled is not None:
            set_if_missing("AIWAF_ENABLE_IP_BLOCKING", bool(enabled))
        allowlist = ip_blocking.get("ALLOWLIST")
        if allowlist:
            set_if_missing("AIWAF_EXEMPT_IPS", list(allowlist))

    # Logging compatibility (best-effort)
    logging_cfg = legacy.get("LOGGING")
    if isinstance(logging_cfg, dict):
        enabled = logging_cfg.get("ENABLED")
        if enabled is not None:
            set_if_missing("AIWAF_MIDDLEWARE_LOGGING", bool(enabled))
        level = logging_cfg.get("LEVEL")
        if level is not None:
            set_if_missing("AIWAF_LOG_LEVEL", level)
        log_format = logging_cfg.get("FORMAT")
        if log_format is not None:
            set_if_missing("AIWAF_LOG_FORMAT", log_format)

    if logger.isEnabledFor(logging.INFO):
        logger.info("Applied AIWAF_SETTINGS compatibility mapping.")

    _expand_middleware_all_alias()


def _expand_middleware_all_alias() -> None:
    middleware = list(getattr(settings, "MIDDLEWARE", []) or [])
    alias = "aiwaf.django.middleware.all"
    if alias not in middleware:
        return

    access_log = getattr(settings, "AIWAF_ACCESS_LOG", None)
    geo_enabled_flag = bool(getattr(settings, "AIWAF_GEO_BLOCK_ENABLED", False))
    static_block = getattr(settings, "AIWAF_GEO_BLOCK_COUNTRIES", []) or []
    has_uuid_routes = None
    try:
        from django.urls import get_resolver

        has_uuid_routes = detect_uuid_routes_in_django_resolver(get_resolver())
    except Exception:
        has_uuid_routes = None

    chain = [
        "aiwaf.django.middleware.JsonExceptionMiddleware",
        "aiwaf.django.middleware.IPAndKeywordBlockMiddleware",
        "aiwaf.django.middleware.RateLimitMiddleware",
        "aiwaf.django.middleware.AIAnomalyMiddleware",
        "aiwaf.django.middleware.HoneypotTimingMiddleware",
        "aiwaf.django.middleware.HeaderValidationMiddleware",
    ]
    if should_enable_uuid_tamper(has_uuid_routes=has_uuid_routes):
        chain.insert(5, "aiwaf.django.middleware.UUIDTamperMiddleware")
    if should_enable_geo(
        geo_enabled_flag=geo_enabled_flag,
        static_block_countries=static_block,
        dynamic_block_countries=[],
    ):
        chain.insert(1, "aiwaf.django.middleware.GeoBlockMiddleware")
    if should_enable_logging(access_log):
        chain.append("aiwaf.django.middleware_logger.AIWAFLoggerMiddleware")

    expanded = []
    for item in middleware:
        if item == alias:
            expanded.extend(chain)
        else:
            expanded.append(item)
    setattr(settings, "MIDDLEWARE", expanded)
