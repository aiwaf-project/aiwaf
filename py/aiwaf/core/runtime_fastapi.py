"""
Main AIWAF class - orchestrates all security middleware components
"""
import os
import logging
import time
from typing import Optional, Dict, Any, Set, List
from fastapi import FastAPI
from contextlib import asynccontextmanager

from aiwaf import __version__ as AIWAF_VERSION
from .crawler_verification import list_file
from .runtime_config import AIWAFConfig, initialize_config
from .runtime_storage import initialize_storage, get_exemption_store, get_geo_block_store
from .runtime_blocklist import BlocklistManager
from .middleware_plan import plan_enabled_middlewares, should_enable_geo
from .route_capabilities import detect_uuid_routes_in_fastapi_app
from .path_manifest import get_effective_path_rules
from aiwaf.fast.middleware import (
    AIAnomalyMiddleware,
    AIWAFLoggingMiddleware,
    GeoBlockMiddleware,
    HeaderValidationMiddleware,
    HoneypotTimingMiddleware,
    IPAndKeywordBlockMiddleware,
    RateLimitMiddleware,
    UUIDTamperMiddleware,
)
from aiwaf.core.cache_backend import CacheBackendConfig, make_cache_backend

logger = logging.getLogger(__name__)


# FastAPI's regular header check skips these (aiwaf.core.runtime_utils.is_static_file and its
# static paths).
FASTAPI_STATIC_EXTENSIONS = ('.css', '.js', '.png', '.jpg', '.jpeg', '.gif', '.ico', '.svg', '.woff', '.woff2', '.ttf',
                             '.eot', '.otf', '.map', '.json', '.xml', '.txt', '.pdf', '.zip', '.tar', '.gz', '.webp', '.avif')
FASTAPI_STATIC_PATHS = ('/static/', '/media/', '/assets/', '/favicon.ico')


def core_header_patterns():
    from aiwaf.core import header_validation

    return header_validation.SUSPICIOUS_USER_AGENTS


class AIWAF:
    """
    AI Web Application Firewall for FastAPI.
    
    This class provides a comprehensive security middleware suite that includes:
    - Header validation to detect bots and malicious requests
    - IP blocklisting and allowlisting
    - Rate limiting
    - Request monitoring and logging
    
    Usage:
        ```python
        from fastapi import FastAPI
        from aiwaf import AIWAF
        
        app = FastAPI()
        aiwaf = AIWAF(app)
        ```
    """
    
    def __init__(
        self,
        app: Optional[FastAPI] = None,
        config: Optional[AIWAFConfig] = None,
        config_file: Optional[str] = None,
        middlewares: Optional[List[str]] = None,
        disable_middlewares: Optional[List[str]] = None,
        native_pipeline: Optional[bool] = None,
        **config_overrides
    ):
        """
        Initialize AIWAF.
        
        Args:
            app: FastAPI application instance
            config: Configuration object
            config_file: Path to configuration file
            **config_overrides: Configuration overrides
        """
        # Initialize configuration
        if config is not None:
            self.config = config
        else:
            self.config = initialize_config(config_file, **config_overrides)
        self.profile = self._apply_profile(config_overrides.get("profile"))
        
        # Initialize storage
        storage_config = self.config.get_storage_config()
        initialize_storage(**storage_config)
        
        # Auto-setup exemptions
        self._setup_auto_exemptions()
        
        self._requested_middlewares = middlewares
        self._disabled_middlewares = disable_middlewares
        # False keeps the regular middleware when the native pipeline would be the default.
        self.native_pipeline = native_pipeline
        self.native = False

        # Initialize middleware
        if app is not None:
            self.init_app(app)
        
        logger.info("AIWAF initialized successfully")
    
    def init_app(self, app: FastAPI):
        """
        Initialize AIWAF with a FastAPI application.
        
        Args:
            app: FastAPI application instance
        """
        self.app = app
        setattr(self.app.state, "aiwaf_config", self.config)
        setattr(
            self.app.state,
            "aiwaf_route_plan_version",
            self.config.get("route_plan_version", self.config.get("ROUTE_PLAN_VERSION", 0)),
        )
        
        # AIWAF_RECORD_INPUTS (a setting or the environment) records what each endpoint reads, for
        # init. Added first, so it sits closest to the endpoints.
        from aiwaf.core.input_recorder import AsgiInputRecorder, destination

        recording = self.config.get("AIWAF_RECORD_INPUTS")
        if destination(str(recording) if recording is not None else None) is not None:
            self.app.add_middleware(AsgiInputRecorder, path=str(recording) if recording is not None else None)

        # Add middleware in reverse order (FastAPI adds them in reverse)
        self._add_middleware()
        
        # Add startup and shutdown events
        self._add_lifecycle_events(app)
        
        logger.info("AIWAF integrated with FastAPI app")
    
    def _apply_profile(self, chosen=None) -> str:
        """AIWAF_PROFILE: its values replace those still at their built-in defaults."""
        from aiwaf.core import profiles

        name = profiles.activate(chosen or self.config.get(profiles.PROFILE_SETTING) or self.config.get("profile"))
        defaults = AIWAFConfig(load_from_env=False)
        nested = {
            "AIWAF_RATE_MAX": "rate_limiting.max_requests",
            "AIWAF_RATE_FLOOD": "rate_limiting.flood_threshold",
            "AIWAF_HEADER_VALIDATION_ENABLED": "header_validation.enabled",
            "AIWAF_SQL_INJECTION_MODE": "ip_keyword_block.sql_injection_mode",
        }
        self._monitor_auto = set()
        values = profiles.settings_for(name, defaults.get("rate_limiting.max_requests", 20),
                                       defaults.get("rate_limiting.flood_threshold", 40))
        for setting, value in values.items():
            if setting in nested:
                if self.config.get(nested[setting]) == defaults.get(nested[setting]):
                    self.config.set(nested[setting], value)
                    if name == "monitor":
                        self._monitor_auto.add(nested[setting])
            elif self.config.get(setting) is None and setting not in os.environ:
                self.config.set(setting, value)
                if name == "monitor":
                    self._monitor_auto.add(setting)
        if name == "monitor":
            profiles.LOGGER.warning("AIWAF monitor: nothing is blocked; what would be blocked is logged here")
        return name

    def _add(self, middleware, **options):
        """Adds AIWAF middleware; in monitor mode it logs what it would block instead of blocking."""
        from aiwaf.core import profiles
        from aiwaf.fast.monitor import monitored

        self.app.add_middleware(monitored(middleware) if profiles.monitoring() else middleware, **options)

    def _add_middleware(self):
        """Add middleware to the FastAPI app."""
        path_rules = get_effective_path_rules(
            self.config.get("path_rules", []) or self.config.get("PATH_RULES", []) or [],
            manifest_path=self.config.get("path_manifest", self.config.get("PATH_MANIFEST", ".aiwaf/paths.json")),
        )
        ordered_available = [
            "geo_block",
            "ip_keyword_block",
            "rate_limiting",
            "ai_anomaly",
            "honeypot",
            "uuid_tamper",
            "header_validation",
            "logging_middleware",
        ]
        middleware_key_map = {
            "geo_block": "geo_block",
            "ip_keyword_block": "ip_keyword_block",
            "rate_limiting": "rate_limiting",
            "ai_anomaly": "ai_anomaly",
            "honeypot": "honeypot",
            "uuid_tamper": "uuid_tamper",
            "header_validation": "header_validation",
            "logging_middleware": "logging_middleware",
            "rate_limit": "rate_limiting",
            "logging": "logging_middleware",
        }
        requested = None
        if self._requested_middlewares is not None:
            requested = [middleware_key_map.get(str(x), str(x)) for x in self._requested_middlewares]
        disabled = [middleware_key_map.get(str(x), str(x)) for x in (self._disabled_middlewares or [])]
        enabled = plan_enabled_middlewares(
            ordered_available=ordered_available,
            requested=requested,
            disabled=disabled,
            access_log=self.config.get("AIWAF_ACCESS_LOG"),
            geo_enabled_flag=bool(self.config.get("geo_block.enabled", False)),
            static_block_countries=self.config.get("geo_block.block_countries", []) or [],
            dynamic_block_countries=get_geo_block_store().get_countries(),
            has_uuid_routes=detect_uuid_routes_in_fastapi_app(self.app),
        )

        self.native = self._native_default(enabled, path_rules)
        if self.native:
            return
        from aiwaf.core.telemetry_hook import runtime_client
        runtime_client("fastapi", aiwaf_mode="monitor" if self.profile == "monitor" else "block",
                       storage_backend="other" if self.config.get("storage.backend") == "db"
                       else self.config.get("storage.backend"))
        if self.profile == "monitor":
            from aiwaf.core import profiles
            profiles.LOGGER.warning("AIWAF monitor: running the regular Python middleware (nothing is blocked; "
                                    "what would be blocked is logged here).")
        self._diagnostics = {"native": False, "engine": "python", "monitor": self.profile == "monitor"}

        # FastAPI executes middleware in reverse registration order.
        # Register in inverse of Django-equivalent chain:
        # Geo -> IP/Keyword -> Rate -> AI -> Honeypot -> UUID -> Header -> Logging
        if "logging_middleware" in enabled and self.config.is_enabled("logging_middleware"):
            logging_cfg = self.config.get("logging_middleware", {})
            self._add(
                AIWAFLoggingMiddleware,
                log_dir=logging_cfg.get("log_dir", "aiwaf_logs"),
                log_format=logging_cfg.get("log_format", "combined"),
                path_rules=path_rules,
            )

        # Header validation middleware
        if "header_validation" in enabled and self.config.is_enabled('header_validation'):
            header_config = self.config.get_header_validation_config()
            
            # Add the middleware to FastAPI
            self._add(
                HeaderValidationMiddleware,
                enabled=header_config.get('enabled', True),
                block_suspicious=header_config.get('block_suspicious', True),
                quality_threshold=header_config.get('quality_threshold', 3),
                exempt_paths=set(header_config.get('exempt_paths', [])),
                custom_suspicious_patterns=header_config.get('custom_suspicious_patterns', []),
                custom_legitimate_patterns=header_config.get('custom_legitimate_patterns', []),
                trust_legitimate_bots=header_config.get('trust_legitimate_bots', False),
                verify_crawlers=header_config.get('verify_crawlers', True),
                allowed_bots=header_config.get('allowed_bots'),
                bot_list_file=list_file(header_config.get('bot_list_refresh'),
                                        self.config.get('storage.data_dir') or os.environ.get('AIWAF_DATA_DIR')),
                path_rules=path_rules,
            )
            
            logger.info("Header validation middleware added")

        if "uuid_tamper" in enabled and self.config.is_enabled("uuid_tamper"):
            self._add(UUIDTamperMiddleware, path_rules=path_rules)

        if "honeypot" in enabled and self.config.is_enabled("honeypot"):
            honeypot_cfg = self.config.get("honeypot", {})
            self._add(
                HoneypotTimingMiddleware,
                min_form_time=honeypot_cfg.get("min_form_time", 1.0),
                max_page_time=honeypot_cfg.get("max_page_time", 240),
                skip_authenticated=honeypot_cfg.get("skip_authenticated", True),
                path_rules=path_rules,
            )

        if "ai_anomaly" in enabled and self.config.is_enabled("ai_anomaly"):
            anomaly_cfg = self.config.get("ai_anomaly", {})
            self._add(
                AIAnomalyMiddleware,
                source_app=self.app,
                enabled=anomaly_cfg.get("enabled", True),
                path_rules=path_rules,
            )

        if "rate_limiting" in enabled and self.config.is_enabled("rate_limiting"):
            rate_cfg = self.config.get_rate_limiting_config()
            cache_backend = None
            try:
                backend_name = rate_cfg.get("cache_backend", "memory")
                if str(backend_name).strip().lower() == "redis" and rate_cfg.get("redis_url"):
                    cache_backend = make_cache_backend(
                        CacheBackendConfig(
                            backend="redis",
                            redis_url=rate_cfg.get("redis_url"),
                            key_prefix=rate_cfg.get("cache_key_prefix", "aiwaf:rate:"),
                        )
                    )
            except Exception:
                cache_backend = None
            self._add(
                RateLimitMiddleware,
                max_requests=rate_cfg.get("max_requests", 20),
                window_seconds=rate_cfg.get("window_seconds", 10),
                flood_threshold=rate_cfg.get("flood_threshold", 40),
                key_mode=rate_cfg.get("key_mode", "ip_path"),
                soft_block_blocklist=rate_cfg.get("soft_block_blocklist", False),
                path_rules=path_rules,
                cache_backend=cache_backend,
            )

        if "ip_keyword_block" in enabled and self.config.is_enabled("ip_keyword_block"):
            ipkw_cfg = self.config.get("ip_keyword_block", {})
            self._add(
                IPAndKeywordBlockMiddleware,
                source_app=self.app,
                malicious_keywords=ipkw_cfg.get("malicious_keywords"),
                sql_injection_mode=ipkw_cfg.get("sql_injection_mode"),
                payload_max_bytes=ipkw_cfg.get("payload_max_bytes"),
                path_rules=path_rules,
            )

        geo_cfg = self.config.get("geo_block", {})
        geo_runtime_enabled = should_enable_geo(
            geo_enabled_flag=bool(geo_cfg.get("enabled", False)),
            static_block_countries=geo_cfg.get("block_countries", []) or [],
            dynamic_block_countries=get_geo_block_store().get_countries(),
        )
        if "geo_block" in enabled and geo_runtime_enabled:
            self._add(
                GeoBlockMiddleware,
                enabled=geo_runtime_enabled,
                allow_countries=geo_cfg.get("allow_countries", []),
                block_countries=geo_cfg.get("block_countries", []),
                path_rules=path_rules,
                use_rust=bool(self.config.get('AIWAF_USE_RUST', True) and self.config.get('AIWAF_RUST_CSV', True)),
            )
    
    def _native_default(self, enabled, path_rules=None) -> bool:
        """Run the native pipeline instead, when it can run these exact settings."""
        from aiwaf.core.native_settings import (_engine_supports, log_native_default, native_access_log,
                                                native_by_default, native_config_fastapi)

        monitor_auto = getattr(self, "_monitor_auto", set())
        saved_auto = {}
        if self.profile == "monitor" and monitor_auto:
            defaults = AIWAFConfig(load_from_env=False)
            for key in monitor_auto:
                saved_auto[key] = self.config.get(key)
                if key == "ip_keyword_block.sql_injection_mode":
                    self.config.set(key, defaults.get(key, "block"))
                elif isinstance(self.config._config, dict):
                    self.config._config.pop(key, None)

        conversion = native_config_fastapi(self.config)
        if self.profile == "monitor" and not conversion.config.get("monitor"):
            conversion.config["monitor"] = True
            if not _engine_supports("monitor"):
                conversion.note("AIWAF_PROFILE", "not carried",
                                "Native monitor mode needs a newer aiwaf-rust: pip install -U aiwaf-rust")
        geo_cfg = self.config.get("geo_block", {}) or {}
        geo = should_enable_geo(
            geo_enabled_flag=bool(geo_cfg.get("enabled", False)),
            static_block_countries=geo_cfg.get("block_countries", []) or [],
            dynamic_block_countries=get_geo_block_store().get_countries(),
        )
        # The stages the regular middleware would register below, under their native names.
        sections = [("geo_block", "geo_block"), ("ip_keyword_block", "ip_keyword_block"), ("rate_limiting", "rate_limit"),
                    ("ai_anomaly", "ai_anomaly"), ("honeypot", "honeypot"), ("uuid_tamper", "uuid_tamper"),
                    ("header_validation", "header_validation"), ("logging_middleware", "logging")]
        stages = [stage for section, stage in sections
                  if section in enabled and (geo if section == "geo_block" else self.config.is_enabled(section))]
        logging_cfg = self.config.get("logging_middleware", {}) or {}
        # Requests are logged by the regular logging middleware, beside the native pipeline, in the
        # app's format and files. It runs innermost, so it never logs requests AIWAF blocked.
        regular_log = "logging" in stages
        if regular_log:
            stages.remove("logging")
        conversion.config["enabled"] = stages
        if "ip_keyword_block" in stages or "ai_anomaly" in stages:
            from aiwaf.fast.middleware.ip_and_keyword_block_middleware import DEFAULT_LEGITIMATE
            from aiwaf.fast.runtime_policy import route_keywords

            keywords, prefixes = route_keywords(self.app)
            conversion.config["legitimate_keywords"] = sorted(DEFAULT_LEGITIMATE | keywords)
            conversion.config["safe_prefixes"] = sorted(prefixes)
        if "ai_anomaly" in stages:
            from aiwaf.core.native_settings import carry_learning
            from aiwaf.fast.middleware.anomaly_middleware import STATIC_KW

            carry_learning(conversion, "fastapi", STATIC_KW)
        if "header_validation" in stages:
            # FastAPI's regular header check skips static files and also flags a bare Mozilla/5.0.
            from aiwaf.core.native_settings import _engine_supports
            from aiwaf.fast.middleware.header_validation import HeaderValidationMiddleware

            if _engine_supports("header_skip") and _engine_supports("extra_user_agents"):
                conversion.config["header_skip_extensions"] = sorted(FASTAPI_STATIC_EXTENSIONS)
                conversion.config["header_skip_paths"] = list(FASTAPI_STATIC_PATHS)
                extra = HeaderValidationMiddleware.SUSPICIOUS_USER_AGENTS[len(core_header_patterns()):]
                conversion.config["extra_suspicious_user_agents"] = list(extra)
            else:
                conversion.note("header_validation", "changed", "The regular header check skips static files and "
                                                                "flags a bare Mozilla/5.0; the installed aiwaf-rust "
                                                                "can't. Upgrade it: pip install -U aiwaf-rust")
        # The log directory only places the request log, decided below.
        conversion.notes = [note for note in conversion.notes if note.setting not in (
            "logging_middleware", "logging_middleware.log_dir", "logging_middleware.log_format")]
        conversion.config.pop("log_path", None)
        if "logging" in stages:
            log_dir = (self.config.get("logging_middleware", {}) or {}).get("log_dir", "aiwaf_logs")
            native_access_log(conversion, "logging_middleware", log_dir)
        def _restore_monitor_auto():
            for key, value in saved_auto.items():
                self.config.set(key, value)

        if not native_by_default(conversion, choice=self.native_pipeline, framework="FastAPI"):
            _restore_monitor_auto()
            return False
        from aiwaf.core.native_settings import log_native_fallback
        from aiwaf.fast.csv_pipeline import NativeAIWAFMiddleware

        try:
            # FastAPI builds middleware when the app starts, too late to choose the regular
            # middleware instead, so build one now to see that it can start.
            probe = NativeAIWAFMiddleware(self.app, config=dict(conversion.config), aiwaf_config=self.config, stores_ready=True, source_app=self.app)
        except Exception as error:
            _restore_monitor_auto()
            log_native_fallback("FastAPI", error)
            return False
        log_native_default("FastAPI", monitor=bool(conversion.config.get("monitor")))
        self._diagnostics = probe.diagnostics()
        if regular_log:
            # Registered first, innermost, where the regular chain puts it. The same logging as
            # the regular middleware's, as plain ASGI, which costs far less.
            from aiwaf.fast.middleware.logging_middleware import ASGIRequestLogger

            self.app.add_middleware(ASGIRequestLogger, log_dir=logging_cfg.get("log_dir", "aiwaf_logs"),
                                    log_format=logging_cfg.get("log_format", "combined"), path_rules=path_rules)
        self.app.add_middleware(NativeAIWAFMiddleware, config=dict(conversion.config), aiwaf_config=self.config,
                                stores_ready=True, source_app=self.app)
        return True

    def diagnostics(self) -> Dict[str, Any]:
        return dict(getattr(self, "_diagnostics", {"native": bool(self.native), "monitor": self.profile == "monitor"}))

    def _add_lifecycle_events(self, app: FastAPI):
        """Add startup and shutdown events."""
        if app.router.lifespan_context is not None:
            logger.debug("Lifespan context already set on app; skipping AIWAF lifecycle registration")
            return

        @asynccontextmanager
        async def aiwaf_lifespan(app: FastAPI):
            """Lifespan context handling AIWAF startup/shutdown tasks."""
            logger.info("AIWAF startup tasks initiated")
            
            # Cleanup expired blocks
            if self.config.get('blocklist.auto_unblock_enabled', True):
                cleaned = BlocklistManager.cleanup_expired()
                if cleaned > 0:
                    logger.info(f"Cleaned up {cleaned} expired blocks on startup")
            
            try:
                yield
            finally:
                logger.info("AIWAF shutdown tasks initiated")
                storage_backend = self.config.get('storage.backend')
                if storage_backend == 'file':
                    logger.info("Saving AIWAF data to file")
        
        app.router.lifespan_context = aiwaf_lifespan
        logger.info("AIWAF lifespan events registered")
    
    def _setup_auto_exemptions(self):
        """Setup automatic IP exemptions."""
        exemption_config = self.config.get('exemptions', {})
        
        if exemption_config.get('private_ips_exempted', True):
            exemption_store = get_exemption_store()
            
            # Add common private IP patterns
            private_patterns = exemption_config.get('auto_exempt_patterns', [])
            for pattern in private_patterns:
                exemption_store.add_pattern(pattern, "Auto-exempt private IPs")
            
            logger.info(f"Auto-exempted {len(private_patterns)} private IP patterns")
    
    def add_exemption(self, ip: str, reason: str = "Manual exemption"):
        """
        Add an IP to the exemption list.
        
        Args:
            ip: IP address to exempt
            reason: Reason for exemption
        """
        BlocklistManager.add_to_allowlist(ip, reason)
        logger.info(f"IP {ip} added to exemption list: {reason}")
    
    def remove_exemption(self, ip: str) -> bool:
        """
        Remove an IP from the exemption list.
        
        Args:
            ip: IP address to remove
            
        Returns:
            True if removed successfully
        """
        result = BlocklistManager.remove_from_allowlist(ip)
        if result:
            logger.info(f"IP {ip} removed from exemption list")
        return result
    
    def block_ip(self, ip: str, reason: str, duration: Optional[int] = None) -> bool:
        """
        Block an IP address.
        
        Args:
            ip: IP address to block
            reason: Reason for blocking
            duration: Block duration in seconds (None for permanent)
            
        Returns:
            True if blocked successfully
        """
        return BlocklistManager.block(ip, reason, duration)
    
    def unblock_ip(self, ip: str) -> bool:
        """
        Unblock an IP address.
        
        Args:
            ip: IP address to unblock
            
        Returns:
            True if unblocked successfully
        """
        return BlocklistManager.unblock(ip)
    
    def is_blocked(self, ip: str) -> bool:
        """
        Check if an IP is blocked.
        
        Args:
            ip: IP address to check
            
        Returns:
            True if blocked
        """
        return BlocklistManager.is_blocked(ip)
    
    def is_exempted(self, ip: str) -> bool:
        """
        Check if an IP is exempted.
        
        Args:
            ip: IP address to check
            
        Returns:
            True if exempted
        """
        return BlocklistManager.is_allowlisted(ip)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive AIWAF statistics.
        
        Returns:
            Statistics dictionary
        """
        stats = {
            'aiwaf': {
                'version': AIWAF_VERSION,
                'enabled_features': [
                    feature for feature in ['header_validation', 'rate_limiting', 'blocklist']
                    if self.config.is_enabled(feature)
                ]
            },
            'blocklist': BlocklistManager.get_statistics(),
            'allowlist': BlocklistManager.get_allowlist(),
            'configuration': {
                'storage_backend': self.config.get('storage.backend'),
                'header_validation_enabled': self.config.is_enabled('header_validation'),
                'rate_limiting_enabled': self.config.is_enabled('rate_limiting'),
                'quality_threshold': self.config.get('header_validation.quality_threshold'),
                'rate_limit': {
                    'max_requests': self.config.get('rate_limiting.max_requests'),
                    'window_seconds': self.config.get('rate_limiting.window_seconds')
                }
            }
        }
        
        return stats
    
    def get_recent_activity(self, hours: int = 24) -> Dict[str, Any]:
        """
        Get recent security activity.
        
        Args:
            hours: Hours to look back
            
        Returns:
            Recent activity summary
        """
        recent_blocks = BlocklistManager.get_recent_blocks(hours)
        top_reasons = BlocklistManager.get_top_blocked_reasons()
        
        return {
            'recent_blocks': recent_blocks,
            'top_block_reasons': top_reasons,
            'summary': {
                'blocks_in_period': len(recent_blocks),
                'unique_ips': len(set(block['ip'] for block in recent_blocks)),
                'most_common_reason': top_reasons[0]['reason'] if top_reasons else 'None'
            }
        }
    
    def enable_feature(self, feature: str):
        """
        Enable a security feature.
        
        Args:
            feature: Feature name ('header_validation', 'rate_limiting')
        """
        self.config.enable_feature(feature)
        logger.info(f"Feature enabled: {feature}")
    
    def disable_feature(self, feature: str):
        """
        Disable a security feature.
        
        Args:
            feature: Feature name
        """
        self.config.disable_feature(feature)
        logger.info(f"Feature disabled: {feature}")
    
    def update_config(self, updates: Dict[str, Any]):
        """
        Update configuration at runtime.
        
        Args:
            updates: Configuration updates
        """
        self.config.update(updates)
        
        # Validate updated configuration
        errors = self.config.validate()
        if errors:
            logger.error(f"Configuration validation failed: {errors}")
            raise ValueError(f"Invalid configuration: {errors}")
        
        logger.info("Configuration updated successfully")
    
    def save_config(self, config_file: str):
        """
        Save current configuration to file.
        
        Args:
            config_file: Path to save configuration
        """
        self.config.save_to_file(config_file)
    
    def cleanup(self):
        """Perform cleanup tasks."""
        # Cleanup expired blocks
        cleaned_blocks = BlocklistManager.cleanup_expired()
        
        # Cleanup rate limiter
        # (Rate limiter cleans itself automatically)
        
        logger.info(f"Cleanup completed: {cleaned_blocks} expired blocks removed")
        
        return {
            'cleaned_blocks': cleaned_blocks
        }
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check of AIWAF components.
        
        Returns:
            Health check results
        """
        health = {
            'status': 'healthy',
            'components': {},
            'errors': []
        }
        
        try:
            # Check storage
            from .runtime_storage import get_storage
            storage = get_storage()
            test_key = '__aiwaf_health_check__'
            storage.set(test_key, 'test', ttl=60)
            if storage.get(test_key) == 'test':
                health['components']['storage'] = 'healthy'
                storage.delete(test_key)
            else:
                health['components']['storage'] = 'unhealthy'
                health['errors'].append('Storage read/write test failed')
        
        except Exception as e:
            health['components']['storage'] = 'error'
            health['errors'].append(f'Storage error: {str(e)}')
        
        try:
            # Check blocklist
            stats = BlocklistManager.get_statistics()
            health['components']['blocklist'] = 'healthy'
        except Exception as e:
            health['components']['blocklist'] = 'error'
            health['errors'].append(f'Blocklist error: {str(e)}')
        
        try:
            # Check exemption store
            exemption_store = get_exemption_store()
            exemption_store.is_exempted('127.0.0.1')  # Test call
            health['components']['exemptions'] = 'healthy'
        except Exception as e:
            health['components']['exemptions'] = 'error'
            health['errors'].append(f'Exemption store error: {str(e)}')
        
        # Overall health
        if health['errors']:
            health['status'] = 'unhealthy' if any('error' in str(e) for e in health['errors']) else 'degraded'
        
        return health
    
    def export_data(self) -> Dict[str, Any]:
        """
        Export AIWAF data for backup or analysis.
        
        Returns:
            Exported data
        """
        return {
            'configuration': self.config.get_all(),
            'statistics': self.get_statistics(),
            'recent_activity': self.get_recent_activity(),
            'health': self.health_check(),
            'export_timestamp': time.time()
        }
    
    def __repr__(self) -> str:
        """String representation of AIWAF instance."""
        enabled_features = [
            feature for feature in ['header_validation', 'rate_limiting']
            if self.config.is_enabled(feature)
        ]
        
        return f"AIWAF(features={enabled_features}, storage={self.config.get('storage.backend')})"


# Compatibility aliases for callers using the previous terminology.
BlacklistManager = BlocklistManager
