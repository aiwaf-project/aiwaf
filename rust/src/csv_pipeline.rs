//! Rust-owned enforcement with CSV state and optional delegated honeypot cache I/O.
use crate::{csv_runtime as csv, runtime_policy as policy};
use aiwaf_core::client_ip::rate_limit_address;
use aiwaf_core::payload::decode;
use aiwaf_core::pipeline::{
    self, EXEMPT_PATHS, Finding, FormEvent, LEGITIMATE_KEYWORDS, PayloadPolicy, Refusal, STAGES, Sent, Stages,
};
use aiwaf_core::{
    HeaderLimits, IsolationForest, RecentEntryInput, analyze_recent_behavior, validate_headers_full,
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering},
    },
};

/// Monitor mode's shadow state is bounded, as the WASM engine bounds its learned keywords: past
/// these sizes, new keywords and blocks aren't remembered (the request is still reported).
const MAX_SHADOW_KEYWORDS: usize = 4096;
const MAX_SHADOW_BLOCKS: usize = 10_000;
const ALLOWLIST_CSV: &str = "allowlist.csv";
const BLOCKLIST_CSV: &str = "blocklist.csv";
/// Files written under the earlier list names, moved to the current ones on first use.
const LEGACY_LIST_FILES: [(&str, &str); 2] = [("whitelist.csv", ALLOWLIST_CSV), ("blacklist.csv", BLOCKLIST_CSV)];

const BLOCKLIST_HEADERS: [&str; 12] = [
    "ip",
    "reason",
    "reputation_reason",
    "added_date",
    "extended_request_info",
    "score",
    "offenses",
    "blocked_at",
    "expires_at",
    "duration",
    "permanent",
    "reasons",
];
const LOG_HEADERS: [&str; 11] = [
    "timestamp",
    "ip",
    "method",
    "path",
    "status_code",
    "content_length",
    "response_time_ms",
    "referer",
    "user_agent",
    "blocked",
    "block_reason",
];

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Profile {
    data_dir: String,
    enabled: HashSet<String>,
    exempt_paths: Vec<String>,
    exempt_ips: HashSet<String>,
    sql_mode: String,
    max_bytes: usize,
    learning: bool,
    top_n: usize,
    static_keywords: HashSet<String>,
    legitimate_keywords: HashSet<String>,
    exempt_keywords: HashSet<String>,
    safe_prefixes: Vec<String>,
    geo_allow: HashSet<String>,
    geo_block: HashSet<String>,
    rate_backend: String,
    rate_key_mode: String,
    rate_window: f64,
    rate_max: i64,
    rate_flood: i64,
    #[serde(alias = "soft_block_blacklist")]
    soft_block_blocklist: bool,
    ip_blocking: bool,
    block_duration: Option<i64>,
    min_form_time: f64,
    max_page_time: f64,
    skip_authenticated: bool,
    honeypot_backend: String,
    uuid_score_enabled: bool,
    uuid_window: f64,
    uuid_threshold: i64,
    uuid_malformed_weight: i64,
    uuid_not_found_weight: i64,
    uuid_success_decay: i64,
    required_headers: Vec<String>,
    /// Required headers for particular methods (as given; the regular check looks methods up
    /// in uppercase); other methods use required_headers.
    required_headers_by_method: HashMap<String, Vec<String>>,
    /// The header check skips paths (lowercased) ending in one of these or starting with one of
    /// those, as Django's regular header check skips static files.
    header_skip_extensions: Vec<String>,
    header_skip_paths: Vec<String>,
    /// Suspicious User-Agent patterns checked after the built-in ones (Python regex syntax the
    /// regex crate shares), as FastAPI's regular header check adds one.
    extra_suspicious_user_agents: Vec<String>,
    header_min_score: i32,
    /// The header check's caps, as the regular middleware's AIWAF_MAX_HEADER_BYTES and friends.
    header_max_bytes: usize,
    header_max_count: usize,
    header_max_user_agent: usize,
    header_max_accept: usize,
    /// User agents blocked by substring, after the legitimate-bot and suspicious-pattern checks.
    blocked_user_agents: Vec<String>,
    anomaly_window: f64,
    anomaly_keywords: Vec<String>,
    /// The regular middleware whose keyword-learning rule the anomaly stage follows: "django",
    /// "flask" or "fastapi"; empty for the native rule.
    learn_context: String,
    /// Words never learned, replacing the native exclusions, as the regular middleware has them.
    learn_exclude: Option<HashSet<String>>,
    log_path: String,
    log_fsync: bool,
    /// "csv" keeps the blocklist, exemptions, keywords and countries in data_dir. "host" takes them
    /// as request facts and returns blocks and learned keywords as effects for the host's stores.
    policy_store: String,
    /// What the inputs init saved for each route do, as AIWAF_ROUTE_SCHEMA_MODE: "enforce",
    /// "monitor" or "off". The route manifest is given as JSON in route_manifest.
    route_schema_mode: String,
    route_manifest: Value,
    /// Evaluate every rule and keep rate/scoring/blocklist state in shadow storage without blocking.
    monitor: bool,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            data_dir: "aiwaf_data".into(),
            enabled: STAGES.map(str::to_owned).into(),
            exempt_paths: EXEMPT_PATHS.map(str::to_owned).into(),
            exempt_ips: HashSet::new(),
            sql_mode: "block".into(),
            max_bytes: 65536,
            learning: true,
            top_n: 10,
            static_keywords: [
                ".php",
                "xmlrpc",
                "wp-",
                ".env",
                ".git",
                ".bak",
                "shell",
                "filemanager",
            ]
            .map(str::to_owned)
            .into(),
            legitimate_keywords: LEGITIMATE_KEYWORDS.map(str::to_owned).into(),
            exempt_keywords: HashSet::new(),
            safe_prefixes: vec![],
            geo_allow: HashSet::new(),
            geo_block: HashSet::new(),
            rate_backend: "memory".into(),
            rate_key_mode: "ip_path".into(),
            rate_window: 10.0,
            rate_max: 20,
            rate_flood: 40,
            soft_block_blocklist: false,
            ip_blocking: true,
            block_duration: None,
            min_form_time: 1.0,
            max_page_time: 240.0,
            skip_authenticated: true,
            honeypot_backend: "csv".into(),
            uuid_score_enabled: true,
            uuid_window: 60.0,
            uuid_threshold: 5,
            uuid_malformed_weight: 5,
            uuid_not_found_weight: 1,
            uuid_success_decay: 2,
            required_headers: vec!["HTTP_USER_AGENT".into(), "HTTP_ACCEPT".into()],
            required_headers_by_method: HashMap::new(),
            header_skip_extensions: vec![],
            header_skip_paths: vec![],
            extra_suspicious_user_agents: vec![],
            header_min_score: 3,
            header_max_bytes: 32 * 1024,
            header_max_count: 100,
            header_max_user_agent: 500,
            header_max_accept: 4096,
            blocked_user_agents: vec![],
            anomaly_window: 60.0,
            anomaly_keywords: [
                "admin",
                "wp-admin",
                "wp-content",
                "wp-includes",
                "wp-config",
                "xmlrpc",
                "phpmyadmin",
                "adminer",
                "config",
                "configuration",
                "settings",
                "setup",
                "install",
                "installer",
                "backup",
                "database",
                "mysql",
                "sql",
                "dump",
                ".env",
                ".git",
                ".htaccess",
                ".htpasswd",
                "passwd",
                "shadow",
                "robots",
                "cgi-bin",
                "scripts",
                "shell",
                "cmd",
                "exec",
                "system",
                "eval",
                "base64",
                "union",
                "select",
                "drop",
                "delete",
                "insert",
                "update",
                "script",
                "javascript",
                "onload",
                "onerror",
                "onclick",
                "document",
                "cookie",
                "alert",
            ]
            .map(str::to_owned)
            .to_vec(),
            learn_context: String::new(),
            learn_exclude: None,
            log_path: String::new(),
            log_fsync: false,
            policy_store: "csv".into(),
            route_schema_mode: "off".into(),
            route_manifest: Value::Null,
            monitor: false,
        }
    }
}

/// Moves a list file written under its earlier name (whitelist.csv, blacklist.csv) to its current
/// one. Nothing happens when the current file already exists, so a data directory that has both
/// keeps using the current file and leaves the earlier one alone.
fn move_legacy_list(legacy: &str, current: &str) -> PyResult<()> {
    if Path::new(current).exists() || !Path::new(legacy).exists() {
        return Ok(());
    }
    match std::fs::rename(legacy, current) {
        Ok(()) => Ok(()),
        // Another process moved it first.
        Err(_) if Path::new(current).exists() => Ok(()),
        Err(error) => Err(PyValueError::new_err(format!("Could not move {legacy} to {current}: {error}"))),
    }
}

fn strings(values: &[&str]) -> Vec<String> {
    values.iter().map(|s| (*s).into()).collect()
}
fn err(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}
#[derive(Clone)]
struct Facts {
    ip: String,
    path: String,
    method: String,
    headers: HashMap<String, String>,
    exists: bool,
    now: f64,
    date: String,
    active: HashSet<String>,
    uuid: Option<String>,
    exempt: bool,
    query: String,
    /// The rule a route-specific check matched, found by the adapter with the shared checker.
    route_rule: Option<String>,
    /// The path as the manifest may have it, without the prefix the app is served under, best first.
    route_paths: Vec<String>,
    /// Rate window, limit and flood threshold for this path, after any path-rule override.
    rate: (f64, i64, i64),
    /// With policy_store "host": whether the host's blocklist has this IP, its learned keywords
    /// and its blocked countries.
    blocked: Option<bool>,
    dynamic_keywords: Option<Vec<String>>,
    geo_countries: Option<HashSet<String>>,
    /// Writes for the host's stores, shared with the request context.
    effects: Arc<Mutex<Vec<(String, Vec<String>)>>>,
    /// Blocklist entry suppressed by monitor mode: (ip, reason).
    monitor_blocklist: Arc<Mutex<Option<(String, String)>>>,
}
#[pyclass]
pub struct NativePipelineRequest {
    owner: u64,
    facts: Facts,
    status: i32,
    reason: String,
    finished: AtomicBool,
    started: std::time::Instant,
    /// A SQL finding allowed through because sql_mode is "monitor", for the adapter to log.
    sql_monitor: Option<String>,
    /// The route schema review's log line, as JSON, for the adapter to log.
    schema_event: Option<String>,
    /// The stage that blocked this request, when one did: in begin, or after the response.
    blocked_stage: Mutex<String>,
    /// Suppress-mode decision captured during begin or finish: (status, reason, stage).
    would_status: AtomicI32,
    would_reason: Mutex<String>,
    would_stage: Mutex<String>,
    would_blocklist: Mutex<Option<(String, String)>>,
}

#[pymethods]
impl NativePipelineRequest {
    #[getter]
    fn sql_monitor(&self) -> Option<String> {
        self.sql_monitor.clone()
    }

    #[getter]
    fn schema_event(&self) -> Option<String> {
        self.schema_event.clone()
    }

    /// The stage that blocked this request ("geo_block", "rate_limit" and so on), or None.
    #[getter]
    fn blocked_stage(&self) -> Option<String> {
        let stage = self.blocked_stage.lock().unwrap_or_else(|e| e.into_inner());
        (!stage.is_empty()).then(|| stage.clone())
    }

    /// Monitor-mode decision that would have blocked: (status, reason, stage), or None.
    #[getter]
    fn would_block(&self) -> Option<(i32, String, String)> {
        let status = self.would_status.load(Ordering::Relaxed);
        if status == 0 {
            return None;
        }
        let reason = self.would_reason.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let stage = self.would_stage.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((status, reason, stage))
    }

    /// Returns pending monitor logs (would_block, would_blocklist) and clears them so begin/finish log once each.
    fn take_monitor_events(&self) -> (Option<(i32, String, String)>, Option<(String, String)>) {
        let status = self.would_status.swap(0, Ordering::Relaxed);
        let would_block = if status != 0 {
            let reason = std::mem::take(&mut *self.would_reason.lock().unwrap_or_else(|e| e.into_inner()));
            let stage = std::mem::take(&mut *self.would_stage.lock().unwrap_or_else(|e| e.into_inner()));
            Some((status, reason, stage))
        } else {
            None
        };
        let would_blocklist = self.would_blocklist.lock().unwrap_or_else(|e| e.into_inner()).take();
        (would_block, would_blocklist)
    }

    /// With policy_store "host": the blocks and learned keywords to write, as ("block", [ip, reason])
    /// and ("keywords", [...]). Each call returns what's new since the last one.
    fn take_effects(&self) -> PyResult<Vec<(String, Vec<String>)>> {
        Ok(std::mem::take(
            &mut *self.facts.effects.lock().map_err(err)?,
        ))
    }
}
#[derive(Default)]
struct State {
    rates: HashMap<String, Vec<f64>>,
    honeypot: HashMap<String, (f64, f64)>,
    uuid: HashMap<String, Vec<(f64, i64)>>,
    histories: HashMap<String, Vec<(RecentEntryInput, f64)>>,
    shadow_blocks: HashMap<String, f64>,
    shadow_keywords: HashSet<String>,
    cleanup_at: f64,
    /// The largest rate window used so far, so overrides with longer windows aren't pruned early.
    rate_window: f64,
    model: Option<Arc<IsolationForest>>,
    /// What this process learned, for the "flask" learning rule.
    learned_here: HashSet<String>,
}
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static LOG_FAILURE_REPORTED: AtomicBool = AtomicBool::new(false);
#[pyclass]
pub struct NativeCSVPipeline {
    profile: Profile,
    state: Mutex<State>,
    id: u64,
    processed: AtomicU64,
    honeypot_cache: Option<Py<PyAny>>,
    /// With rate_backend "counter": shared window counts, such as Redis, from the adapter.
    rate_counter: Option<Py<PyAny>>,
    header_limits: HeaderLimits,
    /// The route manifest's saved inputs, when route_schema_mode isn't "off".
    schema: Option<aiwaf_core::route_risks::RouteRisks>,
}

impl NativeCSVPipeline {
    fn host(&self) -> bool {
        self.profile.policy_store == "host"
    }
    fn effect(&self, f: &Facts, kind: &str, values: Vec<String>) -> PyResult<()> {
        f.effects.lock().map_err(err)?.push((kind.into(), values));
        Ok(())
    }
    fn is_blocklisted(&self, py: Python<'_>, f: &Facts) -> PyResult<bool> {
        if self.profile.monitor {
            let shadow = self
                .state
                .lock()
                .map_err(err)?
                .shadow_blocks
                .get(&f.ip)
                .is_some_and(|expiry| *expiry == 0.0 || *expiry > f.now);
            if shadow {
                return Ok(true);
            }
        }
        if self.host() {
            return Ok(f.blocked.unwrap_or(false));
        }
        csv::csv_blocklist_check(
            py,
            self.file(BLOCKLIST_CSV),
            strings(&BLOCKLIST_HEADERS),
            f.ip.clone(),
            f.now,
        )
    }
    /// The segments of a 404 probe the anomaly stage learns as keywords. `learn_context` picks
    /// the regular middleware whose rule it follows: "django", "flask" or "fastapi"; by default
    /// the native rule. With `learn_exclude`, exactly those words (and, for "flask", what this
    /// process already learned) are never learned.
    fn learned_segments(&self, f: &Facts) -> Vec<String> {
        let p = &self.profile;
        static SEGMENTS: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        let split = SEGMENTS.get_or_init(|| regex::Regex::new(r"\W+").unwrap());
        let lower = f.path.to_lowercase();
        let query_lower = f.query.to_lowercase();
        let query_keys: Vec<String> = f
            .query
            .split('&')
            .map(|part| decode(part.split('=').next().unwrap_or("").as_bytes()))
            .collect();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        // Flask counts its anomaly keywords (the exclusions) and what it learned as malicious.
        let flask_known = |seg: &str, state: &State| {
            p.learn_exclude.as_ref().map_or_else(|| p.static_keywords.contains(seg), |ex| ex.contains(seg))
                || state.learned_here.contains(seg)
        };
        let path_wide = match p.learn_context.as_str() {
            // aiwaf.django.middleware.AIAnomalyMiddleware._is_malicious_context
            "django" => {
                split.split(&f.path).filter(|seg| p.static_keywords.contains(*seg)).count() > 1
                    || ["../", "..\\", ".env", "wp-admin", "phpmyadmin", "config", "backup", "database", "mysql",
                        "passwd", "shadow"]
                        .iter()
                        .any(|s| lower.contains(s))
                    || query_keys.iter().any(|key| ["cmd", "exec", "system", "shell"].contains(&key.as_str()))
                    || ["%2e%2e", "%252e", "%c0%ae"].iter().any(|s| f.path.contains(s))
            }
            // aiwaf.flask.anomaly_middleware.AIAnomalyMiddleware._is_malicious_context
            "flask" => {
                split.split(&lower).filter(|seg| flask_known(seg, &state)).count() > 1
                    || ["../", "..\\", ".env", "wp-admin", "phpmyadmin", "config", "backup", "database", "mysql",
                        "passwd", "shadow", "admin", "shell", "cmd", "exec", "system"]
                        .iter()
                        .any(|s| lower.contains(s))
                    || query_keys.iter().any(|key| ["cmd", "exec", "system", "shell", "eval"].contains(&key.as_str()))
                    || ["%2e%2e", "%252e", "%c0%ae", "%2f", "%5c"].iter().any(|s| lower.contains(s))
                    || ["union select", "drop table", "insert into", "delete from", "update set", "<script",
                        "javascript:", "onload=", "onerror=", "document.cookie"]
                        .iter()
                        .any(|s| query_lower.contains(s))
            }
            // FastAPI decides per segment, below.
            "fastapi" => false,
            _ => {
                [
                    "../",
                    "..\\",
                    ".env",
                    "wp-admin",
                    "phpmyadmin",
                    "config",
                    "backup",
                    "database",
                    "mysql",
                    "passwd",
                    "shadow",
                    "admin",
                    "shell",
                    "cmd",
                    "exec",
                    "system",
                    "%2e%2e",
                    "%252e",
                    "%c0%ae",
                    "%2f",
                    "%5c",
                ]
                .iter()
                .any(|s| lower.contains(s))
                    || [
                        "union select",
                        "drop table",
                        "insert into",
                        "delete from",
                        "update set",
                        "<script",
                        "javascript:",
                        "onload=",
                        "onerror=",
                        "document.cookie",
                    ]
                    .iter()
                    .any(|s| f.query.contains(s))
                    || f.query.split('&').any(|part| {
                        ["cmd", "exec", "system", "shell", "eval"].contains(
                            &decode(part.split('=').next().unwrap_or("").as_bytes()).as_str(),
                        )
                    })
            }
        };
        let segments: Vec<&str> = split.split(&lower).filter(|s| s.chars().count() > 3).collect();
        let learned: Vec<String> = segments
            .into_iter()
            .filter(|seg| match p.learn_context.as_str() {
                // aiwaf.fast.middleware.anomaly_middleware._segment_has_malicious_context
                "fastapi" => {
                    lower.contains("../")
                        || lower.contains("..\\")
                        || (query_lower.contains(*seg)
                            && ["union", "select", "drop", "insert", "script", "alert", "eval"]
                                .iter()
                                .any(|token| query_lower.contains(token)))
                }
                _ => path_wide,
            })
            .filter(|seg| match &p.learn_exclude {
                Some(exclude) => {
                    !exclude.contains(*seg) && !(p.learn_context == "flask" && state.learned_here.contains(*seg))
                }
                None => {
                    !p.anomaly_keywords.iter().any(|kw| kw == seg)
                        && !p.static_keywords.contains(*seg)
                        && !p.legitimate_keywords.contains(*seg)
                        && !p.exempt_keywords.contains(*seg)
                }
            })
            .map(str::to_owned)
            .collect();
        if p.learn_context == "flask" {
            // Flask's regular middleware adds what it learns to the words it counts as malicious.
            state.learned_here.extend(learned.iter().cloned());
        }
        learned
    }

    fn learn(&self, py: Python<'_>, f: &Facts, keywords: Vec<String>) -> PyResult<()> {
        if self.profile.monitor {
            let mut state = self.state.lock().map_err(err)?;
            for keyword in keywords {
                if state.shadow_keywords.len() >= MAX_SHADOW_KEYWORDS {
                    break;
                }
                state.shadow_keywords.insert(keyword.to_lowercase());
            }
            return Ok(());
        }
        if self.host() {
            return self.effect(f, "keywords", keywords);
        }
        csv::csv_keywords_update(
            py,
            self.file("keywords.csv"),
            f.date.clone(),
            keywords,
            HashSet::new(),
        )?;
        Ok(())
    }
    fn cached_honeypot_time(&self, py: Python<'_>, ip: &str, now: f64) -> PyResult<Option<f64>> {
        let cache = self
            .honeypot_cache
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Honeypot cache missing"))?;
        let value: Option<(f64, f64)> = cache
            .call_method1(py, "get_timestamp", (ip,))?
            .extract(py)?;
        match value {
            Some((time, expiry)) if !time.is_finite() || !expiry.is_finite() || expiry < time => {
                Err(PyValueError::new_err("Invalid cached honeypot timestamp"))
            }
            Some((time, expiry)) if now <= expiry => Ok(Some(time)),
            _ => Ok(None),
        }
    }
    fn file(&self, name: &str) -> String {
        Path::new(&self.profile.data_dir)
            .join(name)
            .to_string_lossy()
            .into_owned()
    }
    fn blocklist(&self, py: Python<'_>, f: &Facts, reason: &str) -> PyResult<()> {
        if self.profile.monitor {
            if self.profile.ip_blocking && !f.exempt {
                let expiry = self.profile.block_duration.map(|d| f.now + d as f64).unwrap_or(0.0);
                let mut state = self.state.lock().map_err(err)?;
                if state.shadow_blocks.len() < MAX_SHADOW_BLOCKS || state.shadow_blocks.contains_key(&f.ip) {
                    state.shadow_blocks.insert(f.ip.clone(), expiry);
                }
                drop(state);
                *f.monitor_blocklist.lock().map_err(err)? = Some((f.ip.clone(), reason.into()));
            }
            return Ok(());
        }
        if self.profile.ip_blocking && !f.exempt && self.host() {
            return self.effect(f, "block", vec![f.ip.clone(), reason.into()]);
        }
        if self.profile.ip_blocking && !f.exempt {
            csv::csv_blocklist_block(
                py,
                self.file(BLOCKLIST_CSV),
                strings(&BLOCKLIST_HEADERS),
                f.ip.clone(),
                reason.into(),
                f.date.clone(),
                None,
                f.now,
                self.profile.block_duration,
            )?;
        }
        Ok(())
    }
    fn exempt(&self, py: Python<'_>, ip: &str, path: &str) -> PyResult<bool> {
        if self.profile.exempt_ips.contains(ip)
            || (!self.host()
                && csv::csv_contains(py, self.file(ALLOWLIST_CSV), "ip".into(), ip.into(), true)?)
        {
            return Ok(true);
        }
        let paths = if self.host() {
            HashSet::new()
        } else {
            csv::csv_read_set(py, self.file("path_exemptions.csv"), "path".into(), true)?
        };
        Ok(self
            .profile
            .exempt_paths
            .iter()
            .chain(paths.iter())
            .any(|p| {
                let base = p.to_lowercase();
                let base = base.trim_end_matches('/');
                path == base || pipeline::under(path, base)
            }))
    }
    fn uuid_score(&self, py: Python<'_>, ip: &str, now: f64, delta: i64) -> PyResult<i64> {
        if !self.profile.uuid_score_enabled || delta == 0 {
            return Ok(0);
        }
        py.detach(|| {
            let mut state = self.state.lock().map_err(err)?;
            let events = state.uuid.entry(ip.into()).or_default();
            events.retain(|(t, _)| *t >= now - self.profile.uuid_window);
            events.push((now, delta));
            Ok(events.iter().map(|(_, d)| d).sum())
        })
    }
}

#[pymethods]
impl NativeCSVPipeline {
    #[new]
    #[pyo3(signature = (profile_json, honeypot_cache=None, rate_counter=None))]
    fn new(
        py: Python<'_>,
        profile_json: String,
        honeypot_cache: Option<Py<PyAny>>,
        rate_counter: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let mut p: Profile = serde_json::from_str(&profile_json)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if p.data_dir.is_empty()
            || !["block", "monitor", "off"].contains(&p.sql_mode.as_str())
            || !["csv", "host"].contains(&p.policy_store.as_str())
            || !["enforce", "monitor", "off"].contains(&p.route_schema_mode.as_str())
            || !(1..=1048576).contains(&p.max_bytes)
            || !["memory", "csv", "counter"].contains(&p.rate_backend.as_str())
            || !["memory", "csv", "django_cache", "cache"].contains(&p.honeypot_backend.as_str())
            || !["ip", "ip_path"].contains(&p.rate_key_mode.as_str())
            || !["", "django", "flask", "fastapi"].contains(&p.learn_context.as_str())
            || p.enabled.iter().any(|s| !STAGES.contains(&s.as_str()))
            || [p.rate_window, p.anomaly_window, p.uuid_window]
                .iter()
                .any(|v| !v.is_finite() || *v < 1.0)
            || [p.min_form_time, p.max_page_time]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
            || p.rate_max < 0
            || p.rate_flood < p.rate_max
            || p.uuid_threshold < 1
            || [
                p.uuid_malformed_weight,
                p.uuid_not_found_weight,
                p.uuid_success_decay,
            ]
            .iter()
            .any(|v| *v < 0)
        {
            return Err(PyValueError::new_err("Invalid native CSV pipeline profile"));
        }
        if ["django_cache", "cache"].contains(&p.honeypot_backend.as_str()) {
            let cache = honeypot_cache.as_ref().ok_or_else(|| {
                PyValueError::new_err("Cache backend requires a honeypot cache adapter")
            })?;
            for method in ["get_timestamp", "set_timestamp"] {
                if !cache.bind(py).getattr(method)?.is_callable() {
                    return Err(PyValueError::new_err("Invalid honeypot cache adapter"));
                }
            }
        } else if honeypot_cache.is_some() {
            return Err(PyValueError::new_err(
                "Cache adapter requires honeypot_backend=cache or django_cache",
            ));
        }
        if p.rate_backend == "counter" {
            let counter = rate_counter.as_ref().ok_or_else(|| {
                PyValueError::new_err("rate_backend=counter requires a rate counter")
            })?;
            if !counter.bind(py).getattr("count")?.is_callable() {
                return Err(PyValueError::new_err("Invalid rate counter"));
            }
        } else if rate_counter.is_some() {
            return Err(PyValueError::new_err(
                "A rate counter requires rate_backend=counter",
            ));
        }
        if p.exempt_paths
            .iter()
            .any(|s| s.contains('*') || s.contains('?') || s.contains('['))
        {
            return Err(PyValueError::new_err(
                "Pipeline exempt_paths accept literal prefixes, not glob patterns",
            ));
        }
        p.geo_allow = p
            .geo_allow
            .iter()
            .map(|s| s.trim().to_uppercase())
            .filter(|s| !s.is_empty())
            .collect();
        p.geo_block = p
            .geo_block
            .iter()
            .map(|s| s.trim().to_uppercase())
            .filter(|s| !s.is_empty())
            .collect();
        for list in [&mut p.header_skip_extensions, &mut p.header_skip_paths] {
            *list = list.iter().map(|s| s.to_lowercase()).collect();
        }
        let header_limits = HeaderLimits {
            max_header_bytes: p.header_max_bytes,
            max_header_count: p.header_max_count,
            max_user_agent_length: p.header_max_user_agent,
            max_accept_length: p.header_max_accept,
            blocked_user_agents: pipeline::blocked_user_agents(&p.blocked_user_agents),
            count_http_prefix: true,
            extra_suspicious: p
                .extra_suspicious_user_agents
                .iter()
                .map(|pattern| regex::Regex::new(&format!("(?i){pattern}")))
                .collect::<Result<_, _>>()
                .map_err(|error| PyValueError::new_err(format!("Invalid User-Agent pattern: {error}")))?,
        };
        let schema = (p.route_schema_mode != "off").then(|| aiwaf_core::route_risks::RouteRisks::new(&p.route_manifest));
        let pipeline = Self {
            header_limits,
            schema,
            profile: p,
            state: Mutex::new(State::default()),
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            processed: AtomicU64::new(0),
            honeypot_cache,
            rate_counter,
        };
        if !pipeline.host() {
            for (legacy, current) in LEGACY_LIST_FILES {
                move_legacy_list(&pipeline.file(legacy), &pipeline.file(current))?;
            }
        }
        for (name, fields) in [
            (ALLOWLIST_CSV, strings(&["ip", "added_date"])),
            (BLOCKLIST_CSV, strings(&BLOCKLIST_HEADERS)),
            ("keywords.csv", strings(&["keyword", "added_date"])),
            (
                "geo_blocked_countries.csv",
                strings(&["country", "added_date"]),
            ),
            (
                "path_exemptions.csv",
                strings(&["path", "reason", "added_date"]),
            ),
            (
                if pipeline.profile.monitor { "shadow_pipeline_state.csv" } else { "pipeline_state.csv" },
                strings(&["key", "value", "expires_at"]),
            ),
            (
                if pipeline.profile.monitor { "shadow_rate_buckets.csv" } else { "rate_buckets.csv" },
                strings(&["key", "value", "expires_at"]),
            ),
        ] {
            if name.ends_with("pipeline_state.csv") && pipeline.profile.honeypot_backend != "csv" {
                continue;
            }
            if name.ends_with("rate_buckets.csv") && pipeline.profile.rate_backend != "csv" {
                // Counted in memory or by the host's counter, so the file would never be read.
                continue;
            }
            if pipeline.host() && !name.ends_with("pipeline_state.csv") && !name.ends_with("rate_buckets.csv") {
                // The host's stores hold the blocklist, exemptions, keywords and countries.
                continue;
            }
            let path = pipeline.file(name);
            if !Path::new(&path).exists() {
                csv::csv_write(py, path.clone(), fields.clone(), vec![], true)?;
            }
            if !csv::csv_headers_match(py, path, fields)? {
                return Err(PyValueError::new_err(format!("Invalid CSV schema: {name}")));
            }
        }
        if pipeline.profile.enabled.contains("logging") {
            let path = if pipeline.profile.log_path.is_empty() {
                pipeline.file("requests.csv")
            } else {
                pipeline.profile.log_path.clone()
            };
            if !Path::new(&path).exists() {
                csv::csv_write(py, path.clone(), strings(&LOG_HEADERS), vec![], true)?;
            }
            if !csv::csv_headers_match(py, path, strings(&LOG_HEADERS))? {
                return Err(PyValueError::new_err("Invalid pipeline log CSV schema"));
            }
        }
        Ok(pipeline)
    }
    /// Whether this build supports an optional request fact. Adapters check before relying on one,
    /// so they keep working with older published builds: "route_rule", "rate_overrides",
    /// "sql_monitor", "uuid_fact" and "host_store".
    #[staticmethod]
    fn supports(feature: &str) -> bool {
        [
            "route_rule",
            "route_paths",
            "crawler_fact",
            "route_schema",
            "strict_inputs",
            "strict_exempt",
            "rate_overrides",
            "sql_monitor",
            "uuid_fact",
            "host_store",
            "rate_counter",
            "header_limits",
            "header_skip",
            "method_headers",
            "extra_user_agents",
            "learn_context",
            "blocked_stage",
            "monitor",
            // Manifest entries the route schema check reads: inputs_types_by_method,
            // inputs_types_by_location, and inputs_nested keys deeper than the first level.
            "method_types",
            "location_types",
            "nested_paths",
        ]
        .contains(&feature)
    }

    #[getter]
    fn processed_requests(&self) -> u64 {
        self.processed.load(Ordering::Relaxed)
    }

    #[pyo3(signature = (model=None))]
    fn set_model(&self, model: Option<PyRef<'_, crate::IsolationForest>>) -> PyResult<()> {
        if let Some(m) = &model {
            let state = m.inner.to_state();
            if state.n_features_in_ != 6 || state.trees.is_empty() {
                return Err(PyValueError::new_err(
                    "Pipeline model must be fitted on six request features",
                ));
            }
        }
        self.state.lock().map_err(err)?.model = model.map(|m| Arc::new(m.inner.clone()));
        Ok(())
    }

    /// Explicit warm-start API; eligibility is a framework fact supplied once.
    fn seed_history(
        &self,
        ip: String,
        entries: Vec<(f64, String, i32, f64, bool)>,
    ) -> PyResult<()> {
        if entries.iter().any(|(t, _, s, rt, _)| {
            !t.is_finite() || !rt.is_finite() || *rt < 0.0 || !(100..=599).contains(s)
        }) {
            return Err(PyValueError::new_err("Invalid anomaly history"));
        }
        self.state.lock().map_err(err)?.histories.insert(
            ip,
            entries
                .into_iter()
                .map(|(timestamp, path, status, response_time, kw_check)| {
                    (
                        RecentEntryInput {
                            timestamp,
                            path_lower: path.to_lowercase(),
                            status,
                            kw_check,
                        },
                        response_time,
                    )
                })
                .collect(),
        );
        Ok(())
    }

    fn diagnostics(&self) -> PyResult<(bool, usize, usize, usize)> {
        let state = self.state.lock().map_err(err)?;
        Ok((
            state.model.is_some(),
            state.rates.len(),
            state.uuid.len(),
            state.histories.len(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ip, path, method, headers, query, body, exists, accepts_get, accepts_post, accepts_method, authenticated, disabled, exempt, now, date, exhausted=false, route_rule=None, rate_window=None, rate_max=None, rate_flood=None, uuid=None, blocked=None, dynamic_keywords=None, geo_countries=None, route_paths=None))]
    fn begin(
        &self,
        py: Python<'_>,
        ip: String,
        path: String,
        method: String,
        headers: HashMap<String, String>,
        query: Vec<u8>,
        body: Vec<u8>,
        exists: bool,
        accepts_get: bool,
        accepts_post: bool,
        accepts_method: bool,
        authenticated: bool,
        disabled: HashSet<String>,
        exempt: bool,
        now: f64,
        date: String,
        exhausted: bool,
        route_rule: Option<String>,
        rate_window: Option<f64>,
        rate_max: Option<i64>,
        rate_flood: Option<i64>,
        uuid: Option<String>,
        blocked: Option<bool>,
        dynamic_keywords: Option<Vec<String>>,
        geo_countries: Option<HashSet<String>>,
        route_paths: Option<Vec<String>>,
    ) -> PyResult<(NativePipelineRequest, i32, String)> {
        if !now.is_finite() {
            return Err(PyValueError::new_err("Request time must be finite"));
        }
        let rate = (
            rate_window.unwrap_or(self.profile.rate_window),
            rate_max.unwrap_or(self.profile.rate_max),
            rate_flood.unwrap_or(self.profile.rate_flood),
        );
        if !rate.0.is_finite() || rate.0 < 1.0 || rate.1 < 0 || rate.2 < rate.1 {
            return Err(PyValueError::new_err("Invalid path-rule rate limit"));
        }
        let started = std::time::Instant::now();
        let exempt = exempt || self.exempt(py, &ip, &path.to_lowercase())?;
        let active = self
            .profile
            .enabled
            .iter()
            .filter(|s| !disabled.contains(*s) && (!exempt || s.as_str() == "logging"))
            .cloned()
            .collect();
        // A route's UUID parameter, as Django routes carry it, or else the ?uuid= query parameter.
        let uuid = uuid.or_else(|| {
            query.split(|b| *b == b'&').find_map(|part| {
                let mut pair = part.splitn(2, |b| *b == b'=');
                (decode(pair.next().unwrap_or_default()) == "uuid")
                    .then(|| decode(pair.next().unwrap_or_default()))
            })
        });
        let f = Facts {
            ip,
            path,
            method: method.to_uppercase(),
            headers,
            exists,
            now,
            date,
            active,
            uuid,
            exempt,
            query: String::from_utf8_lossy(&query).to_lowercase(),
            route_rule: route_rule.filter(|rule| !rule.is_empty()),
            route_paths: route_paths.unwrap_or_default(),
            rate,
            blocked,
            dynamic_keywords,
            geo_countries: geo_countries.map(|set| {
                set.into_iter()
                    .map(|c| c.trim().to_uppercase())
                    .filter(|c| !c.is_empty())
                    .collect()
            }),
            effects: Arc::new(Mutex::new(Vec::new())),
            monitor_blocklist: Arc::new(Mutex::new(None)),
        };
        // Bound state maps without evicting active subjects or changing thresholds.
        py.detach(|| -> PyResult<()> {
            let mut state = self.state.lock().map_err(err)?;
            state.rate_window = state.rate_window.max(rate.0).max(self.profile.rate_window);
            if now >= state.cleanup_at || now < state.cleanup_at - 30.0 {
                let window = state.rate_window;
                state
                    .rates
                    .retain(|_, entries| entries.iter().any(|t| now - t < window));
                state.honeypot.retain(|_, (_, expiry)| now <= *expiry);
                state.shadow_blocks.retain(|_, exp| *exp == 0.0 || *exp > now);
                state.uuid.retain(|_, entries| {
                    entries
                        .iter()
                        .any(|(t, _)| now - t <= self.profile.uuid_window)
                });
                state.histories.retain(|_, entries| {
                    entries
                        .iter()
                        .any(|(e, _)| now - e.timestamp < self.profile.anomaly_window)
                });
                state.cleanup_at = now + 30.0;
            }
            Ok(())
        })?;
        let mut stages = CsvStages {
            engine: self,
            py,
            f: &f,
            query: &query,
            body: &body,
            exhausted,
            accepts_get,
            accepts_post,
            accepts_method,
            authenticated,
            sql_monitor: None,
            schema_event: None,
        };
        let refusal = pipeline::run(&f.active, &mut stages)?;
        let (sql_monitor, schema_event) = (stages.sql_monitor, stages.schema_event);
        if let Some((_, refusal)) = refusal.as_ref().filter(|(_, refusal)| refusal.blocklist) {
            self.blocklist(py, &f, &refusal.reason)?;
        }
        let (stage, eval_status, eval_payload, eval_reason) = match refusal {
            Some((stage, refusal)) => (stage, i32::from(refusal.status), refusal.body, refusal.reason),
            None => ("", 0, Value::Null, String::new()),
        };
        self.processed.fetch_add(1, Ordering::Relaxed);
        let monitor_blocklist = f.monitor_blocklist.lock().map_err(err)?.take();
        let (status, payload, reason, blocked_stage, would_status, would_reason, would_stage) = if self.profile.monitor && eval_status != 0 {
            (0, Value::Null, String::new(), String::new(), eval_status, eval_reason, stage.to_string())
        } else {
            let s = if eval_status != 0 { stage.to_string() } else { String::new() };
            (eval_status, eval_payload, eval_reason, s, 0, String::new(), String::new())
        };
        let ctx = NativePipelineRequest {
            owner: self.id,
            facts: f,
            status,
            reason,
            finished: AtomicBool::new(false),
            started,
            sql_monitor,
            schema_event,
            blocked_stage: Mutex::new(blocked_stage),
            would_status: AtomicI32::new(would_status),
            would_reason: Mutex::new(would_reason),
            would_stage: Mutex::new(would_stage),
            would_blocklist: Mutex::new(monitor_blocklist),
        };
        Ok((ctx, status, payload.to_string()))
    }

    #[pyo3(signature = (ctx, status, now, content_length, monotonic=false))]
    fn finish(
        &self,
        py: Python<'_>,
        ctx: PyRef<'_, NativePipelineRequest>,
        status: i32,
        now: f64,
        content_length: String,
        monotonic: bool,
    ) -> PyResult<(i32, String)> {
        if ctx.owner != self.id || !now.is_finite() || !(100..=599).contains(&status) {
            return Err(PyValueError::new_err("Invalid pipeline response context"));
        }
        if ctx.finished.swap(true, Ordering::AcqRel) {
            return Err(PyRuntimeError::new_err(
                "Pipeline response already finalized",
            ));
        }
        let elapsed = if monotonic {
            ctx.started.elapsed().as_secs_f64()
        } else {
            (now - ctx.facts.now).max(0.0)
        };
        let mut f = ctx.facts.clone();
        f.now = now;
        let p = &self.profile;
        let mut final_status = status;
        let mut reason = ctx.reason.clone();
        let mut payload = Value::Null;
        let allow_post = ctx.status == 0 && ctx.would_status.load(Ordering::Relaxed) == 0;
        if allow_post
            && f.active.contains("uuid_tamper")
            && f.uuid
                .as_ref()
                .is_some_and(|s| policy::policy_uuid(s.clone()))
        {
            let delta = if status == 404 {
                p.uuid_not_found_weight
            } else if status < 400 {
                -p.uuid_success_decay
            } else {
                0
            };
            let score = self.uuid_score(py, &f.ip, now, delta)?;
            if status == 404 && score >= p.uuid_threshold {
                let uuid_reason = format!("UUID tampering score={score}");
                self.blocklist(py, &f, &uuid_reason)?;
                if p.monitor {
                    ctx.would_status.store(403, Ordering::Relaxed);
                    *ctx.would_reason.lock().unwrap_or_else(|e| e.into_inner()) = uuid_reason;
                    *ctx.would_stage.lock().unwrap_or_else(|e| e.into_inner()) = "uuid_tamper".into();
                } else {
                    reason = uuid_reason;
                    *ctx.blocked_stage.lock().unwrap_or_else(|e| e.into_inner()) = "uuid_tamper".into();
                    final_status = 403;
                    payload = json!({"error":"blocked"});
                }
            }
        }
        if allow_post && f.active.contains("ai_anomaly") {
            let anomaly = py.detach(|| -> PyResult<Option<String>> {
                let mut state = self.state.lock().map_err(err)?;
                let model = state.model.clone();
                let entries = state.histories.entry(f.ip.clone()).or_default();
                entries.retain(|(e, _)| now - e.timestamp < p.anomaly_window);
                let kw_check = !f.exists && !f.exempt;
                let lower = f.path.to_lowercase();
                let hits = if kw_check { p.anomaly_keywords.iter().filter(|s| !s.is_empty() && lower.contains(s.as_str())).count() } else { 0 };
                let statuses = [200,201,204,301,302,400,401,403,404,405,500,502,503];
                let features = vec![f.path.chars().count() as f64, hits as f64, elapsed,
                    statuses.iter().position(|s| *s == final_status).map(|i| i as f64).unwrap_or(-1.0),
                    entries.iter().filter(|(e, _)| now - e.timestamp <= 10.0).count() as f64,
                    entries.iter().filter(|(e, _)| e.status == 404).count() as f64];
                let mut block_reason = None;
                if let Some(model) = model {
                    let prediction = model.predict(&[features])[0];
                    if prediction == -1 {
                        if let Some(stats) = analyze_recent_behavior(entries.iter().map(|(e, _)| e.clone()).collect(), p.anomaly_keywords.clone()) {
                            if stats.should_block { block_reason = Some(format!("AI anomaly + scanning behavior (404s:{}, scanning:{}, kw:{:.1}, burst:{:.1})", stats.max_404s, stats.scanning_404s, stats.avg_kw_hits, stats.avg_burst)); }
                        }
                    } else {
                        let scanning = analyze_recent_behavior(vec![RecentEntryInput { path_lower: lower.clone(), timestamp: now, status: 404, kw_check }], vec![]).is_some_and(|s| s.scanning_404s > 0);
                        let hits = p.anomaly_keywords.iter().filter(|s| !s.is_empty() && lower.contains(s.as_str())).count();
                        if scanning && hits >= 3 { block_reason = Some(format!("AI anomaly + scanning behavior (kw:{hits}, scanning_path:{})", f.path)); }
                    }
                }
                entries.push((RecentEntryInput { path_lower: lower, timestamp: now, status: final_status, kw_check }, elapsed));
                Ok(block_reason)
            })?;
            if let Some(block_reason) = anomaly {
                self.blocklist(py, &f, &block_reason)?;
                if p.ip_blocking {
                    if p.monitor {
                        ctx.would_status.store(403, Ordering::Relaxed);
                        *ctx.would_reason.lock().unwrap_or_else(|e| e.into_inner()) = block_reason;
                        *ctx.would_stage.lock().unwrap_or_else(|e| e.into_inner()) = "ai_anomaly".into();
                    } else {
                        final_status = 403;
                        payload = json!({"error":"blocked"});
                        reason = block_reason;
                        *ctx.blocked_stage.lock().unwrap_or_else(|e| e.into_inner()) = "ai_anomaly".into();
                    }
                }
            }
            if p.learning && status == 404 && !f.exists && !f.exempt {
                let learned = self.learned_segments(&f);
                if !learned.is_empty() {
                    self.learn(py, &f, learned)?;
                }
            }
        }
        if let Some(bl) = f.monitor_blocklist.lock().map_err(err)?.take() {
            *ctx.would_blocklist.lock().unwrap_or_else(|e| e.into_inner()) = Some(bl);
        }
        if f.active.contains("logging") {
            let path = if p.log_path.is_empty() {
                self.file("requests.csv")
            } else {
                p.log_path.clone()
            };
            let length = if payload.is_null() {
                content_length
            } else {
                payload.to_string().len().to_string()
            };
            // A request log that can't be written (a full disk, say) mustn't fail the response:
            // the failure is logged once per process and requests carry on.
            let logged = csv::csv_log_append(
                py,
                path.clone(),
                strings(&LOG_HEADERS),
                vec![
                    f.date,
                    f.ip,
                    f.method,
                    f.path,
                    final_status.to_string(),
                    length,
                    (elapsed * 1000.0).trunc().to_string(),
                    f.headers.get("HTTP_REFERER").cloned().unwrap_or_default(),
                    f.headers
                        .get("HTTP_USER_AGENT")
                        .cloned()
                        .unwrap_or_default(),
                    if reason.is_empty() { "False" } else { "True" }.into(),
                    reason,
                ],
                p.log_fsync,
            );
            if let Err(error) = logged {
                if !LOG_FAILURE_REPORTED.swap(true, Ordering::Relaxed) {
                    let _ = py.import("logging").and_then(|logging| {
                        logging.call_method1("getLogger", ("aiwaf.native",))?.call_method1(
                            "warning",
                            (
                                "AIWAF couldn't write the request log %s: %s; requests continue unlogged",
                                path,
                                error.to_string(),
                            ),
                        )
                    });
                }
            }
        }
        Ok((final_status, payload.to_string()))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeCSVPipeline>()?;
    m.add_class::<NativePipelineRequest>()?;
    Ok(())
}

/// The stages over this engine's state. Its reasons and response bodies are the Python middleware's.
struct CsvStages<'a, 'py> {
    engine: &'a NativeCSVPipeline,
    py: Python<'py>,
    f: &'a Facts,
    query: &'a [u8],
    body: &'a [u8],
    exhausted: bool,
    accepts_get: bool,
    accepts_post: bool,
    accepts_method: bool,
    authenticated: bool,
    sql_monitor: Option<String>,
    schema_event: Option<String>,
}

fn blocked_body() -> Value {
    json!({"error":"blocked"})
}
/// Refuses the request and blocklists its address.
fn block(status: u16, reason: String) -> Refusal {
    Refusal::blocklisting(status, reason).with_body(blocked_body())
}
/// A cache or counter failed: the request can't be judged.
fn unavailable(error: &str, reason: &str) -> Refusal {
    Refusal::once(503, reason).with_body(json!({"error":error}))
}

impl CsvStages<'_, '_> {
    /// Where form timing and rate counts go when they're kept in CSV: monitor mode has its own files.
    fn state_file(&self, name: &str) -> String {
        self.engine.file(&if self.engine.profile.monitor { format!("shadow_{name}") } else { name.to_owned() })
    }

    /// Counts the request, and decides on the count.
    fn rate_action(&self) -> PyResult<Option<String>> {
        let (p, f, py) = (&self.engine.profile, self.f, self.py);
        let (window, max, flood) = f.rate;
        let bucket = pipeline::rate_bucket(p.rate_key_mode == "ip", &f.path, window, p.rate_window);
        let address = rate_limit_address(&f.ip);
        let key = if bucket.is_empty() { format!("ratelimit:{address}") } else { format!("ratelimit:{address}:{bucket}") };
        if p.rate_backend == "counter" {
            // The counter records this request atomically and returns the window's count;
            // the decision stays here.
            let counted = self.engine.rate_counter.as_ref().unwrap().call_method1(py, "count", (key, f.now, window.max(1.0)));
            return Ok(counted
                .and_then(|v| v.extract::<usize>(py))
                .ok()
                .map(|count| policy::rate_action(count, max, flood).to_owned()));
        }
        if p.rate_backend == "csv" {
            let file = self.state_file("rate_buckets.csv");
            return Ok(csv::csv_rate_consume(py, file, key, f.now, window, max, flood).ok().map(|decision| decision.0));
        }
        let state = &self.engine.state;
        py.detach(|| {
            let mut state = state.lock().map_err(err)?;
            let count = pipeline::count_request(state.rates.entry(key).or_default(), f.now, window, None);
            Ok(Some(policy::rate_action(count, max, flood).to_owned()))
        })
    }

    /// Keeps when a page was loaded. False when the cache can't.
    fn keep_form_time(&self, id: String) -> PyResult<bool> {
        let (p, now, py) = (&self.engine.profile, self.f.now, self.py);
        let expiry = now + 300.0;
        match p.honeypot_backend.as_str() {
            "memory" => {
                let state = &self.engine.state;
                py.detach(|| -> PyResult<()> {
                    state.lock().map_err(err)?.honeypot.insert(id, (now, expiry));
                    Ok(())
                })?;
            }
            "csv" => {
                let file = self.state_file("pipeline_state.csv");
                csv::csv_kv_update(py, file, format!("honeypot_get:{id}"), Some(now.to_string()), Some(expiry), now)?;
            }
            _ => {
                let cache = self.engine.honeypot_cache.as_ref().unwrap();
                return Ok(cache.call_method1(py, "set_timestamp", (id, now, expiry, 300)).is_ok());
            }
        }
        Ok(true)
    }

    /// Judges a posted form by when its page was loaded. None when the cache can't tell.
    #[allow(clippy::type_complexity)]
    fn form_decision(&self, id: String) -> PyResult<Option<(String, Option<String>, Option<i32>, Option<String>)>> {
        let (p, f, py) = (&self.engine.profile, self.f, self.py);
        let decide = |time| policy::policy_form(f.now, time, f.path.clone(), p.min_form_time, p.max_page_time);
        Ok(Some(match p.honeypot_backend.as_str() {
            "memory" => {
                let state = &self.engine.state;
                py.detach(|| -> PyResult<_> {
                    // Read, evaluate and expire atomically: a concurrent GET
                    // must not be removed by an older POST's expiry decision.
                    let mut state = state.lock().map_err(err)?;
                    let time = state.honeypot.get(&id).filter(|(_, expiry)| f.now <= *expiry).map(|(time, _)| *time);
                    let decision = decide(time);
                    if time.is_none() || decision.0 == "page_expired" {
                        state.honeypot.remove(&id);
                    }
                    Ok(decision)
                })?
            }
            "csv" => {
                let (file, key) = (self.state_file("pipeline_state.csv"), format!("honeypot_get:{id}"));
                let time = csv::csv_kv_get(py, file.clone(), key.clone(), f.now)?.and_then(|v| v.parse::<f64>().ok());
                let decision = decide(time);
                if decision.0 == "page_expired" {
                    csv::csv_kv_update(py, file, key, None, None, f.now)?;
                }
                decision
            }
            // Do not delete a stale snapshot: a concurrent GET may have
            // refreshed it. Cache TTL owns physical cleanup.
            _ => match self.engine.cached_honeypot_time(py, &id, f.now) {
                Ok(time) => decide(time),
                Err(_) => return Ok(None),
            },
        }))
    }
}

impl Stages for CsvStages<'_, '_> {
    type Error = PyErr;

    fn country(&mut self) -> PyResult<Option<Refusal>> {
        let (p, f) = (&self.engine.profile, self.f);
        let country = f.headers.get("AIWAF_COUNTRY").cloned().unwrap_or_default();
        let decision = if self.engine.host() {
            let dynamic = f.geo_countries.clone().unwrap_or_default();
            policy::policy_geo(country, p.geo_allow.clone(), p.geo_block.clone(), dynamic)
        } else {
            let file = self.engine.file("geo_blocked_countries.csv");
            csv::csv_geo_policy(self.py, file, country, p.geo_allow.clone(), p.geo_block.clone())?
        };
        Ok(decision.0.then(|| block(403, decision.2)))
    }

    fn blocklist(&mut self, stage: &'static str) -> PyResult<Option<Refusal>> {
        if !self.engine.profile.ip_blocking || !self.engine.is_blocklisted(self.py, self.f)? {
            return Ok(None);
        }
        let reason = if stage == pipeline::AI_ANOMALY { "IP blocklisted".into() } else { format!("IP blocklisted: {}", self.f.ip) };
        Ok(Some(Refusal::once(403, reason).with_body(blocked_body())))
    }

    fn payload(&mut self) -> PyResult<Option<Refusal>> {
        let (p, f) = (&self.engine.profile, self.f);
        let refuse = |found: Finding| Refusal::once(found.status, found.rule.clone()).with_body(json!({"error":found.rule}));
        if let Some(rule) = &f.route_rule {
            return Ok(Some(refuse(Finding::new(403, rule.clone()))));
        }
        let (query, body, exhausted, schema) = (self.query, self.body, self.exhausted, self.engine.schema.as_ref());
        let checked = self.py.detach(|| {
            use aiwaf_core::route_risks::{Source, sent_as};
            let query_text = if schema.is_some() { String::from_utf8_lossy(query) } else { "".into() };
            let route = f.route_paths.iter().find(|path| schema.is_some_and(|schema| schema.routed(path))).unwrap_or(&f.path);
            PayloadPolicy { sql_mode: &p.sql_mode, schema, schema_mode: &p.route_schema_mode, max_bytes: p.max_bytes }.check(
                &Sent { method: &f.method, route_path: route, found_path: &f.path, query: &query_text, exhausted, deferred: false },
                || {
                    aiwaf_core::payload::inspect_sql(query, body, p.max_bytes, exhausted)
                        .map(|(rule, status)| (Finding::new(status as u16, rule), Source::Payload))
                        .or_else(|| {
                            let headers = f.headers.iter().map(|(name, value)| (name.as_str(), value.as_str()));
                            pipeline::find_outside_body(headers, &f.path, p.max_bytes)
                        })
                },
                || sent_as(f.headers.get("CONTENT_TYPE").map_or("", String::as_str), body),
            )
        });
        self.schema_event = checked.event.map(|event| event.to_string());
        self.sql_monitor = checked.monitored.map(|found| found.rule);
        Ok(checked.refused.map(refuse))
    }

    fn keywords(&mut self) -> PyResult<Option<Refusal>> {
        let (engine, p, f, py) = (self.engine, &self.engine.profile, self.f, self.py);
        let mut dynamic = if !p.learning {
            vec![]
        } else if engine.host() {
            f.dynamic_keywords.clone().unwrap_or_default()
        } else {
            csv::csv_read_set(py, engine.file("keywords.csv"), "keyword".into(), true)?
                .into_iter()
                .collect::<Vec<_>>()
        };
        if p.learning && p.monitor {
            let shadow = engine.state.lock().map_err(err)?.shadow_keywords.clone();
            if !shadow.is_empty() {
                let mut merged: HashSet<String> = dynamic.into_iter().collect();
                merged.extend(shadow);
                dynamic = merged.into_iter().collect();
            }
        }
        // A stable subset replaces the old process-dependent Python set order.
        dynamic.sort();
        dynamic.truncate(p.top_n);
        let keys = self
            .query
            .split(|b| *b == b'&')
            .map(|part| decode(part.split(|b| *b == b'=').next().unwrap_or_default()).to_lowercase())
            .collect();
        let decision = policy::policy_keyword_flask(
            py,
            f.path.clone(),
            String::from_utf8_lossy(self.query).into_owned(),
            keys,
            f.exists,
            p.learning,
            p.static_keywords.clone(),
            dynamic.into_iter().collect(),
            p.legitimate_keywords.clone(),
            p.exempt_keywords.clone(),
            p.safe_prefixes.clone(),
            p.static_keywords.clone(),
        );
        if p.learning && !decision.1.is_empty() {
            engine.learn(py, f, decision.1)?;
        }
        Ok(decision.0.map(|reason| block(403, reason)))
    }

    fn rate(&mut self) -> PyResult<Option<Refusal>> {
        Ok(match self.rate_action()?.as_deref() {
            None => Some(unavailable("temporarily_unavailable", "Rate cache unavailable")),
            Some("flood_block") => Some(block(403, "Flood pattern".into())),
            Some("throttle") => Some(Refusal {
                blocklist: self.engine.profile.soft_block_blocklist,
                ..Refusal::once(429, "Rate limit exceeded").with_body(json!({"error":"too_many_requests"}))
            }),
            Some(_) => None,
        })
    }

    fn honeypot(&mut self) -> PyResult<Option<Refusal>> {
        let f = self.f;
        if self.engine.profile.skip_authenticated && self.authenticated {
            return Ok(None);
        }
        let method_reason = if f.method == "GET"
            && !self.accepts_get
            && ["/create/", "/submit/", "/upload/", "/delete/", "/process/"].iter().any(|s| f.path.ends_with(s))
        {
            Some(format!("GET to obvious POST-only endpoint: {}", f.path))
        } else if f.method == "POST" && !self.accepts_post {
            Some(format!("POST to GET-only view: {}", f.path))
        } else if !["GET", "POST", "HEAD", "OPTIONS"].contains(&f.method.as_str()) && !self.accepts_method {
            Some(format!("{} to view that doesn't support it: {}", f.method, f.path))
        } else {
            None
        };
        if let Some(reason) = method_reason {
            let message = format!("{} not allowed for {}", f.method, f.path);
            return Ok(Some(block(405, reason).with_body(json!({"error":"blocked", "message":message}))));
        }
        let cache_failed = || unavailable("honeypot_cache_unavailable", "Honeypot cache unavailable");
        // Keyed by address and page, so an API call after a page load isn't a form filled in too fast.
        match pipeline::form_event(&f.method, &f.path, &f.headers) {
            None => Ok(None),
            Some(FormEvent::Loaded(page)) => Ok((!self.keep_form_time(format!("{}|{page}", f.ip))?).then(cache_failed)),
            Some(FormEvent::Posted(page)) => {
                let Some(decision) = self.form_decision(format!("{}|{page}", f.ip))? else {
                    return Ok(Some(cache_failed()));
                };
                Ok(match decision.0.as_str() {
                    "page_expired" => Some(
                        Refusal::once(409, "Page expired")
                            .with_body(json!({"error":"page_expired", "message":decision.3, "reload_required":true})),
                    ),
                    "block" => Some(block(403, decision.1.unwrap())),
                    _ => None,
                })
            }
        }
    }

    fn uuid(&mut self) -> PyResult<Option<Refusal>> {
        let f = self.f;
        match &f.uuid {
            Some(uuid) if !uuid.is_empty() && !policy::policy_uuid(uuid.clone()) => {
                let weight = self.engine.profile.uuid_malformed_weight;
                let score = self.engine.uuid_score(self.py, &f.ip, f.now, weight)?;
                Ok(Some(block(403, format!("UUID tampering score={score}"))))
            }
            _ => Ok(None),
        }
    }

    fn headers(&mut self) -> PyResult<Option<Refusal>> {
        let (p, f, limits) = (&self.engine.profile, self.f, &self.engine.header_limits);
        if pipeline::skips_headers(&f.path, &p.header_skip_extensions, &p.header_skip_paths) {
            return Ok(None);
        }
        let refusal = self.py.detach(|| {
            pipeline::header_refusal(f.headers.get("AIWAF_CRAWLER").map(String::as_str), || {
                let required = pipeline::required_headers(&f.method, &p.required_headers_by_method, &p.required_headers);
                let min_score = if required.is_empty() { 0 } else { p.header_min_score };
                validate_headers_full(&f.headers, required, min_score, limits)
            })
        });
        Ok(refusal.map(|refusal| refusal.with_body(blocked_body())))
    }
}

#[cfg(test)]
mod rate_address_tests {
    use super::rate_limit_address;

    #[test]
    fn ipv6_addresses_are_counted_by_their_network() {
        assert_eq!(rate_limit_address("2001:db8:1:2:aaaa:bbbb:cccc:dddd"), "2001:db8:1:2::/64");
        assert_eq!(rate_limit_address("2001:db8:1:2::1"), rate_limit_address("2001:db8:1:2::ffff"));
        assert_eq!(rate_limit_address("203.0.113.5"), "203.0.113.5");
        assert_eq!(rate_limit_address("::ffff:203.0.113.5"), "::ffff:203.0.113.5");
        assert_eq!(rate_limit_address("unknown"), "unknown");
    }
}
