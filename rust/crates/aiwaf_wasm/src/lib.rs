use aiwaf_core::{
    BehaviorAnalysis, BuiltFeatureRecord, Contamination, FeatureBatchResult, FeatureRecordInput,
    FeatureRecordOutput, FeatureState, IsolationForest as CoreForest, IsolationForestState,
    KeywordMatcher as CoreKeywordMatcher, MaxFeatures, MaxSamples, ParsedFeatureRecord, RawFeatureRecord,
    RouteMatcher as CoreRouteMatcher,
    RecentEntryInput, analyze_recent_behavior as core_analyze_recent_behavior,
    build_records as core_build_records, extract_features as core_extract_features,
    extract_features_batch_with_state as core_extract_features_batch_with_state,
    extract_raw_features as core_extract_raw_features,
    extract_training_features as core_extract_training_features,
    finalize_feature_state as core_finalize_feature_state,
    rust_payload_from_records as core_rust_payload_from_records,
    validate_headers_with_config as core_validate_headers_with_config,
    validate_url as core_validate_url, validate_content as core_validate_content,
};
use js_sys::{Array, Function, Map};
use serde_wasm_bindgen::{from_value, to_value};
use std::collections::HashMap;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use web_sys::{Headers, Window};
mod request_pipeline;

/// Pure Rust receipt engine; the host persists snapshots under a shared lock.
#[wasm_bindgen]
pub struct NativeTrainingEvidence {
    inner: aiwaf_core::training_evidence::ReceiptLedger,
}

#[wasm_bindgen]
impl NativeTrainingEvidence {
    #[wasm_bindgen(constructor)]
    pub fn new(state: &str) -> Result<NativeTrainingEvidence, JsValue> {
        Ok(Self { inner: aiwaf_core::training_evidence::ReceiptLedger::from_json(state)
            .map_err(|e| JsValue::from_str(&e))? })
    }
    #[wasm_bindgen(getter)]
    pub fn had_history(&self) -> bool { self.inner.had_history }
    pub fn fresh_indices(&mut self, records: &str) -> Result<String, JsValue> {
        let records = serde_json::from_str(records).map_err(|e| JsValue::from_str(&format!("{e}")))?;
        let indices = self.inner.observe(records).map_err(|e| JsValue::from_str(&e))?;
        serde_json::to_string(&indices).map_err(|e| JsValue::from_str(&e.to_string()))
    }
    pub fn can_block(&self, ip: &str) -> bool { self.inner.can_block(ip) }
    pub fn committed_state(&self, ip: &str) -> Result<String, JsValue> {
        self.inner.committed_state(ip).map_err(|e| JsValue::from_str(&e))
    }
    pub fn commit(&mut self, ip: &str) -> Result<(), JsValue> {
        self.inner.commit(ip).map_err(|e| JsValue::from_str(&e))
    }
}

/// Explicit stateful request engine. No JavaScript policy fallback.
#[wasm_bindgen]
pub struct NativeRequestPipeline {
    inner: request_pipeline::Engine,
}

#[wasm_bindgen]
impl NativeRequestPipeline {
    #[wasm_bindgen(constructor)]
    pub fn new(profile: &str) -> Result<NativeRequestPipeline, JsValue> {
        Ok(Self { inner: request_pipeline::Engine::new(profile).map_err(|e| JsValue::from_str(&e))? })
    }
    pub fn begin(&mut self, request: &str) -> Result<String, JsValue> {
        self.inner.begin(request).map_err(|e| JsValue::from_str(&e))
    }
    pub fn finish(&mut self, context: &str, status: u16, elapsed_ms: f64, now: f64) -> Result<String, JsValue> {
        self.inner.finish(context, status, elapsed_ms, now).map_err(|e| JsValue::from_str(&e))
    }
    pub fn inspect_payload(&self, payload: &str) -> Result<String, JsValue> {
        self.inner.inspect_payload(payload).map_err(|e| JsValue::from_str(&e))
    }
    pub fn inspect_body(&mut self, context:&str, payload:&str, exhausted:bool, authenticated:bool, now:f64)->Result<String,JsValue> {
        self.inner.inspect_body(context,payload,exhausted,authenticated,now).map_err(|e|JsValue::from_str(&e))
    }
    pub fn set_model(&mut self, model: &IsolationForest) -> Result<(), JsValue> {
        self.inner.set_model(model.inner.clone()).map_err(|e| JsValue::from_str(&e))
    }
    pub fn clear_model(&mut self) { self.inner.model = None; }
    /// Whether the engine's own blocklist holds an address, so an adapter can refuse it before it
    /// waits for the body. Adapters check that this exists: older builds don't have it.
    pub fn is_blocked(&self, ip: &str, now: f64) -> bool { self.inner.is_blocked(ip, now) }
    /// Whether this build supports an optional request fact. Adapters check before relying on one,
    /// so they keep working with older published builds: "rate_overrides" is path-rule rate limits.
    pub fn supports(&self, feature: &str) -> bool {
        request_pipeline::FEATURES.contains(&feature)
    }
    pub fn diagnostics(&self) -> String { self.inner.diagnostics() }
}

/// Whether this build supports an optional feature, without a pipeline to ask: init uses it to
/// say when a manifest it wrote has checks the installed engine can't make. Older builds don't
/// export it, which means no.
#[wasm_bindgen]
pub fn supports_feature(feature: &str) -> bool {
    request_pipeline::FEATURES.contains(&feature)
}

#[wasm_bindgen]
pub struct KeywordMatcher {
    inner: CoreKeywordMatcher,
}

#[wasm_bindgen]
impl KeywordMatcher {
    #[wasm_bindgen(constructor)]
    pub fn new(keywords: JsValue) -> Result<KeywordMatcher, JsValue> {
        let keywords: Vec<String> = from_value(keywords)?;
        Ok(Self {
            inner: CoreKeywordMatcher::new(keywords)
                .map_err(|err| JsValue::from_str(&err.to_string()))?,
        })
    }

    pub fn first_match(&self, path: &str) -> Option<String> {
        self.inner.first_match(path).map(str::to_string)
    }
}

#[wasm_bindgen]
pub struct RouteMatcher {
    inner: CoreRouteMatcher,
}

#[wasm_bindgen]
impl RouteMatcher {
    #[wasm_bindgen(constructor)]
    pub fn new(prefixes: JsValue) -> Result<RouteMatcher, JsValue> {
        let prefixes: Vec<String> = from_value(prefixes)?;
        Ok(Self {
            inner: CoreRouteMatcher::new(prefixes),
        })
    }

    pub fn match_index(&self, path: &str) -> Option<u32> {
        self.inner.match_index(path).map(|index| index as u32)
    }
}

fn headers_js_to_map(headers: JsValue) -> Result<HashMap<String, String>, JsValue> {
    if let Ok(map) = from_value::<HashMap<String, String>>(headers.clone()) {
        return Ok(map);
    }

    // Try treating as a Headers object (e.g., fetch Request headers)
    if let Ok(h) = headers.clone().dyn_into::<Headers>() {
        let mut map = HashMap::new();
        let entries = h.entries();
        if let Some(mut iter) = js_sys::try_iter(&entries)? {
            while let Some(item) = iter.next() {
                let value = item?;
                let pair = Array::from(&value);
                if pair.length() >= 2 {
                    let key = pair.get(0).as_string().unwrap_or_default();
                    let value = pair.get(1).as_string().unwrap_or_default();
                    if !key.is_empty() {
                        map.insert(key, value);
                    }
                }
            }
            return Ok(map);
        }
    }

    // Try treating as a plain object with string values
    let obj = js_sys::Object::from(headers);
    let keys = js_sys::Object::keys(&obj);
    let mut map = HashMap::new();
    for key in keys.iter() {
        let k = key.as_string().unwrap_or_default();
        if k.is_empty() {
            continue;
        }
        let v = js_sys::Reflect::get(&obj, &key).unwrap_or(JsValue::UNDEFINED);
        let value = v.as_string().unwrap_or_else(|| format!("{v:?}"));
        map.insert(k, value);
    }
    Ok(map)
}

fn add_navigator_ua_if_missing(map: &mut HashMap<String, String>) {
    if map.contains_key("user-agent") {
        return;
    }
    let ua = web_sys::window()
        .and_then(|w: Window| w.navigator().user_agent().ok())
        .unwrap_or_default();
    if !ua.is_empty() {
        map.insert("user-agent".to_string(), ua);
    }
}

#[wasm_bindgen]
pub fn validate_headers(headers: JsValue) -> Result<JsValue, JsValue> {
    let mut map = headers_js_to_map(headers)?;
    add_navigator_ua_if_missing(&mut map);
    to_value(&core_validate_headers_with_config(
        &map,
        Some(vec![]),
        Some(0),
    ))
    .map_err(|e| e.into())
}

/// `max_user_agent_length` is the app's AIWAF_MAX_USER_AGENT_LENGTH; by default 500.
#[wasm_bindgen]
pub fn validate_headers_with_config(
    headers: JsValue,
    required_headers: JsValue,
    min_score: JsValue,
    max_user_agent_length: JsValue,
) -> Result<JsValue, JsValue> {
    let mut map = headers_js_to_map(headers)?;
    add_navigator_ua_if_missing(&mut map);
    let required: Option<Vec<String>> =
        if required_headers.is_null() || required_headers.is_undefined() {
            None
        } else {
            Some(from_value(required_headers)?)
        };
    let min_score: Option<i32> = if min_score.is_null() || min_score.is_undefined() {
        None
    } else {
        Some(from_value(min_score)?)
    };
    let limits = aiwaf_core::HeaderLimits {
        max_user_agent_length: if max_user_agent_length.is_null()
            || max_user_agent_length.is_undefined()
        {
            500
        } else {
            from_value(max_user_agent_length)?
        },
        ..aiwaf_core::HeaderLimits::default()
    };
    to_value(&aiwaf_core::validate_headers_with_config_limits(
        &map, required, min_score, &limits,
    ))
    .map_err(|e| e.into())
}

/// Checks a request's raw query string and buffered body for SQL injection. Returns
/// `{"rule": ..., "status": 403 | 413}` as JSON, or `null`.
#[wasm_bindgen]
pub fn sql_inspect(query: &[u8], body: &[u8], max_bytes: usize) -> String {
    match aiwaf_core::payload::inspect_sql(query, body, max_bytes, false) {
        Some((rule, status)) => serde_json::json!({"rule": rule, "status": status}).to_string(),
        None => "null".into(),
    }
}

/// True when a Content-Type names a character set a request's body can't be checked in.
#[wasm_bindgen]
pub fn unreadable_content_type(content_type: &str) -> bool {
    aiwaf_core::charset::unreadable_content_type(content_type)
}

/// The ways an application may read a body in an East Asian character set, as UTF-8: as it is,
/// then decoded. Only the body when it isn't in one, and undefined when it can't be read reliably.
#[wasm_bindgen]
pub fn body_readings(content_type: &str, body: &[u8], compressed: bool) -> Option<Vec<js_sys::Uint8Array>> {
    let views = aiwaf_core::charset::readings(content_type, body, compressed)?;
    Some(views.iter().map(|view| js_sys::Uint8Array::from(view.as_slice())).collect())
}

/// Checks request headers for SQL injection: cookie names and values, the Referer's query
/// string and path, and any other header except those holding credentials, framing or
/// browser-set values. Takes a
/// JSON array of [name, value] pairs and returns JSON like `sql_inspect`.
#[wasm_bindgen]
pub fn sql_inspect_headers(headers_json: &str, max_bytes: usize) -> String {
    let headers: Vec<(String, String)> = serde_json::from_str(headers_json).unwrap_or_default();
    match aiwaf_core::payload::inspect_sql_headers(headers.iter().map(|(n, v)| (n.as_str(), v.as_str())), max_bytes) {
        Some((rule, status)) => serde_json::json!({"rule": rule, "status": status}).to_string(),
        None => "null".into(),
    }
}

/// Checks a URL path for SQL injection, one segment at a time. Returns JSON {rule, status} or null.
#[wasm_bindgen]
pub fn sql_inspect_path(path: &str, max_bytes: usize) -> String {
    match aiwaf_core::payload::inspect_sql_path(path, max_bytes) {
        Some((rule, status)) => serde_json::json!({"rule": rule, "status": status}).to_string(),
        None => "null".into(),
    }
}

/// Trusted proxy networks, parsed once. `resolve` runs per request; the JavaScript adapter reads
/// the setting, expands shortcut names such as "cloudflare" and logs the warning.
#[wasm_bindgen]
pub struct TrustedProxySet {
    inner: aiwaf_core::client_ip::TrustedProxies,
    ignored_header: Option<&'static str>,
}

#[wasm_bindgen]
impl TrustedProxySet {
    #[wasm_bindgen(constructor)]
    pub fn new(entries: JsValue) -> Result<TrustedProxySet, JsValue> {
        let entries: Vec<String> = from_value(entries)?;
        Ok(Self {
            inner: aiwaf_core::client_ip::TrustedProxies::new(entries),
            ignored_header: None,
        })
    }

    /// Entries that aren't an address or a CIDR range. They never widen trust.
    pub fn invalid(&self) -> Result<JsValue, JsValue> {
        to_value(self.inner.invalid()).map_err(Into::into)
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// The client address. Afterwards, `ignored_header` names the proxy header an untrusted
    /// peer sent, if any.
    pub fn resolve(&mut self, peer: &str, forwarded_for: &str, real_ip: &str) -> String {
        let (ip, ignored) = self.inner.resolve(peer, forwarded_for, real_ip);
        self.ignored_header = ignored.map(|header| header.name());
        ip
    }

    pub fn ignored_header(&self) -> Option<String> {
        self.ignored_header.map(str::to_string)
    }
}

/// Returns the SQL tokenizer's rule for one value, or undefined.
#[wasm_bindgen]
pub fn sql_tokenizer(value: &str) -> Option<String> {
    aiwaf_core::sql::classify(value).map(str::to_owned)
}

/// The bot a User-Agent names, checked against its published ranges, as JSON with `id`, `category`,
/// `status` and `dns_suffixes`; undefined when it names none the site allows.
#[wasm_bindgen]
pub fn identify_bot(user_agent: &str, ip: &str, allowed: Vec<String>) -> Option<String> {
    aiwaf_core::bots::identify(user_agent, ip, &allowed).map(|bot| {
        serde_json::json!({
            "id": bot.id,
            "category": bot.category,
            "status": bot.status.as_str(),
            "dns_suffixes": bot.dns_suffixes,
        })
        .to_string()
    })
}

/// Uses downloaded ranges for a bot, or the built-in ones again when `ranges` is undefined.
#[wasm_bindgen]
pub fn set_bot_ranges(bot: &str, ranges: Option<Vec<String>>) -> Result<(), JsValue> {
    aiwaf_core::bots::set_ranges(bot, ranges.as_deref()).map_err(|error| JsValue::from_str(&error))
}

/// The date of the bot registry built into this package.
#[wasm_bindgen]
pub fn bot_registry_version() -> String {
    aiwaf_core::bots::registry_version().to_string()
}

/// Returns the first route-check rule for this operation that matches the value, or undefined.
#[wasm_bindgen]
pub fn route_rule(sink: &str, value: &str) -> Option<String> {
    aiwaf_core::route_risks::rule_for(sink, value)
}

/// The boundary a multipart form's Content-Type names, or undefined when parsers could disagree on it.
#[wasm_bindgen]
pub fn multipart_boundary(content_type: &str) -> Option<Vec<u8>> {
    aiwaf_core::multipart::boundary(content_type)
}

/// Reads a multipart form's parts as the body streams past. `feed` returns what to act on, in
/// order: a part to check, as a form of its own, or null for something that can't be checked.
/// `fields` gives each part, and `inspect` leaves out those in which `sql_inspect` finds nothing.
/// A file without a Content-Type is always given, in pieces, since formidable reads it as text.
#[wasm_bindgen]
pub struct MultipartScanner {
    inner: aiwaf_core::multipart::Scanner,
}

#[wasm_bindgen]
impl MultipartScanner {
    #[wasm_bindgen(constructor)]
    pub fn new(boundary: &[u8], max_bytes: usize, fields: bool, inspect: bool) -> MultipartScanner {
        let options = aiwaf_core::multipart::Options { fields, inspect, untyped: true };
        MultipartScanner { inner: aiwaf_core::multipart::Scanner::new(boundary, max_bytes, options) }
    }

    pub fn feed(&mut self, data: &[u8]) -> js_sys::Array {
        use aiwaf_core::multipart::Event;
        self.inner
            .feed(data)
            .iter()
            .map(|event| match event {
                Event::Form(form) => JsValue::from(js_sys::Uint8Array::from(form.as_slice())),
                Event::Limit => JsValue::NULL,
            })
            .collect()
    }
}

/// Route-specific checks compiled from a manifest's saved audit findings.
#[wasm_bindgen]
pub struct RouteRiskChecker {
    risks: aiwaf_core::route_risks::RouteRisks,
}

#[wasm_bindgen]
impl RouteRiskChecker {
    /// Compiles a manifest given as JSON text. Text that isn't a manifest gives no checks.
    #[wasm_bindgen(constructor)]
    pub fn new(manifest_json: &str) -> RouteRiskChecker {
        let manifest = serde_json::from_str(manifest_json).unwrap_or(serde_json::Value::Null);
        RouteRiskChecker { risks: aiwaf_core::route_risks::RouteRisks::new(&manifest) }
    }

    #[wasm_bindgen(getter)]
    pub fn empty(&self) -> bool {
        self.risks.is_empty()
    }

    /// Whether the manifest has a route for this path.
    pub fn routed(&self, path: &str) -> bool {
        self.risks.routed(path)
    }

    /// Whether the manifest turned strict inputs on (its `strict_inputs` key). An engine
    /// without this getter is too old to check them.
    #[wasm_bindgen(getter)]
    pub fn strict(&self) -> bool {
        self.risks.strict()
    }

    /// Whether this engine skips strict inputs' exempt paths; an older one would check them.
    #[wasm_bindgen(getter)]
    pub fn strict_exempt(&self) -> bool {
        self.risks.strict_exempt()
    }

    /// Reviews a request against its route's saved inputs, after the general check found
    /// `found` (or ""). Returns JSON: {"action":"mismatch","route","input","type"},
    /// {"action":"unexpected","route","input"},
    /// {"action":"relax","route","rule"}, or null to keep the general check's answer.
    pub fn review(&self, path: &str, query: &str, body: &[u8], max_bytes: usize, found: &str) -> String {
        use aiwaf_core::route_risks::Review;
        let found = (!found.is_empty()).then_some(found);
        match self.risks.review(path, query, body, max_bytes, found) {
            Some(Review::Mismatch { route, input, kind }) => {
                serde_json::json!({"action": "mismatch", "route": route, "input": input, "type": kind}).to_string()
            }
            Some(Review::Relax { route, rule }) => serde_json::json!({"action": "relax", "route": route, "rule": rule}).to_string(),
            Some(review @ Review::Unexpected { .. }) => {
                let event = review.event("", "");
                serde_json::json!({"action": "unexpected", "route": event["route"], "input": event["input"]}).to_string()
            }
            None => "null".into(),
        }
    }

    /// As `review`, for a request with this method: strict inputs check the names that method
    /// reads when the manifest saved them.
    pub fn review_method(&self, method: &str, path: &str, query: &str, body: &[u8], max_bytes: usize, found: &str) -> String {
        let found = (!found.is_empty()).then_some(found);
        match self.risks.review_method(method, path, query, body, max_bytes, found) {
            Some(review) => {
                let mut event = review.event("", "");
                let object = event.as_object_mut().unwrap();
                for key in ["event", "mode", "method"] {
                    object.remove(key);
                }
                event.to_string()
            }
            None => "null".into(),
        }
    }

    /// Reviews a finding from the URL path against its route's parameters, as `review` does.
    pub fn review_path(&self, path: &str, max_bytes: usize, found: &str) -> String {
        match self.risks.review_path(path, max_bytes, found) {
            Some(review) => {
                let mut event = review.event("", "");
                let object = event.as_object_mut().unwrap();
                for key in ["event", "mode", "method"] {
                    object.remove(key);
                }
                event.to_string()
            }
            None => "null".into(),
        }
    }

    /// Returns the matches as a JSON array of {route, sink, input, rule, confidence}.
    pub fn inspect(&self, path: &str, query: &str, body: &[u8]) -> String {
        let events: Vec<serde_json::Value> = self
            .risks
            .inspect(path, query, body)
            .into_iter()
            .map(|e| serde_json::json!({
                "route": e.route, "sink": e.sink, "input": e.input, "rule": e.rule, "confidence": e.confidence
            }))
            .collect();
        serde_json::Value::Array(events).to_string()
    }
}

#[wasm_bindgen]
pub fn validate_url(url: &str) -> Result<JsValue, JsValue> {
    to_value(&core_validate_url(url)).map_err(|error| error.into())
}

#[wasm_bindgen]
pub fn validate_content(content: &str) -> Result<JsValue, JsValue> {
    to_value(&core_validate_content(content)).map_err(|error| error.into())
}

#[wasm_bindgen]
pub fn build_records(
    parsed: JsValue,
    ip_404: JsValue,
    path_exists_fn: JsValue,
    path_exempt_fn: JsValue,
    status_idx_list: JsValue,
) -> Result<JsValue, JsValue> {
    let parsed = parse_parsed_records(parsed)?;
    let ip_404: HashMap<String, i32> = from_value(ip_404)?;
    let status_idx_list: Vec<i32> = from_value(status_idx_list)?;
    let path_exists_fn = path_exists_fn
        .dyn_into::<Function>()
        .map_err(|_| JsValue::from_str("path_exists_fn must be a function"))?;
    let path_exempt_fn = path_exempt_fn
        .dyn_into::<Function>()
        .map_err(|_| JsValue::from_str("path_exempt_fn must be a function"))?;

    let records = core_build_records(
        parsed,
        &ip_404,
        |path| {
            path_exists_fn
                .call1(&JsValue::NULL, &JsValue::from_str(path))
                .map(|value| value.as_bool().unwrap_or(false))
                .map_err(|_| ())
        },
        |path| {
            path_exempt_fn
                .call1(&JsValue::NULL, &JsValue::from_str(path))
                .map(|value| value.as_bool().unwrap_or(false))
                .map_err(|_| ())
        },
        &status_idx_list,
    );
    to_value(&records).map_err(|e| e.into())
}

#[wasm_bindgen]
pub fn rust_payload_from_records(records: JsValue) -> Result<JsValue, JsValue> {
    let records = parse_built_records(records)?;
    to_value(&core_rust_payload_from_records(&records)).map_err(|e| e.into())
}

#[wasm_bindgen]
pub fn python_feature_from_record(
    record: JsValue,
    ip_times: JsValue,
    static_keywords: JsValue,
) -> Result<JsValue, JsValue> {
    let record = parse_built_record(record)?;
    let ip_times = parse_ip_times(ip_times)?;
    let static_keywords: Vec<String> = from_value(static_keywords)?;
    to_value(&feature_from_built_record(
        &record,
        &ip_times,
        &static_keywords,
    ))
    .map_err(|e| e.into())
}

#[wasm_bindgen]
pub fn python_features_batched(
    records: JsValue,
    ip_times: JsValue,
    static_keywords: JsValue,
    _iter_batches_fn: JsValue,
    batch_size: i32,
    _parallel_enabled: bool,
    _parallel_chunk_size: i32,
    _max_workers: i32,
) -> Result<JsValue, JsValue> {
    let records = parse_built_records(records)?;
    if records.is_empty() {
        return to_value(&Vec::<FeatureRecordOutput>::new()).map_err(|e| e.into());
    }

    let ip_times = parse_ip_times(ip_times)?;
    let static_keywords: Vec<String> = from_value(static_keywords)?;
    let batch_size = batch_size.max(1) as usize;
    let mut features = Vec::with_capacity(records.len());
    for batch in records.chunks(batch_size) {
        for record in batch {
            features.push(feature_from_built_record(
                record,
                &ip_times,
                &static_keywords,
            ));
        }
    }
    to_value(&features).map_err(|e| e.into())
}

#[wasm_bindgen]
pub fn extract_features(records: JsValue, static_keywords: JsValue) -> Result<JsValue, JsValue> {
    let records: Vec<FeatureRecordInput> = from_value(records)?;
    let keywords: Vec<String> = from_value(static_keywords)?;
    let out: Vec<FeatureRecordOutput> = core_extract_features(records, keywords);
    to_value(&out).map_err(|e| e.into())
}

#[wasm_bindgen]
pub fn extract_training_features(
    records: JsValue,
    static_keywords: JsValue,
) -> Result<JsValue, JsValue> {
    let records: Vec<FeatureRecordInput> = from_value(records)?;
    let keywords: Vec<String> = from_value(static_keywords)?;
    to_value(&core_extract_training_features(records, keywords)).map_err(|e| e.into())
}

#[wasm_bindgen]
pub fn extract_raw_training_features(
    records: JsValue,
    static_keywords: JsValue,
    status_indices: JsValue,
) -> Result<JsValue, JsValue> {
    let rows = Array::from(&records);
    let mut parsed = Vec::with_capacity(rows.length() as usize);
    for row in rows.iter() {
        let obj = row
            .dyn_into::<js_sys::Object>()
            .map_err(|_| JsValue::from_str("training records must be objects"))?;
        let timestamp = get_value(&obj, "timestamp")
            .ok_or_else(|| JsValue::from_str("timestamp is required"))?;
        let timestamp = js_sys::Date::new(&timestamp).get_time() / 1000.0;
        if !timestamp.is_finite() {
            return Err(JsValue::from_str("timestamp must be a valid date"));
        }
        let response_time = match get_value(&obj, "responseTime") {
            Some(value) => js_sys::Number::from(value).value_of(),
            None => get_f64_required(&obj, "response_time")?,
        };
        if !response_time.is_finite() {
            return Err(JsValue::from_str("responseTime must be finite"));
        }
        let status = get_value(&obj, "status")
            .ok_or_else(|| JsValue::from_str("status is required"))?;
        let status = status
            .as_string()
            .or_else(|| status.as_f64().map(|value| value.to_string()))
            .ok_or_else(|| JsValue::from_str("status must be a string or number"))?;
        parsed.push(RawFeatureRecord {
            ip: get_string_required(&obj, "ip")?,
            path: get_string_required(&obj, "path")?,
            timestamp,
            response_time,
            status,
        });
    }
    let keywords: Vec<String> = from_value(static_keywords)?;
    let statuses: Vec<String> = from_value(status_indices)?;
    to_value(&core_extract_raw_features(
        parsed,
        keywords,
        &statuses,
        &HashMap::new(),
        None,
        true,
    ))
    .map_err(|error| error.into())
}

#[wasm_bindgen]
pub fn extract_features_batch_with_state(
    records: JsValue,
    static_keywords: JsValue,
    state: JsValue,
) -> Result<JsValue, JsValue> {
    let records: Vec<FeatureRecordInput> = from_value(records)?;
    let keywords: Vec<String> = from_value(static_keywords)?;
    let state: Option<FeatureState> = if state.is_null() || state.is_undefined() {
        None
    } else {
        Some(from_value(state)?)
    };
    let result: FeatureBatchResult =
        core_extract_features_batch_with_state(records, keywords, state);
    to_value(&result).map_err(|e| e.into())
}

#[wasm_bindgen]
pub fn finalize_feature_state() -> Result<JsValue, JsValue> {
    let result: FeatureBatchResult = core_finalize_feature_state();
    to_value(&result).map_err(|e| e.into())
}

#[wasm_bindgen]
pub fn analyze_recent_behavior(
    entries: JsValue,
    static_keywords: JsValue,
) -> Result<JsValue, JsValue> {
    let entries: Vec<RecentEntryInput> = from_value(entries)?;
    let keywords: Vec<String> = from_value(static_keywords)?;
    let result: Option<BehaviorAnalysis> = core_analyze_recent_behavior(entries, keywords);
    to_value(&result).map_err(|e| e.into())
}

struct JsForestConfig {
    n_estimators: usize,
    max_samples: Option<JsValue>,
    contamination: Option<JsValue>,
    max_features: Option<JsValue>,
    bootstrap: bool,
    random_state: Option<u64>,
    verbose: usize,
    warm_start: bool,
}

impl JsForestConfig {
    fn default() -> Self {
        Self {
            n_estimators: 100,
            max_samples: None,
            contamination: None,
            max_features: None,
            bootstrap: false,
            random_state: None,
            verbose: 0,
            warm_start: false,
        }
    }
}

#[wasm_bindgen]
pub struct IsolationForest {
    inner: CoreForest,
}

#[wasm_bindgen]
impl IsolationForest {
    #[wasm_bindgen(constructor)]
    pub fn new(config: Option<JsValue>) -> Result<IsolationForest, JsValue> {
        let cfg = match config {
            None => JsForestConfig::default(),
            Some(v) if v.is_null() || v.is_undefined() => JsForestConfig::default(),
            Some(v) => parse_config_object(v)?,
        };

        let max_samples = parse_max_samples(cfg.max_samples)?;
        let contamination = parse_contamination(cfg.contamination)?;
        let max_features = parse_max_features(cfg.max_features)?;

        let inner = CoreForest::new(
            cfg.n_estimators,
            max_samples,
            contamination,
            max_features,
            cfg.bootstrap,
            cfg.random_state,
            cfg.verbose,
            cfg.warm_start,
        );
        Ok(IsolationForest { inner })
    }

    pub fn fit(&mut self, data: JsValue) -> Result<(), JsValue> {
        let data: Vec<Vec<f64>> = from_value(data)?;
        self.inner.fit(data);
        Ok(())
    }

    pub fn retrain(&mut self, data: JsValue) -> Result<(), JsValue> {
        let data: Vec<Vec<f64>> = from_value(data)?;
        self.inner.retrain(data);
        Ok(())
    }

    pub fn anomaly_score(&self, point: JsValue) -> Result<f64, JsValue> {
        let point: Vec<f64> = from_value(point)?;
        Ok(self.inner.anomaly_score(&point))
    }

    pub fn is_anomaly(&self, point: JsValue, thresh: Option<f64>) -> Result<bool, JsValue> {
        let point: Vec<f64> = from_value(point)?;
        let t = thresh.unwrap_or(0.5);
        Ok(self.inner.is_anomaly(&point, t))
    }

    pub fn score_samples(&self, data: JsValue) -> Result<JsValue, JsValue> {
        let data: Vec<Vec<f64>> = from_value(data)?;
        to_value(&self.inner.score_samples(&data)).map_err(|e| e.into())
    }

    pub fn decision_function(&self, data: JsValue) -> Result<JsValue, JsValue> {
        let data: Vec<Vec<f64>> = from_value(data)?;
        to_value(&self.inner.decision_function(&data)).map_err(|e| e.into())
    }

    pub fn predict(&self, data: JsValue) -> Result<JsValue, JsValue> {
        let data: Vec<Vec<f64>> = from_value(data)?;
        to_value(&self.inner.predict(&data)).map_err(|e| e.into())
    }

    pub fn to_json(&self) -> Result<JsValue, JsValue> {
        let state: IsolationForestState = self.inner.to_state();
        to_value(&state).map_err(|e| e.into())
    }

    #[allow(unused_variables)]
    #[wasm_bindgen(static_method_of = IsolationForest)]
    pub fn from_json(state: JsValue) -> Result<IsolationForest, JsValue> {
        let state: IsolationForestState = from_value(state)?;
        Ok(IsolationForest {
            inner: CoreForest::from_state(state),
        })
    }
}

fn parse_max_samples(value: Option<JsValue>) -> Result<MaxSamples, JsValue> {
    match value {
        None => Ok(MaxSamples::Auto),
        Some(v) if v.is_null() || v.is_undefined() => Ok(MaxSamples::Auto),
        Some(v) => {
            if let Ok(s) = from_value::<String>(v.clone()) {
                if s == "auto" {
                    return Ok(MaxSamples::Auto);
                }
            }
            if let Ok(i) = from_value::<u32>(v.clone()) {
                return Ok(MaxSamples::Int(i as usize));
            }
            if let Ok(f) = from_value::<f64>(v) {
                return Ok(MaxSamples::Float(f));
            }
            Err(JsValue::from_str(
                "max_samples must be 'auto', int, or float",
            ))
        }
    }
}

fn parse_max_features(value: Option<JsValue>) -> Result<MaxFeatures, JsValue> {
    match value {
        None => Ok(MaxFeatures::Float(1.0)),
        Some(v) if v.is_null() || v.is_undefined() => Ok(MaxFeatures::Float(1.0)),
        Some(v) => {
            if let Ok(i) = from_value::<u32>(v.clone()) {
                return Ok(MaxFeatures::Int(i as usize));
            }
            if let Ok(f) = from_value::<f64>(v) {
                return Ok(MaxFeatures::Float(f));
            }
            Err(JsValue::from_str("max_features must be int or float"))
        }
    }
}

fn parse_contamination(value: Option<JsValue>) -> Result<Contamination, JsValue> {
    match value {
        None => Ok(Contamination::Auto),
        Some(v) if v.is_null() || v.is_undefined() => Ok(Contamination::Auto),
        Some(v) => {
            if let Ok(s) = from_value::<String>(v.clone()) {
                if s == "auto" {
                    return Ok(Contamination::Auto);
                }
            }
            if let Ok(f) = from_value::<f64>(v) {
                if f > 0.0 && f <= 0.5 {
                    return Ok(Contamination::Fixed(f));
                }
            }
            Err(JsValue::from_str(
                "contamination must be 'auto' or float in (0, 0.5]",
            ))
        }
    }
}

fn parse_config_object(value: JsValue) -> Result<JsForestConfig, JsValue> {
    let obj = value
        .dyn_into::<js_sys::Object>()
        .map_err(|_| JsValue::from_str("config must be an object"))?;
    let n_estimators = get_u64(&obj, "n_estimators")?.unwrap_or(100) as usize;
    let bootstrap = get_bool(&obj, "bootstrap")?.unwrap_or(false);
    let verbose = get_u64(&obj, "verbose")?.unwrap_or(0) as usize;
    let warm_start = get_bool(&obj, "warm_start")?.unwrap_or(false);
    let random_state = get_u64(&obj, "random_state")?;
    let max_samples = get_value(&obj, "max_samples");
    let contamination = get_value(&obj, "contamination");
    let max_features = get_value(&obj, "max_features");

    Ok(JsForestConfig {
        n_estimators,
        max_samples,
        contamination,
        max_features,
        bootstrap,
        random_state,
        verbose,
        warm_start,
    })
}

fn get_value(obj: &js_sys::Object, key: &str) -> Option<JsValue> {
    let key = JsValue::from_str(key);
    if let Ok(value) = js_sys::Reflect::get(obj, &key) {
        if !value.is_undefined() && !value.is_null() {
            return Some(value);
        }
    }

    let value = JsValue::from(obj.clone());
    let map = value.dyn_ref::<Map>()?;
    let value = map.get(&key);
    if value.is_undefined() || value.is_null() {
        None
    } else {
        Some(value)
    }
}

fn get_u64(obj: &js_sys::Object, key: &str) -> Result<Option<u64>, JsValue> {
    match get_value(obj, key) {
        None => Ok(None),
        Some(v) => {
            let n = js_sys::Number::from(v).value_of();
            if n.is_finite() && n >= 0.0 {
                Ok(Some(n as u64))
            } else {
                Err(JsValue::from_str(&format!(
                    "{} must be a non-negative number",
                    key
                )))
            }
        }
    }
}

fn get_bool(obj: &js_sys::Object, key: &str) -> Result<Option<bool>, JsValue> {
    match get_value(obj, key) {
        None => Ok(None),
        Some(v) => Ok(Some(v.as_bool().unwrap_or(false))),
    }
}

fn parse_parsed_records(value: JsValue) -> Result<Vec<ParsedFeatureRecord>, JsValue> {
    if let Ok(records) = from_value::<Vec<ParsedFeatureRecord>>(value.clone()) {
        return Ok(records);
    }

    let rows = Array::from(&value);
    let mut records = Vec::with_capacity(rows.length() as usize);
    for row in rows.iter() {
        let obj = row
            .dyn_into::<js_sys::Object>()
            .map_err(|_| JsValue::from_str("parsed records must be objects"))?;
        records.push(ParsedFeatureRecord {
            ip: get_string_required(&obj, "ip")?,
            path: get_string_required(&obj, "path")?,
            response_time: get_f64_required(&obj, "response_time")?,
            status: get_f64_required(&obj, "status")? as i32,
            timestamp: get_timestamp_required(&obj, "timestamp")?,
        });
    }
    Ok(records)
}

fn parse_built_records(value: JsValue) -> Result<Vec<BuiltFeatureRecord>, JsValue> {
    let rows = Array::from(&value);
    let mut records = Vec::with_capacity(rows.length() as usize);
    for row in rows.iter() {
        records.push(parse_built_record(row)?);
    }
    Ok(records)
}

fn parse_built_record(value: JsValue) -> Result<BuiltFeatureRecord, JsValue> {
    if let Ok(record) = from_value::<BuiltFeatureRecord>(value.clone()) {
        return Ok(record);
    }

    let obj = value
        .dyn_into::<js_sys::Object>()
        .map_err(|_| JsValue::from_str("record must be an object"))?;
    let timestamp_epoch = match get_value(&obj, "timestamp_epoch") {
        Some(value) => timestamp_epoch(value)?,
        None => get_timestamp_required(&obj, "timestamp")?,
    };
    Ok(BuiltFeatureRecord {
        ip: get_string_required(&obj, "ip")?,
        path_len: get_f64_required(&obj, "path_len")? as usize,
        path_lower: get_string_required(&obj, "path_lower")?,
        resp_time: get_f64_required(&obj, "resp_time")?,
        status_idx: get_f64_required(&obj, "status_idx")? as i32,
        timestamp: timestamp_epoch,
        timestamp_epoch,
        kw_check: get_bool_required(&obj, "kw_check")?,
        total_404: get_f64_required(&obj, "total_404")? as i32,
    })
}

fn parse_ip_times(value: JsValue) -> Result<HashMap<String, Vec<f64>>, JsValue> {
    if let Ok(map) = from_value::<HashMap<String, Vec<f64>>>(value.clone()) {
        return Ok(map);
    }

    if let Some(js_map) = value.dyn_ref::<Map>() {
        let entries = Array::from(&js_map.entries());
        let mut map = HashMap::new();
        for entry in entries.iter() {
            let pair = Array::from(&entry);
            if pair.length() < 2 {
                continue;
            }
            let key = pair.get(0).as_string().unwrap_or_default();
            if key.is_empty() {
                continue;
            }
            let values = Array::from(&pair.get(1));
            let mut timestamps = Vec::with_capacity(values.length() as usize);
            for value in values.iter() {
                timestamps.push(timestamp_epoch(value)?);
            }
            map.insert(key, timestamps);
        }
        return Ok(map);
    }

    let obj = value
        .dyn_into::<js_sys::Object>()
        .map_err(|_| JsValue::from_str("ip_times must be an object"))?;
    let keys = js_sys::Object::keys(&obj);
    let mut map = HashMap::new();
    for key_value in keys.iter() {
        let key = key_value.as_string().unwrap_or_default();
        if key.is_empty() {
            continue;
        }
        let values = Array::from(&js_sys::Reflect::get(&obj, &key_value)?);
        let mut timestamps = Vec::with_capacity(values.length() as usize);
        for value in values.iter() {
            timestamps.push(timestamp_epoch(value)?);
        }
        map.insert(key, timestamps);
    }
    Ok(map)
}

fn feature_from_built_record(
    record: &BuiltFeatureRecord,
    ip_times: &HashMap<String, Vec<f64>>,
    static_keywords: &[String],
) -> FeatureRecordOutput {
    let kw_hits = if record.kw_check {
        static_keywords
            .iter()
            .filter(|keyword| record.path_lower.contains(keyword.as_str()))
            .count() as i32
    } else {
        0
    };
    let burst_count = ip_times
        .get(&record.ip)
        .map(|timestamps| {
            timestamps
                .iter()
                .filter(|timestamp| record.timestamp - **timestamp <= 10.0)
                .count() as i32
        })
        .unwrap_or(0);

    FeatureRecordOutput {
        ip: record.ip.clone(),
        path_len: record.path_len,
        kw_hits,
        resp_time: record.resp_time,
        status_idx: record.status_idx,
        burst_count,
        total_404: record.total_404,
    }
}

fn get_string_required(obj: &js_sys::Object, key: &str) -> Result<String, JsValue> {
    get_value(obj, key)
        .and_then(|value| value.as_string())
        .ok_or_else(|| JsValue::from_str(&format!("{key} must be a string")))
}

fn get_f64_required(obj: &js_sys::Object, key: &str) -> Result<f64, JsValue> {
    match get_value(obj, key) {
        Some(value) => {
            let number = js_sys::Number::from(value).value_of();
            if number.is_finite() {
                Ok(number)
            } else {
                Err(JsValue::from_str(&format!("{key} must be a finite number")))
            }
        }
        None => Err(JsValue::from_str(&format!("{key} is required"))),
    }
}

fn get_bool_required(obj: &js_sys::Object, key: &str) -> Result<bool, JsValue> {
    get_value(obj, key)
        .and_then(|value| value.as_bool())
        .ok_or_else(|| JsValue::from_str(&format!("{key} must be a boolean")))
}

fn get_timestamp_required(obj: &js_sys::Object, key: &str) -> Result<f64, JsValue> {
    match get_value(obj, key) {
        Some(value) => timestamp_epoch(value),
        None => Err(JsValue::from_str(&format!("{key} is required"))),
    }
}

fn timestamp_epoch(value: JsValue) -> Result<f64, JsValue> {
    if let Some(number) = value.as_f64() {
        if number.is_finite() {
            return Ok(number);
        }
    }

    let get_time = js_sys::Reflect::get(&value, &JsValue::from_str("getTime"))?;
    if let Some(get_time) = get_time.dyn_ref::<Function>() {
        let millis = js_sys::Number::from(get_time.call0(&value)?).value_of();
        if millis.is_finite() {
            return Ok(millis / 1000.0);
        }
    }

    Err(JsValue::from_str(
        "timestamp must be an epoch number or Date",
    ))
}

#[cfg(test)]
mod request_check_tests {
    use super::*;

    #[test]
    fn sql_inspect_returns_json() {
        assert_eq!(sql_inspect(b"id=1%20OR%201%3D1", b"", 65536), r#"{"rule":"sql_breakout_numeric","status":403}"#);
        assert_eq!(sql_inspect(b"q=hello", br#"{"name":"O'Reilly"}"#, 65536), "null");
        assert_eq!(sql_inspect(b"", b"aaaaaaaaaaaa", 10), r#"{"rule":"payload_inspection_limit","status":413}"#);
        assert_eq!(sql_tokenizer("1 OR 1=1").as_deref(), Some("sql_breakout_numeric"));
        assert_eq!(sql_tokenizer("o'reilly"), None);
        assert_eq!(sql_inspect_headers(r#"[["Cookie","a=' OR 1=1--"]]"#, 65536), r#"{"rule":"sql_breakout_single_quote","status":403}"#);
        assert_eq!(sql_inspect_headers(r#"[["User-Agent","Mozilla/5.0 (X11; Linux x86_64)"]]"#, 65536), "null");
        assert_eq!(sql_inspect_headers("not json", 65536), "null");
    }

    #[test]
    fn route_checks_return_json() {
        let checker = RouteRiskChecker::new(r#"{"routes":{"/f/:n":{"injection_risks":[{"sink":"path","input":"n","confidence":"medium"}]}}}"#);
        assert!(!checker.empty());
        assert_eq!(
            checker.inspect("/f/x", "n=../y", b""),
            r#"[{"confidence":"medium","input":"n","route":"/f/:n","rule":"path_traversal","sink":"path"}]"#
        );
        assert_eq!(checker.inspect("/f/x", "n=fine", b""), "[]");
        assert!(RouteRiskChecker::new("not json").empty());
        assert_eq!(route_rule("command", "x; ls -la").as_deref(), Some("command_chain"));
        assert_eq!(route_rule("command", "cat food"), None);
    }
}
