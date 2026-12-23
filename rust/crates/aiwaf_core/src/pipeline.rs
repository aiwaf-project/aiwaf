//! The request pipeline that the Python and Node.js engines both run: its stages, their order, and
//! the rules they share. An engine implements `Stages` over the state it keeps, in CSV files, a
//! cache, the host's stores or memory, so a rule here is fixed once for both.

use crate::route_risks::{Review, RouteRisks, Source, schema_rule};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

pub const GEO_BLOCK: &str = "geo_block";
pub const IP_KEYWORD_BLOCK: &str = "ip_keyword_block";
pub const RATE_LIMIT: &str = "rate_limit";
pub const AI_ANOMALY: &str = "ai_anomaly";
pub const HONEYPOT: &str = "honeypot";
pub const UUID_TAMPER: &str = "uuid_tamper";
pub const HEADER_VALIDATION: &str = "header_validation";
pub const LOGGING: &str = "logging";
/// Every stage a profile can turn on, in order.
pub const STAGES: [&str; 8] =
    [GEO_BLOCK, IP_KEYWORD_BLOCK, RATE_LIMIT, AI_ANOMALY, HONEYPOT, UUID_TAMPER, HEADER_VALIDATION, LOGGING];
/// Where `run` says a blocklisted address was refused, though no profile names it.
pub const BLOCKLIST: &str = "blocklist";

/// Paths exempt unless a profile names its own.
pub const EXEMPT_PATHS: [&str; 3] = ["/health", "/robots.txt", "/sitemap.xml"];
/// Words of ordinary routes, which keyword checks leave alone unless a profile names its own.
pub const LEGITIMATE_KEYWORDS: [&str; 10] =
    ["profile", "users", "account", "settings", "dashboard", "search", "admin", "login", "register", "api"];

/// A request refused by a stage.
#[derive(Debug, PartialEq)]
pub struct Refusal {
    pub status: u16,
    pub reason: String,
    /// Whether the address goes on the blocklist, or only this request is refused.
    pub blocklist: bool,
    /// The response's JSON, for an engine that writes it.
    pub body: Value,
}

impl Refusal {
    /// Refuses this request alone.
    pub fn once(status: u16, reason: impl Into<String>) -> Self {
        Self { status, reason: reason.into(), blocklist: false, body: Value::Null }
    }
    /// Refuses the request and blocklists its address.
    pub fn blocklisting(status: u16, reason: impl Into<String>) -> Self {
        Self { blocklist: true, ..Self::once(status, reason) }
    }
    pub fn with_body(self, body: Value) -> Self {
        Self { body, ..self }
    }
}

type Outcome<E> = Result<Option<Refusal>, E>;

/// What an engine does at each stage. `run` calls only those the request needs, in order, and stops
/// at the first refusal.
pub trait Stages {
    type Error;
    fn country(&mut self) -> Outcome<Self::Error>;
    /// Refuses an address on the blocklist, for the stage named.
    fn blocklist(&mut self, stage: &'static str) -> Outcome<Self::Error>;
    fn payload(&mut self) -> Outcome<Self::Error>;
    fn keywords(&mut self) -> Outcome<Self::Error>;
    fn rate(&mut self) -> Outcome<Self::Error>;
    fn honeypot(&mut self) -> Outcome<Self::Error>;
    fn uuid(&mut self) -> Outcome<Self::Error>;
    fn headers(&mut self) -> Outcome<Self::Error>;
}

/// Runs the stages in `active`. Returns the first refusal and the stage it came from.
pub fn run<S: Stages>(active: &HashSet<String>, stages: &mut S) -> Result<Option<(&'static str, Refusal)>, S::Error> {
    type Step<S> = fn(&mut S) -> Outcome<<S as Stages>::Error>;
    let steps: [(&str, &'static str, Step<S>); 9] = [
        (GEO_BLOCK, GEO_BLOCK, S::country),
        (IP_KEYWORD_BLOCK, BLOCKLIST, |s| s.blocklist(IP_KEYWORD_BLOCK)),
        (IP_KEYWORD_BLOCK, IP_KEYWORD_BLOCK, S::payload),
        (IP_KEYWORD_BLOCK, IP_KEYWORD_BLOCK, S::keywords),
        (RATE_LIMIT, RATE_LIMIT, S::rate),
        // An address already blocked, when the stage above that looks is off.
        (AI_ANOMALY, AI_ANOMALY, |s| s.blocklist(AI_ANOMALY)),
        (HONEYPOT, HONEYPOT, S::honeypot),
        (UUID_TAMPER, UUID_TAMPER, S::uuid),
        (HEADER_VALIDATION, HEADER_VALIDATION, S::headers),
    ];
    for (enabled, stage, step) in steps {
        if active.contains(enabled) {
            if let Some(refusal) = step(stages)? {
                return Ok(Some((stage, refusal)));
            }
        }
    }
    Ok(None)
}

/// Whether a country, in upper case, is refused: one outside the allowed ones when there are any,
/// or else a blocked one.
pub fn country_refused(country: &str, allow: &HashSet<String>, block: &HashSet<String>, stored: &HashSet<String>) -> bool {
    !country.is_empty()
        && if allow.is_empty() { block.contains(country) || stored.contains(country) } else { !allow.contains(country) }
}

/// Whether a path, in lower case, is under an exempt one, by whole segments: /health covers /health
/// and /health/live, not /healthcare. `base` has no slash at its end, and an empty one covers nothing.
pub fn under(path: &str, base: &str) -> bool {
    !base.is_empty() && path.strip_prefix(base).is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// A finding in what the request sent: the rule it matched and the status it gets.
#[derive(Clone, Debug, PartialEq)]
pub struct Finding {
    pub status: u16,
    pub rule: String,
}

impl Finding {
    pub fn new(status: u16, rule: impl Into<String>) -> Self {
        Self { status, rule: rule.into() }
    }
    /// The body is larger than, or can't be read within, the limit.
    pub fn limit() -> Self {
        Self::new(413, "payload_inspection_limit")
    }
}

/// How the payload check and the route's saved inputs are set.
pub struct PayloadPolicy<'a> {
    /// "block", "monitor" or "off".
    pub sql_mode: &'a str,
    /// The route manifest's saved inputs, unless their check is off.
    pub schema: Option<&'a RouteRisks>,
    /// "enforce", "monitor" or "off".
    pub schema_mode: &'a str,
    pub max_bytes: usize,
}

/// What the saved inputs' review needs to know of a request.
pub struct Sent<'a> {
    pub method: &'a str,
    /// The path as the manifest has it.
    pub route_path: &'a str,
    /// The path a finding in the path is reviewed in.
    pub found_path: &'a str,
    pub query: &'a str,
    /// The body couldn't be read, so there's nothing to review.
    pub exhausted: bool,
    /// The body comes later: without a finding yet, the review waits for it.
    pub deferred: bool,
}

/// What the payload check found, after the review.
#[derive(Debug, Default, PartialEq)]
pub struct Checked {
    pub refused: Option<Finding>,
    /// A finding that sql_mode "monitor" lets through, to log.
    pub monitored: Option<Finding>,
    /// The review's log line.
    pub event: Option<Value>,
}

impl PayloadPolicy<'_> {
    /// Checks what a request sent. `find` runs the payload check, unless it's off. A route's saved
    /// inputs, which have a mode of their own, then confirm, clear or add a finding. `body` gives the
    /// body as `sent_as` marks it, and is only called for a review.
    pub fn check<'b>(
        &self,
        sent: &Sent,
        find: impl FnOnce() -> Option<(Finding, Source)>,
        body: impl FnOnce() -> Cow<'b, [u8]>,
    ) -> Checked {
        let found = if self.sql_mode == "off" { None } else { find() };
        let mut event = None;
        let mut finding = found.as_ref().map(|(finding, _)| finding.clone());
        if let Some(schema) = self.schema.filter(|_| !(sent.exhausted || sent.deferred && found.is_none())) {
            let monitor = self.sql_mode == "monitor";
            // A finding in the path is about the whole of it.
            let path = if !monitor && matches!(found, Some((_, Source::Path))) { sent.found_path } else { sent.route_path };
            let run = if monitor { RouteRisks::review_monitored } else { RouteRisks::review_found_method };
            let refused = found.as_ref().filter(|(found, _)| found.status == 403).map(|(found, source)| (found.rule.as_str(), *source));
            let review = run(schema, sent.method, path, sent.query, &body(), self.max_bytes, refused);
            event = review.as_ref().map(|review| review.event(self.schema_mode, sent.method));
            if self.schema_mode == "enforce" {
                match review {
                    Some(Review::Mismatch { .. }) => finding = Some(Finding::new(403, "schema_type_mismatch")),
                    Some(Review::Unexpected { .. }) => finding = Some(Finding::new(403, "schema_unexpected_input")),
                    Some(Review::Relax { .. }) => finding = None,
                    None => {}
                }
            }
        }
        let logged = self.sql_mode == "monitor" && finding.as_ref().is_some_and(|found| !schema_rule(&found.rule));
        let (refused, monitored) = if logged { (None, finding) } else { (finding, None) };
        Checked { refused, monitored, event }
    }
}

/// A finding in the headers, such as a cookie or the Referer, or else in the path.
pub fn find_outside_body<'a>(
    headers: impl Iterator<Item = (&'a str, &'a str)>,
    path: &str,
    max_bytes: usize,
) -> Option<(Finding, Source)> {
    let found = |(rule, status): (String, i32), source| (Finding::new(status as u16, rule), source);
    crate::payload::inspect_sql_headers(headers, max_bytes)
        .map(|hit| found(hit, Source::Headers))
        .or_else(|| crate::payload::inspect_sql_path(path, max_bytes).map(|hit| found(hit, Source::Path)))
}

/// Which of an address's counts a request adds to: one for each path, or with `per_address` a single
/// one, except that a route with a window of its own keeps its own count. One shared list would be cut
/// to each request's window, so a long window never filled.
pub fn rate_bucket<'a>(per_address: bool, path: &'a str, window: f64, usual_window: f64) -> Cow<'a, str> {
    if !per_address {
        path.into()
    } else if window == usual_window {
        "".into()
    } else {
        format!("w{window}").into()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rate {
    Allow,
    Throttle,
    Flood,
}

/// The decision for a window that holds `count` requests, this one included.
pub fn rate_decision(count: usize, max: i64, flood: i64) -> Rate {
    let count = i64::try_from(count).unwrap_or(i64::MAX);
    if count > flood {
        Rate::Flood
    } else if count > max {
        Rate::Throttle
    } else {
        Rate::Allow
    }
}

/// Adds a request to an address's window and returns how many the window holds. With `cap`, a window
/// that already holds more than that many isn't added to, so a flood can't grow it.
pub fn count_request(times: &mut Vec<f64>, now: f64, window: f64, cap: Option<usize>) -> usize {
    times.retain(|time| now - time < window);
    if cap.is_none_or(|cap| times.len() <= cap) {
        times.push(now);
    }
    times.len()
}

/// A page's key for form timing: its path, without the query, the last slash or its case.
pub fn page_key(page: &str) -> String {
    let page = page.split(['?', '#']).next().unwrap_or("").trim_end_matches('/').to_lowercase();
    if page.is_empty() { "/".into() } else { page }
}

/// The path of a Referer, absolute or not; None when it has none.
pub fn referer_path(referer: &str) -> Option<&str> {
    let rest = match referer.find("://") {
        Some(at) => &referer[at + 3..],
        None if referer.starts_with('/') => return Some(referer),
        None => return None,
    };
    rest.find('/').map(|at| &rest[at..])
}

#[derive(Debug, PartialEq)]
pub enum FormEvent {
    /// The page with this key was loaded: its time is kept.
    Loaded(String),
    /// A form was posted from the page with this key: its time is checked.
    Posted(String),
}

/// What a request means for form timing, as PHP times it too. A GET loads a page, and only an HTML form
/// post is timed, against the page it came from (its Referer, else the path posted to). A JSON or other
/// API call isn't a form someone fills in, and a page load says nothing about how fast a form on another
/// page was filled in.
pub fn form_event(method: &str, path: &str, headers: &HashMap<String, String>) -> Option<FormEvent> {
    if method == "GET" {
        return Some(FormEvent::Loaded(page_key(path)));
    }
    let form = headers.get("CONTENT_TYPE").is_some_and(|value| {
        let media = value.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
        media == "application/x-www-form-urlencoded" || media == "multipart/form-data"
    });
    (method == "POST" && form).then(|| {
        FormEvent::Posted(page_key(headers.get("HTTP_REFERER").and_then(|value| referer_path(value)).unwrap_or(path)))
    })
}

#[derive(Debug, PartialEq)]
pub enum FormFault {
    /// The page was loaded too long ago.
    Expired,
    TooFast,
}

/// Judges a form posted this many seconds after its page was loaded.
pub fn form_fault(elapsed: f64, min: f64, max: f64) -> Option<FormFault> {
    if elapsed > max {
        Some(FormFault::Expired)
    } else if elapsed < min {
        Some(FormFault::TooFast)
    } else {
        None
    }
}

/// The headers a method needs: its own list, or else the usual one.
pub fn required_headers<'a>(method: &str, by_method: &'a HashMap<String, Vec<String>>, usual: &'a [String]) -> &'a [String] {
    by_method.get(&method.to_uppercase()).map_or(usual, Vec::as_slice)
}

/// Whether the header check skips a path, as for static files, by its ending or start (lowercased).
pub fn skips_headers(path: &str, extensions: &[String], prefixes: &[String]) -> bool {
    let path = path.to_lowercase();
    extensions.iter().any(|ending| path.ends_with(ending.as_str())) || prefixes.iter().any(|start| path.starts_with(start.as_str()))
}

/// Blocked user agents as the header check compares them.
pub fn blocked_user_agents(agents: &[String]) -> Vec<String> {
    agents.iter().map(|agent| agent.trim().to_lowercase()).filter(|agent| !agent.is_empty()).collect()
}

/// Judges the headers. The host confirms a request claiming to be a search crawler by DNS: a confirmed
/// crawler ("verified") skips the check, and one that isn't ("unverified") is refused. A User-Agent alone
/// refuses the request but doesn't blocklist the address: it is easy to get wrong (an unverified crawler,
/// a script) and easy to change.
pub fn header_refusal(crawler: Option<&str>, check: impl FnOnce() -> Option<String>) -> Option<Refusal> {
    const AGENT: &str = "Suspicious user agent";
    let reason = match crawler {
        Some("verified") => return None,
        Some("unverified") => format!("{AGENT}: unverified crawler"),
        _ => check()?,
    };
    Some(Refusal { blocklist: !reason.starts_with(AGENT), ..Refusal::once(403, reason) })
}

/// A request-log cell: one starting with =, +, -, @, a tab or a carriage return gets a leading
/// apostrophe, so a spreadsheet shows it as text rather than running it, as PHP's and Java's logs
/// do. "-" and negative numbers are kept.
pub fn log_cell(value: &str) -> String {
    let number = value.strip_prefix('-').is_some_and(|rest| {
        let mut parts = rest.splitn(2, '.');
        let whole = parts.next().unwrap_or("");
        !whole.is_empty()
            && whole.bytes().all(|b| b.is_ascii_digit())
            && parts.next().is_none_or(|f| !f.is_empty() && f.bytes().all(|b| b.is_ascii_digit()))
    });
    if value.starts_with(['=', '+', '-', '@', '\t', '\r']) && value != "-" && !number {
        format!("'{value}")
    } else {
        value.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn set(values: &[&str]) -> HashSet<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    /// Records the stages asked, and refuses at one of them.
    struct Recorder(Vec<&'static str>, &'static str);
    impl Recorder {
        fn step(&mut self, name: &'static str) -> Outcome<()> {
            self.0.push(name);
            Ok((self.1 == name).then(|| Refusal::once(403, name)))
        }
    }
    impl Stages for Recorder {
        type Error = ();
        fn country(&mut self) -> Outcome<()> { self.step("country") }
        fn blocklist(&mut self, stage: &'static str) -> Outcome<()> {
            self.step(if stage == AI_ANOMALY { "blocklist again" } else { "blocklist" })
        }
        fn payload(&mut self) -> Outcome<()> { self.step("payload") }
        fn keywords(&mut self) -> Outcome<()> { self.step("keywords") }
        fn rate(&mut self) -> Outcome<()> { self.step("rate") }
        fn honeypot(&mut self) -> Outcome<()> { self.step("honeypot") }
        fn uuid(&mut self) -> Outcome<()> { self.step("uuid") }
        fn headers(&mut self) -> Outcome<()> { self.step("headers") }
    }

    #[test]
    fn stages_run_in_order_until_one_refuses() {
        let all = ["country", "blocklist", "payload", "keywords", "rate", "blocklist again", "honeypot", "uuid", "headers"];
        let mut every = Recorder(vec![], "");
        assert_eq!(run(&set(&STAGES), &mut every), Ok(None));
        assert_eq!(every.0, all);
        for (at, stage) in [(0, GEO_BLOCK), (1, BLOCKLIST), (2, IP_KEYWORD_BLOCK), (3, IP_KEYWORD_BLOCK), (4, RATE_LIMIT), (5, AI_ANOMALY), (6, HONEYPOT), (7, UUID_TAMPER), (8, HEADER_VALIDATION)] {
            let mut stages = Recorder(vec![], all[at]);
            assert_eq!(run(&set(&STAGES), &mut stages).unwrap().unwrap().0, stage);
            assert_eq!(stages.0, all[..=at]);
        }
        let mut some = Recorder(vec![], "");
        run(&set(&[RATE_LIMIT, LOGGING]), &mut some).unwrap();
        assert_eq!(some.0, ["rate"]);
    }

    #[test]
    fn countries_and_exempt_paths() {
        let (none, us, ru) = (set(&[]), set(&["US"]), set(&["RU"]));
        assert!(country_refused("RU", &none, &ru, &none) && country_refused("RU", &none, &none, &ru));
        assert!(!country_refused("RU", &ru, &ru, &ru) && country_refused("FR", &us, &none, &none));
        assert!(!country_refused("", &us, &ru, &none));
        assert!(under("/health", "/health") && under("/health/live", "/health"));
        assert!(!under("/healthcare", "/health") && !under("/", "") && !under("/x", ""));
    }

    #[test]
    fn a_monitored_finding_is_logged_and_an_absent_check_finds_nothing() {
        let sent = Sent { method: "GET", route_path: "/a", found_path: "/a", query: "", exhausted: false, deferred: false };
        let policy = |sql_mode| PayloadPolicy { sql_mode, schema: None, schema_mode: "off", max_bytes: 65536 };
        let find = || Some((Finding::new(403, "sql_x"), Source::Payload));
        let body = || -> Cow<[u8]> { panic!("only read for a review") };
        assert_eq!(policy("block").check(&sent, find, body).refused, Some(Finding::new(403, "sql_x")));
        let monitored = policy("monitor").check(&sent, find, body);
        assert_eq!((monitored.refused, monitored.monitored), (None, Some(Finding::new(403, "sql_x"))));
        assert_eq!(policy("off").check(&sent, || panic!("the check is off"), body), Checked::default());
    }

    #[test]
    fn a_routes_saved_inputs_review_the_finding() {
        let schema = RouteRisks::new(&json!({"routes": {"/item": {"inputs": {"id": "int"}, "inputs_complete": true}}}));
        let sent = |query, exhausted, deferred| Sent { method: "GET", route_path: "/item", found_path: "/item", query, exhausted, deferred };
        let check = |sql_mode, schema_mode, sent: &Sent| {
            PayloadPolicy { sql_mode, schema: Some(&schema), schema_mode, max_bytes: 65536 }.check(sent, || None, || b"".into())
        };
        let mismatch = Some(Finding::new(403, "schema_type_mismatch"));
        for sql_mode in ["block", "monitor", "off"] {
            let checked = check(sql_mode, "enforce", &sent("id=abc", false, false));
            assert_eq!(checked.refused, mismatch, "{sql_mode}");
            assert_eq!(checked.event.unwrap()["action"], "mismatch");
        }
        let logged = check("block", "monitor", &sent("id=abc", false, false));
        assert!(logged.refused.is_none() && logged.event.is_some());
        // A body that can't be read isn't reviewed, and one still to come is reviewed when it's here.
        assert_eq!(check("block", "enforce", &sent("id=abc", true, false)), Checked::default());
        assert_eq!(check("block", "enforce", &sent("id=abc", false, true)), Checked::default());
    }

    #[test]
    fn rate_windows() {
        assert_eq!(rate_bucket(false, "/a", 60.0, 10.0), "/a");
        assert_eq!(rate_bucket(true, "/a", 10.0, 10.0), "");
        assert_eq!(rate_bucket(true, "/a", 60.0, 10.0), "w60");
        assert_eq!([2, 3, 4].map(|count| rate_decision(count, 2, 3)), [Rate::Allow, Rate::Throttle, Rate::Flood]);
        let mut times = vec![1.0, 5.0];
        assert_eq!(count_request(&mut times, 11.0, 10.0, None), 2);
        for _ in 0..9 {
            count_request(&mut times, 11.0, 10.0, Some(3));
        }
        assert_eq!(times.len(), 4);
    }

    #[test]
    fn forms_are_timed_against_the_page_they_came_from() {
        let headers = |kind: &str, referer: &str| HashMap::from([("CONTENT_TYPE".to_string(), kind.to_string()), ("HTTP_REFERER".to_string(), referer.to_string())]);
        let posted = |kind, referer| form_event("POST", "/send", &headers(kind, referer));
        let form = "application/x-www-form-urlencoded; charset=utf-8";
        assert_eq!(form_event("GET", "/Contact/?x=1", &HashMap::new()), Some(FormEvent::Loaded("/contact".into())));
        assert_eq!(form_event("GET", "", &HashMap::new()), Some(FormEvent::Loaded("/".into())));
        assert_eq!(posted(form, "https://shop.example/contact?x=1"), Some(FormEvent::Posted("/contact".into())));
        assert_eq!(posted("multipart/form-data; boundary=x", "/contact"), Some(FormEvent::Posted("/contact".into())));
        // A Referer without a path says nothing about the page.
        assert_eq!(posted(form, "https://shop.example"), Some(FormEvent::Posted("/send".into())));
        assert_eq!(posted("application/json", "/contact"), None);
        assert_eq!(form_event("PUT", "/send", &headers(form, "")), None);
        assert_eq!([0.5, 1.0, 9.0].map(|elapsed| form_fault(elapsed, 1.0, 8.0)), [Some(FormFault::TooFast), None, Some(FormFault::Expired)]);
    }

    #[test]
    fn a_user_agent_alone_does_not_blocklist() {
        let refused = |crawler, reason: Option<&str>| header_refusal(crawler, || reason.map(str::to_owned));
        assert_eq!(refused(Some("verified"), Some("Missing Accept")), None);
        assert_eq!(refused(None, None), None);
        assert!(!refused(Some("unverified"), None).unwrap().blocklist);
        assert!(!refused(None, Some("Suspicious user agent: curl")).unwrap().blocklist);
        assert!(refused(Some(""), Some("Missing Accept")).unwrap().blocklist);
        assert!(skips_headers("/a.CSS", &[".css".into()], &[]) && skips_headers("/Static/x", &[], &["/static/".into()]));
        let own = HashMap::from([("POST".to_string(), vec!["A".to_string()])]);
        assert_eq!(required_headers("post", &own, &["B".into()]), ["A"]);
        assert_eq!(required_headers("GET", &own, &["B".into()]), ["B"]);
    }

    #[test]
    fn log_cells_are_not_formulas() {
        for (value, cell) in [("=1+1", "'=1+1"), ("@x", "'@x"), ("-1.5", "-1.5"), ("-", "-"), ("-a", "'-a"), ("\tx", "'\tx"), ("a=b", "a=b")] {
            assert_eq!(log_cell(value), cell);
        }
    }
}
