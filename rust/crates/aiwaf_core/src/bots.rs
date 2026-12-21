//! Which known bot a User-Agent names, and whether the address is in that bot's published ranges.
//!
//! bot_registry.json is the registry every AIWAF runtime uses (scripts/sync_bot_registry.py copies
//! it to the others). DNS is the host's part: a bot that publishes DNS names instead of, or as well
//! as, its ranges comes back as `BotStatus::Dns` with the names to check.

use serde::Deserialize;
use std::collections::HashMap;
use std::net::{IpAddr, Ipv6Addr};
use std::sync::{OnceLock, RwLock};

const REGISTRY: &str = include_str!("bot_registry.json");

/// Always checked: these User-Agents are otherwise trusted as sent.
const ALWAYS_CHECKED: &str = "search_engine";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BotStatus {
    /// The address is in the bot's published ranges.
    Verified,
    /// Not in them; reverse DNS can still confirm it.
    Dns,
    /// Not in them, and the bot publishes nothing else to check. This doesn't prove a fake.
    Unknown,
}

impl BotStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::Dns => "dns",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BotMatch {
    pub id: &'static str,
    pub category: &'static str,
    pub status: BotStatus,
    /// Endings of the bot's reverse DNS names.
    pub dns_suffixes: &'static [String],
}

#[derive(Deserialize)]
struct RawRegistry {
    version: String,
    bots: Vec<RawBot>,
}

#[derive(Deserialize)]
struct RawBot {
    id: String,
    category: String,
    user_agents: Vec<String>,
    dns_suffixes: Vec<String>,
    ranges: Vec<String>,
}

struct Bot {
    id: String,
    category: String,
    user_agents: Vec<String>,
    dns_suffixes: Vec<String>,
    ranges: Ranges,
}

/// First and last address of each range, sorted, without overlaps.
struct Ranges {
    v4: Vec<(u32, u32)>,
    v6: Vec<(u128, u128)>,
}

struct Registry {
    version: String,
    bots: Vec<Bot>,
}

fn registry() -> &'static Registry {
    static PARSED: OnceLock<Registry> = OnceLock::new();
    PARSED.get_or_init(|| {
        let raw: RawRegistry = serde_json::from_str(REGISTRY).expect("bot_registry.json is valid");
        Registry {
            version: raw.version,
            bots: raw.bots.into_iter().map(Bot::new).collect(),
        }
    })
}

impl Bot {
    fn new(raw: RawBot) -> Self {
        Self {
            ranges: Ranges::parse(&raw.ranges).expect("the registry's ranges are valid"),
            id: raw.id,
            category: raw.category,
            user_agents: raw.user_agents,
            dns_suffixes: raw.dns_suffixes,
        }
    }
}

impl Ranges {
    fn parse<S: AsRef<str>>(ranges: &[S]) -> Result<Self, String> {
        let (mut v4, mut v6) = (Vec::new(), Vec::new());
        for range in ranges {
            let range = range.as_ref();
            let invalid = || format!("invalid range {range}");
            let (address, bits) = range.split_once('/').ok_or_else(invalid)?;
            let bits: u32 = bits.parse().map_err(|_| invalid())?;
            match address.parse().map_err(|_| invalid())? {
                IpAddr::V4(ip) if bits <= 32 => {
                    let host = u32::MAX.checked_shr(bits).unwrap_or(0);
                    v4.push((u32::from(ip) & !host, u32::from(ip) | host));
                }
                IpAddr::V6(ip) if bits <= 128 => {
                    let host = u128::MAX.checked_shr(bits).unwrap_or(0);
                    v6.push((u128::from(ip) & !host, u128::from(ip) | host));
                }
                _ => return Err(invalid()),
            }
        }
        Ok(Self { v4: without_overlaps(v4), v6: without_overlaps(v6) })
    }

    fn contains(&self, ip: IpAddr) -> bool {
        match ip {
            IpAddr::V4(ip) => in_ranges(&self.v4, u32::from(ip)),
            IpAddr::V6(ip) => in_ranges(&self.v6, u128::from(ip)),
        }
    }
}

/// Networks are either nested or apart, so dropping the nested ones leaves no overlap.
fn without_overlaps<T: Ord + Copy>(mut ranges: Vec<(T, T)>) -> Vec<(T, T)> {
    ranges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    ranges.dedup_by(|next, kept| next.1 <= kept.1);
    ranges
}

/// Ranges a host downloaded from a provider, used in place of the registry's.
fn refreshed() -> &'static RwLock<HashMap<String, Ranges>> {
    static REFRESHED: OnceLock<RwLock<HashMap<String, Ranges>>> = OnceLock::new();
    REFRESHED.get_or_init(Default::default)
}

/// Uses `ranges` for the bot from now on, or the registry's own again when None. The host checks
/// and keeps the lists; an invalid range is an error and changes nothing.
pub fn set_ranges<S: AsRef<str>>(bot: &str, ranges: Option<&[S]>) -> Result<(), String> {
    let parsed = ranges.map(Ranges::parse).transpose()?;
    let mut current = refreshed().write().unwrap_or_else(|poisoned| poisoned.into_inner());
    match parsed {
        Some(ranges) => current.insert(bot.to_string(), ranges),
        None => current.remove(bot),
    };
    Ok(())
}

fn is_listed(bot: &Bot, ip: IpAddr) -> bool {
    let current = refreshed().read().unwrap_or_else(|poisoned| poisoned.into_inner());
    current.get(&bot.id).unwrap_or(&bot.ranges).contains(ip)
}

fn in_ranges<T: Ord + Copy>(ranges: &[(T, T)], value: T) -> bool {
    let after = ranges.partition_point(|(first, _)| *first <= value);
    after > 0 && value <= ranges[after - 1].1
}

/// An address as sent, with IPv4-mapped IPv6 (`::ffff:1.2.3.4`) read as IPv4.
fn parse_ip(text: &str) -> Option<IpAddr> {
    match text.parse().ok()? {
        IpAddr::V6(ip) => Some(Ipv6Addr::to_ipv4_mapped(&ip).map_or(IpAddr::V6(ip), IpAddr::V4)),
        ip => Some(ip),
    }
}

/// The registry's date, so a host can tell whether its own copy is newer.
pub fn registry_version() -> &'static str {
    &registry().version
}

/// The bot `user_agent` names, checked against its published ranges. `allowed` holds the bot ids and
/// categories the site lets in; search engines are always checked. None when the User-Agent names no
/// such bot, and the ordinary checks then decide.
pub fn identify<S: AsRef<str>>(user_agent: &str, ip: &str, allowed: &[S]) -> Option<BotMatch> {
    if user_agent.is_empty() {
        return None;
    }
    let agent = user_agent.to_ascii_lowercase();
    let bot = registry()
        .bots
        .iter()
        .find(|bot| bot.user_agents.iter().any(|token| agent.contains(token.as_str())))?;
    if bot.category != ALWAYS_CHECKED
        && !allowed.iter().any(|name| name.as_ref() == bot.id || name.as_ref() == bot.category)
    {
        return None;
    }
    let status = if parse_ip(ip).is_some_and(|ip| is_listed(bot, ip)) {
        BotStatus::Verified
    } else if bot.dns_suffixes.is_empty() {
        BotStatus::Unknown
    } else {
        BotStatus::Dns
    };
    Some(BotMatch {
        id: &bot.id,
        category: &bot.category,
        status,
        dns_suffixes: &bot.dns_suffixes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct Cases {
        version: String,
        cases: Vec<Case>,
    }

    #[derive(Deserialize)]
    struct Case {
        user_agent: String,
        ip: String,
        allowed: Vec<String>,
        bot: Option<String>,
        category: Option<String>,
        status: Option<String>,
    }

    #[test]
    fn matches_the_shared_cases() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../tests/fixtures/bot_registry_cases.json");
        // The published crate doesn't carry the monorepo's fixtures.
        let Ok(text) = std::fs::read_to_string(path) else { return };
        let shared: Cases = serde_json::from_str(&text).unwrap();
        assert_eq!(shared.version, registry_version());
        assert!(shared.cases.len() > 100);
        for case in shared.cases {
            let found = identify(&case.user_agent, &case.ip, &case.allowed);
            let context = format!("{} {} {:?}", case.user_agent, case.ip, case.allowed);
            assert_eq!(found.map(|f| f.id), case.bot.as_deref(), "{context}");
            assert_eq!(found.map(|f| f.category), case.category.as_deref(), "{context}");
            assert_eq!(found.map(|f| f.status.as_str()), case.status.as_deref(), "{context}");
        }
    }

    #[test]
    fn ranges_are_inclusive_and_separate() {
        let ranges = [(10u32, 19), (30, 30)];
        for (value, inside) in [(9, false), (10, true), (19, true), (20, false), (30, true), (31, false)] {
            assert_eq!(in_ranges(&ranges, value), inside, "{value}");
        }
        assert!(!in_ranges::<u32>(&[], 1));
    }

    #[test]
    fn registry_ranges_do_not_overlap() {
        for bot in &registry().bots {
            assert!(bot.ranges.v4.windows(2).all(|pair| pair[0].1 < pair[1].0), "{}", bot.id);
            assert!(bot.ranges.v6.windows(2).all(|pair| pair[0].1 < pair[1].0), "{}", bot.id);
        }
    }

    #[test]
    fn refreshed_ranges_replace_the_registrys() {
        // Yandex has no ranges of its own, so the other tests don't depend on them.
        let status = |ip| identify("YandexBot/3.0", ip, &[] as &[&str]).unwrap().status;
        assert_eq!(status("8.8.8.8"), BotStatus::Dns);
        // Nested ranges: the outer one still counts after the inner one ends.
        set_ranges("yandexbot", Some(&["8.8.0.0/16", "8.8.4.0/24", "2001:4860::/32"])).unwrap();
        for ip in ["8.8.4.4", "8.8.8.8", "2001:4860::1", "::ffff:8.8.8.8"] {
            assert_eq!(status(ip), BotStatus::Verified, "{ip}");
        }
        assert_eq!(status("8.9.0.1"), BotStatus::Dns);
        for bad in ["8.8.8.8", "8.8.8.0/33", "x/24", "2001:4860::/129"] {
            assert!(set_ranges("yandexbot", Some(&[bad])).is_err(), "{bad}");
        }
        assert_eq!(status("8.8.8.8"), BotStatus::Verified);
        set_ranges::<&str>("yandexbot", None).unwrap();
        assert_eq!(status("8.8.8.8"), BotStatus::Dns);
    }
}
