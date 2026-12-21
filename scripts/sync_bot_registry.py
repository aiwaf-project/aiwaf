#!/usr/bin/env python3
"""Keep every runtime's copy of the bot registry the same, and refresh its published IP ranges.

The registry is rust/crates/aiwaf_core/src/bot_registry.json. Edit its bots there, then:

    python scripts/sync_bot_registry.py                      # rewrites the copies and shared cases
    python scripts/sync_bot_registry.py --check              # exits 1 if a copy is out of date
    python scripts/sync_bot_registry.py --fetch              # downloads the published ranges first
    python scripts/sync_bot_registry.py --php ~/aiwaf-php    # also writes (or checks) the PHP copy

A download that fails or looks wrong changes nothing.
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import ipaddress
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Under its own name: with another, coverage would ignore the file for the rest of a test run.
_spec = importlib.util.spec_from_file_location("aiwaf.core.bot_lists", ROOT / "py" / "aiwaf" / "core" / "bot_lists.py")
bot_lists = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bot_lists)
REGISTRY = ROOT / "rust" / "crates" / "aiwaf_core" / "src" / "bot_registry.json"
COPIES = (
    ROOT / "py" / "aiwaf" / "core" / "bot_registry.json",
    ROOT / "js" / "lib" / "botRegistry.json",
    ROOT / "java" / "src" / "main" / "resources" / "com" / "aiwaf" / "core" / "bot_registry.json",
)
CASES = ROOT / "tests" / "fixtures" / "bot_registry_cases.json"
CATEGORIES = ("search_engine", "ai_search", "ai_assistant", "ai_training", "seo")
MAX_BYTES = 3_000_000
MAX_RANGES = 10_000
# A published range wider than this is taken for a mistake.
WIDEST = {4: 14, 6: 32}


def read_ranges(data: dict) -> list:
    """The networks in a provider's published list, merged and sorted."""
    networks = {4: [], 6: []}
    for entry in data["prefixes"]:
        text = entry.get("ipv4Prefix") or entry.get("ipv6Prefix")
        network = ipaddress.ip_network(text)
        if not bot_lists.is_public(network) or network.prefixlen < WIDEST[network.version]:
            raise ValueError(f"unexpected range {text}")
        networks[network.version].append(network)
    ranges = [str(n) for version in (4, 6) for n in ipaddress.collapse_addresses(networks[version])]
    if not ranges or len(ranges) > MAX_RANGES:
        raise ValueError(f"{len(ranges)} ranges")
    return ranges


def download(url: str) -> list:
    if not url.startswith("https://"):
        raise ValueError(f"not an https address: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "aiwaf-bot-registry"})
    with urllib.request.urlopen(request, timeout=15) as response:
        body = response.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise ValueError(f"{url} is larger than {MAX_BYTES} bytes")
    return read_ranges(json.loads(body))


def validate(registry: dict) -> None:
    datetime.date.fromisoformat(registry["version"])
    ids, tokens = set(), set()
    for bot in registry["bots"]:
        if bot["id"] in ids or bot["category"] not in CATEGORIES or not bot["user_agents"]:
            raise SystemExit(f"Invalid registry entry: {bot['id']}")
        ids.add(bot["id"])
        for token in bot["user_agents"]:
            if token != token.lower() or not token.isascii() or token in tokens:
                raise SystemExit(f"{bot['id']}: user_agents must be unique and lowercase: {token}")
            tokens.add(token)
        if any(not suffix.startswith(".") or suffix != suffix.lower() for suffix in bot["dns_suffixes"]):
            raise SystemExit(f"{bot['id']}: dns_suffixes must be lowercase and start with a dot")
        if not bot["ranges"] and not bot["dns_suffixes"]:
            raise SystemExit(f"{bot['id']} can't be verified: it has no ranges and no dns_suffixes")
        for text in bot["ranges"]:
            ipaddress.ip_network(text)


def render(registry: dict) -> str:
    """One range per line, so a refresh reads well in a diff."""
    return json.dumps(registry, indent=1, ensure_ascii=True) + "\n"


def render_cases(registry: dict) -> str:
    """Shared expectations for every runtime, worked out with Python's ipaddress module."""
    cases = []
    every = ["ai_search", "ai_assistant", "ai_training", "seo"]

    def add(agent, ip, bot, status, allowed=every):
        cases.append({"user_agent": agent, "ip": ip, "allowed": allowed,
                      "bot": bot and bot["id"], "category": bot and bot["category"], "status": status})

    for bot in registry["bots"]:
        agent = f"Mozilla/5.0 (compatible; {bot['user_agents'][0].title()}/1.0)"
        networks = [ipaddress.ip_network(text) for text in bot["ranges"]]
        missed = "dns" if bot["dns_suffixes"] else "unknown"
        for version in (4, 6):
            family = [n for n in networks if n.version == version]
            for network in {str(n): n for n in family[:1] + family[len(family) // 2:][:1] + family[-1:]}.values():
                add(agent, str(network[0]), bot, "verified")
                add(agent, str(network[-1]), bot, "verified")
                for outside in (network[0] - 1, network[-1] + 1):
                    add(agent, str(outside), bot, "verified" if any(outside in n for n in family) else missed)
        for token in bot["user_agents"][1:]:
            add(f"{token.upper()}/2.1", "192.0.2.1", bot, missed)
        for ip in ("192.0.2.1", "2001:db8::1", "10.0.0.1", "not-an-ip", ""):
            add(agent, ip, bot, missed)
        # Only AI search bots allowed: anything else isn't claimed, so the usual checks decide.
        default = bot["category"] in ("search_engine", "ai_search")
        add(agent, "192.0.2.1", bot if default else None, missed if default else None, ["ai_search"])
        # Search engines are always checked; other bots can be allowed one at a time.
        search = bot["category"] == "search_engine"
        add(agent, "192.0.2.1", bot if search else None, missed if search else None, [])
        add(agent, "192.0.2.1", bot, missed, [bot["id"]])
    google = registry["bots"][0]
    first = next(n for n in google["ranges"] if ":" not in n).split("/")[0]
    agent = "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)"
    add(agent, "::ffff:" + first, google, "verified")
    add(agent, "0" + first, google, "dns")  # Leading zeros aren't an address.
    for ordinary in ("Mozilla/5.0 (X11; Linux x86_64) Chrome/131.0", "facebookexternalhit/1.1", "curl/8.5.0", ""):
        add(ordinary, first, None, None)
    return json.dumps({"version": registry["version"], "cases": cases}, indent=1) + "\n"


def php_value(value, indent: str) -> str:
    if isinstance(value, dict):
        rows = [f"{indent}    '{key}' => {php_value(item, indent + '    ')},\n" for key, item in value.items()]
        return "[\n" + "".join(rows) + indent + "]"
    if isinstance(value, list):
        return "[" + ", ".join(php_value(item, indent) for item in value) + "]"
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def render_php(registry: dict) -> dict:
    """The PHP copy as PHP arrays, which opcache keeps in memory. The ranges are a file of their own,
    read only for a request whose User-Agent names one of the bots."""
    head = "<?php\n\ndeclare(strict_types=1);\n\n// Generated by scripts/sync_bot_registry.py in the AIWAF monorepo. Don't edit.\n"
    bots = {bot["id"]: {key: bot[key] for key in ("category", "user_agents", "dns_suffixes", "sources")} for bot in registry["bots"]}
    data = (head + "\nnamespace AIWAF\\Core;\n\nfinal class BotRegistryData\n{\n"
            f"    public const VERSION = '{registry['version']}';\n\n"
            f"    public const BOTS = {php_value(bots, '    ')};\n}}\n")
    ranges = head + "\nreturn [\n" + "".join(
        f"    '{bot['id']}' => [\n" + "".join(f"        '{text}',\n" for text in bot["ranges"]) + "    ],\n"
        for bot in registry["bots"]) + "];\n"
    return {Path("src/Core/BotRegistryData.php"): data, Path("src/Core/bot_ranges.php"): ranges}


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="exit 1 if a copy is out of date")
    parser.add_argument("--fetch", action="store_true", help="download the published ranges first")
    parser.add_argument("--php", type=Path, help="an aiwaf-php checkout to write or check too")
    args = parser.parse_args(argv)
    if args.check and args.fetch:
        parser.error("--check and --fetch can't be used together")

    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if args.fetch:
        found = {}
        for bot in registry["bots"]:
            for url in bot["sources"]:
                if url not in found:
                    try:
                        found[url] = download(url)
                    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                        print(f"Nothing was changed: {url}: {error}", file=sys.stderr)
                        return 1
            ranges = [ipaddress.ip_network(text) for url in bot["sources"] for text in found[url]]
            bot["ranges"] = [str(n) for version in (4, 6)
                             for n in ipaddress.collapse_addresses([n for n in ranges if n.version == version])]
        registry["version"] = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    validate(registry)

    text = render(registry)
    outputs = {REGISTRY: text, **{path: text for path in COPIES}, CASES: render_cases(registry)}
    if args.php:
        php = args.php.expanduser().resolve()
        outputs.update({php / path: content for path, content in render_php(registry).items()})
        outputs[php / "tests" / "fixtures" / CASES.name] = outputs[CASES]
    stale = [path for path, content in outputs.items()
             if not path.is_file() or path.read_text(encoding="utf-8") != content]
    if args.check:
        for path in stale:
            print(f"{path} is out of date: run python scripts/sync_bot_registry.py", file=sys.stderr)
        return 1 if stale else 0
    for path in stale:
        write(path, outputs[path])
        print(f"Wrote {path}")
    print(f"{len(registry['bots'])} bots, {sum(len(bot['ranges']) for bot in registry['bots'])} ranges, "
          f"version {registry['version']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
