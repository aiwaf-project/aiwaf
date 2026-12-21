"""The AI providers' IP lists, downloaded daily when AIWAF_BOT_LIST_REFRESH is on."""

import json
import threading
from pathlib import Path

import pytest

from aiwaf.core import bot_lists
from aiwaf.core import crawler_verification as cv
from aiwaf.core import profiles
from aiwaf.core import rust_backend

DAY = 24 * 60 * 60
CASES = json.loads((Path(__file__).parents[1] / "fixtures" / "bot_list_cases.json").read_text())["cases"]
REGISTRY = cv._registry()
SEARCH_BOTS = [bot for bot in REGISTRY["bots"] if bot["category"] == "ai_search"]
URLS = sorted({url for bot in SEARCH_BOTS for url in bot["sources"]})
SEARCHBOT = "Mozilla/5.0 (compatible; OAI-SearchBot/1.0; +https://openai.com/searchbot)"


@pytest.fixture
def clock(monkeypatch):
    # After the built-in lists' date, whatever day the tests run.
    from datetime import datetime, timezone
    now = [datetime.strptime(REGISTRY["version"], "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() + 2 * DAY]
    monkeypatch.setattr(bot_lists.time, "time", lambda: now[0])
    return now


def _open(path, applied=None, store=None):
    applied = {} if applied is None else applied
    return bot_lists.BotLists(path, REGISTRY, applied.__setitem__, store), applied


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_takes_the_shared_provider_lists_or_refuses_them_whole(case):
    try:
        found = bot_lists.parse_list(case["body"].encode())
    except ValueError:
        found = None
    assert found == case["ranges"]


def test_downloads_once_a_day_and_keeps_the_lists_for_seven_days(tmp_path, monkeypatch, clock):
    path = tmp_path / "data" / "bot_lists.json"
    asked = []
    monkeypatch.setattr(bot_lists, "download", lambda url: asked.append(url) or ["8.8.8.0/24"])
    lists, applied = _open(path)
    lists.check(SEARCH_BOTS, background=False)
    assert asked == URLS
    assert applied["oai-searchbot"] == ["8.8.8.0/24"] and applied["gptbot"] is None
    clock[0] += DAY - 1
    lists.check(SEARCH_BOTS, background=False)
    assert asked == URLS

    # Another process finds them on disk; a day later its failed download keeps them.
    def down(url):
        asked.append(url)
        raise OSError("down")

    monkeypatch.setattr(bot_lists, "download", down)
    other, applied = _open(path)
    asked.clear()
    other.check(SEARCH_BOTS, background=False)
    assert asked == [] and applied["oai-searchbot"] == ["8.8.8.0/24"]
    clock[0] += 2
    other.check(SEARCH_BOTS, background=False)
    assert asked == URLS and applied["oai-searchbot"] == ["8.8.8.0/24"]
    clock[0] += 3599
    other.check(SEARCH_BOTS, background=False)
    assert asked == URLS, "tried again only after an hour"
    clock[0] += 2
    other.check(SEARCH_BOTS, background=False)
    assert asked == URLS * 2
    clock[0] += 7 * DAY
    other.check(SEARCH_BOTS, background=False)
    assert applied["oai-searchbot"] is None


def test_lists_older_than_the_built_in_ones_or_from_the_future_are_not_used(tmp_path, monkeypatch, clock):
    monkeypatch.setattr(bot_lists, "download", lambda url: pytest.fail("downloaded"))
    path = tmp_path / "bot_lists.json"
    for fetched in (clock[0] - 2 * DAY - 1, clock[0] + 3600):
        path.write_text(json.dumps({"attempted": clock[0], "lists": {url: {"fetched": fetched, "ranges": ["8.8.8.0/24"]}
                                                                     for url in URLS}}))
        lists, applied = _open(path)
        lists.check(SEARCH_BOTS, background=False)
        assert applied["oai-searchbot"] is None


@pytest.mark.parametrize("contents", ["", "[]", "{}", '{"attempted": 1, "lists": {"x": {"fetched": 1, "ranges": ["0.0.0.0/0"]}}}'])
def test_a_damaged_file_is_ignored(tmp_path, monkeypatch, clock, caplog, contents):
    path = tmp_path / "bot_lists.json"
    path.write_text(contents)
    monkeypatch.setattr(bot_lists, "download", lambda url: ["8.8.8.0/24"])
    lists, applied = _open(path)
    lists.check(SEARCH_BOTS, background=False)
    assert "ignored" in caplog.text
    assert applied["oai-searchbot"] == ["8.8.8.0/24"]


def test_a_folder_that_cannot_be_written_keeps_the_lists_in_memory(tmp_path, monkeypatch, clock, caplog):
    (tmp_path / "data").write_text("a file, not a folder")
    monkeypatch.setattr(bot_lists, "download", lambda url: ["8.8.8.0/24"])
    lists, applied = _open(tmp_path / "data" / "bot_lists.json")
    lists.check(SEARCH_BOTS, background=False)
    assert applied["oai-searchbot"] == ["8.8.8.0/24"] and "could not save" in caplog.text


def test_downloads_over_https_only_and_refuses_redirects():
    with pytest.raises(ValueError):
        bot_lists.download("http://openai.com/searchbot.json")
    assert bot_lists._NoRedirects().redirect_request(None, None, 302, "Found", {}, "https://elsewhere.example/") is None


@pytest.mark.parametrize("native", [True, False], ids=["default", "python"])
def test_a_refreshed_list_decides_the_verdict_without_holding_up_requests(tmp_path, monkeypatch, clock, native):
    if not native:
        monkeypatch.setattr(rust_backend, "aiwaf_rust", None)
    release = threading.Event()

    def slow(url):
        assert release.wait(10)
        return ["8.8.0.0/16", "8.8.4.0/24"]

    monkeypatch.setattr(bot_lists, "download", slow)
    path = cv.list_file(True, tmp_path)
    old = SEARCH_BOTS[0]["ranges"][0].split("/")[0]
    monkeypatch.setattr(cv, "_lists", {})
    monkeypatch.setattr(cv, "_store", bot_lists.Store())
    try:
        # A search engine never starts a download; this request does, and is answered from the old list.
        assert cv.bot_verdict("Googlebot/2.1", REGISTRY["bots"][0]["ranges"][0].split("/")[0], lists=path) == "verified"
        assert cv._lists == {}
        assert cv.bot_verdict(SEARCHBOT, old, lists=path) == "verified"
        thread = next(t for t in threading.enumerate() if t.name == "aiwaf-bot-lists")
        release.set()
        thread.join(10)
        # In the wider of two nested ranges, past the end of the inner one.
        assert cv.bot_verdict(SEARCHBOT, "8.8.8.8", lists=path) == "verified"
        assert cv.bot_verdict(SEARCHBOT, old, lists=path) is None
    finally:
        release.set()
        # All of them: one list can name several bots.
        for bot in REGISTRY["bots"]:
            cv._set_ranges(bot["id"], None)
    assert cv.bot_verdict(SEARCHBOT, old) == "verified"


def test_apps_with_different_files_keep_each_others_lists(tmp_path, monkeypatch, clock):
    monkeypatch.setattr(bot_lists, "download", lambda url: ["8.8.8.0/24"])
    gptbot = [bot for bot in REGISTRY["bots"] if bot["id"] == "gptbot"]
    store, applied = bot_lists.Store(), {}
    first, _ = _open(tmp_path / "a" / "bot_lists.json", applied, store)
    second, _ = _open(tmp_path / "b" / "bot_lists.json", applied, store)
    first.check(gptbot, background=False)
    second.check(SEARCH_BOTS, background=False)
    assert applied["gptbot"] == applied["oai-searchbot"] == ["8.8.8.0/24"]
    # Either app's visit puts a list that is too old out of use.
    monkeypatch.setattr(bot_lists, "download", lambda url: (_ for _ in ()).throw(OSError("down")))
    clock[0] += 8 * DAY
    second.check(SEARCH_BOTS, background=False)
    assert applied["gptbot"] is None and applied["oai-searchbot"] is None


def test_the_profile_decides_unless_the_setting_is_given(tmp_path, monkeypatch):
    path = str(tmp_path / "bot_lists.json")
    monkeypatch.delenv("AIWAF_BOT_LIST_REFRESH")
    try:
        for profile, expected in (("balanced", path), ("strict", path), ("monitor", None)):
            profiles.activate(profile)
            assert cv.list_file(None, tmp_path) == expected
        assert cv.list_file(True, tmp_path) == path, "asked for in monitor mode"
        profiles.activate("strict")
        monkeypatch.setenv("AIWAF_BOT_LIST_REFRESH", "false")
        assert cv.list_file(None, tmp_path) is None
    finally:
        profiles.activate("balanced")
    for off in (False, "false", "0"):
        assert cv.list_file(off, tmp_path) is None
    for on in (True, "true", "1"):
        assert cv.list_file(on, tmp_path) == str(tmp_path / "bot_lists.json")
