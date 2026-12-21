import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sync_bot_registry.py"
spec = importlib.util.spec_from_file_location("sync_bot_registry", SCRIPT)
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)


def test_every_copy_matches_the_registry():
    assert sync.main(["--check"]) == 0, "run python scripts/sync_bot_registry.py"


def test_a_bad_list_is_refused():
    assert sync.read_ranges({"prefixes": [{"ipv4Prefix": "8.8.9.0/24"}, {"ipv4Prefix": "8.8.8.0/24"}]}) == ["8.8.8.0/23"]
    for prefix in ({"ipv4Prefix": "0.0.0.0/0"}, {"ipv4Prefix": "10.0.0.0/24"}, {"ipv6Prefix": "2000::/3"}, {"other": "x"}):
        with pytest.raises(ValueError):
            sync.read_ranges({"prefixes": [prefix]})
    with pytest.raises(ValueError):
        sync.read_ranges({"prefixes": []})


def test_a_failed_download_changes_nothing(monkeypatch, tmp_path):
    registry = tmp_path / "registry.json"
    registry.write_text(sync.REGISTRY.read_text())
    monkeypatch.setattr(sync, "REGISTRY", registry)
    monkeypatch.setattr(sync, "COPIES", ())
    monkeypatch.setattr(sync, "CASES", tmp_path / "cases.json")

    def refuse(url):
        raise OSError("no answer")

    monkeypatch.setattr(sync, "download", refuse)
    before = registry.read_text()
    assert sync.main(["--fetch"]) == 1
    assert registry.read_text() == before and not (tmp_path / "cases.json").exists()
    monkeypatch.setattr(sync, "download", lambda url: ["8.8.8.0/24"])
    assert sync.main(["--fetch"]) == 0
    assert json.loads(registry.read_text())["bots"][0]["ranges"] == ["8.8.8.0/24"]
