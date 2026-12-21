"""A flood of false crawlers must leave places for genuine ones' DNS lookups."""

import threading

import anyio
import pytest

from aiwaf.core import crawler_verification as cv
from aiwaf.fast import dns_threads

GOOGLEBOT, YANDEXBOT = "Googlebot/2.1", "YandexBot/3.0"
GENUINE = "77.88.8.8"


@pytest.fixture
def flood(monkeypatch):
    """Runs `flood(false, genuine)`: the false crawlers' lookups hang until the genuine one is answered."""
    monkeypatch.setattr(dns_threads, "_confirmed", {})
    cv.clear_cache()
    release = threading.Event()

    def confirm(ip, domains):
        if ip.startswith("77.88."):
            return True
        assert release.wait(20)
        return False

    monkeypatch.setattr(cv, "_confirm_by_dns", confirm)

    def run(false, genuine=GENUINE):
        release.clear()
        refused = []

        async def ask(agent, ip):
            if not await dns_threads.look_up(agent, ip, ()):
                refused.append(ip)

        async def main():
            async with anyio.create_task_group() as group:
                for agent, ip in false:
                    group.start_soon(ask, agent, ip)
                try:
                    await anyio.sleep(0.2)
                    with anyio.move_on_after(5) as slow:
                        answered = await dns_threads.look_up(YANDEXBOT, genuine, ())
                    assert not slow.cancelled_caught, "the genuine crawler waited for the false ones"
                finally:
                    release.set()
            # Nothing is left behind once every request is answered.
            lanes, addresses = dns_threads._state.get()
            assert not addresses and not any(lane.running or lane.waiting for lane in lanes.values())
            return answered

        return anyio.run(main), refused

    yield run
    release.set()
    cv.clear_cache()


def test_false_googlebots_do_not_affect_other_providers(flood):
    answered, refused = flood([(GOOGLEBOT, f"8.{number}.4.1") for number in range(100, 150)])
    assert answered and len(refused) == 50 - dns_threads.MAX_LOOKUPS


@pytest.mark.parametrize("address", ["8.8.4.{}", "2600:1234:0:1::{}", "2600:1234:0:{}::1"],
                         ids=["IPv4", "IPv6 /64", "IPv6 /48"])
def test_one_network_leaves_places_for_others(flood, address):
    answered, refused = flood([(YANDEXBOT, address.format(number + 1)) for number in range(50)])
    assert answered
    # Only its first few took a place; as many as MAX_LOOKUPS more waited for those.
    assert len(refused) == 50 - dns_threads.MAX_PER_NETWORK - dns_threads.MAX_LOOKUPS


def test_a_confirmed_network_keeps_its_places_in_a_flood_from_many(flood):
    many = [(YANDEXBOT, f"8.{number}.4.1") for number in range(100, 150)]
    answered, refused = flood(many)
    assert not answered, "nothing sets an unknown network apart"
    assert len(refused) == 50 - dns_threads.MAX_LOOKUPS

    assert flood([])[0], "confirmed while there was no flood"
    cv.clear_cache()
    assert flood(many, "77.88.8.9")[0], "another address in that network"
    cv.clear_cache()
    assert not flood(many, "77.88.9.9")[0], "another network"

    for key in dns_threads._confirmed:
        dns_threads._confirmed[key] -= dns_threads.CONFIRMED_SECONDS + 1
    cv.clear_cache()
    assert not flood(many, "77.88.8.9")[0], "forgotten after a week"


def test_a_burst_from_one_new_network_is_answered(flood):
    burst = [(YANDEXBOT, f"77.88.8.{number}") for number in range(20, 36)]
    answered, refused = flood(burst)
    assert answered and not refused


def test_an_answer_about_to_expire_is_looked_up_once(monkeypatch):
    cv.clear_cache()
    lookups = []
    monkeypatch.setattr(cv, "_confirm_by_dns", lambda ip, domains: lookups.append(ip) or True)

    async def main():
        await dns_threads.look_up(YANDEXBOT, GENUINE, ())
        (key, (answer, _)), = cv._cache.items()
        cv._cache[key] = answer, cv.time.monotonic() + cv.EXPIRING_SECONDS - 1
        with anyio.fail_after(1):
            assert await dns_threads.look_up(YANDEXBOT, GENUINE, ())
        assert not cv.needs_dns(YANDEXBOT, GENUINE, ()), "the answer was replaced"

    try:
        anyio.run(main)
    finally:
        cv.clear_cache()
    assert lookups == [GENUINE] * 2


def test_a_false_crawler_does_not_confirm_its_network(flood):
    flood([(YANDEXBOT, "8.8.4.4")])
    assert [str(network) for network, _ in dns_threads._confirmed] == ["77.88.8.0/24"]


def test_confirmed_networks_are_bounded(monkeypatch):
    monkeypatch.setattr(dns_threads, "_confirmed", {})
    monkeypatch.setattr(dns_threads, "MAX_CONFIRMED", 2)
    for name in ("a", "b", "a", "c"):
        dns_threads._remember(name, ())
    assert [name for name, _ in dns_threads._confirmed] == ["a", "c"], "the oldest goes first"
