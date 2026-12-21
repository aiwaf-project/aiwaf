"""Crawler DNS lookups in threads of their own, apart from the ones the app's endpoints use.

Until DNS answers, a false crawler looks like a genuine one, so the places are shared out to keep a
flood of false ones from taking them all: each provider has its own, each network can use only a
few, and networks where DNS has confirmed a crawler before have places of their own.
"""
import ipaddress
import time
from functools import partial

from anyio import CapacityLimiter, Event, to_thread
from anyio.lowlevel import RunVar

from aiwaf.core import crawler_verification

# For each provider, and again for its confirmed networks.
MAX_THREADS = 4
# Lookups running or waiting for a thread. Requests past this are answered at once.
MAX_LOOKUPS = 16
# Fewer than the threads, so one unknown network never holds them all. Its other requests wait for
# these without taking a place, up to MAX_LOOKUPS of them.
MAX_PER_NETWORK = 3
CONFIRMED_SECONDS = 7 * 86400
MAX_CONFIRMED = 10000

# When each (network, provider) DNS has confirmed is forgotten.
_confirmed = {}
_state = RunVar("aiwaf_dns_lookups")


class _Lane:
    """The places of one provider, for confirmed networks or for the others."""

    def __init__(self):
        self.limiter = CapacityLimiter(MAX_THREADS)
        self.running = {}  # by network, an event for each lookup
        self.waiting = {}  # by network, how many requests wait for one of those


def _network(ip, ipv6_bits=64):
    address = ipaddress.ip_address(ip.split("%", 1)[0])
    address = getattr(address, "ipv4_mapped", None) or address
    return ipaddress.ip_network((address, 24 if address.version == 4 else ipv6_bits), strict=False)


def _remember(network, provider):
    # Taken out first, so the oldest stay at the front.
    _confirmed.pop((network, provider), None)
    if len(_confirmed) >= MAX_CONFIRMED:
        _confirmed.pop(next(iter(_confirmed)), None)
    _confirmed[network, provider] = time.monotonic() + CONFIRMED_SECONDS


async def look_up(user_agent, ip, allowed):
    """Waits until `bot_verdict` has its DNS answer cached. False when too many lookups are waiting."""
    state = _state.get(None)
    if state is None:
        state = {}, {}
        _state.set(state)
    lanes, addresses = state
    # Asked again after waiting: the request that ran the lookup may have been cancelled.
    while crawler_verification.needs_dns(user_agent, ip, allowed):
        provider = tuple(crawler_verification.identify_bot(user_agent, ip, allowed)[3])
        done = addresses.get((ip, provider))
        if done is not None:
            await done.wait()
            continue
        confirmed = _confirmed.get((_network(ip), provider), 0) > time.monotonic()
        # One client often has a whole /48, so that counts as one network here.
        network = _network(ip, 48)
        lane = lanes.get((provider, confirmed))
        if lane is None:
            lane = lanes[provider, confirmed] = _Lane()
        running = lane.running.get(network, [])
        if not confirmed and len(running) >= MAX_PER_NETWORK:
            if lane.waiting.get(network, 0) >= MAX_LOOKUPS:
                return False
            lane.waiting[network] = lane.waiting.get(network, 0) + 1
            try:
                await running[0].wait()
            finally:
                lane.waiting[network] -= 1
                if not lane.waiting[network]:
                    del lane.waiting[network]
            continue
        if sum(map(len, lane.running.values())) >= MAX_LOOKUPS:
            return False
        done = addresses[ip, provider] = Event()
        lane.running.setdefault(network, []).append(done)
        try:
            verdict = await to_thread.run_sync(
                partial(crawler_verification.bot_verdict, user_agent, ip, allowed,
                        fresh_for=crawler_verification.EXPIRING_SECONDS), limiter=lane.limiter)
            if verdict == "verified":
                _remember(_network(ip), provider)
            return True
        finally:
            del addresses[ip, provider]
            lane.running[network].remove(done)
            if not lane.running[network]:
                del lane.running[network]
            done.set()
    return True
