package com.aiwaf.runtime;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class LocalRuntimeStateTest {
    @Test
    void applies_rate_uuid_honeypot_and_recent_state_semantics() {
        LocalRuntimeState state = new LocalRuntimeState();

        assertEquals(RuntimeState.RateAction.ALLOW,
                state.recordRate("ip|path", 1_000, 10, 1, 2, 100).action());
        assertEquals(RuntimeState.RateAction.LIMIT,
                state.recordRate("ip|path", 1_001, 10, 1, 2, 100).action());
        assertEquals(RuntimeState.RateAction.FLOOD,
                state.recordRate("ip|path", 1_002, 10, 1, 2, 100).action());

        assertTrue(state.recordFormGet("ip|form", 2_000, 60, 100));
        assertEquals(2_000L, state.getFormGet("ip|form"));

        RuntimeState.UuidResult first = state.recordUuid("ip", 3, 3_000, 60, 5, 100);
        RuntimeState.UuidResult second = state.recordUuid("ip", 2, 3_001, 60, 5, 100);
        assertFalse(first.blocked());
        assertTrue(second.blocked());
        assertEquals(5, second.score());

        state.recordRecent("ip", 4_000, 404, 300, 100);
        state.recordRecent("ip", 4_001, 200, 300, 100);
        RuntimeState.RecentStats recent = state.recentStats("ip", 4_002, 300);
        assertEquals(2, recent.count());
        assertEquals(1, recent.notFoundCount());
        assertEquals(2, recent.burstCount());
    }

    @Test
    void full_rate_table_drops_least_recent_clients_instead_of_refusing_new_ones() {
        LocalRuntimeState state = new LocalRuntimeState();
        for (int i = 0; i < 100; i++) {
            state.recordRate("client" + i, 1_000 + i, 60, 5, 10, 100);
        }
        RuntimeState.RateResult fresh = state.recordRate("new", 2_000, 60, 5, 10, 100);
        assertEquals(RuntimeState.RateAction.ALLOW, fresh.action());
        // The least recently seen client was dropped and starts again; a recent one kept its count.
        assertEquals(1, state.recordRate("client0", 2_001, 60, 5, 10, 100).count());
        assertEquals(2, state.recordRate("client99", 2_002, 60, 5, 10, 100).count());
    }

    @Test
    void full_rate_table_keeps_clients_that_reached_the_limit() {
        LocalRuntimeState state = new LocalRuntimeState();
        for (int r = 0; r < 2; r++) {
            assertEquals(RuntimeState.RateAction.ALLOW, state.recordRate("abuser", 1_000 + r, 60, 2, 10, 100).action());
        }
        for (int i = 0; i < 99; i++) {
            state.recordRate("client" + i, 1_100 + i, 60, 2, 10, 100);
        }
        // Filling the table with new keys drops quiet clients, never the one at its limit.
        for (int i = 0; i < 500; i++) {
            assertEquals(RuntimeState.RateAction.ALLOW, state.recordRate("new" + i, 2_000 + i, 60, 2, 10, 100).action());
        }
        assertEquals(RuntimeState.RateAction.LIMIT, state.recordRate("abuser", 3_000, 60, 2, 10, 100).action());
    }

    @Test
    void full_rate_table_keeps_long_window_buckets_at_their_own_limit() {
        LocalRuntimeState state = new LocalRuntimeState();
        // A login route allowing 5 an hour, at its limit.
        for (int r = 0; r < 5; r++) {
            assertEquals(RuntimeState.RateAction.ALLOW, state.recordRate("ip|/login", 1_000 + r, 3_600, 5, 10, 100).action());
        }
        // 11 s later, fill the table through routes with the default 10 s window and limit 20.
        for (int i = 0; i < 99; i++) {
            state.recordRate("ip|/p" + i, 12_000 + i, 10, 20, 40, 100);
        }
        for (int i = 0; i < 50; i++) {
            state.recordRate("ip|/q" + i, 13_000 + i, 10, 20, 40, 100);
        }
        // Neither the 10 s sweep nor the eviction under limit 20 dropped the login count.
        assertEquals(RuntimeState.RateAction.LIMIT, state.recordRate("ip|/login", 14_000, 3_600, 5, 10, 100).action());
    }

    @Test
    void full_form_table_frees_entries_once_they_can_expire() {
        LocalRuntimeState state = new LocalRuntimeState();
        for (int i = 0; i < 100; i++) {
            assertTrue(state.recordFormGet("form" + i, 1_000 + i, 60, 100));
        }
        assertFalse(state.recordFormGet("late", 2_000, 60, 100));
        assertFalse(state.recordFormGet("later", 3_000, 60, 100));
        // Once the first entries are older than the TTL, a new key makes room for itself.
        assertTrue(state.recordFormGet("after", 61_050, 60, 100));
        assertEquals(61_050L, state.getFormGet("after"));
        assertEquals(1_099L, state.getFormGet("form99"));
    }
}
