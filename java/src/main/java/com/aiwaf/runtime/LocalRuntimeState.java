package com.aiwaf.runtime;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/** Per-engine bounded runtime state for non-distributed storage backends. */
public final class LocalRuntimeState implements RuntimeState {
    private record UuidEvent(long timestampMillis, int delta) {}
    private record RecentEvent(long timestampMillis, int statusCode) {}

    private final Map<String, Deque<Long>> requestBuckets = new ConcurrentHashMap<>();
    private final Map<String, Long> formGets = new ConcurrentHashMap<>();
    private final Map<String, Deque<UuidEvent>> uuidEvents = new ConcurrentHashMap<>();
    private final Map<String, Deque<RecentEvent>> recentEvents = new ConcurrentHashMap<>();

    /**
     * The oldest timestamp a full map held after its last sweep. Entries only get newer, so until
     * the cutoff passes it a sweep can free nothing, and is skipped: without this, a map kept full
     * scanned every entry on every request with a new key.
     */
    private static final class Sweep {
        volatile long oldest = Long.MIN_VALUE;
    }

    /**
     * A client's requests, with the window and limit of the route that last counted them: a full
     * table frees and evicts each bucket by its own, so a login limit of 5 an hour isn't dropped
     * as idle after the default 10 seconds, nor as quiet for being under another route's limit.
     */
    private static final class Bucket extends ArrayDeque<Long> {
        volatile long windowMillis = 1_000L;
        volatile int limit = 1;
    }

    private final Sweep requestSweep = new Sweep();
    private final Sweep formSweep = new Sweep();
    private final Sweep uuidSweep = new Sweep();
    private final Sweep recentSweep = new Sweep();

    @Override
    public RateResult recordRate(
            String key,
            long nowMillis,
            int windowSeconds,
            int maxRequests,
            int floodThreshold,
            int maxEntries
    ) {
        long cutoff = nowMillis - Math.max(1, windowSeconds) * 1_000L;
        // A full table of clients still inside the window makes room by dropping up to a tenth of
        // it, least recently seen first, so new clients aren't refused: the default per-path scope
        // makes a key of every address and path pair, and paths with IDs fill it on a busy site.
        // Only clients under the limit are dropped. One that has reached it keeps its count, so
        // flooding the table with new keys can't reset it; if all have, new keys are refused.
        if (!reserveDeque(requestBuckets, requestSweep, key, cutoff, maxEntries, nowMillis)
                && !(evictQuietest(requestBuckets, bounded(maxEntries) / 10)
                        && reserveDeque(requestBuckets, requestSweep, key, cutoff, maxEntries, nowMillis))) {
            return new RateResult(RateAction.CAPACITY, 0);
        }
        Deque<Long> bucket = requestBuckets.computeIfAbsent(key, ignored -> new Bucket());
        synchronized (bucket) {
            if (bucket instanceof Bucket own) {
                own.windowMillis = Math.max(1, windowSeconds) * 1_000L;
                own.limit = Math.max(1, maxRequests);
            }
            while (!bucket.isEmpty() && bucket.peekFirst() < cutoff) bucket.removeFirst();
            bucket.addLast(nowMillis);
            int count = bucket.size();
            if (count > Math.max(1, floodThreshold)) return new RateResult(RateAction.FLOOD, count);
            if (count > Math.max(1, maxRequests)) return new RateResult(RateAction.LIMIT, count);
            return new RateResult(RateAction.ALLOW, count);
        }
    }

    @Override
    public boolean recordFormGet(String key, long nowMillis, int ttlSeconds, int maxEntries) {
        if (!formGets.containsKey(key) && formGets.size() >= bounded(maxEntries)) {
            long cutoff = nowMillis - Math.max(1, ttlSeconds) * 1_000L;
            if (cutoff <= formSweep.oldest) return false;
            long[] oldest = {Long.MAX_VALUE};
            formGets.entrySet().removeIf(entry -> {
                long timestamp = entry.getValue();
                if (timestamp < cutoff) return true;
                oldest[0] = Math.min(oldest[0], timestamp);
                return false;
            });
            formSweep.oldest = oldest[0] == Long.MAX_VALUE ? Long.MIN_VALUE : oldest[0];
            if (formGets.size() >= bounded(maxEntries)) return false;
        }
        formGets.put(key, nowMillis);
        return true;
    }

    @Override
    public Long getFormGet(String key) {
        return formGets.get(key);
    }

    @Override
    public UuidResult recordUuid(
            String subject,
            int delta,
            long nowMillis,
            int windowSeconds,
            int blockThreshold,
            int maxEntries
    ) {
        if (delta == 0) return new UuidResult(0, false);
        long cutoff = nowMillis - Math.max(1, windowSeconds) * 1_000L;
        if (!reserveDeque(uuidEvents, uuidSweep, subject, cutoff, maxEntries, nowMillis)) return new UuidResult(0, false);
        Deque<UuidEvent> events = uuidEvents.computeIfAbsent(subject, ignored -> new ArrayDeque<>());
        synchronized (events) {
            while (!events.isEmpty() && events.peekFirst().timestampMillis() < cutoff) events.removeFirst();
            events.addLast(new UuidEvent(nowMillis, delta));
            int score = events.stream().mapToInt(UuidEvent::delta).sum();
            return new UuidResult(score, score >= Math.max(1, blockThreshold));
        }
    }

    @Override
    public void recordRecent(
            String subject,
            long nowMillis,
            int statusCode,
            int windowSeconds,
            int maxEntries
    ) {
        long cutoff = nowMillis - Math.max(1, windowSeconds) * 1_000L;
        if (!reserveDeque(recentEvents, recentSweep, subject, cutoff, maxEntries, nowMillis)) return;
        Deque<RecentEvent> events = recentEvents.computeIfAbsent(subject, ignored -> new ArrayDeque<>());
        synchronized (events) {
            events.addLast(new RecentEvent(nowMillis, statusCode));
            while (!events.isEmpty() && events.peekFirst().timestampMillis() < cutoff) events.removeFirst();
        }
    }

    @Override
    public RecentStats recentStats(String subject, long nowMillis, int windowSeconds) {
        Deque<RecentEvent> events = recentEvents.get(subject);
        if (events == null) return RecentStats.EMPTY;
        long cutoff = nowMillis - Math.max(1, windowSeconds) * 1_000L;
        long burstCutoff = nowMillis - 10_000L;
        int count = 0;
        int notFound = 0;
        int burst = 0;
        synchronized (events) {
            while (!events.isEmpty() && events.peekFirst().timestampMillis() < cutoff) events.removeFirst();
            // An emptied list can be freed whatever its age: let the next sweep run.
            if (events.isEmpty()) recentSweep.oldest = Long.MIN_VALUE;
            for (RecentEvent event : events) {
                if (event.timestampMillis() >= cutoff) {
                    count++;
                    if (event.statusCode() == 404) notFound++;
                    if (event.timestampMillis() >= burstCutoff) burst++;
                }
            }
        }
        return new RecentStats(count, notFound, burst);
    }

    @Override
    public void clear() {
        requestBuckets.clear();
        formGets.clear();
        uuidEvents.clear();
        recentEvents.clear();
        requestSweep.oldest = formSweep.oldest = uuidSweep.oldest = recentSweep.oldest = Long.MIN_VALUE;
    }

    private static int bounded(int maxEntries) {
        return Math.max(100, maxEntries);
    }

    /**
     * Drops up to about {@code count} keys holding fewer requests than their own limit, those whose
     * newest request is oldest first; true if any were dropped.
     */
    private static boolean evictQuietest(Map<String, Deque<Long>> state, int count) {
        long[] newest = state.values().stream()
                .filter(LocalRuntimeState::underOwnLimit)
                .mapToLong(LocalRuntimeState::newestOf).toArray();
        if (newest.length == 0) return false;
        java.util.Arrays.sort(newest);
        long threshold = newest[Math.min(newest.length, Math.max(1, count)) - 1];
        return state.entrySet().removeIf(entry ->
                underOwnLimit(entry.getValue()) && newestOf(entry.getValue()) <= threshold);
    }

    private static boolean underOwnLimit(Deque<Long> bucket) {
        return sizeOf(bucket) < (bucket instanceof Bucket own ? own.limit : Integer.MAX_VALUE);
    }

    private static int sizeOf(Deque<Long> bucket) {
        synchronized (bucket) {
            return bucket.size();
        }
    }

    private static long newestOf(Deque<Long> bucket) {
        synchronized (bucket) {
            Long newest = bucket.peekLast();
            return newest == null ? Long.MIN_VALUE : newest;
        }
    }

    private static <T> boolean reserveDeque(
            Map<String, Deque<T>> state,
            Sweep sweep,
            String key,
            long cutoff,
            int maxEntries,
            long nowMillis
    ) {
        if (state.containsKey(key) || state.size() < bounded(maxEntries)) return true;
        // sweep.oldest is when the first kept entry falls out of its window: until then a sweep
        // can free nothing. A rate bucket ages by its own route's window, others by the caller's.
        if (nowMillis <= sweep.oldest) return false;
        long callerWindow = nowMillis - cutoff;
        long[] freeAt = {Long.MAX_VALUE};
        state.entrySet().removeIf(entry -> {
            Deque<T> values = entry.getValue();
            Object newest = values.peekLast();
            if (newest == null) return true;
            long timestamp = newest instanceof Long value ? value
                    : newest instanceof UuidEvent value ? value.timestampMillis()
                    : ((RecentEvent) newest).timestampMillis();
            long window = values instanceof Bucket own ? own.windowMillis : callerWindow;
            if (timestamp < nowMillis - window) return true;
            freeAt[0] = Math.min(freeAt[0], timestamp + window);
            return false;
        });
        sweep.oldest = freeAt[0] == Long.MAX_VALUE ? Long.MIN_VALUE : freeAt[0];
        return state.size() < bounded(maxEntries);
    }
}
