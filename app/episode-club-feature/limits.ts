// Production guards for the ClubRec "classic picks" route: an in-memory TTL cache and a per-user
// token-bucket rate limiter. Pure classes (clock injectable), so they're unit-testable.
//
// Note: on Vercel each serverless instance has its own memory, so these are best-effort per instance.
// That's fine here: scoring is cheap (no paid API), and the guards exist to absorb refresh-spamming
// and repeated TMDB lookups. The Claude route keeps its database-backed cooldown.
//
// AI attribution: written with Claude Code (Claude Opus 5.5); see ATTRIBUTION.md in lillytpress/episode-club-ml.

export class TtlCache<V> {
  private store = new Map<string, { value: V; expires: number }>();
  private ttlMs: number;
  private maxEntries: number;
  private now: () => number;
  constructor(ttlMs: number, maxEntries = 500, now: () => number = Date.now) {
    this.ttlMs = ttlMs;
    this.maxEntries = maxEntries;
    this.now = now;
  }

  get(key: string): V | undefined {
    const hit = this.store.get(key);
    if (!hit) return undefined;
    if (hit.expires <= this.now()) {
      this.store.delete(key);
      return undefined;
    }
    return hit.value;
  }

  set(key: string, value: V): void {
    if (this.store.size >= this.maxEntries) {
      // Evict the oldest insertion (Map keeps insertion order).
      const oldest = this.store.keys().next().value;
      if (oldest !== undefined) this.store.delete(oldest);
    }
    this.store.set(key, { value, expires: this.now() + this.ttlMs });
  }
}

export class RateLimiter {
  private buckets = new Map<string, { tokens: number; last: number }>();
  private perMinute: number;
  private burst: number;
  private now: () => number;
  constructor(perMinute: number, burst: number, now: () => number = Date.now) {
    this.perMinute = perMinute;
    this.burst = burst;
    this.now = now;
  }

  /** Takes a token for `key`. Returns 0 if allowed, else the seconds to wait. */
  take(key: string): number {
    const t = this.now();
    const b = this.buckets.get(key) ?? { tokens: this.burst, last: t };
    b.tokens = Math.min(this.burst, b.tokens + ((t - b.last) / 60_000) * this.perMinute);
    b.last = t;
    this.buckets.set(key, b);
    this.prune(t);
    if (b.tokens >= 1) {
      b.tokens -= 1;
      return 0;
    }
    return Math.ceil(((1 - b.tokens) * 60) / this.perMinute);
  }

  /** Drops buckets that have refilled completely, so the map doesn't grow with every user ever seen. */
  private prune(t: number) {
    if (this.buckets.size < 1000) return;
    const refillMs = (this.burst / this.perMinute) * 60_000;
    for (const [k, b] of this.buckets) if (t - b.last > refillMs) this.buckets.delete(k);
  }
}

/** Small, stable string hash (FNV-1a) for cache keys. */
export function hashKey(s: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16);
}
