// AI attribution: written with Claude Code (Claude Opus 5.5); see ATTRIBUTION.md in lillytpress/episode-club-ml.
import { test } from "node:test";
import assert from "node:assert/strict";
import { hashKey, RateLimiter, TtlCache } from "./limits.ts";

test("TtlCache expires entries and evicts the oldest when full", () => {
  let t = 0;
  const cache = new TtlCache<number>(1000, 2, () => t);
  cache.set("a", 1);
  assert.equal(cache.get("a"), 1);
  t = 1000;
  assert.equal(cache.get("a"), undefined);
  cache.set("b", 2);
  cache.set("c", 3);
  cache.set("d", 4); // evicts b
  assert.equal(cache.get("b"), undefined);
  assert.equal(cache.get("d"), 4);
});

test("RateLimiter allows a burst, then refills over time", () => {
  let t = 0;
  const rl = new RateLimiter(6, 2, () => t); // 6/min = one token every 10 s
  assert.equal(rl.take("u"), 0);
  assert.equal(rl.take("u"), 0);
  assert.equal(rl.take("u"), 10);
  assert.equal(rl.take("other"), 0, "buckets are per key");
  t = 10_000;
  assert.equal(rl.take("u"), 0);
});

test("hashKey is stable and sensitive to changes", () => {
  assert.equal(hashKey("abc"), hashKey("abc"));
  assert.notEqual(hashKey("abc"), hashKey("abd"));
});
